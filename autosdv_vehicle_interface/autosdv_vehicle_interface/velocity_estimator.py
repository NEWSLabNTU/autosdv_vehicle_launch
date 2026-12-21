#!/usr/bin/env python3
"""
Wheel speed from hall-sensor edges: velocity_report's arithmetic, without ROS.

Shared by the velocity_report node and the rc_sim headless lockstep run, so a
headless run measures speed with the car's code. Times are integer
nanoseconds, the unit of the ROS clock, which keeps the arithmetic identical
to the node's ``(now - last).nanoseconds / 10**9``.

- Each edge gives an instantaneous speed ``distance_per_marker / dt``
  (edges closer than 1 ms are ignored), smoothed by an EMA (alpha 0.3).
- ``gap_bound``: no edge for ``since`` seconds means the wheel rolled less
  than one marker spacing in that time, so the estimate is capped at
  ``overdue_slack * distance_per_marker / since``. Without it the estimate
  holds its last value until the timeout after the wheel stops.
- No edge for ``timeout`` seconds: zero.
- ``gap_median`` (1 = off): the gap is the median of the last N edge gaps.
  The node times an edge when its GPIO callback runs, so one late callback
  makes a long gap followed by a short one, and the short one reads far too
  fast (car C: 0.5 -> 0.88 m/s at a steady PWM, which the controller answers
  by slowing the car). A median of 3 rejects that pair.
- ``window`` [s] (0 = off, the edge-to-edge mode above): the speed is the
  distance over the time spanned by the edges of the last ``window`` seconds,
  and never fewer than ``min_edges`` edges, as gpio_speed.py counts it. One
  uneven gap then moves the estimate by one marker in the span instead of
  becoming a spike (car B, 2026-11-23: gap speeds of 0.5-9.6 m/s within one
  second of a slow drive, while counting read steady). After a stop it reads
  zero until ``min_edges`` edges have arrived.
- ``max_accel`` [m/s^2] (0 = off): the estimate rises at most this fast, from
  zero at the first edge after a stop. A wheel rocking on a magnet at the
  start switches the sensor several times in a few milliseconds; the car
  cannot reach that speed in that time, so it reads near zero.

The sensor has no direction: the result is never negative.
"""
from collections import deque
import statistics
from typing import Optional


class VelocityEstimator:
    """Edge-to-edge wheel speed, as published by velocity_report."""

    MIN_EDGE_DT = 0.001  # [s] shorter gaps are noise (about 27 m/s for this wheel)

    def __init__(self, distance_per_marker: float, alpha: float = 0.3,
                 timeout: float = 0.5, overdue_slack: float = 1.5,
                 gap_median: int = 1, window: float = 0.0, min_edges: int = 3,
                 max_accel: float = 0.0):
        if gap_median < 1:
            raise ValueError(f'gap_median must be at least 1, got {gap_median}')
        if window < 0.0 or max_accel < 0.0:
            raise ValueError('window and max_accel must not be negative')
        if min_edges < 2:
            raise ValueError(f'min_edges must be at least 2, got {min_edges}')
        self.window_ns = int(round(window * 1e9))
        self.min_edges = min_edges
        self.max_accel = max_accel
        self.edges: deque = deque()   # window mode: edge times since the last stop
        self.ref: Optional[tuple] = None   # (velocity, t_ns) the acceleration cap rises from
        self.distance_per_marker = distance_per_marker
        self.gaps: deque = deque(maxlen=gap_median)
        self.alpha = alpha
        self.timeout = timeout
        self.overdue_slack = overdue_slack
        self.last_edge_ns: Optional[int] = None
        self.current_velocity = 0.0

    def gap_bound(self, now_ns: int) -> float:
        """Cap the estimate at what the time since the last edge allows."""
        if self.last_edge_ns is None:
            return self.current_velocity
        since = (now_ns - self.last_edge_ns) / (10**9)
        if since <= 0.0:
            return self.current_velocity
        return min(self.current_velocity,
                   self.overdue_slack * self.distance_per_marker / since)

    def on_edge(self, t_ns: int) -> None:
        """Register a marker edge at ``t_ns``."""
        if self.window_ns > 0:
            self._on_edge_window(t_ns)
            return
        if self.last_edge_ns is not None:
            dt = (t_ns - self.last_edge_ns) / (10**9)
            if dt > self.MIN_EDGE_DT:
                self.gaps.append(dt)
                instantaneous = self.distance_per_marker / statistics.median(self.gaps)
                # Start from the capped estimate, so a slowdown the cap already
                # showed does not bounce back up through the EMA
                self.current_velocity = self.gap_bound(t_ns)
                if self.current_velocity == 0.0:
                    self.current_velocity = instantaneous
                else:
                    self.current_velocity = (
                        self.alpha * instantaneous
                        + (1.0 - self.alpha) * self.current_velocity
                    )
        self.last_edge_ns = t_ns

    def _on_edge_window(self, t_ns: int) -> None:
        last = self.last_edge_ns
        if last is not None and (t_ns - last) / (10**9) <= self.MIN_EDGE_DT:
            return
        self.edges.append(t_ns)
        while len(self.edges) > self.min_edges and t_ns - self.edges[1] >= self.window_ns:
            self.edges.popleft()
        self.last_edge_ns = t_ns
        if self.ref is None:
            self.ref = (0.0, t_ns)
        if len(self.edges) < self.min_edges:
            self.current_velocity = 0.0
            return
        v = (len(self.edges) - 1) * self.distance_per_marker / ((t_ns - self.edges[0]) / (10**9))
        if self.max_accel > 0.0:
            v_ref, t_ref = self.ref
            v = min(v, v_ref + self.max_accel * (t_ns - t_ref) / (10**9))
        self.current_velocity = v
        self.ref = (v, t_ns)

    def report(self, now_ns: int) -> float:
        """Return the speed published at ``now_ns`` (applies the timeout, then the cap)."""
        if self.last_edge_ns is not None:
            if (now_ns - self.last_edge_ns) / (10**9) > self.timeout:
                self.current_velocity = 0.0
                # a stop: the next run starts from fresh gaps
                self.gaps.clear()
                self.edges.clear()
                self.ref = None
        return self.gap_bound(now_ns)
