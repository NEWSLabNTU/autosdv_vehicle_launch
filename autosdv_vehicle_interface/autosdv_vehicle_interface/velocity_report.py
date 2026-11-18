#!/usr/bin/env python3
"""
Velocity report node for AutoSDV.

Measures the vehicle's speed from a rear wheel's hall-sensor edges. The
arithmetic is VelocityEstimator's (velocity_estimator.py), shared with the
rc_sim headless lockstep run; this node supplies one edge per magnet and the clock.

``hardware``: ``real`` (the default) or ``sim`` (SimGPIO: edges from the
autosdv_rc_sim plant, each carrying its true time). On the car the edges come
from hall_sensor.GpioBurstReader: the sensor chatters at each switch and
switches twice per magnet, so it counts one burst per magnet (the one that
settles at ``active_level``), timed at the burst's first edge by the kernel. In sim the node
also acknowledges each report on the plant's clock handshake (hal.py,
LockstepParticipant) after publishing it.

``reverse_enabled`` (default false): the hall sensor gives a magnitude only,
so the sign comes from the actuator, which publishes the direction it drives
the car on ``~/input/drive_direction`` (std_msgs/Int8, latched; -1 from a
reverse request's arming until the car stands still after it, +1 otherwise).
With it on, the report is negative while that direction is -1, so Autoware's
controller sees the car rolling backward, coasting included. Off, the
direction is ignored and the report is never negative, as it always was.
"""
import math
import sys

from autosdv_vehicle_interface.hal import (
    HARDWARE_REAL, make_gpio, make_lockstep_participant, timer_deadline_ns, VELOCITY_REPORT)
from autosdv_vehicle_interface.hall_sensor import (
    DEFAULT_ACTIVE_LEVEL, DEFAULT_BURST_GAP, GpioBurstReader)
from autosdv_vehicle_interface.velocity_estimator import VelocityEstimator
from autoware_vehicle_msgs.msg import VelocityReport
import rclpy
from rclpy import Parameter
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Int8


def make_burst_reader(pin, on_marker, clock_ns, burst_gap, active_level):
    """The car's hall-sensor reader (a seam: tests replace it)."""
    return GpioBurstReader(pin, on_marker, clock_ns, burst_gap=burst_gap,
                           active_level=active_level)


class AutoSdvVelocityReportNode(Node):
    """Publish VelocityReport messages from hall-sensor edge timing."""

    def __init__(self, **kwargs) -> None:
        super().__init__('autosdv_velocity_report_node', **kwargs)

        self.declare_parameter("pin", Parameter.Type.INTEGER)
        self.declare_parameter("rate", Parameter.Type.DOUBLE)
        self.declare_parameter("wheel_diameter", Parameter.Type.DOUBLE)
        self.declare_parameter("markers_per_rotation", Parameter.Type.INTEGER)
        self.declare_parameter("frame_id", Parameter.Type.STRING)
        self.declare_parameter('hardware', HARDWARE_REAL)
        # 1 = each edge gap alone; 3 rejects a late GPIO callback (velocity_estimator.py)
        self.declare_parameter('gap_median_window', 1)
        # speed over a time window instead of each gap (0 = off), at least min_edges edges,
        # rising at most max_accel (0 = off) (velocity_estimator.py)
        self.declare_parameter('speed_window', 0.0)
        self.declare_parameter('min_edges', 3)
        self.declare_parameter('max_accel', 0.0)
        # real only: quiet time [s] that ends an edge burst, and the level a burst
        # settles at when a magnet arrives (hall_sensor.py)
        self.declare_parameter('burst_gap', DEFAULT_BURST_GAP)
        self.declare_parameter('active_level', DEFAULT_ACTIVE_LEVEL)
        # Sign the speed by the actuator's drive direction (module docstring)
        self.declare_parameter('reverse_enabled', False)

        self.publisher = self.create_publisher(VelocityReport, '~/output/velocity_status', 1)
        self.reverse_enabled = bool(self.get_parameter('reverse_enabled').value)
        self.drive_direction = 1
        if self.reverse_enabled:
            self.direction_sub = self.create_subscription(
                Int8, '~/input/drive_direction', self.direction_callback,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.get_logger().info("reverse_enabled: the speed is signed by the actuator's "
                                   'drive direction')

        wheel_diameter_cm = self.get_parameter('wheel_diameter').get_parameter_value().double_value
        wheel_circumference_meters = wheel_diameter_cm / 100.0 * math.pi
        self.wheel_circumference_meters = wheel_circumference_meters
        self.markers_per_rotation = (
            self.get_parameter('markers_per_rotation').get_parameter_value().integer_value
        )
        self.frame_id = self.get_parameter('frame_id').get_parameter_value().string_value
        self.distance_per_marker = wheel_circumference_meters / self.markers_per_rotation
        self.estimator = VelocityEstimator(
            self.distance_per_marker,
            gap_median=self.get_parameter('gap_median_window').get_parameter_value().integer_value,
            window=float(self.get_parameter('speed_window').value),
            min_edges=int(self.get_parameter('min_edges').value),
            max_accel=float(self.get_parameter('max_accel').value))
        self.clock = self.get_clock()

        # The hall sensor: one burst per magnet on the car, the rc_sim plant's edges in simulation
        self.pin = self.get_parameter('pin').get_parameter_value().integer_value
        self.reader = None
        if self.get_parameter('hardware').value == HARDWARE_REAL:
            self.reader = make_burst_reader(
                self.pin, lambda stamp_ns: self.on_gpio_rising(self.pin, stamp_ns),
                lambda: self.clock.now().nanoseconds,
                burst_gap=self.get_parameter('burst_gap').value,
                active_level=self.get_parameter('active_level').value)
            self.gpio = None
            self.get_logger().info(f'hall sensor: {self.reader.description}, one count per burst '
                                   f'settling at {self.get_parameter("active_level").value}')
        else:
            self.gpio = make_gpio(self.get_parameter('hardware').value, node=self)
            self.gpio.setmode(self.gpio.BOARD)
            self.gpio.setup(self.pin, self.gpio.IN)
            self.gpio.add_event_detect(self.pin, self.gpio.RISING, callback=self.on_gpio_rising)

        rate = self.get_parameter('rate').get_parameter_value().double_value
        self.timer = self.create_timer(1.0 / rate, self.publish_callback)

        # Sim only: the plant's clock handshake. late_edges counts edges that arrived
        # after a report already covering their time (a race the handshake should prevent).
        # A report whose edges the plant has not finished sending is held until they arrive.
        self.lockstep = make_lockstep_participant(
            self.get_parameter('hardware').value, self, VELOCITY_REPORT,
            on_status=self._on_lockstep_status)
        self.last_report_ns = None
        self.late_edges = 0
        self._held_report_ns = None
        if self.lockstep is not None:
            self.gpio.on_until = self._on_edges_until

    def publish_callback(self) -> None:
        """Publish the current estimate (zero once the edges have stopped)."""
        if self.lockstep is None:
            self.publish_report()
            return
        deadline = timer_deadline_ns(self.timer, self.clock.now().nanoseconds)
        if self._held_report_ns is not None:
            # superseded: the plant moved on without the edges (a lockstep timeout)
            self.lockstep.ack(self._held_report_ns, self.timer.timer_period_ns, skipped=1)
            self._held_report_ns = None
        if self.lockstep.active and self.gpio.awaiting_edges(deadline):
            self._held_report_ns = deadline
            return
        self._lockstep_report(deadline)

    def _on_edges_until(self, until_ns: int) -> None:
        held = self._held_report_ns
        if held is not None and until_ns >= held:
            self._held_report_ns = None
            self._lockstep_report(held)

    def _on_lockstep_status(self, active: bool) -> None:
        held = self._held_report_ns
        if not active and held is not None:
            self._held_report_ns = None
            self._lockstep_report(held)

    def _lockstep_report(self, deadline_ns: int) -> None:
        """Publish the report, then acknowledge its deadline."""
        curr_time = self.publish_report()
        self.last_report_ns = curr_time.nanoseconds
        self.lockstep.ack(deadline_ns, self.timer.timer_period_ns, late_edges=self.late_edges)

    def publish_report(self):
        """Publish the estimate at the current time; return that time."""
        curr_time = self.clock.now()
        msg = VelocityReport()
        msg.header.stamp = curr_time.to_msg()
        msg.header.frame_id = self.frame_id
        speed = self.estimator.report(curr_time.nanoseconds)
        if self.reverse_enabled and self.drive_direction < 0 and speed > 0.0:
            speed = -speed
        msg.longitudinal_velocity = speed
        msg.lateral_velocity = 0.0
        msg.heading_rate = 0.0
        self.publisher.publish(msg)
        return curr_time

    def direction_callback(self, msg: Int8) -> None:
        """Take the actuator's drive direction (+1 forward, -1 reverse)."""
        self.drive_direction = -1 if msg.data < 0 else 1

    def on_gpio_rising(self, channel, stamp_ns=None) -> None:
        """
        Register a marker edge.

        Args:
            channel: GPIO channel that triggered the event
            stamp_ns: The edge's time [ns]: the burst's first edge on the car,
                the true time from a simulated backend; None times it on arrival.
        """
        if stamp_ns is None:
            stamp_ns = self.clock.now().nanoseconds
        elif self.last_report_ns is not None and stamp_ns <= self.last_report_ns:
            self.late_edges += 1
        self.estimator.on_edge(stamp_ns)


def main():
    """
    Main function to initialize and run the node.
    """
    rclpy.init(args=sys.argv)
    node = AutoSdvVelocityReportNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Gracefully shutdown on keyboard interrupt
        pass
    finally:
        # Destroy the node explicitly
        if node.reader is not None:
            node.reader.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
