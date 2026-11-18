#!/usr/bin/env python3
"""
The actuator's control logic, free of ROS.

actuator.py wraps this class: it turns ROS messages into the calls below and
writes the returned PWM to the PCA9685. The rc_sim headless lockstep run drives the
same class directly, so a headless run is the car's code, tick for tick.

Times are seconds on clocks the caller chooses: ``now`` for the PID's dt and
the shell (the node: wall time, or the ROS clock under use_sim_time), and
``monotonic_now`` for the watchdogs.
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

from autosdv_vehicle_interface.longitudinal import (
    ESC_PWM_KEYS,
    LongitudinalShell,
    OVERRIDE_COMMAND_TIMEOUT,
    OVERRIDE_EMERGENCY,
    OVERRIDE_VELOCITY_TIMEOUT,
    ShellConfig,
)
from autosdv_vehicle_interface.safety import InputState, InputWatchdog
from autosdv_vehicle_interface.speed_controller import DEFAULT_SPEED_CONTROLLER

# Parameters the node declares with a default; the others come from
# actuator.yaml and vehicle_info.param.yaml and have none.
DEFAULTS: Dict[str, Any] = {
    'speed_controller_class': DEFAULT_SPEED_CONTROLLER,
    'speed_controller_params': '',
    'speed_controller_dt_source': 'velocity_report',
    'controller_fault_holdoff': 1.0,
    'controller_max_faults': 3,
    'control_cmd_timeout': 0.3,
    'control_cmd_max_stamp_age': 0.5,
    'velocity_timeout': 0.5,
    'override_brake_duration': 1.5,
    'enable_emergency_input': True,
    'emergency_stop_on_any_mrm': False,
    'neutral_write_timeout': 0.5,
    # The car's ESC thresholds (longitudinal.py, docs/design/esc-pwm-model.md);
    # 0 = not measured, which leaves the shell as it always was.
    'forward_start_pwm': 0,
    'forward_hold_pwm': 0,
    'reverse_stop_pwm': 0,
    'reverse_start_pwm': 0,
    'reverse_arm_pwm': 0,
    # The default controller's ESC dead-band compensation (speed_controller.py),
    # set per car in its speed_controller.param.yaml; off unless set
    'esc_deadzone_compensation': False,
    'drive_floor_pwm': 0,
    # The steering servo's dead band around init_steer, per car (0 = none)
    'steer_deadband': 0,
    'steer_deadband_min_angle': 0.01,
    # Stop the motor when it is driven but the wheel speed reads zero
    # (longitudinal.py); on for every car, off for a lifted-car inspection
    'wheel_speed_check_enabled': True,
    'wheel_speed_check_pwm_margin': 10,
    'wheel_speed_check_time': 1.0,
    'wheel_speed_check_min_speed': 0.05,
    # Deliberate reverse (longitudinal.py); off unless asked for, and refused
    # when the car's reverse thresholds are not measured
    'reverse_enabled': False,
    'reverse_max_speed': 0.5,
    'reverse_floor_pwm': 0,
    'reverse_ff_gain': 20.0,
    'reverse_kp': 20.0,
    'reverse_ki': 20.0,
    'reverse_integral_limit': 15.0,
    'reverse_arm_time': 0.3,
    'reverse_arm_margin': 5,
    'reverse_arm_return_time': 0.3,
    'reverse_standstill_time': 0.5,
}

# The reverse parameters, in DEFAULTS (not the ESC thresholds: ESC_PWM_KEYS)
REVERSE_KEYS = ('reverse_enabled', 'reverse_max_speed', 'reverse_floor_pwm', 'reverse_ff_gain',
                'reverse_kp', 'reverse_ki', 'reverse_integral_limit', 'reverse_arm_time',
                'reverse_arm_margin',
                'reverse_arm_return_time', 'reverse_standstill_time')

# The wheel speed check's parameters, in DEFAULTS
WHEEL_SPEED_CHECK_KEYS = ('wheel_speed_check_enabled', 'wheel_speed_check_pwm_margin',
                          'wheel_speed_check_time', 'wheel_speed_check_min_speed')

# vehicle_info.param.yaml's names -> the names this code uses
FILE_KEY_RENAMES = {
    'max_steer_angle': 'max_steering_angle',
    'wheel_base': 'wheelbase',
    'wheel_tread': 'track_width',
}

# Actuator parameters every speed controller receives in its params dict
SPEED_CONTROLLER_BASE_PARAMS = (
    'init_pwm', 'min_pwm', 'max_pwm', 'brake_pwm', 'rate',
    'kp_speed', 'ki_speed', 'kd_speed', 'integral_limit',
    'enable_conditional_integration', 'derivative_filter_alpha',
    # the car's ESC dead band, for a controller that compensates it
    'forward_start_pwm', 'forward_hold_pwm', 'full_stop_threshold',
    'esc_deadzone_compensation', 'drive_floor_pwm',
)


def normalize_params(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Turn merged parameter files into the dict the node builds from its parameters."""
    params = dict(DEFAULTS)
    for key, value in raw.items():
        params[FILE_KEY_RENAMES.get(key, key)] = value
    return params


def build_controller_params(params: Dict[str, Any],
                            overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the speed controller's params: the actuator's base set, overrides winning."""
    controller_params = {name: params[name] for name in SPEED_CONTROLLER_BASE_PARAMS}
    controller_params.update(overrides or {})
    return controller_params


@dataclass
class State:
    """
    Dataclass to hold the current state of the controller.

    Attributes:
        target_speed: Target longitudinal velocity from control commands
        current_speed: Current measured vehicle speed
        target_tire_angle: Target steering tire angle from control commands
        current_tire_angle: Current measured tire angle (if available)

        last_speed: Previous measured speed (for velocity estimation)
        last_update_time: Wall time of the last velocity report

    The motor-side state (PWM held in deadband, reverse intent, PWM offset)
    lives in LongitudinalShell.
    """

    target_speed: Optional[float]
    current_speed: Optional[float]

    target_tire_angle: Optional[float]
    current_tire_angle: Optional[float]

    # Control state variables
    last_speed: float
    last_update_time: float

    # Filtered values for PID control (with defaults - must be at end)
    filtered_measured_velocity: float = 0.0
    filtered_target_velocity: float = 0.0
    filtered_pwm_output: float = 0.0  # Smoothed PWM output


@dataclass
class Config:
    """
    Dataclass to hold the configuration parameters.

    All values are loaded from actuator.yaml (single source of truth).

    Attributes:
        min_pwm: Minimum PWM value for backward movement
        init_pwm: Initial PWM value (stopped)
        max_pwm: Maximum PWM value for forward movement
        brake_pwm: PWM value for active braking
        min_steer: Minimum steering PWM value (left turn)
        init_steer: Initial steering PWM value (straight)
        max_steer: Maximum steering PWM value (right turn)
        tire_angle_to_steer_ratio: Conversion ratio from tire angle to steering PWM
        steering_speed: Maximum steering speed [rad/s]
        max_steering_angle: Maximum steering angle [rad]
        wheelbase: Distance between front and rear axles [m]
        track_width: Distance between left and right wheels [m]
        steer_deadband: Counts around init_steer where the servo does not move
            the wheels; a command outside steer_deadband_min_angle starts there
        steer_deadband_min_angle: |angle| [rad] below which the steering stays
            centred when steer_deadband is set
    """

    min_pwm: int
    init_pwm: int
    max_pwm: int
    brake_pwm: int

    min_steer: int
    init_steer: int
    max_steer: int

    tire_angle_to_steer_ratio: float

    # Ackermann-specific parameters
    steering_speed: float
    max_steering_angle: float

    # Ackermann geometry (from actuator.yaml)
    wheelbase: float
    track_width: float

    steer_deadband: int = 0
    steer_deadband_min_angle: float = 0.01


def make_config(params: Dict[str, Any]) -> Config:
    return Config(
        min_pwm=params['min_pwm'],
        init_pwm=params['init_pwm'],
        max_pwm=params['max_pwm'],
        brake_pwm=params['brake_pwm'],
        min_steer=params['min_steer'],
        init_steer=params['init_steer'],
        max_steer=params['max_steer'],
        tire_angle_to_steer_ratio=params['tire_angle_to_steer_ratio'],
        steering_speed=params['steering_speed'],
        max_steering_angle=params['max_steering_angle'],
        wheelbase=params['wheelbase'],
        track_width=params['track_width'],
        steer_deadband=int(params.get('steer_deadband', 0) or 0),
        steer_deadband_min_angle=float(params.get('steer_deadband_min_angle', 0.01)),
    )


def make_shell_config(params: Dict[str, Any]) -> ShellConfig:
    return ShellConfig(
        init_pwm=params['init_pwm'],
        min_pwm=params['min_pwm'],
        max_pwm=params['max_pwm'],
        brake_pwm=params['brake_pwm'],
        full_stop_threshold=params['full_stop_threshold'],
        brake_threshold=params['brake_threshold'],
        velocity_deadband=params['velocity_deadband'],
        override_brake_duration=params['override_brake_duration'],
        controller_fault_holdoff=params['controller_fault_holdoff'],
        controller_max_faults=params['controller_max_faults'],
        dt_source=params['speed_controller_dt_source'],
        **{key: int(params[key]) for key in ESC_PWM_KEYS},
        wheel_speed_check_enabled=bool(params['wheel_speed_check_enabled']),
        wheel_speed_check_pwm_margin=int(params['wheel_speed_check_pwm_margin']),
        wheel_speed_check_time=float(params['wheel_speed_check_time']),
        wheel_speed_check_min_speed=float(params['wheel_speed_check_min_speed']),
        reverse_enabled=bool(params['reverse_enabled']),
        reverse_floor_pwm=int(params['reverse_floor_pwm']),
        reverse_arm_margin=int(params['reverse_arm_margin']),
        **{key: float(params[key]) for key in REVERSE_KEYS
           if key not in ('reverse_enabled', 'reverse_floor_pwm', 'reverse_arm_margin')},
    )


class ActuatorCore:
    """One actuator tick: watchdogs, overrides, the longitudinal shell, steering."""

    def __init__(self, params: Dict[str, Any], controller, logger=None, start_time: float = 0.0):
        self.config = make_config(params)
        self.speed_controller = controller
        self.longitudinal = LongitudinalShell(make_shell_config(params), controller, logger=logger)
        self.cmd_watchdog = InputWatchdog('control command', params['control_cmd_timeout'], logger)
        self.velocity_watchdog = InputWatchdog(
            'velocity report', params['velocity_timeout'], logger)
        self.vel_meas_alpha = params['velocity_measurement_filter_alpha']
        self.vel_cmd_alpha = params['velocity_command_filter_alpha']
        self.gate_emergency = False
        self.mrm_emergency = False
        self.state = State(
            target_speed=None,
            current_speed=None,
            target_tire_angle=None,
            current_tire_angle=None,
            last_speed=0.0,
            last_update_time=start_time,
        )

    def on_velocity(self, now: float, monotonic_now: float, speed: float) -> None:
        """Take a velocity report."""
        self.state.last_speed = (
            self.state.current_speed if self.state.current_speed is not None else 0.0
        )
        self.state.current_speed = speed
        self.state.last_update_time = now
        self.velocity_watchdog.feed(monotonic_now)

    def on_command(self, monotonic_now: float, velocity: float, tire_angle: float) -> None:
        """Take a usable control command (the node validates stamps and finiteness)."""
        self.cmd_watchdog.feed(monotonic_now)
        self.state.target_speed = velocity
        max_angle = self.config.max_steering_angle
        self.state.target_tire_angle = max(-max_angle, min(tire_angle, max_angle))

    def on_gear_command(self, reverse: bool) -> None:
        """Take Autoware's gear command (REVERSE or not); reverse needs it as well as the speed."""
        self.longitudinal.set_gear_reverse(reverse)

    def select_override(self, cmd_state: InputState, velocity_state: InputState) -> Optional[str]:
        """Return the reason the motor must stop regardless of the command, or None."""
        if self.gate_emergency or self.mrm_emergency:
            return OVERRIDE_EMERGENCY
        if cmd_state == InputState.TIMED_OUT:
            return OVERRIDE_COMMAND_TIMEOUT
        if velocity_state == InputState.TIMED_OUT:
            return OVERRIDE_VELOCITY_TIMEOUT
        return None

    def tick(self, now: float, monotonic_now: float) -> Tuple[int, int]:
        """Run one control tick; return (motor PWM, steering PWM)."""
        delta_time = now - self.state.last_update_time

        # Apply velocity filtering (exponential moving average)
        if self.state.current_speed is not None:
            raw = self.state.current_speed
            if self.state.filtered_measured_velocity == 0.0:
                self.state.filtered_measured_velocity = raw
            else:
                self.state.filtered_measured_velocity = (
                    self.vel_meas_alpha * raw
                    + (1.0 - self.vel_meas_alpha) * self.state.filtered_measured_velocity
                )
        if self.state.target_speed is not None:
            raw = self.state.target_speed
            if self.state.filtered_target_velocity == 0.0:
                self.state.filtered_target_velocity = raw
            else:
                self.state.filtered_target_velocity = (
                    self.vel_cmd_alpha * raw
                    + (1.0 - self.vel_cmd_alpha) * self.state.filtered_target_velocity
                )

        # Safety checks: command watchdog, stale velocity, emergency
        cmd_state = self.cmd_watchdog.check(monotonic_now)
        velocity_state = self.velocity_watchdog.check(monotonic_now)
        override = self.select_override(cmd_state, velocity_state)

        # Lateral control: centre the steering when the commands have stopped
        if cmd_state == InputState.TIMED_OUT:
            steer_value = self.config.init_steer
        else:
            steer_value = self.run_steering_control(delta_time)

        # Longitudinal control (see longitudinal.py)
        current_speed = (
            None if velocity_state == InputState.TIMED_OUT else self.state.current_speed
        )
        pwm_value = self.longitudinal.step(
            now, self.state.target_speed, current_speed, self.state.last_update_time, override)
        return pwm_value, steer_value

    def run_steering_control(self, delta_time: float) -> int:
        """
        Implement the steering control logic using the Ackermann model.

        The Ackermann model calculates inner and outer wheel angles:
        - Inner angle: atan(L / (R - track/2))
        - Outer angle: atan(L / (R + track/2))

        Where L = wheelbase, R = turning radius

        For simplicity with single steering servo, we use the average angle.

        Args:
            delta_time: Time since last update in seconds

        Returns:
            int: PWM value for the steering servo
        """
        # If no target tire angle available, return initial steering value (straight)
        if self.state.target_tire_angle is None:
            return self.config.init_steer

        # Clamp the commanded angle to limits
        commanded_angle = max(
            -self.config.max_steering_angle,
            min(self.state.target_tire_angle, self.config.max_steering_angle)
        )

        # Low-pass filter the commanded angle (from diagram)
        if not hasattr(self.state, 'filtered_commanded_angle'):
            self.state.filtered_commanded_angle = commanded_angle
        else:
            # EMA filter with alpha = 0.3 (from diagram)
            alpha = 0.3
            self.state.filtered_commanded_angle = (
                alpha * commanded_angle +
                (1.0 - alpha) * self.state.filtered_commanded_angle
            )

        clamped_angle = self.state.filtered_commanded_angle

        # Apply Ackermann geometry model
        if abs(clamped_angle) < 0.001:  # Near zero - straight ahead
            inner_angle = 0.0
            outer_angle = 0.0
        else:
            # Calculate turning radius from steering angle
            # R = L / tan(delta) where delta is the steering angle
            turning_radius = self.config.wheelbase / math.tan(abs(clamped_angle))

            # Calculate inner and outer wheel angles using Ackermann formula
            # Inner wheel (sharper turn)
            inner_radius = turning_radius - (self.config.track_width / 2.0)
            inner_angle = math.atan(self.config.wheelbase / inner_radius)

            # Outer wheel (gentler turn)
            outer_radius = turning_radius + (self.config.track_width / 2.0)
            outer_angle = math.atan(self.config.wheelbase / outer_radius)

            # Preserve sign from commanded angle
            if clamped_angle < 0:
                inner_angle = -inner_angle
                outer_angle = -outer_angle

        # For a single servo, use the average of inner and outer angles
        # (In a real Ackermann system, you'd have separate servos)
        average_angle = (inner_angle + outer_angle) / 2.0

        # Store for debugging
        self.state.current_tire_angle = average_angle

        # Convert the steering angle to PWM value
        steer = average_angle * self.config.tire_angle_to_steer_ratio
        if self.config.steer_deadband > 0:
            # A servo whose wheels do not move within +-steer_deadband counts of
            # init_steer (car C, about 385..412 around 400) ignores every small
            # correction; the tracker's error grows until a large one moves the
            # wheels, late, and the car snakes. A command starts at the band's
            # edge instead; a near-zero one stays centred, so it does not chatter.
            if abs(average_angle) < self.config.steer_deadband_min_angle:
                steer = 0.0
            else:
                steer = math.copysign(self.config.steer_deadband + abs(steer), steer)
        steer_pwm = self.config.init_steer + int(steer)

        # Clamp PWM to limits
        steer_pwm = max(self.config.min_steer, min(self.config.max_steer, steer_pwm))

        return steer_pwm
