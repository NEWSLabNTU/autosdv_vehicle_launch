# Copyright 2026 NEWSLab, National Taiwan University
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The actuator node, with the PCA9685 replaced by a fake.

Needs rclpy and the Autoware message packages (skipped without them); never
touches I2C or GPIO.
"""
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest
import yaml

os.environ.setdefault("ROS_DOMAIN_ID", "75")
rclpy = pytest.importorskip("rclpy")
actuator = pytest.importorskip("autosdv_vehicle_interface.actuator")

from autoware_adapi_v1_msgs.msg import MrmState  # noqa: E402
from autoware_control_msgs.msg import Control  # noqa: E402
from autoware_vehicle_msgs.msg import VelocityReport  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from tier4_vehicle_msgs.msg import VehicleEmergencyStamped  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ACTUATOR_YAML = os.path.join(PKG, "params", "actuator.yaml")
VEHICLE_INFO_YAML = os.path.join(
    PKG, "..", "autosdv_vehicle_description", "config", "vehicle_info.param.yaml"
)
# The neutral outputs are whatever actuator.yaml says: they differ per car.
with open(ACTUATOR_YAML) as _f:
    _P = yaml.safe_load(_f)["/**"]["ros__parameters"]
INIT_PWM, INIT_STEER, BRAKE_PWM = _P["init_pwm"], _P["init_steer"], _P["brake_pwm"]


def load_params(**overrides):
    values = {}
    for path in (ACTUATOR_YAML, VEHICLE_INFO_YAML):
        with open(path) as f:
            values.update(yaml.safe_load(f)["/**"]["ros__parameters"])
    values['vehicle_id'] = 'car_a'     # actuator.yaml's values are car A's
    values.update(overrides)
    return [Parameter(k, value=v) for k, v in values.items()]


@pytest.fixture(scope="module")
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


@pytest.fixture
def make_node(ros, fake_pca, monkeypatch):
    monkeypatch.setattr(actuator, "PCA9685", fake_pca)
    nodes = []

    def _make(**overrides):
        overrides.setdefault("enable_debug_publishing", False)
        node = actuator.AutoSdvActuator(parameter_overrides=load_params(**overrides))
        nodes.append(node)
        return node

    yield _make
    for node in nodes:
        node._neutral_written = True  # already checked where it matters
        node.destroy_node()


@pytest.mark.parametrize('vehicle_id', ['', 'default'])
def test_refuses_to_start_without_a_vehicle_id(make_node, vehicle_id):
    with pytest.raises(RuntimeError, match='vehicle_id:=car_a'):
        make_node(vehicle_id=vehicle_id)


def control(node, velocity, steer=0.0, age=0.0, stamped=True):
    msg = Control()
    msg.longitudinal.velocity = float(velocity)
    msg.lateral.steering_tire_angle = float(steer)
    if stamped:
        now_ns = node.get_clock().now().nanoseconds - int(age * 1e9)
        msg.stamp.sec, msg.stamp.nanosec = divmod(now_ns, 10**9)
    node.control_callback(msg)


def velocity(node, speed):
    msg = VelocityReport()
    msg.longitudinal_velocity = float(speed)
    node.velocity_callback(msg)


def tick(node):
    node.timer_callback()
    return node.driver.last(0), node.driver.last(1)


def expire_commands(node, seconds=1.0):
    node.cmd_watchdog.last_feed_time -= seconds


def test_bad_controller_refuses_to_start_before_touching_hardware(make_node, fake_pca):
    with pytest.raises(ImportError):
        make_node(speed_controller_class="no_such_pkg.speed_pid:SpeedPID")
    assert fake_pca.instances == []


def test_waits_in_neutral_until_commanded(make_node):
    node = make_node()
    assert tick(node) == (INIT_PWM, INIT_STEER)
    assert node.longitudinal.mode.value == "waiting"


def test_watchdog_brakes_then_neutral_and_recovers(make_node):
    node = make_node()
    velocity(node, 1.0)
    control(node, 1.0, steer=0.2)
    motor, steer = tick(node)
    assert motor == node.longitudinal.last_pwm_value and node.longitudinal.mode.value == "active"
    assert steer != INIT_STEER

    # Commands stop: brake (still moving), steering centred
    expire_commands(node)
    velocity(node, 1.0)
    assert tick(node) == (BRAKE_PWM, INIT_STEER)
    assert node.longitudinal.override_reason == "command_timeout"
    # Stopped: neutral
    velocity(node, 0.0)
    assert tick(node) == (INIT_PWM, INIT_STEER)
    assert node.cmd_watchdog.episodes == 1

    # Fresh command: control resumes
    velocity(node, 0.15)
    control(node, 1.0)
    motor, _ = tick(node)
    assert node.longitudinal.override_reason is None
    assert motor > INIT_PWM


def test_stale_and_bad_commands_do_not_feed_the_watchdog(make_node):
    node = make_node()
    velocity(node, 0.0)
    control(node, 1.0, age=2.0)               # stale stamp
    control(node, 1.0, age=-2.0)              # from the future
    control(node, 1.0, age=5000.0)            # clock mismatch
    control(node, float("nan"))
    assert node.cmd_watchdog.last_feed_time is None
    assert node.state.target_speed is None
    assert tick(node)[0] == INIT_PWM

    control(node, 1.0, stamped=False)         # unstamped is accepted
    assert node.state.target_speed == 1.0


def test_stamp_check_can_be_disabled(make_node):
    node = make_node(control_cmd_max_stamp_age=0.0)
    control(node, 1.0, age=5000.0)
    assert node.state.target_speed == 1.0


def test_gate_emergency_brakes(make_node):
    node = make_node()
    velocity(node, 1.0)
    control(node, 1.0)
    tick(node)
    node.emergency_callback(VehicleEmergencyStamped(emergency=True))
    control(node, 1.0)
    assert tick(node)[0] == BRAKE_PWM
    assert node.longitudinal.override_reason == "emergency"
    node.emergency_callback(VehicleEmergencyStamped(emergency=False))
    velocity(node, 0.15)
    control(node, 1.0)
    assert tick(node)[0] > INIT_PWM


def test_mrm_comfortable_stop_passes_by_default(make_node):
    # Default off: a comfortable stop is left to the planner, as stock Autoware
    # does; an emergency-stop MRM still brakes (the gate's own rule).
    node = make_node()
    velocity(node, 0.15)
    control(node, 1.0)
    node.mrm_state_callback(MrmState(state=MrmState.MRM_OPERATING,
                                     behavior=MrmState.COMFORTABLE_STOP))
    assert tick(node)[0] > INIT_PWM
    node.mrm_state_callback(MrmState(state=MrmState.MRM_OPERATING,
                                     behavior=MrmState.EMERGENCY_STOP))
    velocity(node, 1.0)
    assert tick(node)[0] == BRAKE_PWM


def test_mrm_comfortable_stop_brakes_when_configured(make_node):
    # What the waypoint follower's launch turns on: its planner ignores the velocity limit a
    # comfortable stop acts through.
    node = make_node(emergency_stop_on_any_mrm=True)
    velocity(node, 1.0)
    control(node, 1.0)
    node.mrm_state_callback(MrmState(state=MrmState.MRM_OPERATING,
                                     behavior=MrmState.COMFORTABLE_STOP))
    assert tick(node)[0] == BRAKE_PWM


@pytest.mark.parametrize("last_speed,expected", [(1.0, BRAKE_PWM), (0.15, INIT_PWM)])
def test_stale_velocity_stops_the_motor(make_node, last_speed, expected):
    node = make_node()
    velocity(node, last_speed)
    control(node, 1.0)
    tick(node)
    node.velocity_watchdog.last_feed_time -= 1.0
    control(node, 1.0)
    motor, _ = tick(node)
    assert node.longitudinal.override_reason == "velocity_timeout"
    assert motor == expected  # judged by the last reading before the lapse


def test_wheel_speed_check_switch_at_run_time(make_node):
    node = make_node(forward_start_pwm=INIT_PWM + 5)
    assert node.longitudinal.config.wheel_speed_check_enabled  # on by default
    node.longitudinal.wheel_fault_latched = True
    result = node.set_parameters([Parameter('wheel_speed_check_enabled', value=False)])
    assert result[0].successful
    assert not node.longitudinal.config.wheel_speed_check_enabled
    assert not node.longitudinal.wheel_fault_latched
    result = node.set_parameters([Parameter('wheel_speed_check_enabled', value='no')])
    assert not result[0].successful


def test_plugin_controller_selected_by_parameter(make_node):
    node = make_node(
        speed_controller_class="autosdv_vehicle_interface.speed_controller:SpeedPID",
    )
    velocity(node, 0.15)
    control(node, 1.0)
    # The interface base class raises NotImplementedError: neutral, not a crash
    assert tick(node)[0] == INIT_PWM
    assert node.longitudinal.fault_count == 1


def test_speed_controller_params_are_merged(make_node):
    node = make_node(speed_controller_params="{kp_speed: 30.0}")
    assert node.speed_controller.pid.kp == 30.0
    assert node.speed_controller.params["init_pwm"] == INIT_PWM


def test_speed_controller_params_arrive_as_a_nested_mapping(make_node):
    # what the actuator sees when the launch system parses "{kp_speed: 30.0}" as YAML
    node = make_node(**{"speed_controller_params.kp_speed": 30.0})
    assert node.speed_controller.pid.kp == 30.0
    assert node.speed_controller.params["init_pwm"] == INIT_PWM


def test_speed_controller_params_may_arrive_empty(make_node):
    # what the actuator sees when the launch system parses "{}" as YAML: an
    # override with no value, which get_parameter() refuses to read
    node = make_node(speed_controller_params=None)
    assert node.speed_controller.pid.kp == 12.0
    assert node.speed_controller.params["init_pwm"] == INIT_PWM


def test_speed_controller_params_must_be_a_mapping(make_node):
    with pytest.raises(ValueError):
        make_node(speed_controller_params="[1, 2]")


def test_write_neutral_outputs(make_node):
    node = make_node()
    velocity(node, 1.0)
    control(node, 1.0, steer=0.3)
    tick(node)
    assert node.write_neutral_outputs()
    assert node.driver.writes[-2:] == [(0, INIT_PWM), (1, INIT_STEER)]
    assert node.timer.is_canceled()
    n = len(node.driver.writes)
    assert node.write_neutral_outputs()        # idempotent
    assert len(node.driver.writes) == n


def test_write_neutral_outputs_does_not_hang(make_node, hang_event):
    node = make_node(neutral_write_timeout=0.2)
    node.driver.hang = hang_event
    start = time.monotonic()
    assert not node.write_neutral_outputs()
    assert time.monotonic() - start < 1.0


# ------------------------------------------------------- whole process

RUNNER = textwrap.dedent("""
    import os, sys, types
    log = open(os.environ["FAKE_PCA_LOG"], "a", buffering=1)

    class PCA9685:
        def __init__(self, address=0x40, busnum=None, **kw):
            log.write("init\\n")
        def set_pwm_freq(self, freq):
            pass
        def set_pwm(self, channel, on, off):
            log.write(f"{channel} {off}\\n")

    sys.modules["Adafruit_PCA9685"] = types.SimpleNamespace(PCA9685=PCA9685)

    from autosdv_vehicle_interface import actuator
    if os.environ.get("FAIL_IN_TIMER"):
        def boom(self):
            raise RuntimeError("injected failure")
        actuator.AutoSdvActuator.timer_callback = boom
    sys.argv = ["actuator", "--ros-args", "--params-file", sys.argv[1],
                "--params-file", sys.argv[2], "-p", "enable_debug_publishing:=false",
                "-p", "vehicle_id:=car_a"]
    actuator.main()
""")


@pytest.mark.parametrize("how", ["sigterm", "sigint", "exception"])
def test_process_exit_leaves_outputs_neutral(tmp_path, how):
    log_path = tmp_path / "pca.log"
    script = tmp_path / "run_actuator.py"
    script.write_text(RUNNER)
    env = dict(os.environ, FAKE_PCA_LOG=str(log_path), ROS_DOMAIN_ID="75",
               PYTHONPATH=PKG + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if how == "exception":
        env["FAIL_IN_TIMER"] = "1"

    proc = subprocess.Popen(
        [sys.executable, str(script), ACTUATOR_YAML, VEHICLE_INFO_YAML],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
        # Wait for the control loop to write at least once (or, for the
        # injected failure, for the process to exit by itself)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and proc.poll() is None:
            if log_path.exists() and log_path.read_text().count("\n") >= 3:
                break
            time.sleep(0.05)
        if how == "sigterm":
            proc.send_signal(signal.SIGTERM)
        elif how == "sigint":
            proc.send_signal(signal.SIGINT)
        output = proc.communicate(timeout=10.0)[0].decode(errors="replace")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)

    writes = [tuple(map(int, line.split()))
              for line in log_path.read_text().splitlines() if line != "init"]
    assert writes[-2:] == [(0, INIT_PWM), (1, INIT_STEER)], output
    # ...and they came from the exit path, not merely from the last tick
    assert "Outputs set to neutral" in output, output
    if how == "exception":
        assert proc.returncode != 0 and "injected failure" in output


# ---------------------------------------------------------------- lockstep (hardware:=sim)
def stamped_velocity(node, speed, stamp_ns):
    msg = VelocityReport()
    msg.longitudinal_velocity = float(speed)
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    node.velocity_callback(msg)


@pytest.fixture
def sim_node(make_node):
    node = make_node(hardware='sim')
    acks = []
    node.lockstep.ack = lambda deadline, period, **extra: acks.append((deadline, extra))
    return node, acks


def test_real_hardware_takes_no_part_in_lockstep(make_node):
    node = make_node()
    assert node.lockstep is None
    tick(node)          # the real path: no ack, no gate


def test_sim_tick_is_acknowledged_with_its_report_and_pwm(sim_node):
    node, acks = sim_node
    node.timer_callback()
    assert len(acks) == 1
    deadline, extra = acks[0]
    assert extra['report'] == -1            # none received yet
    assert extra['gate'] == 0               # lockstep not active, schedule unknown
    assert extra['pwm'] == INIT_PWM and extra['steer'] == INIT_STEER


def test_sim_tick_waits_for_the_report_of_its_instant(sim_node, monkeypatch):
    node, acks = sim_node
    tick_ns = 7_050_000_000                 # an equal instant: velocity_report is due too
    monkeypatch.setattr(actuator, 'timer_deadline_ns', lambda timer, now: tick_ns)
    node.lockstep.active = True
    node._report_gate.on_ack('velocity_report', 7_000_000_000, 50_000_000)
    stamped_velocity(node, 0.0, 7_000_000_000)      # the previous report only
    node.timer_callback()
    assert acks == [] and node._held_tick_ns == tick_ns     # held, PWM not written
    stamped_velocity(node, 1.0, 7_050_000_000)
    assert acks == [(tick_ns, {'report': 7_050_000_000, 'gate': 1, 'pwm': INIT_PWM,
                               'steer': INIT_STEER, 'cmd': -1, 'cgate': 0,
                               'egate': 0})]
    assert node._held_tick_ns is None
    # the next tick, 10 ms on, has its report already: no hold
    monkeypatch.setattr(actuator, 'timer_deadline_ns', lambda timer, now: tick_ns + 10_000_000)
    node.timer_callback()
    assert len(acks) == 2


def test_sim_held_tick_runs_when_lockstep_drops(sim_node):
    node, acks = sim_node
    node.lockstep.active = True
    now = node.get_clock().now().nanoseconds
    node._report_gate.on_ack('velocity_report', now, 50_000_000)
    node.timer_callback()
    assert acks == []
    node.lockstep.active = False
    node._on_lockstep_status(False)
    assert len(acks) == 1 and node._held_tick_ns is None


def test_sim_superseded_held_tick_is_acknowledged_as_skipped(sim_node):
    node, acks = sim_node
    node.lockstep.active = True
    node._report_gate.on_ack('velocity_report', node.get_clock().now().nanoseconds, 50_000_000)
    node.timer_callback()
    node._held_tick_ns -= 10_000_000        # pretend the clock moved a period on
    node.lockstep.active = False
    node.timer_callback()
    assert [extra.get('skipped') for _, extra in acks] == [1, None]


def stamped_control(node, velocity, stamp_ns):
    msg = Control()
    msg.longitudinal.velocity = float(velocity)
    msg.stamp.sec, msg.stamp.nanosec = divmod(stamp_ns, 10**9)
    node.control_callback(msg)


def test_sim_tick_waits_for_the_command_of_its_instant(sim_node, monkeypatch):
    node, acks = sim_node
    tick_ns = 7_040_000_000
    monkeypatch.setattr(actuator, 'timer_deadline_ns', lambda timer, now: tick_ns)
    node.lockstep.active = True
    node._command_gate.on_ack('path_tracker', 7_000_000_000, 33_333_333)
    stamped_control(node, 1.0, 7_000_000_000)              # arms the command gate
    assert node._command_gate_armed
    node.timer_callback()                                  # needs the 7.0333 command
    assert acks == [] and node._held_tick_ns == tick_ns
    stamped_control(node, 2.0, 7_033_333_333)
    assert len(acks) == 1 and acks[0][1]['cmd'] == 7_033_333_333 and acks[0][1]['cgate'] == 1


def test_sim_missing_command_disarms_the_gate_after_a_wall_timeout(sim_node, monkeypatch):
    node, acks = sim_node
    monkeypatch.setattr(actuator, 'timer_deadline_ns', lambda timer, now: 7_040_000_000)
    node.lockstep.active = True
    node._command_gate.on_ack('path_tracker', 7_000_000_000, 33_333_333)
    stamped_control(node, 1.0, 7_000_000_000)
    node.timer_callback()
    assert acks == []
    node._check_command_hold()                             # not yet timed out
    assert acks == []
    node._held_since -= 1.0
    node._check_command_hold()
    assert len(acks) == 1 and not node._command_gate_armed
    stamped_control(node, 1.0, 7_100_000_000)              # the next command re-arms it
    assert node._command_gate_armed


def test_sim_tick_held_for_a_command_computes_on_that_command(sim_node, monkeypatch):
    """The release comes after the command is applied: the held tick drives on it."""
    node, acks = sim_node
    tick_ns = node.get_clock().now().nanoseconds
    monkeypatch.setattr(actuator, 'timer_deadline_ns', lambda timer, now: tick_ns)
    node.lockstep.active = True
    node._command_gate.on_ack('path_tracker', tick_ns - 33_333_333, 33_333_333)
    stamped_control(node, 0.0, tick_ns - 33_333_333)       # arms the gate, target 0
    velocity(node, 0.0)
    node.timer_callback()
    assert acks == []                                      # held for the tick's command
    stamped_control(node, 2.0, tick_ns)                    # the command of the instant
    assert len(acks) == 1
    assert acks[0][1]['pwm'] > INIT_PWM                    # drove on 2.0, not on 0


def stamped_emergency(node, emergency, stamp_ns):
    msg = VehicleEmergencyStamped()
    msg.emergency = bool(emergency)
    msg.stamp.sec, msg.stamp.nanosec = divmod(stamp_ns, 10**9)
    node.emergency_callback(msg)


def test_sim_tick_waits_for_the_emergency_of_its_instant(sim_node, monkeypatch):
    node, acks = sim_node
    tick_ns = node.get_clock().now().nanoseconds
    monkeypatch.setattr(actuator, 'timer_deadline_ns', lambda timer, now: tick_ns)
    node.lockstep.active = True
    node._emergency_gate.on_ack('emergency', tick_ns - 50_000_000, 50_000_000)
    stamped_emergency(node, False, tick_ns - 50_000_000)    # arms the gate
    velocity(node, 3.0)                                     # moving: an e-stop brakes
    node.timer_callback()
    assert acks == []                                       # held for the e-stop source
    stamped_emergency(node, True, tick_ns)                  # raised at this very instant
    assert len(acks) == 1 and acks[0][1]['egate'] == 1
    assert acks[0][1]['pwm'] < INIT_PWM                     # braked on it, this tick


def test_emergency_gate_never_arms_without_its_participant(sim_node):
    node, acks = sim_node
    node.lockstep.active = True
    stamped_emergency(node, False, node.get_clock().now().nanoseconds)   # vehicle_cmd_gate's
    assert not node._emergency_gate_armed
    node.timer_callback()
    assert len(acks) == 1


def test_sim_off_schedule_command_does_not_rearm_the_command_gate(sim_node, monkeypatch):
    """A command vehicle_cmd_gate makes up (its own stamp) must not re-arm the wait."""
    node, acks = sim_node
    node.lockstep.active = True
    node._command_gate.on_ack('path_tracker', 7_000_000_000, 33_333_333)
    stamped_control(node, 0.0, 7_015_000_000)               # not on the tracker's schedule
    assert not node._command_gate_armed
    stamped_control(node, 0.0, 7_033_333_333)               # the tracker's: arms
    assert node._command_gate_armed
