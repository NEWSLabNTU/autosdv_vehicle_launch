# The RC car's planning parameters

Autoware's planning files, changed where the RC car (and the small indoor tracks it drives on)
needs them. Each file sits at the sub-path the stock file has under
`autoware_launch/config/` (and AutoSDV's fork of it, `autosdv_launch/config/`), and
`autosdv_launch`'s `vehicle_param.py` loads it in place of the stock one whenever
`vehicle_model:=autosdv_vehicle`: every car instance, `sim`, `twin`, `just sim rc`, and
the logging simulation and `just sim planning`, which both default to it.
Only an explicit `vehicle_model:=sample_vehicle` (also the bare
`planning_simulator.launch.xml`'s default) gets stock values.

Each file is a copy of upstream's (Autoware 1.5.0) with the changed lines marked
`AutoSDV rc:`. Only files that differ from stock live here; to change another one,
copy it from `autosdv_launch/config/` to the same sub-path here and resolve its
argument in `autosdv_launch`'s `tier4_planning_component.launch.xml` the way the others
are (an include of `vehicle_param.launch.py`). Re-diff after an Autoware upgrade.

**Autoware 2.1.0** added keys to five of these files, so a 2.1.0 build installs its own copies
over them, from `autoware/2.1.0/config/planning/` in this package's source: 2.1.0's files with
the same changes. `trajectory_checker.param.yaml` and `velocity_smoother.param.yaml` have the
same keys in both versions and are shared. `direction_change.param.yaml` exists only there (the
module is 2.1.0's, off by default). A change to one of the five goes into both copies.

| file | change | why |
|---|---|---|
| `start_planner.param.yaml` | `enable_back` false, freespace pull-out off | the car cannot reverse; a pull-out that backs up first leaves it parked at the start (seen on an indoor loop's second lap, from a stop 13 deg off the lane) |
| (module preset) | `launch_start_planner_module` false | from a stop a few degrees off the lane its pull-outs reverse, or with reversing off find no forward path and hold the car; a loop has nothing to pull out of. Set in the planning component whenever `start_planner.param.yaml` resolves here |
| `goal_planner.param.yaml` | backward-arc and freespace parking off | both reverse; freespace parking also runs its own planning thread, and the behavior planner once crashed tearing the goal planner's threads down on a route change |
| `behavior_path_planner.param.yaml` | path interval 2.0 -> 0.5 m | a 2 m interval cuts a 1.5 m corner into straight chords |
| `behavior_path_planner.param.yaml` | `backward_path_length` 5.0 -> 0.2 m | the path behind the car reached the goal lanelet behind it and was cut at the goal, so the car never left |
| `mission_planner.param.yaml` | arrival overshoot 2.0 -> 0.2 m | a lap is one route whose goal sits about 0.5-1 m behind the start; with 2.0 the route counts as arrived the moment Auto is pressed |
| `path_optimizer.param.yaml` | `enable_outside_drivable_area_stop` true -> false | a lap's path wraps round the loop; the drivable-area check misjudges it and holds the car at 0 m/s at the start. The lanes, the speed limit and the transmitter remain |
| `trajectory_checker.param.yaml` | curvature 1.0 -> 1.2 | the car turns at 0.88 m radius (curvature 1.14); 1.0 rejects curves it can drive |
| `velocity_smoother.param.yaml` | `sparse_min_interval_distance` 4.0 -> 0.5 | far ahead of the car the smoother resamples the path every 4 m; on a 0.9 m-radius U-turn the chords meet at a corner the planning validator rejects (relative angle > 2.0 rad), and the MRM stops the car before the turn. 0.5 drives it (RC planning sim, a small indoor loop map, 2026-12-08) |

Control uses Autoware's stock values: no control file differs, so none is here.

**One goal per lap.** With these, a single 2D Goal Pose just behind the start drives the whole
loop (RC simulator, 2026-11-16: 96.2 m in 122 s). The goal must lie in the lanelet *before* the
start's: with goal and start in one lanelet Autoware routes the 1 m behind the car, and Auto
never becomes available. Measured: start 0.1, 0.3 or 0.5 m past a lanelet boundary with the goal
1.0 m behind, all arrived; goal 0.5 m behind with the start 0.3 m past (goal 0.2 m before the
boundary) did not move. The car stops about 0.3 m short of its goal (the longitudinal PID's
smooth stop, `stopping_state_stop_dist` 0.49).
