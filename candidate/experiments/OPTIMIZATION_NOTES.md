# Level 2 Efficiency Optimization Notes (`OPTIMIZATION_NOTES.md`)

## 1. Pre-Optimization Baseline (`candidate/experiments/baseline_metrics.json`)

Measured across all 6 public scenarios (`2` seeded runs each, `startSeed=100`, `12/12` passing, `0` collisions, `0` violations):

| Scenario | Avg `simTime` (s) | Avg Joint (rad) | Avg Path (m) | Avg Cmds | Dominant Cost Phase (from `logs/`) |
|---|---:|---:|---:|---:|---|
| `baseline` | 6.5886 | 7.3721 | 1.8090 | 8 | 4 linear moves (`3.580s`, `0.65s` overhead each at `speedScale=0.5`); transits hold `72.9%` of joint travel (`5.373 rad`) |
| `obstacle_barrier` | 7.2091 | 10.4203 | 2.0389 | 9 | Carry transit around barrier (`1.894s`, `5.594 rad` = `53.7%` of joint travel, `0.958 m`) + 4 linear moves (`3.580s`) |
| `obstacle_pillar_shifted` | 7.2475 | 11.4632 | 1.8629 | 9 | Carry transit around `0.88 m` column (`1.933s`, `6.150 rad` = `53.6%` of joint travel) + Home→Pick (`3.389 rad`) |
| `obstacle_inner_block` | 7.1711 | 8.6475 | 1.8907 | 9 | Carry transit over `mid_side_guard` (`1.847s`, `4.068 rad` = `47.0%`) + 4 linear moves (`3.614s`, `50.4%` of `simTime`) |
| `efficiency_corridor` | 7.6616 | 12.8127 | 1.9250 | 9 | Carry transit took an `8.046 rad` (`1.777s`, `0.830 m`) shoulder-back IK flip (`62.8%` of joint travel) instead of mid-corridor |
| `soak_test_fault` | 8.5151 | 10.6484 | 2.0641 | 12 | Carry transit (`~5.78 rad`) + spurious `0.000 m` linear re-align move (`0.650s`, `+1` cmd) during slip recovery |
| **Aggregate** | **7.3988** | **10.2274** | **1.9318** | **9.33** | — |

---

## 2. Iterative Optimization Log (One Hypothesis & Change at a Time)

### Iteration 1 — Raise `speedScale` to Documented Maximum (`1.0`)
- **Hypothesis:** Removing the false `REC-02` `0.80` speed cap (`TRANSIT_SPEED_SCALE: 0.8 -> 1.0`, `LINEAR_SPEED_SCALE: 0.5 -> 1.0`) will reduce move durations and cut linear `rampOverhead` (`0.25 / speedScale`) from `0.50 s` to `0.25 s` per linear move without altering paths or clearances.
- **Change:** Updated `TRANSIT_SPEED_SCALE = 1.0` and `LINEAR_SPEED_SCALE = 1.0` in [candidate/controller/mission_controller.py](file:///c:/Users/jagadeesh%20chinta/project-atlas/candidate/controller/mission_controller.py).
- **Before → After (Aggregate, 12/12 pass, 0 collisions):**
  - `avgSimTime`: `7.3988s` → `5.5916s` (**+24.43%**)
  - `avgJoint`: `10.2274 rad` → `10.2274 rad` (`+0%`)
  - `avgPath`: `1.9318 m` → `1.9317 m` (`+0.01%`)
  - `avgCmds`: `9.33` → `9.33` (`+0%`)
- **Trade-off accepted:** Zero geometric clearance reduction; robot commands run at full rated motor speed (`1.0`, clamped strictly `<= 1.0`).

### Iteration 2 — Fix Top-Down Jaw Yaw Extraction in `_realign_to_pose`
- **Hypothesis:** `_realign_to_pose` previously read `euler["yaw"]`, which shifts by `π` on top-down poses (`roll = π`), triggering a redundant `0.000 m` linear re-alignment (`+1` cmd, `+0.400 s` at `speedScale=1.0`) during `soak_test_fault` slip recovery. Computing true jaw yaw from `rotationMatrix` (`atan2(-R[1][0], -R[0][0])`) will eliminate the no-op move while preserving real re-alignment when pose/yaw drifts.
- **Change:** Extracted `cur_yaw = math.atan2(-rot[1][0], -rot[0][0])` in `_realign_to_pose()` in [candidate/controller/mission_controller.py](file:///c:/Users/jagadeesh%20chinta/project-atlas/candidate/controller/mission_controller.py).
- **Before → After:**
  - `soak_test_fault`: `6.5215s`, `12 cmds` → `6.1216s`, `11 cmds` (`-0.3999s`, `-1 cmd`)
  - Aggregate: `avgSimTime`: `5.5916s` → `5.5249s` (**+25.33%** vs baseline), `avgCmds`: `9.33` → `9.17` (**+1.71%** vs baseline), `12/12` pass.
- **Trade-off accepted:** None — re-alignment still triggers whenever `dxy > 0.5 mm`, `dz > 0.5 mm`, or `dyaw > 0.005 rad`.

### Iteration 3 — Reject Shoulder-Back Flips in Favor of Shorter Corridor Via-Points
- **Hypothesis:** In `plan_transit_route()`, returning Stage 1's first collision-free direct branch unconditionally caused `efficiency_corridor` to take an `8.046 rad` shoulder-back flip instead of flying through the open mid-height corridor (`z ∈ [0.28, 0.62]`). Allowing Stage 2 via-points to compete whenever direct joint travel exceeds `DIRECT_FLIP_THRESHOLD_RAD = 4.0` (with `+0.35 rad` overhead penalty per extra command) will cut joint travel on `efficiency_corridor`.
- **Change:** Updated `plan_transit_route()` in [candidate/strategies/planner.py](file:///c:/Users/jagadeesh%20chinta/project-atlas/candidate/strategies/planner.py).
- **Before → After:**
  - `efficiency_corridor`: `joint`: `12.8127 rad` → `8.9401 rad` (**-30.2%**), `path`: `1.9250 m` → `1.8820 m`, `time`: `5.8079s` → `5.8942s` (`cmds`: `9 -> 10`)
  - Aggregate: `avgSimTime`: `5.5249s` → `5.5393s` (`+25.13%`), `avgJoint`: `10.2274 rad` → `9.5819 rad` (**+6.31%**), `avgPath`: `1.9317 m` → `1.9246 m` (`+0.37%`), `12/12` pass.
- **Trade-off accepted:** Trades `+0.086 s` (one extra `0.15 s` stop) on `efficiency_corridor` to eliminate `3.87 rad` of rear-arm swing while preserving the `8 mm` swept collision safety margin (`PREFERRED_SAFETY_MARGIN = 0.008 m`).

### Iteration 4 — Remove Redundant Post-Release Retract Move
- **Hypothesis:** After `openGripper()` releases `EM-01` at `place_release` (`10 mm` above resting center), all mission acceptance criteria are already met. Removing the post-release upward linear retract (`place_release -> place_approach`) saves 1 linear move (`0.15 s` overhead + `0.25 s` ramp + vertical stroke, `~0.13 m`, `~0.48 rad`) in every scenario.
- **Change:** Removed post-release `move_linear_checked(client, place_approach, ...)` in [candidate/controller/mission_controller.py](file:///c:/Users/jagadeesh%20chinta/project-atlas/candidate/controller/mission_controller.py).
- **Before → After:**
  - `baseline`: `4.8568s → 4.3393s` | `7.3721 → 6.892rad` | `1.8089 → 1.6789m` | `8 → 7 cmds`
  - `obstacle_barrier`: `5.4537s → 4.9362s` | `10.4203 → 9.9402rad` | `2.0389 → 1.9089m` | `9 → 8 cmds`
  - `obstacle_pillar_shifted`: `5.4990s → 4.9845s` | `11.4632 → 10.9951rad` | `1.8629 → 1.7329m` | `9 → 8 cmds`
  - `obstacle_inner_block`: `5.4107s → 4.8900s` | `8.6475 → 8.1547rad` | `1.8907 → 1.7607m` | `9 → 8 cmds`
  - `efficiency_corridor`: `5.8942s → 5.3825s` | `8.9401 → 8.4836rad` | `1.8820 → 1.7520m` | `10 → 9 cmds`
  - `soak_test_fault`: `6.1216s → 5.6085s` | `10.6484 → 10.1863rad` | `2.0640 → 1.9340m` | `11 → 10 cmds`
  - **Aggregate vs Baseline:** `avgSimTime=5.0235s` (**+32.10%**), `avgJoint=9.1086 rad` (**+10.94%**), `avgPath=1.7946 m` (**+7.10%**), `avgCmds=8.33` (**+10.72%**), `12/12` pass, `0` collisions, `0` violations.
- **Trade-off accepted:** Gripper finishes open at `dest_z + 0.010 m` right above the released module instead of lifting `0.14 m` clear after release (does not affect any grasp/transit/release clearance).

### Iteration 5 (Tested & Reverted) — Reduce `APPROACH_CLEARANCE_Z` (`0.14 m -> 0.10 m`)
- **Hypothesis:** Shortening vertical approach/lift clearance from `0.14 m` to `0.10 m` would trim linear stroke by `120 mm` total across the 3 linear moves.
- **Measured result (Regression):** Aggregate worsened from `5.0235s` (`+32.10%`) to `5.2408s` (`+29.17%`), `avgJoint` worsened (`9.1086 -> 9.382 rad`), and `avgCmds` worsened (`8.33 -> 8.67`). Specifically, `obstacle_pillar_shifted` regressed (`4.9845s -> 5.5561s`, `cmds: 8 -> 9`) and `obstacle_inner_block` regressed (`4.8900s -> 5.8562s`, `joint: 8.1547 -> 10.5104`, `cmds: 8 -> 9`) because dipping `Home -> pick_approach` to `z = 0.18 m` clipped obstacle clearance and forced an extra via-point.
- **Decision:** Reverted `APPROACH_CLEARANCE_Z = 0.14` and re-verified `12/12` pass at `avgTime=5.0235s (+32.10%)`, plus `custom_split_corridor` (`6.6306s`, `collisions=0`) and `soak_test_fault --seed 77` (`5.6287s`, `dXY=2.05mm`, `collisions=0`).
