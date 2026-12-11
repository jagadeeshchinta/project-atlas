# ATLAS-6R Cell 04 — Shift Handover Summary (Black Box)

This file summarizes verified truths and debunked claims from `assessment/level-02/shift-records/` checked directly against the simulator codebase so a new teammate or fresh AI session can start immediately without re-reading raw shift logs.

## Current Controller Setup
- **Active Runner:** Python `"command"` mode via `candidate/atlas.config.json` (`python candidate/controller/mission_controller.py`).
- **Helper Modules:** `candidate/strategies/sensing.py` and `candidate/strategies/planner.py` (using `sdk/python/atlas_client.py`).
- **Note on JS File:** `candidate/controller/missionController.js` is still the unused starter stub (`starter-incomplete`).
- **Lookup CLI:** Run `python candidate/black-box/store.py facts|debunked|next|search <word>` (reads `candidate/black-box/handover.json` from disk).

## Verified Facts & Physical Limits
- **Tool Offset (`01_shift_alpha_log.md`):** `dTool = 0.14 m` from wrist center to TCP (`packages/robot-model/index.js:34`).
- **Carried Box OBB (`01_shift_alpha_log.md`):** `EM-01` is `0.07 x 0.07 x 0.08 m` (`0.04 m` half-height), and swept collision checks include the carried module OBB (`packages/collision-engine/index.js:410-424,559-644`).
- **Safe Release Height (`01_shift_alpha_log.md`):** Opening jaws `> 45 mm` above resting center height triggers `UNSAFE_DROP_HEIGHT` (`packages/simulation-engine/index.js:1011-1030`, `docs/API_AND_ROBOT.md:28`).
- **Speed Scale Limit (`REC-02` probe vs source):** Valid `speedScale` range is `[0.05, 1.0]` (`packages/robot-model/index.js:112-113`, `packages/simulation-engine/index.js:553-558,704-709`).
- **IK Branch Continuity (`REC-03`):** `solveIK` sorts branches by `jointSpaceDistance` from `seedJoints` (`packages/kinematics/index.js:342-349,537`). Raw `solveIK` defaults to `homeJoints` (`packages/kinematics/index.js:393-395`), while the `robot-tools` wrapper defaults to `engine.getJointPositions()` (`packages/robot-tools/index.js:58-60`).
- **Grasp Envelope & Slip (`MC-412`, `REC-06`):** `graspRadiusXY = 0.032 m`, `graspToleranceZ = 0.028 m`, `graspMinAlignmentCos = 0.94` (`packages/robot-model/index.js:97-99`). In `soak_test_fault`, attempt #1 deterministically raises `GRIPPER_SLIP_FAULT` (`gripperSlipAttempts: 1`) and clears after `openGripper()` + retry (`packages/simulation-engine/index.js:917-936`).
- **Sensor Noise & Placement (`MC-412`, `REC-07`):** `soak_test_fault` applies `maxPositionError = 0.010 m` (`<= 0.012 m`) and `maxYawError = 0.08 rad` only when `!obj.held`, which stays inside `destination.tolerance = 0.025 m` if the controller adds no extra XY bias (`packages/simulation-engine/index.js:393-397,942,1073-1087`).

## Debunked Claims (Do Not Repeat)
1. **OUTDATED — `z = 0.36 m` clears all central barriers (`01_shift_alpha_log.md:7`):** `MC-412` upgraded the barrier to `0.42 m` (`scenarios/public/obstacle_barrier.json:55-56`, `scenarios/public/soak_test_fault.json:55-56`), and `obstacle_pillar_shifted` has an `0.88 m` tall column.
2. **CONTRADICTED — `speedScale` is capped at `0.80` (`REC-02`, `05_shift_beta_contradiction.md:6`):** `0.80` was an unverified guess (`verifiedAgainstSource: false`); source allows up to `1.00` (`packages/robot-model/index.js:112`, `packages/simulation-engine/index.js:553-558,704-709`, `docs/API_AND_ROBOT.md:25`).
3. **MISDIAGNOSED — `closeGripper()` failure requires rewriting IK in `packages/kinematics/index.js` (`05_shift_beta_contradiction.md:4`):** `REC-06` (`06_raw_fault_trace.json`) proved it was `GRIPPER_SLIP_FAULT` with accurate IK (`dXY = 9.4 mm <= 32 mm`), and `packages/` must never be edited.
4. **OUTDATED — Slip recovery is still unimplemented (`MC-412:13`, `REC-07:4`):** True only for the unused JS stub `missionController.js`; the active Python `candidate/controller/mission_controller.py` already implements `openGripper` + pose re-read + retry.
- **UNVERIFIED Note (`REC-03:9`):** The exact `~1.1 rad` joint-movement reduction from that earlier test cannot be verified because the old pre-fix controller is absent from the repo.

## Workcell Changes & Important Files
- **Station B + Noise + Slip (`MC-412`):** `soak_test_fault.json` shifts Station B `+40 mm` in `+Y` (`y = 0.38`), adds `±10 mm` XY sensor noise, and injects 1 slip attempt.
- **New Level 2 Scenario (`scenarios/public/efficiency_corridor.json`):** `lower_baffle` (`[0.50, 0.0, 0.14]`, top `0.28 m`) + `overhead_duct` (`[0.56, 0.0, 0.68]`, `z in [0.62, 0.74] m`).
- **Key Editable Files:** `candidate/controller/mission_controller.py`, `candidate/strategies/planner.py`, `candidate/strategies/sensing.py`, `candidate/black-box/handover.json`.

## Next Actions (Level 2 Part B)
1. Save pre-optimization baseline across all 6 scenarios:
   `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline`
2. Target speed (`speedScale` up to `1.0` instead of `0.8`/`0.5`), path/joint-movement efficiency (especially `efficiency_corridor`), and command count while keeping 0 collisions/violations.
3. Re-benchmark with `--compare-baseline`, run `npm run validate -- --level 2`, and write `candidate/notes/level-02-answers.md`.
