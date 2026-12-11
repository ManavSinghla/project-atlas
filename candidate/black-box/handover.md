# ATLAS-6R Cell 04 — Engineering Shift Handover (Black Box)

> **Purpose:** Single-source-of-truth handover distilled from all 7 shift records (`01_shift_alpha_log.md` through `07_open_questions.md`) and verified against `packages/`.

---

## Verified Facts & Physical Limits
1. **Workcell Upgrades (`04_maintenance_change_order.txt` / `MC-412`):**
   - Central barrier upgraded to **0.42 m** tall.
   - Processing Station B shifted **+40 mm** along `+Y`.
   - Optical tracker noise active on unheld objects (`<= 0.012 m` in `MC-412`; `0.010 m` in `soak_test_fault`).
   - Transient first-attempt `GRIPPER_SLIP_FAULT` occurs on Station A until hardware swap.
2. **Speed Limits (`packages/robot-model/index.js`):**
   - Valid `speedScale` range is **`[0.05, 1.0]`**. Each move command adds `0.15 s` dispatch/settle overhead.
3. **Gripper & Collision Envelope (`packages/robot-model/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`):**
   - `dTool = 0.14 m`; `EM-01` height = `0.08 m`. Carried module OBB is included in swept collision checks once held.
   - Grasp capture zone: `<= 32 mm` XY (`graspRadiusXY = 0.032 m`), `<= 28 mm` Z.
   - Safe release height: `<= 45 mm` above surface (`UNSAFE_DROP_HEIGHT` above `0.045 m`).
4. **IK Branch Continuity (`03_experiment_ik_flip.md` / `REC-03`, `packages/kinematics/index.js`):**
   - `solveIK` sorts branches by `jointSpaceDistance(branch, seedJoints)`. Passing `seedJoints=prevJoints` reduced wrist flip jumps to 0 and cut `totalJointMovement` by ~1.1 rad on `obstacle_pillar_shifted` (seed 42), rather than defaulting to `homeJoints`.
5. **Gripper Slip Root Cause (`06_raw_fault_trace.json` / `REC-06`):**
   - Station A grasp failure was `GRIPPER_SLIP_FAULT` on attempt #1 (`dXY = 9.4 mm`, well inside `32 mm`), resolved cleanly by `openGripper()` + retry `closeGripper()`.
6. **Sensor Noise Compensation (`07_open_questions.md` / `REC-07`, `packages/simulation-engine/index.js`):**
   - Sensor noise is fixed per seeded run only while unheld (`!obj.held`). Reading `getObjectPose()` *after* grasping returns the exact un-noised center, enabling exact TCP offset compensation.

---

## Outdated / Contradicted / False Claims (Do NOT Repeat)
| Status | Claim | Source | Evidence / Truth |
|---|---|---|---|
| **OUTDATED / OBSOLETE** | `z = 0.36 m` TCP height always clears the central barrier (`0.28 m` `baffle_main`). | `01_shift_alpha_log.md` | `MC-412` upgraded the barrier to **0.42 m**, making `z = 0.36 m` collide. |
| **CONTRADICTED / FALSE** | Safe maximum `speedScale` is `0.80`; never exceed `0.80`. | `02_experiment_speed_cap.json` (`REC-02`), `05_shift_beta_contradiction.md` | `REC-02` only tested `1.2`, which explicitly reported valid range `[0.05, 1]`. `packages/robot-model/index.js` confirms `maxSpeedScale = 1.0`. |
| **FALSE / MISDIAGNOSED** | `packages/kinematics/index.js` IK is broken and caused the Station A grasp failure. | `05_shift_beta_contradiction.md` | `06_raw_fault_trace.json` (`REC-06`) proves IK was accurate (`dXY = 9.4 mm`); the fault was `GRIPPER_SLIP_FAULT`. |

---

## Key Files & Next Actions
- **Controller & Planner:** `candidate/controller/mission_controller.py`, `candidate/controller/planner.py`, `candidate/atlas.config.json`.
- **Actions:** Plan dynamically from `scanEnvironment()`, use `speedScale` up to `1.0` for prevalidated transit moves, keep `GRIPPER_SLIP_FAULT` retry + post-grasp offset compensation, and validate all segments with `checkCollision()`.
