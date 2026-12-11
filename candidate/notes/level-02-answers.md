# Level 2 Engineering Answers

1. **Black Box Design**:
   I built a persistent, dual-format Black Box under `candidate/black-box/` consisting of `handover.json` (structured machine-readable facts, outdated/false claims, citations, and open-item resolutions), `handover.md` (concise human/LLM brief), and `black_box.py` (a zero-dependency Python CLI supporting `list`, `query`, and `export`). This lets both automated tools and a fresh AI chat immediately inspect verified vs. debunked claims without re-reading all 7 raw shift logs.

2. **Contradictions Caught**:
   First, `02_experiment_speed_cap.json` (`REC-02`) and `05_shift_beta_contradiction.md` claimed `speedScale` must not exceed `0.80`, whereas `REC-02` only tested `1.2` and `packages/robot-model/index.js` confirms `maxSpeedScale = 1.0`. Second, `05_shift_beta_contradiction.md` blamed `packages/kinematics/index.js` for a Station A grasp failure, whereas `06_raw_fault_trace.json` (`REC-06`) proves IK positioned the TCP at `dXY = 9.4 mm` (well inside `32 mm` `graspRadiusXY`) and the true cause was transient `GRIPPER_SLIP_FAULT` on attempt #1. (Additionally, `01_shift_alpha_log.md`'s `z = 0.36 m` barrier clearance was obsoleted by `MC-412`'s `0.42 m` barrier upgrade.)

3. **Optimization Hypothesis & Result**:
   I targeted three bottlenecks from the 6-scenario baseline (`avgTime = 7.6697 s`, `avgJoint = 10.0644 rad`, `avgCmds = 12.17`): (a) raising `TRANSIT_SPEED` from `0.85` to `1.0` and `APPROACH_SPEED` from `0.55` to `0.85`, (b) merging 2-step vertical approaches into single swept `move_joints` segments with `0.09 m` adaptive clearance (saving `0.15 s` settle overhead per eliminated move), and (c) adding mid-height corridor waypoints for `efficiency_corridor` with a joint+time cost function. Across the 12-run comparison (`startSeed=42`), aggregate `simTime` improved **+26.06%** (`5.6713 s`), `totalJointMovement` improved **+11.30%** (`8.9270 rad`), `commandCount` improved **+23.34%** (`9.33`), and `efficiency_corridor` dropped from `8.0592 s / 13.2686 rad` to `5.9858 s / 8.3153 rad`.

4. **Trade-Offs & Continuity**:
   Preferring `0.09 m` pre-grasp/pre-place clearance (with `0.12 m` fallback) and single-segment vertical moves trades a smaller vertical approach margin for fewer `0.15 s` command-overhead stops, while preserving `0` collisions because every segment is still prevalidated with `check_collision({fromJoints, toJoints})`. From `handover.md` and `black_box.py` alone, a fresh reader gets the exact physical limits, debunked assumptions, and active fault-recovery requirements in under a minute.
