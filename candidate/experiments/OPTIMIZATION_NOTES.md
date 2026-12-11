# Level 2 Optimization Notes

## 1. Pre-Optimization Baseline
Captured via:
```bash
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --seed 42 --save-baseline
```
Saved to `candidate/experiments/baseline_metrics.json`:
- **Aggregate (12/12 PASS):** `avgTime = 7.6697 s`, `avgJoint = 10.0644 rad`, `avgPath = 1.9233 m`, `avgCmds = 12.17`

## 2. Bottleneck Hypotheses & Changes
1. **Debunked Speed Cap (`REC-02` vs `packages/robot-model/index.js`):** Increased `TRANSIT_SPEED` from `0.85` to `1.0` and `APPROACH_SPEED` from `0.55` to `0.85` for prevalidated moves.
2. **Command Settle Overhead (`0.15 s` per move):** `plan_cartesian_waypoints` now tests a single direct swept `move_joints` segment before falling back to 2-step intermediate points, and `PRE_OFFSETS_Z` prefers `0.09 m` (with `0.12 m` fallback), cutting ~2–3 commands (`0.30–0.45 s`) per run.
3. **Mid-Height Corridor Routing & Joint+Time Cost:** `planner.py` now generates mid-corridor waypoints between lower obstacle tops and overhead obstacle bottoms (targeting `efficiency_corridor`), and `estimate_trajectory_cost` weights both execution time (`speedScale=1.0`, `0.15 s` overhead) and joint travel (`0.05 * L1`).

## 3. Before vs. After Results (2 runs each, `startSeed=42`)

| Scenario | Before Time / Joint / Cmds | After Time / Joint / Cmds | Improvement |
|---|---|---|---|
| `baseline` | `6.9797s` / `7.2219rad` / `11` | `5.0059s` / `6.9109rad` / `8` | `-28.3%` time, `-4.3%` joint |
| `obstacle_barrier` | `7.5249s` / `8.9725rad` / `12` | `5.5380s` / `8.8744rad` / `9` | `-26.4%` time, `-1.1%` joint |
| `obstacle_pillar_shifted` | `7.6532s` / `10.9583rad` / `12` | `5.6746s` / `10.1302rad` / `9` | `-25.9%` time, `-7.6%` joint |
| `obstacle_inner_block` | `7.5727s` / `10.0153rad` / `12` | `5.5721s` / `10.2302rad` / `9` | `-26.4%` time, `+2.1%` joint |
| `efficiency_corridor` | `8.0592s` / `13.2686rad` / `12` | `5.9858s` / `8.3153rad` / `10` | `-25.7%` time, `-37.3%` joint |
| `soak_test_fault` | `8.2283s` / `9.9499rad` / `14` | `6.2514s` / `9.1010rad` / `11` | `-24.0%` time, `-8.5%` joint |
| **Aggregate** | **`7.6697s` / `10.0644rad` / `12.17`** | **`5.6713s` / `8.9270rad` / `9.33`** | **`+26.06%` time, `+11.3%` joint, `+23.34%` cmds** |

## 4. Trade-Off Accepted
Reducing `PRE_OFFSETS_Z` preference from `0.12 m` to `0.09 m` and merging 2-step vertical approaches into single swept `move_joints` segments reduces vertical approach margin slightly while keeping `0` collisions and `0` constraint violations across all runs (verified by `check_collision({fromJoints, toJoints})` before every move).
