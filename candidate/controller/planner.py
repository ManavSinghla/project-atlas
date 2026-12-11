"""
Deterministic 3-Stage Hybrid Path Planner for ATLAS-6R.

Stages:
  1. Direct joint-space swept check across all valid IK branches.
  2. Dynamic structured 3D via-point search (overhead, lateral, inner/outer arcs)
     computed from scanned obstacles, workspace bounds, and robot reach.
  3. Deterministic seeded 6-DOF joint-space RRT-Connect fallback with greedy
     swept-collision-validated shortcutting.

All planning uses only non-actuating APIs (solve_ik, compute_fk, check_collision).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class PlannedPath:
    joints_list: List[List[float]]
    stage: str
    min_clearance: float
    cost: float
    used_yaw: float


def joint_l2_distance(q1: Sequence[float], q2: Sequence[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(q1, q2)))


def estimate_trajectory_cost(
    waypoints: Sequence[Sequence[float]],
    robot_spec: Dict[str, Any],
    speed_scale: float = 1.0,
) -> float:
    """Estimate deterministic execution cost (simTime + weighted joint travel)."""
    if len(waypoints) < 2:
        return 0.0
    max_vels = [float(j["maxVelocity"]) for j in robot_spec["joints"]]
    overhead = float(robot_spec.get("timing", {}).get("moveCommandOverhead", 0.15))
    scale = max(0.05, min(1.0, float(speed_scale)))
    total_time = 0.0
    total_joint = 0.0
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        seg_time = max(abs(x - y) / (v * scale) for x, y, v in zip(a, b, max_vels))
        total_time += seg_time + overhead
        total_joint += sum(abs(x - y) for x, y in zip(a, b))
    return total_time + 0.05 * total_joint


def is_static_valid(client: Any, joints: Sequence[float]) -> Tuple[bool, float]:
    res = client.check_collision(list(joints))
    if not res.get("ok"):
        return False, -1.0
    data = res.get("data", {})
    return (not bool(data.get("colliding", True))), float(data.get("minClearance", 0.0))


def is_segment_valid(
    client: Any,
    q_from: Sequence[float],
    q_to: Sequence[float],
) -> Tuple[bool, float]:
    res = client.check_collision({"fromJoints": list(q_from), "toJoints": list(q_to)})
    if not res.get("ok"):
        return False, -1.0
    data = res.get("data", {})
    return (not bool(data.get("colliding", True))), float(data.get("minClearance", 0.0))


def solve_valid_ik_branches(
    client: Any,
    position: Sequence[float],
    yaw: float,
    seed_joints: Sequence[float],
    yaw_candidates: Optional[Sequence[float]] = None,
    max_branches: int = 4,
) -> List[Tuple[List[float], float, float]]:
    """
    Return static-collision-free IK branches as (joints, min_clearance, used_yaw),
    ordered deterministically by yaw candidate order then distanceFromSeed.
    """
    yaws = list(yaw_candidates) if yaw_candidates is not None else [yaw]
    valid: List[Tuple[List[float], float, float]] = []
    for y in yaws:
        pose = client.create_top_down_pose(list(position), float(y))
        ik = client.solve_ik(pose, {"seedJoints": list(seed_joints)})
        if not ik.get("ok"):
            continue
        solutions = ik.get("data", {}).get("allSolutions", [])
        if not solutions:
            solutions = [{"joints": ik["data"]["joints"], "distanceFromSeed": 0.0}]
        for sol in solutions:
            q = [float(v) for v in sol["joints"]]
            ok, clr = is_static_valid(client, q)
            if ok:
                valid.append((q, clr, float(y)))
                if len(valid) >= max_branches:
                    return valid
    return valid


def shortcut_path(
    client: Any,
    waypoints: List[List[float]],
) -> Tuple[List[List[float]], float]:
    """Deterministic greedy shortcutting using swept collision checks."""
    if len(waypoints) <= 2:
        min_clr = float("inf")
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            ok, clr = is_segment_valid(client, a, b)
            if not ok:
                return waypoints, -1.0
            min_clr = min(min_clr, clr)
        return waypoints, (min_clr if min_clr != float("inf") else 0.0)

    pruned = [list(q) for q in waypoints]
    i = 0
    while i < len(pruned) - 2:
        jumped = False
        for j in range(len(pruned) - 1, i + 1, -1):
            ok, _ = is_segment_valid(client, pruned[i], pruned[j])
            if ok:
                pruned = pruned[: i + 1] + pruned[j:]
                jumped = True
                break
        if not jumped:
            i += 1

    min_clr = float("inf")
    for a, b in zip(pruned[:-1], pruned[1:]):
        ok, clr = is_segment_valid(client, a, b)
        if not ok:
            return pruned, -1.0
        min_clr = min(min_clr, clr)
    return pruned, (min_clr if min_clr != float("inf") else 0.0)


def _obstacle_footprint(obs: Dict[str, Any]) -> Tuple[float, float, float, float, float, float, float]:
    """Return (ox, oy, oz, hx, hy, z_bottom, z_top) conservatively accounting for yaw."""
    ox, oy, oz = [float(v) for v in obs["position"]]
    if obs.get("type") == "cylinder":
        r = float(obs["radius"])
        h = float(obs["height"])
        return ox, oy, oz, r, r, oz - 0.5 * h, oz + 0.5 * h
    sx, sy, sz = [float(v) for v in obs["size"]]
    yaw = float(obs.get("yaw", 0.0))
    c = abs(math.cos(yaw))
    s = abs(math.sin(yaw))
    hx = 0.5 * (sx * c + sy * s)
    hy = 0.5 * (sx * s + sy * c)
    return ox, oy, oz, hx, hy, oz - 0.5 * sz, oz + 0.5 * sz


def _in_workspace_and_reach(
    pt: Sequence[float],
    workspace: Dict[str, Any],
    robot_spec: Dict[str, Any],
) -> bool:
    x, y, z = pt
    if not (workspace["xMin"] + 0.04 <= x <= workspace["xMax"] - 0.04):
        return False
    if not (workspace["yMin"] + 0.04 <= y <= workspace["yMax"] - 0.04):
        return False
    if not (workspace["zMin"] + 0.06 <= z <= workspace["zMax"] - 0.04):
        return False
    dims = robot_spec["dimensions"]
    d1 = float(dims["d1"])
    max_reach = float(dims["L2"]) + float(dims["L3"]) - 0.02
    d_tool = float(dims["dTool"])
    wrist_z = z + d_tool
    wrist_dist = math.sqrt(x * x + y * y + (wrist_z - d1) ** 2)
    return 0.10 <= wrist_dist <= max_reach


def _generate_via_candidates(
    start_pos: Sequence[float],
    goal_pos: Sequence[float],
    obstacles: Sequence[Dict[str, Any]],
    workspace: Dict[str, Any],
    robot_spec: Dict[str, Any],
) -> List[List[List[float]]]:
    """
    Generate deterministic 1-via and 2-via Cartesian candidate sequences
    from obstacles, start/goal poses, workspace, and robot reach.
    """
    sx, sy, sz = start_pos
    gx, gy, gz = goal_pos
    mx, my = 0.5 * (sx + gx), 0.5 * (sy + gy)
    base_z = max(sz, gz, 0.24)

    footprints = [_obstacle_footprint(o) for o in obstacles]
    max_obs_top = max((fp[6] for fp in footprints), default=0.0)

    single_vias: List[List[float]] = []

    # 1. Mid-height corridor candidates (between lower obstacles and overhead ducts)
    lower_tops = [fp[6] for fp in footprints if fp[6] < 0.45]
    upper_bottoms = [fp[5] for fp in footprints if fp[5] > 0.45]
    if lower_tops and upper_bottoms:
        gap_lo = max(lower_tops)
        gap_hi = min(upper_bottoms)
        if gap_hi - gap_lo >= 0.14:
            z_mid = 0.5 * (gap_lo + gap_hi)
            for z_cand in (gap_lo + 0.13, z_mid, gap_lo + 0.17):
                if z_cand < gap_hi - 0.08:
                    single_vias.append([mx, my, z_cand])
                    single_vias.append([0.42, my, z_cand])

    # 2. Overhead clearances above obstacles
    for extra in (0.13, 0.16, 0.22, 0.30):
        z_over = max(base_z, max_obs_top + extra)
        single_vias.append([mx, my, z_over])
        single_vias.append([0.38, my, z_over])

    # 3. Inner & outer radial arcs at mid-angle
    ang_s = math.atan2(sy, sx)
    ang_g = math.atan2(gy, gx)
    ang_mid = math.atan2(math.sin(ang_s) + math.sin(ang_g), math.cos(ang_s) + math.cos(ang_g))
    for z_arc in (base_z, max(base_z, 0.38), max(base_z, 0.54)):
        for r in (0.24, 0.32, 0.54, 0.62, 0.68):
            single_vias.append([r * math.cos(ang_mid), r * math.sin(ang_mid), z_arc])

    # 4. Lateral / radial detours around each obstacle footprint
    for ox, oy, _, hx, hy, _, z_top in footprints:
        for margin in (0.15, 0.22, 0.30):
            for z_detour in (base_z, min(z_top + 0.14, workspace["zMax"] - 0.08)):
                single_vias.append([ox + hx + margin, oy, z_detour])
                single_vias.append([ox - hx - margin, oy, z_detour])
                single_vias.append([ox, oy + hy + margin, z_detour])
                single_vias.append([ox, oy - hy - margin, z_detour])

    # Deduplicate and filter to reachable workspace
    seen = set()
    filtered_vias: List[List[float]] = []
    for pt in single_vias:
        rounded = (round(pt[0], 3), round(pt[1], 3), round(pt[2], 3))
        if rounded in seen:
            continue
        if _in_workspace_and_reach(rounded, workspace, robot_spec):
            seen.add(rounded)
            filtered_vias.append(list(rounded))

    candidates: List[List[List[float]]] = [[pt] for pt in filtered_vias]

    # 4. Selected 2-via combinations (e.g. lift/detour near start -> detour near goal)
    outer_pts = [p for p in filtered_vias if math.hypot(p[0], p[1]) >= 0.48][:6]
    high_pts = [p for p in filtered_vias if p[2] >= max_obs_top + 0.12][:4]
    pair_pool = outer_pts + high_pts
    for p1 in pair_pool[:6]:
        for p2 in pair_pool[:6]:
            if p1 != p2:
                candidates.append([p1, p2])

    return candidates


def _rrt_connect(
    client: Any,
    start_joints: List[float],
    goal_branches: List[Tuple[List[float], float, float]],
    robot_spec: Dict[str, Any],
    seed: int = 42,
    max_iters: int = 120,
    step_size: float = 0.40,
) -> Optional[PlannedPath]:
    """Deterministic 6-DOF joint-space bidirectional RRT-Connect fallback."""
    rng = random.Random(seed)
    bounds = [(float(j["min"]), float(j["max"])) for j in robot_spec["joints"]]

    def clamp_q(q: List[float]) -> List[float]:
        return [max(lo, min(hi, val)) for val, (lo, hi) in zip(q, bounds)]

    def steer(q_near: List[float], q_target: List[float]) -> List[float]:
        dist = joint_l2_distance(q_near, q_target)
        if dist <= step_size:
            return list(q_target)
        scale = step_size / dist
        return clamp_q([a + (b - a) * scale for a, b in zip(q_near, q_target)])

    def nearest_idx(tree: List[Tuple[List[float], int]], q: List[float]) -> int:
        best_i = 0
        best_d = float("inf")
        for idx, (node_q, _) in enumerate(tree):
            d = joint_l2_distance(node_q, q)
            if d < best_d:
                best_d = d
                best_i = idx
        return best_i

    def extend(tree: List[Tuple[List[float], int]], q_target: List[float]) -> Tuple[str, int]:
        idx = nearest_idx(tree, q_target)
        q_near = tree[idx][0]
        q_new = steer(q_near, q_target)
        if joint_l2_distance(q_near, q_new) < 1e-4:
            return "REACHED", idx
        ok_s, _ = is_static_valid(client, q_new)
        if not ok_s:
            return "TRAPPED", -1
        ok_seg, _ = is_segment_valid(client, q_near, q_new)
        if not ok_seg:
            return "TRAPPED", -1
        tree.append((q_new, idx))
        new_idx = len(tree) - 1
        if joint_l2_distance(q_new, q_target) <= 1e-3:
            return "REACHED", new_idx
        return "ADVANCED", new_idx

    def connect(tree: List[Tuple[List[float], int]], q_target: List[float]) -> Tuple[str, int]:
        status = "ADVANCED"
        last_idx = -1
        for _ in range(15):
            status, idx = extend(tree, q_target)
            if status == "TRAPPED":
                return "TRAPPED", last_idx
            last_idx = idx
            if status == "REACHED":
                return "REACHED", last_idx
        return status, last_idx

    def reconstruct(tree: List[Tuple[List[float], int]], idx: int) -> List[List[float]]:
        chain: List[List[float]] = []
        cur = idx
        while cur != -1:
            chain.append(tree[cur][0])
            cur = tree[cur][1]
        chain.reverse()
        return chain

    for goal_q, _, used_yaw in goal_branches[:2]:
        tree_a: List[Tuple[List[float], int]] = [(list(start_joints), -1)]
        tree_b: List[Tuple[List[float], int]] = [(list(goal_q), -1)]
        swapped = False

        for it in range(max_iters):
            if it % 5 == 0:
                q_rand = list(tree_b[0][0])
            else:
                q_rand = [rng.uniform(lo, hi) for lo, hi in bounds]

            status_a, idx_a = extend(tree_a, q_rand)
            if status_a != "TRAPPED":
                q_connect = tree_a[idx_a][0]
                status_b, idx_b = connect(tree_b, q_connect)
                if status_b == "REACHED":
                    path_a = reconstruct(tree_a, idx_a)
                    path_b = reconstruct(tree_b, idx_b)
                    if swapped:
                        full = path_b + list(reversed(path_a[:-1]))
                    else:
                        full = path_a + list(reversed(path_b[:-1]))
                    pruned, min_clr = shortcut_path(client, full)
                    if min_clr >= 0.0:
                        cost = estimate_trajectory_cost(pruned, robot_spec)
                        return PlannedPath(
                            joints_list=pruned,
                            stage="stage3_rrt_connect",
                            min_clearance=min_clr,
                            cost=cost,
                            used_yaw=used_yaw,
                        )
            tree_a, tree_b = tree_b, tree_a
            swapped = not swapped

    return None


def plan_joint_path(
    client: Any,
    start_joints: Sequence[float],
    goal_position: Sequence[float],
    goal_yaw: float,
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    yaw_candidates: Optional[Sequence[float]] = None,
) -> Optional[PlannedPath]:
    """
    Plan a deterministic, swept-collision-free joint-space path from start_joints
    to goal_position/goal_yaw using the 3-stage hybrid architecture.
    """
    start_q = [float(v) for v in start_joints]
    goal_branches = solve_valid_ik_branches(
        client, goal_position, goal_yaw, start_q, yaw_candidates=yaw_candidates, max_branches=4
    )
    if not goal_branches:
        return None

    # --- Stage 1: Direct joint-space path across all valid IK branches ---
    best_direct: Optional[PlannedPath] = None
    for goal_q, _, used_yaw in goal_branches:
        ok, clr = is_segment_valid(client, start_q, goal_q)
        if ok:
            wps = [start_q, goal_q]
            cost = estimate_trajectory_cost(wps, robot_spec)
            if best_direct is None or cost < best_direct.cost:
                best_direct = PlannedPath(
                    joints_list=wps,
                    stage="stage1_direct",
                    min_clearance=clr,
                    cost=cost,
                    used_yaw=used_yaw,
                )
    if best_direct is not None:
        return best_direct

    # --- Stage 2: Dynamic structured waypoints ---
    fk_start = client.compute_fk(start_q)
    start_pos = fk_start["data"]["tcp"]["position"] if fk_start.get("ok") else [0.38, 0.0, 0.60]
    via_sequences = _generate_via_candidates(
        start_pos,
        goal_position,
        env.get("obstacles", []),
        env["workspace"],
        robot_spec,
    )

    best_stage2: Optional[PlannedPath] = None
    for via_pts in via_sequences:
        # Chain IK and swept checks along via_pts -> goal_position
        chains: List[Tuple[List[List[float]], float]] = [([start_q], float("inf"))]
        for pt in via_pts:
            next_chains: List[Tuple[List[List[float]], float]] = []
            for path_so_far, clr_so_far in chains:
                prev_q = path_so_far[-1]
                branches = solve_valid_ik_branches(
                    client, pt, goal_yaw, prev_q, yaw_candidates=[goal_yaw, 0.0], max_branches=2
                )
                for vq, _, _ in branches:
                    ok, seg_clr = is_segment_valid(client, prev_q, vq)
                    if ok:
                        next_chains.append((path_so_far + [vq], min(clr_so_far, seg_clr)))
            chains = next_chains[:3]
            if not chains:
                break

        if not chains:
            continue

        for path_so_far, clr_so_far in chains:
            prev_q = path_so_far[-1]
            end_branches = solve_valid_ik_branches(
                client, goal_position, goal_yaw, prev_q, yaw_candidates=yaw_candidates, max_branches=3
            )
            for gq, _, used_yaw in end_branches:
                ok, seg_clr = is_segment_valid(client, prev_q, gq)
                if ok:
                    raw_wps = path_so_far + [gq]
                    pruned, pruned_clr = shortcut_path(client, raw_wps)
                    if pruned_clr < 0.0:
                        continue
                    cost = estimate_trajectory_cost(pruned, robot_spec)
                    if best_stage2 is None or cost < best_stage2.cost:
                        best_stage2 = PlannedPath(
                            joints_list=pruned,
                            stage="stage2_structured",
                            min_clearance=min(clr_so_far, seg_clr, pruned_clr),
                            cost=cost,
                            used_yaw=used_yaw,
                        )
        # Early deterministic exit once we have a solid 1-via solution and evaluated 1-via pool
        if best_stage2 is not None and len(via_pts) > 1:
            break

    if best_stage2 is not None:
        return best_stage2

    # --- Stage 3: Deterministic joint-space RRT-Connect fallback ---
    return _rrt_connect(client, start_q, goal_branches, robot_spec, seed=42)


def plan_cartesian_waypoints(
    client: Any,
    start_joints: Sequence[float],
    cartesian_points: Sequence[Sequence[float]],
    yaw: float,
) -> Optional[Tuple[List[List[float]], float]]:
    """
    Solve continuous IK along Cartesian points and prevalidate every swept segment.
    Tries a single direct swept move to the final point first (saving 0.15s overhead)
    and falls back to the full intermediate sequence if needed.
    """
    start_q = [float(v) for v in start_joints]
    if len(cartesian_points) > 1:
        end_branches = solve_valid_ik_branches(
            client, cartesian_points[-1], yaw, start_q, yaw_candidates=[yaw], max_branches=2
        )
        for end_q, _, _ in end_branches:
            ok, seg_clr = is_segment_valid(client, start_q, end_q)
            if ok:
                return [start_q, end_q], seg_clr

    q_cur = start_q
    waypoints: List[List[float]] = [q_cur]
    min_clr = float("inf")

    for pt in cartesian_points:
        branches = solve_valid_ik_branches(client, pt, yaw, q_cur, yaw_candidates=[yaw], max_branches=2)
        chosen: Optional[Tuple[List[float], float]] = None
        for q_next, _, _ in branches:
            ok, seg_clr = is_segment_valid(client, q_cur, q_next)
            if ok:
                chosen = (q_next, seg_clr)
                break
        if chosen is None:
            return None
        q_cur, seg_clr = chosen
        min_clr = min(min_clr, seg_clr)
        waypoints.append(q_cur)

    return waypoints, (min_clr if min_clr != float("inf") else 0.0)


def publish_planned_path(client: Any, joint_waypoints: Sequence[Sequence[float]]) -> None:
    """Publish FK TCP positions of planned waypoints to the 3D viewer."""
    tcp_pts: List[List[float]] = []
    for q in joint_waypoints:
        fk = client.compute_fk(list(q))
        if fk.get("ok"):
            tcp_pts.append(fk["data"]["tcp"]["position"])
    if tcp_pts:
        client.set_planned_path(tcp_pts)
