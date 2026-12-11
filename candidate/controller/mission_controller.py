"""
PROJECT ATLAS — Python Mission Controller (Level 1)

Sequential, prevalidated, deterministic pick-and-place mission controller
for ATLAS-6R using AtlasClient and the 3-stage hybrid planner.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

# Allow importing AtlasClient from sdk/python/ and local planner module
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atlas_client import AtlasClient  # type: ignore[import-not-found]  # noqa: E402
from planner import (  # type: ignore[import-not-found]  # noqa: E402
    plan_cartesian_waypoints,
    plan_joint_path,
    publish_planned_path,
)

TRANSIT_SPEED = 1.0
APPROACH_SPEED = 0.85
PRE_OFFSETS_Z = (0.09, 0.12)  # Prefer 0.09 m where safe, fallback to 0.12 m
RELEASE_CLEARANCE_Z = 0.004  # 4 mm above resting center (max safe dropHeight is 45 mm)
MAX_GRASP_ATTEMPTS = 3


def _execute_joint_trajectory(
    client: AtlasClient,
    waypoints: Sequence[Sequence[float]],
    speed_scale: float,
    label: str,
) -> List[float]:
    """Execute a prevalidated sequence of joint waypoints (skipping index 0 = current)."""
    current = [float(v) for v in waypoints[0]]
    for idx, q in enumerate(waypoints[1:], start=1):
        res = client.move_joints(list(q), {"speedScale": speed_scale})
        if not res.get("ok"):
            raise RuntimeError(
                f"{label} failed at waypoint {idx}/{len(waypoints) - 1}: "
                f"{res.get('code')} - {res.get('message')}"
            )
        current = [float(v) for v in res["data"]["joints"]]
    return current


def _rotate_xy(vec: Sequence[float], delta_yaw: float) -> List[float]:
    c = math.cos(delta_yaw)
    s = math.sin(delta_yaw)
    return [
        vec[0] * c - vec[1] * s,
        vec[0] * s + vec[1] * c,
        vec[2],
    ]


def run_mission(client: AtlasClient) -> bool:
    t0 = time.perf_counter()

    # --- Phase A: Sense ---
    env = client.scan_environment()["data"]
    robot_spec = client.get_robot_spec()
    state = client.get_robot_state()["data"]
    gripper_init = client.inspect_gripper()["data"]

    dest = env["destination"]
    target_id = dest["targetObjectId"]
    obj_res = client.get_object_pose(target_id)
    if not obj_res.get("ok"):
        raise RuntimeError(f"Failed to read object {target_id}: {obj_res.get('message')}")
    obj = obj_res["data"]

    current_joints = [float(v) for v in state["joints"]]
    obj_pos = [float(v) for v in obj["position"]]
    obj_yaw = float(obj.get("yaw", 0.0))

    if gripper_init.get("state") != "open":
        open_init = client.open_gripper()
        if not open_init.get("ok"):
            raise RuntimeError(f"Failed to open gripper initially: {open_init.get('message')}")

    # --- Phase B: Approach and Pick (adaptive pre-grasp clearance) ---
    yaw_candidates = [obj_yaw, 0.0, obj_yaw + math.pi / 2.0, obj_yaw - math.pi / 2.0]
    pick_plan = None
    descent_plan = None
    pre_grasp_offset = PRE_OFFSETS_Z[0]
    for offset_z in PRE_OFFSETS_Z:
        pre_grasp_pos = [obj_pos[0], obj_pos[1], obj_pos[2] + offset_z]
        cand_pick = plan_joint_path(
            client,
            current_joints,
            pre_grasp_pos,
            obj_yaw,
            env,
            robot_spec,
            yaw_candidates=yaw_candidates,
        )
        if cand_pick is None:
            continue
        cand_descent = plan_cartesian_waypoints(
            client,
            cand_pick.joints_list[-1],
            [
                [obj_pos[0], obj_pos[1], obj_pos[2] + offset_z * 0.5],
                [obj_pos[0], obj_pos[1], obj_pos[2]],
            ],
            cand_pick.used_yaw,
        )
        if cand_descent is not None:
            pick_plan = cand_pick
            descent_plan = cand_descent
            pre_grasp_offset = offset_z
            break

    if pick_plan is None or descent_plan is None:
        raise RuntimeError(f"Could not plan collision-free pick sequence for {target_id}")

    grasp_yaw = pick_plan.used_yaw
    publish_planned_path(client, pick_plan.joints_list)
    current_joints = _execute_joint_trajectory(
        client, pick_plan.joints_list, TRANSIT_SPEED, "Approach to pre-grasp"
    )

    descent_wps, descent_clr = descent_plan
    current_joints = _execute_joint_trajectory(
        client, descent_wps, APPROACH_SPEED, "Vertical grasp descent"
    )

    # --- Phase C: Simple Gripper Fault Recovery ---
    slip_recoveries = 0
    grasped = False
    for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
        grasp_res = client.close_gripper()
        if grasp_res.get("ok"):
            grip_state = client.inspect_gripper()["data"]
            if grip_state.get("holdingObjectId") == target_id:
                grasped = True
                break
            raise RuntimeError(
                f"close_gripper succeeded but holdingObjectId={grip_state.get('holdingObjectId')!r}"
            )
        if grasp_res.get("code") == "GRIPPER_SLIP_FAULT":
            slip_recoveries += 1
            client.inspect_gripper()
            open_res = client.open_gripper()
            if not open_res.get("ok"):
                raise RuntimeError(f"Failed to open gripper after slip: {open_res.get('message')}")
            continue
        raise RuntimeError(
            f"Grasp attempt {attempt} failed: {grasp_res.get('code')} - {grasp_res.get('message')}"
        )

    if not grasped:
        raise RuntimeError(f"Failed to grasp {target_id} after {MAX_GRASP_ATTEMPTS} attempts.")

    # --- Phase D: Sensor Uncertainty Compensation ---
    # Once held, get_object_pose returns the exact un-noised center.
    held_obj = client.get_object_pose(target_id)["data"]
    tcp_pos = client.get_end_effector_pose()["data"]["position"]
    true_obj_pos = [float(v) for v in held_obj["position"]]
    grasp_offset_world = [float(tcp_pos[i]) - true_obj_pos[i] for i in range(3)]

    # --- Phase E: Lift and Transport (loaded collision state active) ---
    lift_plan = None
    lift_offset = pre_grasp_offset
    for offset_z in PRE_OFFSETS_Z:
        cand_lift = plan_cartesian_waypoints(
            client,
            current_joints,
            [
                [tcp_pos[0], tcp_pos[1], tcp_pos[2] + offset_z * 0.5],
                [tcp_pos[0], tcp_pos[1], tcp_pos[2] + offset_z],
            ],
            grasp_yaw,
        )
        if cand_lift is not None:
            lift_plan = cand_lift
            lift_offset = offset_z
            break
    if lift_plan is None:
        raise RuntimeError("Failed to prevalidate loaded lift trajectory.")
    lift_wps, lift_clr = lift_plan
    current_joints = _execute_joint_trajectory(
        client, lift_wps, APPROACH_SPEED, "Loaded vertical lift"
    )

    dest_pos = [float(v) for v in dest["position"]]
    surface_z = float(dest.get("surfaceZ", 0.04))
    obj_height = float(held_obj["size"][2])
    resting_center_z = surface_z + obj_height / 2.0
    target_release_obj_pos = [dest_pos[0], dest_pos[1], resting_center_z + RELEASE_CLEARANCE_Z]

    # Plan transport with adaptive pre-place clearance (0.09 m preferred, 0.12 m fallback)
    place_yaw_candidates = [grasp_yaw, 0.0, grasp_yaw + math.pi / 2.0, grasp_yaw - math.pi / 2.0]
    carry_plan = None
    place_descent_plan = None
    place_tcp = None
    place_yaw = grasp_yaw
    pre_place_offset = PRE_OFFSETS_Z[0]

    for offset_z in PRE_OFFSETS_Z:
        nominal_pre_place = [
            target_release_obj_pos[0] + grasp_offset_world[0],
            target_release_obj_pos[1] + grasp_offset_world[1],
            target_release_obj_pos[2] + grasp_offset_world[2] + offset_z,
        ]
        cand_carry = plan_joint_path(
            client,
            current_joints,
            nominal_pre_place,
            grasp_yaw,
            env,
            robot_spec,
            yaw_candidates=place_yaw_candidates,
        )
        if cand_carry is None:
            continue

        cand_yaw = cand_carry.used_yaw
        rotated_offset = _rotate_xy(grasp_offset_world, cand_yaw - grasp_yaw)
        cand_place_tcp = [
            target_release_obj_pos[0] + rotated_offset[0],
            target_release_obj_pos[1] + rotated_offset[1],
            target_release_obj_pos[2] + rotated_offset[2],
        ]
        if abs(cand_yaw - grasp_yaw) > 1e-4:
            adj_pre_place = [cand_place_tcp[0], cand_place_tcp[1], cand_place_tcp[2] + offset_z]
            cand_carry_adj = plan_joint_path(
                client,
                current_joints,
                adj_pre_place,
                cand_yaw,
                env,
                robot_spec,
                yaw_candidates=[cand_yaw],
            )
            if cand_carry_adj is not None:
                cand_carry = cand_carry_adj

        cand_place_descent = plan_cartesian_waypoints(
            client,
            cand_carry.joints_list[-1],
            [
                [cand_place_tcp[0], cand_place_tcp[1], cand_place_tcp[2] + offset_z * 0.5],
                [cand_place_tcp[0], cand_place_tcp[1], cand_place_tcp[2]],
            ],
            cand_yaw,
        )
        if cand_place_descent is not None:
            carry_plan = cand_carry
            place_descent_plan = cand_place_descent
            place_tcp = cand_place_tcp
            place_yaw = cand_yaw
            pre_place_offset = offset_z
            break

    if carry_plan is None or place_descent_plan is None or place_tcp is None:
        raise RuntimeError(f"Could not plan collision-free carry/place sequence to {dest_pos}")

    publish_planned_path(client, carry_plan.joints_list)
    current_joints = _execute_joint_trajectory(
        client, carry_plan.joints_list, TRANSIT_SPEED, "Loaded transport"
    )

    # --- Phase F: Placement ---
    place_descent_wps, place_descent_clr = place_descent_plan
    current_joints = _execute_joint_trajectory(
        client, place_descent_wps, APPROACH_SPEED, "Vertical placement descent"
    )

    # Verify held object pose before releasing
    held_before_release = client.get_object_pose(target_id)["data"]["position"]
    xy_err = math.hypot(
        held_before_release[0] - dest_pos[0],
        held_before_release[1] - dest_pos[1],
    )
    drop_height = held_before_release[2] - resting_center_z
    if xy_err > float(dest["tolerance"]):
        raise RuntimeError(
            f"Pre-release XY error {xy_err * 1000:.2f} mm exceeds tolerance "
            f"{float(dest['tolerance']) * 1000:.1f} mm"
        )
    if not (0.0 <= drop_height < 0.045):
        raise RuntimeError(f"Unsafe dropHeight before release: {drop_height:.4f} m")

    open_release = client.open_gripper()
    if not open_release.get("ok"):
        raise RuntimeError(f"Release open_gripper failed: {open_release.get('message')}")
    if client.inspect_gripper()["data"].get("holdingObjectId") is not None:
        raise RuntimeError("Object still held after open_gripper().")

    # Unloaded retraction
    retract_pts = [[place_tcp[0], place_tcp[1], place_tcp[2] + pre_place_offset]]
    retract_plan = plan_cartesian_waypoints(client, current_joints, retract_pts, place_yaw)
    if retract_plan is not None:
        retract_wps, retract_clr = retract_plan
        _execute_joint_trajectory(client, retract_wps, APPROACH_SPEED, "Post-release retract")
    else:
        retract_clr = float("inf")

    # --- Phase G: Mission Verification ---
    status = client.get_mission_status()["data"]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    min_clr = min(
        pick_plan.min_clearance,
        descent_clr,
        lift_clr,
        carry_plan.min_clearance,
        place_descent_clr,
        retract_clr,
    )
    print(
        f"[atlas-py] scenario={env['scenarioId']} | pick={pick_plan.stage} | "
        f"carry={carry_plan.stage} | slips={slip_recoveries} | "
        f"minClearance={min_clr:.4f}m | wallMs={wall_ms:.1f}"
    )

    if not status.get("success"):
        print(f"[atlas-py] FAIL: {status.get('reason')} | criteria={status.get('criteria')}", file=sys.stderr)
        return False
    return True


if __name__ == "__main__":
    with AtlasClient() as atlas:
        ok = run_mission(atlas)
    sys.exit(0 if ok else 1)
