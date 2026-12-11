"""
PROJECT ATLAS — Python Candidate Mission Controller (Level 1)

Dynamically scans the workcell, plans collision-free joint/Cartesian routes
around workspace obstacles using solveIK and checkCollision, handles bounded
sensor noise and transient gripper slip faults, and places the energy module
cleanly on the destination platform.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
sys.path.insert(0, str(REPO_ROOT / "candidate"))

from atlas_client import AtlasClient  # noqa: E402
from strategies.planner import (  # noqa: E402
    get_current_joints,
    get_current_tcp_pose,
    move_joints_checked,
    move_linear_checked,
    plan_transit_route,
)
from strategies.sensing import (  # noqa: E402
    inspect_holding,
    read_mission_context,
    sample_object_pose,
    verify_grasp_zone,
)

# Vertical clearance above pick/place target centers (meters).
APPROACH_CLEARANCE_Z = 0.14
# Release clearance above destination module center (10 mm -> safely > 0 and <= 45 mm limit).
RELEASE_CLEARANCE_Z = 0.010
# Motion speeds strictly <= 1.0 to avoid SPEED_LIMIT_EXCEEDED.
TRANSIT_SPEED_SCALE = 0.8
LINEAR_SPEED_SCALE = 0.5
# Number of unheld object pose readings averaged to mitigate sensor noise.
POSE_AVG_SAMPLES = 5
# Maximum grasp attempts when recovering from GRIPPER_SLIP_FAULT.
MAX_GRASP_ATTEMPTS = 3


def execute_planned_transit(
    client: Any,
    goal_pos: List[float],
    goal_yaw: float,
    obstacles: List[Dict[str, Any]],
    workspace: Dict[str, float],
    carried_size: Optional[List[float]] = None,
    speed_scale: float = TRANSIT_SPEED_SCALE,
) -> Tuple[bool, List[List[float]], str]:
    """Plan and execute a collision-free route to goal_pos; return (ok, waypoints, msg)."""
    ok_j, start_joints, msg_j = get_current_joints(client)
    if not ok_j or start_joints is None:
        return False, [], msg_j

    ok_p, tcp_pose, msg_p = get_current_tcp_pose(client)
    if not ok_p or tcp_pose is None:
        return False, [], msg_p

    ok_plan, joint_waypoints, cartesian_waypoints, msg_plan = plan_transit_route(
        client,
        start_pos=list(tcp_pose["position"]),
        goal_pos=goal_pos,
        goal_yaw=goal_yaw,
        obstacles=obstacles,
        workspace=workspace,
        carried_size=carried_size,
        start_joints=start_joints,
    )
    if not ok_plan:
        return False, [], msg_plan

    for joints in joint_waypoints:
        ok_mv, msg_mv = move_joints_checked(client, joints, speed_scale=speed_scale)
        if not ok_mv:
            return False, [], msg_mv

    return True, cartesian_waypoints, "OK"


def _realign_to_pose(
    client: Any,
    target_pos: List[float],
    target_yaw: float,
) -> Tuple[bool, str]:
    """Move linearly to target_pos/target_yaw only if TCP differs from the newly read pose."""
    ok_tcp, tcp, msg_tcp = get_current_tcp_pose(client)
    if not ok_tcp or tcp is None:
        return False, msg_tcp

    cur_pos = tcp["position"]
    cur_yaw = float(tcp["orientation"]["euler"]["yaw"])
    # Wrap yaw difference into [-pi, pi].
    dyaw = abs((target_yaw - cur_yaw + math.pi) % (2 * math.pi) - math.pi)
    dxy = math.hypot(target_pos[0] - cur_pos[0], target_pos[1] - cur_pos[1])
    dz = abs(target_pos[2] - cur_pos[2])

    if dxy > 0.0005 or dz > 0.0005 or dyaw > 0.005:
        return move_linear_checked(client, target_pos, yaw=target_yaw, speed_scale=LINEAR_SPEED_SCALE)
    return True, "OK"


def grasp_with_recovery(
    client: Any,
    target_id: str,
    initial_pos: List[float],
    initial_yaw: float,
) -> Tuple[bool, List[float], float, str]:
    """
    Attempt to grasp target_id with slip recovery (up to MAX_GRASP_ATTEMPTS).

    Checks both closeGripper and inspectGripper. On GRIPPER_SLIP_FAULT or an
    incomplete grasp: opens the gripper, re-reads the averaged object pose,
    re-aligns if needed, and retries.
    """
    cur_pos = list(initial_pos)
    cur_yaw = initial_yaw

    for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
        ok_zone, msg_zone = verify_grasp_zone(client, cur_pos)
        if not ok_zone:
            print(f"[grasp] Attempt {attempt}/{MAX_GRASP_ATTEMPTS}: {msg_zone}; re-aligning.")
            ok_align, msg_align = _realign_to_pose(client, cur_pos, cur_yaw)
            if not ok_align:
                return False, cur_pos, cur_yaw, msg_align

        close_res = client.close_gripper()
        close_ok = bool(close_res.get("ok"))
        close_code = close_res.get("code", "UNKNOWN")

        ok_insp, holding, info, msg_insp = inspect_holding(client, target_id)
        if close_ok and ok_insp and holding:
            print(
                f"[grasp] Attempt {attempt}/{MAX_GRASP_ATTEMPTS} succeeded "
                f"(quality={info.get('graspQuality')})."
            )
            return True, cur_pos, cur_yaw, "OK"

        print(
            f"[grasp] Attempt {attempt}/{MAX_GRASP_ATTEMPTS} failed "
            f"(code={close_code}, holding={holding}): {close_res.get('message')}"
        )

        # Open gripper, re-read averaged pose, and re-align before retrying.
        open_res = client.open_gripper()
        if not open_res.get("ok"):
            return False, cur_pos, cur_yaw, (
                f"openGripper recovery failed ({open_res.get('code')}): {open_res.get('message')}"
            )

        if attempt < MAX_GRASP_ATTEMPTS:
            ok_pose, refreshed, msg_pose = sample_object_pose(
                client, target_id, num_samples=POSE_AVG_SAMPLES
            )
            if not ok_pose or refreshed is None:
                return False, cur_pos, cur_yaw, msg_pose
            cur_pos = list(refreshed["position"])
            cur_yaw = float(refreshed.get("yaw", 0.0))
            ok_align, msg_align = _realign_to_pose(client, cur_pos, cur_yaw)
            if not ok_align:
                return False, cur_pos, cur_yaw, msg_align

    return False, cur_pos, cur_yaw, f"Failed to grasp {target_id} after {MAX_GRASP_ATTEMPTS} attempts."


def run_mission(client: AtlasClient) -> bool:
    """Run the pick-and-place mission dynamically for the active scenario."""
    # 1. Scan environment and read averaged target object pose dynamically.
    ok_ctx, ctx, msg_ctx = read_mission_context(client)
    if not ok_ctx or ctx is None:
        print(f"[mission] Abort: {msg_ctx}")
        return False

    env = ctx["env"]
    target_id = ctx["target_id"]
    dest = ctx["destination"]
    obstacles = ctx["obstacles"]
    workspace = ctx["workspace"]

    ok_obj, obj, msg_obj = sample_object_pose(client, target_id, num_samples=POSE_AVG_SAMPLES)
    if not ok_obj or obj is None:
        print(f"[mission] Abort: {msg_obj}")
        return False

    pick_pos = list(obj["position"])
    pick_yaw = float(obj.get("yaw", 0.0))
    obj_size = list(obj.get("size", [0.07, 0.07, 0.08]))

    dest_pos = list(dest["position"])
    dest_yaw = float(dest.get("yaw") or 0.0)

    pick_approach = [pick_pos[0], pick_pos[1], pick_pos[2] + APPROACH_CLEARANCE_Z]
    place_approach = [dest_pos[0], dest_pos[1], dest_pos[2] + APPROACH_CLEARANCE_Z]
    place_release = [dest_pos[0], dest_pos[1], dest_pos[2] + RELEASE_CLEARANCE_Z]

    print(
        f"[mission] Scenario={env['scenarioId']} | Obstacles={len(obstacles)} | "
        f"Object={target_id} @ {[round(v, 4) for v in pick_pos]} -> Dest={[round(v, 4) for v in dest_pos]}"
    )

    ok_tcp, tcp_pose, msg_tcp = get_current_tcp_pose(client)
    if not ok_tcp or tcp_pose is None:
        print(f"[mission] Abort: {msg_tcp}")
        return False
    planned_path: List[List[float]] = [list(tcp_pose["position"])]

    # 2. Approach: plan and move above the source module before descending.
    ok_tr, approach_pts, msg_tr = execute_planned_transit(
        client, pick_approach, pick_yaw, obstacles, workspace, carried_size=None
    )
    if not ok_tr:
        print(f"[mission] Approach failed: {msg_tr}")
        return False
    planned_path.extend(approach_pts)

    # 3. Descend: move straight down to the averaged object grasp center.
    ok_mv, msg_mv = move_linear_checked(client, pick_pos, yaw=pick_yaw, speed_scale=LINEAR_SPEED_SCALE)
    if not ok_mv:
        print(f"[mission] Descend failed: {msg_mv}")
        return False
    planned_path.append(pick_pos)

    # 4. Grasp: close fingers, inspect gripper, and recover on GRIPPER_SLIP_FAULT.
    ok_grasp, grasp_pos, grasp_yaw, msg_grasp = grasp_with_recovery(
        client, target_id, pick_pos, pick_yaw
    )
    if not ok_grasp:
        print(f"[mission] Grasp failed: {msg_grasp}")
        return False

    # 5. Lift: raise vertically above the final grasp position to clear Station A.
    lift_pos = [grasp_pos[0], grasp_pos[1], grasp_pos[2] + APPROACH_CLEARANCE_Z]
    ok_lift, msg_lift = move_linear_checked(client, lift_pos, yaw=grasp_yaw, speed_scale=LINEAR_SPEED_SCALE)
    if not ok_lift:
        print(f"[mission] Lift failed: {msg_lift}")
        return False
    planned_path.append(lift_pos)

    # 6. Transit: plan around/over obstacles while carrying the module to above Station B.
    ok_carry, transit_pts, msg_carry = execute_planned_transit(
        client, place_approach, dest_yaw, obstacles, workspace, carried_size=obj_size
    )
    if not ok_carry:
        print(f"[mission] Transit failed: {msg_carry}")
        return False
    planned_path.extend(transit_pts)

    # 7. Descend to release: lower straight down within safe release height (10 mm above resting center).
    ok_desc, msg_desc = move_linear_checked(
        client, place_release, yaw=dest_yaw, speed_scale=LINEAR_SPEED_SCALE
    )
    if not ok_desc:
        print(f"[mission] Release descend failed: {msg_desc}")
        return False
    planned_path.append(place_release)

    # 8. Release: open gripper jaws cleanly onto Station B.
    open_res = client.open_gripper()
    if not open_res.get("ok"):
        print(f"[mission] Release failed ({open_res.get('code')}): {open_res.get('message')}")
        return False

    # 9. Retract: lift vertically away from the placed module.
    ok_ret, msg_ret = move_linear_checked(
        client, place_approach, yaw=dest_yaw, speed_scale=LINEAR_SPEED_SCALE
    )
    if not ok_ret:
        print(f"[mission] Retract failed: {msg_ret}")
        return False
    planned_path.append(place_approach)

    path_res = client.set_planned_path(planned_path)
    if not path_res.get("ok"):
        print(f"[mission] Warning: setPlannedPath failed ({path_res.get('code')})")

    status_res = client.get_mission_status()
    if not status_res.get("ok"):
        print(f"[mission] Warning: getMissionStatus failed ({status_res.get('code')})")
        return False

    status = status_res["data"]
    print(f"[mission] Complete: success={status['success']} | reason={status['reason']}")
    return bool(status["success"])


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
