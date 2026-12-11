"""
Deterministic kinematics, obstacle via-point generation, and collision-checked
motion helpers for ATLAS-6R.

Plans routes with solveIK and checkCollision before executing any move:
  1. Try a direct collision-free joint-space move.
  2. If blocked, generate deterministic single via-points above and beside each
     obstacle (accounting for carried-object dimensions and safety margin) and
     pick the shortest collision-free two-segment route.

Checks ok/code on every simulator tool call without raising unhandled crashes.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


# Clearances added around obstacles beyond the carried box size (meters).
OBSTACLE_CLEARANCE_Z = 0.08
OBSTACLE_CLEARANCE_XY = 0.08
# Swept collision safety margin preferred during transit planning (meters).
PREFERRED_SAFETY_MARGIN = 0.008


def get_current_joints(client: Any) -> Tuple[bool, Optional[List[float]], str]:
    """Return (ok, joints, message) for the robot's current 6 joint angles."""
    res = client.get_joint_positions()
    if not res.get("ok"):
        return False, None, f"getJointPositions failed ({res.get('code')}): {res.get('message')}"
    return True, list(res["data"]), "OK"


def get_current_tcp_pose(client: Any) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Return (ok, tcp_pose, message) for the current gripper tip."""
    res = client.get_end_effector_pose()
    if not res.get("ok"):
        return False, None, f"getEndEffectorPose failed ({res.get('code')}): {res.get('message')}"
    return True, res["data"], "OK"


def _joint_l1_distance(q_a: List[float], q_b: List[float]) -> float:
    """Deterministic joint-space travel distance for comparing candidate routes."""
    return sum(abs(b - a) for a, b in zip(q_a, q_b))


def _solve_ik_candidates(
    client: Any,
    position: List[float],
    yaw: float,
    seed_joints: List[float],
) -> List[List[float]]:
    """Return all valid IK branches for a top-down pose, closest to seed first."""
    pose = client.create_top_down_pose(position, yaw)
    ik_res = client.solve_ik(pose, {"seedJoints": seed_joints})
    if not ik_res.get("ok"):
        return []
    solutions = [list(sol["joints"]) for sol in ik_res["data"].get("allSolutions", [])]
    return solutions if solutions else [list(ik_res["data"]["joints"])]


def _is_segment_clear(
    client: Any,
    from_joints: List[float],
    to_joints: List[float],
    safety_margin: float = 0.0,
) -> bool:
    """Return True if the swept joint-space path has no collisions."""
    opts = {"safetyMargin": safety_margin} if safety_margin > 0.0 else {}
    res = client.check_collision({"fromJoints": from_joints, "toJoints": to_joints}, opts)
    return bool(res.get("ok") and not res["data"]["colliding"])


def _clamp_to_workspace(pos: List[float], workspace: Dict[str, float]) -> List[float]:
    """Keep a candidate 3D via-point safely inside workspace bounds."""
    x_min = float(workspace.get("xMin", -0.75)) + 0.05
    x_max = float(workspace.get("xMax", 0.85)) - 0.05
    y_min = float(workspace.get("yMin", -0.80)) + 0.05
    y_max = float(workspace.get("yMax", 0.80)) - 0.05
    z_min = max(0.12, float(workspace.get("zMin", 0.0)) + 0.12)
    z_max = float(workspace.get("zMax", 1.15)) - 0.08
    return [
        max(x_min, min(x_max, pos[0])),
        max(y_min, min(y_max, pos[1])),
        max(z_min, min(z_max, pos[2])),
    ]


def _obstacle_bounds(obs: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    """Return (cx, cy, cz, half_x, half_y, z_top) for a box or cylinder obstacle."""
    cx, cy, cz = [float(v) for v in obs["position"]]
    if obs.get("type") == "cylinder":
        r = float(obs["radius"])
        hz = 0.5 * float(obs["height"])
        return cx, cy, cz, r, r, cz + hz

    sx, sy, sz = [float(v) for v in obs.get("size", [0.1, 0.1, 0.1])]
    yaw = float(obs.get("yaw", 0.0))
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    hx = 0.5 * (sx * c + sy * s)
    hy = 0.5 * (sx * s + sy * c)
    return cx, cy, cz, hx, hy, cz + 0.5 * sz


def generate_single_via_candidates(
    start_pos: List[float],
    goal_pos: List[float],
    obstacles: List[Dict[str, Any]],
    workspace: Dict[str, float],
    carried_size: Optional[List[float]] = None,
) -> List[List[float]]:
    """
    Generate deterministic 3D via-points above and beside obstacles.

    Pads obstacle bounds by the carried object's half-size plus a safety margin
    so the arm, gripper, and carried module stay clear.
    """
    pad_z = (0.5 * float(carried_size[2]) if carried_size else 0.0) + OBSTACLE_CLEARANCE_Z
    pad_xy = (
        0.5 * math.hypot(float(carried_size[0]), float(carried_size[1]))
        if carried_size
        else 0.035
    ) + OBSTACLE_CLEARANCE_XY

    mid_x = 0.5 * (start_pos[0] + goal_pos[0])
    mid_y = 0.5 * (start_pos[1] + goal_pos[1])
    base_z = max(start_pos[2], goal_pos[2])

    raw_points: List[List[float]] = []

    # 1. Overhead points above each obstacle and above the start-to-goal midpoint.
    for obs in obstacles:
        cx, cy, cz, hx, hy, z_top = _obstacle_bounds(obs)
        for extra_z in (0.0, 0.08, 0.16):
            z_over = z_top + pad_z + extra_z
            raw_points.append([cx, cy, z_over])
            raw_points.append([mid_x, mid_y, z_over])

    # 2. Lateral and radial points beside each obstacle (for walls or tall pillars).
    for obs in obstacles:
        cx, cy, cz, hx, hy, _ = _obstacle_bounds(obs)
        dist_base = math.hypot(cx, cy)
        ux, uy = (cx / dist_base, cy / dist_base) if dist_base > 1e-6 else (1.0, 0.0)
        radial_half = math.hypot(hx * ux, hy * uy)

        side_heights = [base_z, max(base_z, cz), 0.42]
        for clear_xy in (pad_xy, pad_xy + 0.08):
            r_off = radial_half + clear_xy
            x_off = hx + clear_xy
            y_off = hy + clear_xy
            xy_offsets = [
                (cx - ux * r_off, cy - uy * r_off),  # Inward toward robot base
                (cx + ux * r_off, cy + uy * r_off),  # Outward away from base
                (cx - x_off, cy),
                (cx + x_off, cy),
                (cx, cy - y_off),
                (cx, cy + y_off),
            ]
            for z_side in side_heights:
                for px, py in xy_offsets:
                    raw_points.append([px, py, z_side])

    # Deduplicate deterministically after clamping to workspace bounds.
    seen = set()
    candidates: List[List[float]] = []
    for pt in raw_points:
        clamped = _clamp_to_workspace(pt, workspace)
        key = (round(clamped[0], 4), round(clamped[1], 4), round(clamped[2], 4))
        if key not in seen:
            seen.add(key)
            candidates.append(clamped)
    return candidates


# Direct routes above this joint travel (rad) are compared against Stage 2 via-points
# so a ~180 deg shoulder-back flip does not beat a short mid-corridor via route.
DIRECT_FLIP_THRESHOLD_RAD = 4.0
# Extra joint-equivalent cost added per additional move command (0.15s overhead).
VIA_COMMAND_PENALTY_RAD = 0.35


def plan_transit_route(
    client: Any,
    start_pos: List[float],
    goal_pos: List[float],
    goal_yaw: float,
    obstacles: List[Dict[str, Any]],
    workspace: Dict[str, float],
    carried_size: Optional[List[float]] = None,
    start_joints: Optional[List[float]] = None,
) -> Tuple[bool, List[List[float]], List[List[float]], str]:
    """
    Plan a collision-free joint-space route to goal_pos.

    Returns (ok, joint_waypoints, cartesian_waypoints, message). Tries preferred
    safety margin first, then falls back to exact collision clearance if needed.
    """
    if start_joints is None:
        ok_j, start_joints, msg = get_current_joints(client)
        if not ok_j or start_joints is None:
            return False, [], [], msg

    margins = (PREFERRED_SAFETY_MARGIN, 0.0)
    for margin in margins:
        # Stage 1: find the shortest direct swept move from start to goal.
        best_direct_cost: Optional[float] = None
        best_direct_q: Optional[List[float]] = None
        for goal_q in _solve_ik_candidates(client, goal_pos, goal_yaw, start_joints):
            if _is_segment_clear(client, start_joints, goal_q, safety_margin=margin):
                cost = _joint_l1_distance(start_joints, goal_q)
                if best_direct_cost is None or cost < best_direct_cost:
                    best_direct_cost = cost
                    best_direct_q = goal_q

        if best_direct_q is not None and best_direct_cost is not None and best_direct_cost <= DIRECT_FLIP_THRESHOLD_RAD:
            return True, [best_direct_q], [goal_pos], "OK"

        # Stage 2: shortest collision-free single via-point route around/over obstacles.
        via_candidates = generate_single_via_candidates(
            start_pos, goal_pos, obstacles, workspace, carried_size=carried_size
        )
        best_cost: Optional[float] = best_direct_cost
        best_route: Optional[Tuple[List[List[float]], List[List[float]]]] = (
            ([best_direct_q], [goal_pos]) if best_direct_q is not None else None
        )

        for via_pos in via_candidates:
            for via_q in _solve_ik_candidates(client, via_pos, goal_yaw, start_joints):
                if not _is_segment_clear(client, start_joints, via_q, safety_margin=margin):
                    continue
                for goal_q in _solve_ik_candidates(client, goal_pos, goal_yaw, via_q):
                    if not _is_segment_clear(client, via_q, goal_q, safety_margin=margin):
                        continue
                    cost = (
                        _joint_l1_distance(start_joints, via_q)
                        + _joint_l1_distance(via_q, goal_q)
                        + VIA_COMMAND_PENALTY_RAD
                    )
                    if best_cost is None or cost < best_cost:
                        best_cost = cost
                        best_route = ([via_q, goal_q], [via_pos, goal_pos])

        if best_route is not None:
            return True, best_route[0], best_route[1], "OK"

    return False, [], [], f"No collision-free direct or single-via transit path to {goal_pos}"


def move_joints_checked(
    client: Any,
    target_joints: List[float],
    speed_scale: float = 0.8,
) -> Tuple[bool, str]:
    """Execute a joint-space move with speedScale <= 1.0 and return (ok, message)."""
    clamped_speed = max(0.05, min(1.0, speed_scale))
    res = client.move_joints(target_joints, {"speedScale": clamped_speed})
    if not res.get("ok"):
        return False, f"moveJoints failed ({res.get('code')}): {res.get('message')}"
    return True, "OK"


def move_linear_checked(
    client: Any,
    target_position: List[float],
    yaw: float = 0.0,
    speed_scale: float = 0.5,
) -> Tuple[bool, str]:
    """Execute a straight-line Cartesian top-down move and return (ok, message)."""
    clamped_speed = max(0.05, min(1.0, speed_scale))
    pose = client.create_top_down_pose(target_position, yaw)
    res = client.move_to_pose(pose, {"mode": "linear", "speedScale": clamped_speed})
    if not res.get("ok"):
        return False, f"moveToPose(linear) failed ({res.get('code')}): {res.get('message')}"
    return True, "OK"
