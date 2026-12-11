"""
Environment sensing, object-pose averaging, and gripper verification helpers.

Reads workspace, obstacles, target object, and destination dynamically without
hardcoding coordinates. Averages multiple object readings only while unheld,
with zero added XY bias, and checks ok/code on every tool response.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


def read_mission_context(client: Any) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Scan the environment and extract target object ID, destination, and obstacles."""
    res = client.scan_environment()
    if not res.get("ok"):
        return False, None, f"scanEnvironment failed ({res.get('code')}): {res.get('message')}"

    env = res["data"]
    destination = env["destination"]
    target_id = destination["targetObjectId"]
    return True, {
        "env": env,
        "target_id": target_id,
        "destination": destination,
        "obstacles": env.get("obstacles", []),
        "platforms": env.get("platforms", []),
        "workspace": env.get("workspace", {}),
        "sensor_model": env.get("sensorModel", {}),
    }, "OK"


def sample_object_pose(
    client: Any,
    object_id: str,
    num_samples: int = 5,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """
    Read an object's pose and average across several readings if it is unheld.

    Uses arithmetic mean for [x, y, z] and circular mean for yaw without
    adding any fixed offset or XY bias.
    """
    first = client.get_object_pose(object_id)
    if not first.get("ok"):
        return False, None, f"getObjectPose({object_id}) failed ({first.get('code')}): {first.get('message')}"

    data = first["data"]
    if data.get("held") or num_samples <= 1:
        return True, data, "OK"

    readings: List[Dict[str, Any]] = [data]
    for _ in range(num_samples - 1):
        res = client.get_object_pose(object_id)
        if not res.get("ok"):
            return False, None, f"getObjectPose({object_id}) failed ({res.get('code')}): {res.get('message')}"
        if not res["data"].get("held"):
            readings.append(res["data"])

    count = len(readings)
    avg_pos = [sum(r["position"][axis] for r in readings) / count for axis in range(3)]
    sin_sum = sum(math.sin(float(r.get("yaw", 0.0))) for r in readings)
    cos_sum = sum(math.cos(float(r.get("yaw", 0.0))) for r in readings)
    avg_yaw = math.atan2(sin_sum, cos_sum)

    averaged = dict(data)
    averaged["position"] = avg_pos
    averaged["yaw"] = avg_yaw
    return True, averaged, "OK"


def inspect_holding(client: Any, expected_object_id: str) -> Tuple[bool, bool, Dict[str, Any], str]:
    """Inspect the gripper and check whether it is holding expected_object_id."""
    res = client.inspect_gripper()
    if not res.get("ok"):
        return False, False, {}, f"inspectGripper failed ({res.get('code')}): {res.get('message')}"
    info = res["data"]
    is_holding = (
        info.get("state") == "closed"
        and info.get("holdingObjectId") == expected_object_id
    )
    return True, is_holding, info, "OK"


def verify_grasp_zone(
    client: Any,
    target_position: List[float],
    max_xy: float = 0.032,
    max_z: float = 0.028,
    min_down_cos: float = 0.94,
) -> Tuple[bool, str]:
    """Confirm the TCP points downward and is inside the 32 mm XY / 28 mm Z capture zone."""
    res = client.get_end_effector_pose()
    if not res.get("ok"):
        return False, f"getEndEffectorPose failed ({res.get('code')}): {res.get('message')}"
    tcp = res["data"]
    pos = tcp["position"]
    approach = tcp["approachVector"]
    dxy = math.hypot(pos[0] - target_position[0], pos[1] - target_position[1])
    dz = abs(pos[2] - target_position[2])
    down_cos = -float(approach[2])
    if dxy > max_xy or dz > max_z or down_cos < min_down_cos:
        return False, (
            f"TCP outside grasp zone: dXY={dxy * 1000:.1f}mm (<=32), "
            f"dZ={dz * 1000:.1f}mm (<=28), downCos={down_cos:.3f} (>=0.94)"
        )
    return True, "OK"
