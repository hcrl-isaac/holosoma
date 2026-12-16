"""Named solver-term presets: the validated T1 routes, and the T2 interaction route."""

from __future__ import annotations

_T1_COMMON = {
    "limb_retarget": True,
    "foot_calib": True,
    "sole_height_weight": 0.0,
    "self_collision": "left_foot_link:right_foot_link",
    "self_collision_margin": 0.04,
    "self_collision_margin_weight": 1000.0,
    "self_collision_escape": 0.005,
    "foot_stack_clearance": 0.03,
    "foot_stack_weight": 2000.0,
    "t1_manual": True,
    "hip_yaw_cost": 0.5,
    "shoulder_cost": 0.5,
    "twist_cost": 0.0,
    "straight_twist_weight": 2.0,
    "twist_smooth": 5.0,
    "shoulder_smooth": 5.0,
    "joint_smooth": 2.0,
}


def _t2_self_collision() -> str:
    """T2 body pairs kept apart: legs, trunk against legs, each arm against the torso, legs, head and other arm, and
    each hand's links against the other hand's."""
    legs = ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_pitch_link", "ankle_roll_link")
    forearm = ("elbow_yaw_link", "wrist_pitch_link", "wrist_roll_link")
    fingers = tuple(f"{f}_distal_link" for f in ("thumb", "index", "middle", "ring", "pinky"))
    hand = ("wrist_roll_link", "palm_link", *fingers)
    arm = ("elbow_pitch_link", *forearm, *fingers)
    pairs = [(f"left_{a}", f"right_{b}") for i, a in enumerate(legs) for j, b in enumerate(legs) if abs(i - j) <= 1]
    pairs += [("left_hip_pitch_link", "right_hip_yaw_link"), ("left_hip_yaw_link", "right_hip_pitch_link")]
    pairs += [(f"left_{a}", f"right_{b}") for a in forearm for b in forearm]
    pairs += [(f"left_{a}", f"right_{b}") for a in hand for b in hand if a not in forearm or b not in forearm]
    for side, other in (("left", "right"), ("right", "left")):
        pairs += [("trunk", f"{side}_{leg}") for leg in legs[1:4]]
        torso = ["trunk", "waist_yaw_link"]
        torso += [f"{leg}_{part}" for leg in ("left", "right") for part in legs[:3]]
        torso += ["left_knee_pitch_link", "right_knee_pitch_link"]
        pairs += [(f"{side}_{a}", b) for a in arm for b in torso]
        pairs += [(f"{side}_{a}", b) for a in forearm for b in ("head_pitch_link", f"{other}_shoulder_pitch_link")]
    return ",".join(f"{a}:{b}" for a, b in pairs)


PRESETS: dict[str, dict] = {
    # keypoint + joint-angle tracking on top of the mesh, for non-manipulation corpora (AMASS)
    "t1_keypoint": dict(
        _T1_COMMON,
        keypoint_weight=50.0,
        joint_angle_weight=20.0,
        root_smooth=20.0,
        accel_damp=3.0,
        body_contact_gain=1.5,
    ),
    # interaction mesh only, with posture priors, for manipulation corpora (OMOMO)
    "t1_laplacian": dict(
        _T1_COMMON,
        keypoint_weight=0.0,
        joint_angle_weight=0.0,
        joint_limit_weight=0.0,
        pelvis_weight=0.0,
        arm_weight=0.0,
        swing_ankle_weight=0.0,
        root_smooth=0.0,
        accel_damp=0.0,
        arm_plane_weight=0.5,
        body_contact_root=60.0,
        elbow_cap=1.6,
    ),
    # the T1 interaction route on the T2, without the T1's hand-tuned joint regularizers
    "t2_laplacian": dict(
        _T1_COMMON,
        settle_rounds=60,
        self_collision=_t2_self_collision(),
        self_collision_tol=0.005,
        self_collision_weight=20000.0,
        self_collision_margin=0.015,
        t1_manual=False,
        keypoint_weight=0.0,
        joint_angle_weight=0.0,
        joint_limit_weight=0.0,
        pelvis_weight=0.0,
        arm_weight=0.0,
        swing_ankle_weight=0.0,
        root_smooth=0.0,
        accel_damp=0.0,
        arm_plane_weight=0.5,
        body_contact_root=60.0,
        # the palm, not the wrist, holds the box
        box_grip_keys="L_Middle1,R_Middle1",
    ),
}
