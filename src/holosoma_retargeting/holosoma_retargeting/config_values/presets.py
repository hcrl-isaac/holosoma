"""Named solver-term presets: the two validated T1 routes, and the T2 keypoint route."""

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
    "manual_posture": True,
    "hip_yaw_cost": 0.5,
    "shoulder_cost": 0.5,
    "twist_cost": 0.0,
    "straight_twist_weight": 2.0,
    "twist_smooth": 5.0,
    "shoulder_smooth": 5.0,
    "joint_smooth": 2.0,
}

_T2_LEG = ("hip_yaw_link", "knee_pitch_link", "ankle_roll_link")

# a source hand resting on the hip lands inside the T2's wider hips, so forearms and hands collide with the torso;
# legs that cross in the source pass through each other at thigh and shank unless every segment pair collides
_T2_SELF_COLLISION = ",".join(
    [f"left_{a}:right_{b}" for a in _T2_LEG for b in _T2_LEG]
    + [
        f"{side}_{hand}:{body}"
        for side in ("left", "right")
        for hand in ("elbow_yaw_link", "wrist_pitch_link", "wrist_roll_link")
        for body in (
            "trunk",
            "waist_yaw_link",
            *(f"{s}_hip_{j}_link" for s in ("left", "right") for j in ("pitch", "roll")),
        )
    ]
)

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
    # the T1 keypoint route on the T2 with wrist posture, hands kept off the torso, capped hip yaw and extension,
    # each leg's bend plane and the pelvis tilt and heading matched to the source, and wrong-branch shoulders re-solved
    "t2_keypoint": dict(
        _T1_COMMON,
        self_collision=_T2_SELF_COLLISION,
        self_collision_margin=0.02,
        wrist_cost=0.5,
        hip_yaw_cap=1.4,
        hip_extension_cap=1.3,
        leg_plane_weight=10.0,
        pelvis_tilt_weight=20.0,
        pelvis_pitch_offset=0.51,
        pelvis_yaw_weight=20.0,
        arm_branch_err=35.0,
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
}
