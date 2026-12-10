"""Weights and switches for the interaction-mesh retargeter's objective terms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SolverTerms:
    """Weights and switches for the retargeting objective, settable on the CLI as ``--terms.<name>``.

    Defaults are the plain solve: interaction mesh, smoothing, sole orientation, and the redundancy
    priors. Named presets (``--preset``) set a whole route at once.
    """

    # --- target preprocessing ---
    limb_retarget: bool = False
    """Rescale source keypoints to the robot's segment lengths (directions preserved)."""
    foot_calib: bool = False
    """Drop the targets so the planted source toe sits at the robot's toe height."""
    sole_planted: Literal["calib", "flat", "off"] = "calib"
    """Planted sole-normal handling: remove the planted median pitch, force flat, or leave the source."""
    toe_clamp: bool = True
    """Never command a toe target below the sole on flat ground."""
    foot_min_sep: float = 0.0
    """Widen foot targets laterally to at least this toe separation (m, 0 = off)."""
    object_full_scale: bool = False
    """Scale the object's whole position with the human; off keeps its absolute height (object tasks)."""
    object_scale_with_human: bool = False
    """Shrink the object with the human too, so the robot reproduces a uniformly scaled scene (implies full scale)."""
    object_z_offset: float = 0.0
    """Height added to the source object track before the solve, m in the source's units (InterMimic's boxes rest
    ~7.4 cm below its floor; correcting after the solve moves the box into the robot)."""
    object_box_collision: bool = False
    """Collide with the object as the box bounding its mesh: mesh-mesh distances miss deep overlap, so hands sink in."""
    object_clearance: float = 0.0
    """Gap the robot keeps from the object, m (the non-penetration tolerance otherwise lets it sink in slightly)."""
    object_slack_weight: float = 0.0
    """Exact-penalty weight on robot-object non-penetration slack (0 = hard): a box held between chest and arms can make
    the hard constraints infeasible."""

    # --- tracking terms ---
    laplacian_weight: float | None = None
    """Interaction-mesh weight (None = the solver's default)."""
    keypoint_weight: float = 0.0
    """Absolute position term on every mapped keypoint."""
    joint_angle_weight: float = 5.0
    """Track the source's elbow/knee flexion angles."""
    pelvis_weight: float = 5.0
    """Absolute position prior on the pelvis keypoint."""
    arm_weight: float = 2.0
    """Absolute position prior on the arm keypoints."""
    arm_plane_weight: float = 0.0
    """Match the shoulder-elbow-wrist plane normal to the source (fades out for straight arms)."""
    foot_yaw_weight: float = 2.0
    """Steer each foot's heading to the source ankle->toe heading."""
    sole_weight: float = 5.0
    """Match the sole plane orientation to the source."""
    sole_height_weight: float = 2000.0
    """Pull a planted sole down onto the floor (one-sided)."""

    # --- posture priors ---
    swing_ankle_weight: float = 0.5
    """Neutral-ankle prior while a foot swings."""
    joint_limit_weight: float = 50.0
    """Barrier inside ``joint_limit_margin`` of an actuated stop."""
    joint_limit_margin: float = 0.10
    joint_limit_margin_frac: float = 0.15
    joint_limit_joints: str = ""
    """Comma-separated joints the barrier is restricted to (empty = all)."""
    t1_manual: bool = False
    """T1 posture costs and range caps (the G1 config's hand-tuned regularizers, translated)."""
    waist_cost: float = 0.2
    hip_yaw_cost: float = 0.0
    shoulder_cost: float = 0.0
    twist_cost: float = 0.0
    elbow_cap: float | None = None
    """Elbow flexion cap (rad) under ``t1_manual`` that only tightens the robot config's 2.27; None keeps it."""
    straight_twist_weight: float = 0.0
    """Posture cost on the upper-arm twist while the source elbow is nearly straight."""

    # --- temporal smoothing ---
    smooth_weight: float | None = None
    """Scalar velocity smoothing on all rows (None = the solver's default)."""
    root_smooth: float = 8.0
    """Velocity smoothing on the root orientation rows."""
    accel_damp: float = 3.0
    """Acceleration damping on all rows."""
    joint_smooth: float = 0.0
    """Velocity smoothing on every actuated joint (per-joint weights below override)."""
    settle_rounds: int = 0
    """Most repeats of frame 0, with every term on, before frame 1 (0 = off)."""
    joint_speed_weight: float = 0.0
    """Penalty on joint steps faster than ``joint_speed_frac`` of the URDF's velocity limits (0 = off)."""
    joint_speed_frac: float = 0.8
    twist_smooth: float = 0.0
    shoulder_smooth: float = 0.0
    body_contact_gain: float = 0.0
    """Smoothing and damping x (1 + gain x non-foot bodies on the ground)."""
    body_contact_root: float = 0.0
    """Root-orientation smoothing added per non-foot body on the ground."""

    # --- contact handling ---
    foot_sticking: bool = True
    stick_band: bool = True
    """Stance band follows the source toe's own per-frame travel instead of a fixed 1 mm."""
    teleport_guard: bool = True
    self_collision: str = ""
    """Body pairs kept apart, e.g. ``left_foot_link:right_foot_link,Shank_Left:Shank_Right``."""
    self_collision_tol: float = 0.01
    self_collision_weight: float = 500.0
    """Penalty per metre a pair stays closer than the tolerance."""
    self_collision_margin: float = 0.0
    """Soft repulsion starts inside this distance (m, 0 = off)."""
    self_collision_margin_weight: float = 100.0
    self_collision_escape: float = 0.02
    """Metres a violated pair may separate per SQP iteration."""
    foot_stack_clearance: float = 0.0
    """Extra vertical gap a crossing foot keeps over the stance foot (m, 0 = off)."""
    foot_stack_weight: float = 100.0
    ground_margin: float = 0.0
    """Soft cushion above the ground for non-foot bodies (m, 0 = off)."""
    ground_margin_weight: float = 200.0

    # --- ball (Soccer-X) ---
    ball_weight: float = 2000.0
    ball_band: float | None = None
    ball_constraint: bool = False

    # --- box grip (object interaction) ---
    box_grip_weight: float = 0.0
    """Hold each palm on the box face its source hand touches (0 = off); the source grasps are too loose to lift."""
    box_grip_depth: float = 0.01
    """How far inside the touched face the palm is held, m (a palm on the surface exerts no squeeze)."""
    box_grip_contact: float = 0.05
    """Source hand-to-box surface distance counted as touching, m (in the scaled solve frame)."""
    box_grip_keys: str = "L_Wrist,R_Wrist"
    """Source keypoints mapped to the robot palms (left first), comma-separated."""
    box_grip_lift: float = 0.0
    """With ``sides``, also hold the palms on the box while it is this far above its lowest height, m (0 = off)."""
    box_grip_penetration: float = 0.0
    """Depth the hands may sink into the object past the non-penetration tolerance, m: a palm stopped at the surface
    exerts no squeeze."""
    box_grip_pad: int = 10
    """Frames the held span is widened by on each side, so the grasp forms before the lift and outlasts the set-down."""
    box_grip_palm_weight: float = 0.0
    """With ``sides`` and ``box_grip_lift``, turn each palm flat onto the face it holds (0 = off): for robots with
    wrists, whose hands can otherwise meet the box edge-on."""
    palm_ground_weight: float = 0.0
    """Turn each palm flat onto the ground while its source hand is near the floor (0 = off): for robot-only clips
    whose source has no finger joints, such as handstands and cartwheels."""
    palm_ground_height: tuple[float, float] = (0.10, 0.20)
    """Source hand heights, m: the palm pull is full below the first and gone above the second."""
    palm_ground_hands: str = "L_Wrist:left_palm_link,R_Wrist:right_palm_link"
    """Comma-separated ``source keypoint:robot palm body`` pairs the palm pull acts on; the body's -z is its palm."""
    palm_ground_press_weight: float = 0.0
    """With ``palm_ground_weight``, also lower each palm body to ``palm_ground_lift`` while its source hand is below
    the first ``palm_ground_height`` (0 = off)."""
    palm_ground_lift: float = 0.027
    """Height (m) of the palm body over the floor when its palm lies flat on it; 0.027 fits the T2 hand mesh."""
    stance_floor_weight: float = 0.0
    """Hold a foot the source plants flat on the floor (exact penalty on its sole spheres' heights, 0 = off)."""
    stance_floor_height: float = 0.02
    """With the stance floor, a source toe joint below this height is planted, m."""
    stance_floor_support: bool = True
    """With the stance floor, the lower source foot is always planted: set False for motions with a flight phase."""
    stance_floor_rate: float = 0.01
    """With the stance floor, metres per solver iteration a planted foot above the floor descends (caps joint speed)."""
    stance_floor_overlap: int = 2
    """With the stance floor, frames a foot stays planted before and after the source plants it (support handover)."""
    balance_weight: float = 0.0
    """With the stance floor and both source feet planted, keep the centre of mass over the feet (0 = off)."""
    balance_margin: float = 0.0
    """With the balance term, distance the centre of mass stays inside the sole spheres' hull, m."""
    hug_arm_weight: float = 0.0
    """While the box grip is active, hold the shoulder roll and the elbows at the hug's closure (0 = off): a robot
    without wrists then reaches the box by bending, not by stretching its arms."""
    box_grip_fade_power: float = 0.0
    """With ``box_grip_lift``, raise the eased gain to this power and apply it to the grip distance as well, so every
    grip term fades to nothing; a term dropped while it still outweighs the mesh releases the body in one frame."""
    hug_ease: int = 15
    """With the hug or the flat palms, frames on each side of the held span over which their terms come and go."""
    hug_center_weight: float = 300.0
    """Pull of the palms' midpoint onto the box center (hug), soft, so the body leans to the box without following
    every motion the source's arms gave it; with flat palms, of each palm toward the middle of its face."""
    box_grip_mode: Literal["touched", "sides"] = "touched"
    """Hold each palm on the face its source hand touches, or, while both hands touch, both palms on opposite side faces
    (the squeeze a fingerless hand needs)."""

    # --- solve / debug ---
    n_iter: int = 0
    """SQP iterations per frame (0 = the solver's default)."""
    step_size: float = 0.0
    """Trust region per SQP iteration (0 = the solver's default)."""
    debug_terms: bool = False
    dump_targets: str = ""
    """Path to save the solver's per-frame targets to."""


def preset_terms(preset: str | None) -> SolverTerms:
    """The terms a named preset sets over the plain defaults.

    Args:
        preset: Preset name in ``config_values.presets.PRESETS``, or None for the plain defaults.

    Returns:
        The preset's terms.
    """
    if preset is None:
        return SolverTerms()
    from holosoma_retargeting.config_values.presets import PRESETS

    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; available: {sorted(PRESETS)}")
    return SolverTerms(**PRESETS[preset])
