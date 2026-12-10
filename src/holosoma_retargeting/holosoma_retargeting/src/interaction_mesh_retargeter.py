from __future__ import annotations

import logging
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

import cvxpy as cp  # type: ignore[import-not-found]
import mujoco  # type: ignore[import-not-found]
import numpy as np
import trimesh
import viser  # type: ignore[import-not-found]
import yourdfpy  # type: ignore[import-untyped]
from scipy import sparse as sp  # type: ignore[import-untyped]
from scipy.spatial import ConvexHull  # type: ignore[import-untyped]
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]
from tqdm import tqdm
from viser.extras import ViserUrdf  # type: ignore[import-not-found]

from holosoma_retargeting.config_types.data_type import root_keypoint
from holosoma_retargeting.config_types.retargeter import FootLockConfig, SelfCollisionConfig

logger = logging.getLogger(__name__)

# Substrings identifying arm keypoints in a joint mapping, across source formats.
# largest change of any coordinate (m or rad) between repeats of a settled first frame
SETTLED_STEP = 0.004
_ARM_KEYPOINT_PARTS = ("shoulder", "elbow", "wrist", "hand")

# Foot points pushed out of the ball per side per frame. The deepest one drives the correction and the
# rest pin the rotation the rigid foot would otherwise use to dodge it.
BALL_CONTACT_POINTS = 6

# packages whose versions decide the solve's output, recorded in every result file
SOLVER_PACKAGES = ("mujoco", "cvxpy", "clarabel")

# Add src to path for direct execution
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

# Import with type ignore for mypy compatibility
from mujoco_utils import (  # type: ignore[import-not-found,no-redef]  # noqa: E402
    _world_mesh_from_geom,
)
from utils import (  # type: ignore[import-not-found,no-redef]  # noqa: E402
    calculate_laplacian_coordinates,
    calculate_laplacian_matrix,
    create_interaction_mesh,
    get_adjacency_list,
    transform_points_local_to_world,
    transform_points_world_to_local,
)
from viser_utils import create_motion_control_sliders  # type: ignore[import-not-found,no-redef]  # noqa: E402


class InteractionMeshRetargeter:
    """
    A class to perform kinematic retargeting from human motion to a robot,
    preserving spatial relationships using an interaction mesh.
    """

    def __init__(
        self,
        task_constants: ModuleType,
        object_urdf_path: str,
        q_a_init_idx: int = -7,
        activate_foot_sticking: bool = True,
        activate_obj_non_penetration: bool = True,
        activate_joint_limits: bool = True,
        step_size: float = 0.2,
        collision_detection_threshold: float = 0.1,
        penetration_tolerance: float = 1e-3,
        foot_sticking_tolerance: float = 1e-3,
        foot_lock: FootLockConfig | None = None,
        self_collision: SelfCollisionConfig | None = None,
        visualize: bool = False,
        debug: bool = False,
        w_nominal_tracking_init: float = 5.0,
        nominal_tracking_tau: float = 10.0,
    ):
        """This kinematic retargeter solves the diffIK problem with hard constraints in SQP style.
        During each SQP iteration, the problem is solved with the following constraints and costs:
            1. [Cost] Minimize the Laplacian deformation in the object frame.
            2. [Constraint] Enforce the non-penetration constraints w/ the ground and (if activated) the object.
            3. [Constraint] Enforce the foot sticking constraints if activated.
            4. [Constraint] Enforce the joint limits if activated.
            5. [Constraint] Enforce trust region of dq.
        The constraints are linearized and the costs are quadratic with a trust region.

        Args:
            q_a_init_idx: the index in robot's configuration where the optimization variables start. -7: starts from the
            floating base, -3: starts from the translation of the floating base, 0: starts from the actuated DOF,
            12: starts from waist, 15: starts from left shoulder
            step_size: trust region for each SQP iteration.
            collision_detection_threshold: only start to detect collision
            when the distance is smaller than this threshold.
            penetration_tolerance: tolerance for penetration when enforcing non-penetration constraints.
            foot_sticking_tolerance: tolerance for foot sticking constraints in x, y.
            foot_lock: configuration for explicit frame-range based foot locking constraints.
            nominal_tracking_tau: the time constant for the nominal tracking cost.
        """

        self.robot_model_path = task_constants.ROBOT_URDF_FILE
        self.object_model_path = object_urdf_path
        self.object_name = task_constants.OBJECT_NAME
        self.collision_detection_threshold = collision_detection_threshold
        self.activate_foot_sticking = activate_foot_sticking
        self.activate_obj_non_penetration = activate_obj_non_penetration
        self.activate_joint_limits = activate_joint_limits
        self.foot_links = dict(zip(task_constants.FOOT_STICKING_LINKS, task_constants.FOOT_STICKING_LINKS))
        self.penetration_tolerance = penetration_tolerance
        self.step_size = step_size
        self.visualize = visualize
        self.debug = debug
        self.demo_joints = task_constants.DEMO_JOINTS
        self.laplacian_match_links = task_constants.JOINTS_MAPPING
        self.task_constants = task_constants

        self.smplh_mapped_joint_indices = [self.demo_joints.index(name) for name in self.laplacian_match_links]

        # Setup weights and parameters
        self.laplacian_weights: float = 10
        self.smooth_weight = 0.2
        self.settle_rounds = 0  # most repeats of frame 0 before frame 1
        self.joint_speed_weight = 0.0  # > 0: penalize joint steps beyond ``joint_speed_steps``
        self.joint_speed_rows = np.zeros(0, dtype=int)
        self.joint_speed_steps = np.zeros(0)  # largest step per frame of those rows, rad
        self.accel_damp_weight = 0.0  # acceleration damping: zero-cost at constant velocity (anti-oscillation)
        self.foot_step_max_seq: np.ndarray | None = (
            None  # optional (T, 2) [left, right] per-frame toe-step caps (flight phases)
        )
        # Teleporting feet are excluded by bounding Cartesian toe speed, which depends on neither
        # terrain nor contact detection -- so it is not tied to foot_lock.
        self.teleport_guard = True
        # Source sole-plane normals (T, 2, 3) for [left, right], which pin the foot pitch/roll that the
        # mapped ankle and toe points leave free.
        self.sole_normal_seq: np.ndarray | None = None
        self.sole_normal_weight = 0.0
        # Source sole ground heights (T, 2), since flattening a sole alone lifts it off the ground.
        self.sole_height_seq: np.ndarray | None = None
        self.sole_height_weight = 0.0
        self.sole_planted_height = 0.03
        self._sole_body_id_cache: dict[str, list[int]] = {}
        self._foot_geoms: frozenset[int] | None = None
        # Solver-frame centres (T, 3) of an object that does not scale with the human (NaN where absent),
        # and the foot surface points kept out of it.
        self.ball_seq: np.ndarray | None = None
        self.ball_clearance_seq: np.ndarray | None = None  # (T, 2) [left, right] clearance each foot must keep from it
        self.ball_foot_points: dict[str, np.ndarray] | None = None
        self.ball_radius = 0.0
        self.ball_weight = 0.0
        # box grip: palms held a set depth inside the face their source hand touches (0 = off)
        self.box_grip_weight = 0.0
        self.box_grip_depth = 0.01
        self.box_grip_contact = 0.05
        self.box_grip_gain_min = 0.01  # gain below which the eased grip terms are dropped
        self.box_grip_eased = False  # the grip distance follows the gain too, instead of switching on at contact
        self.box_grip_keys: tuple[str, ...] = ("L_Wrist", "R_Wrist")
        self.box_grip_mode = "touched"
        self.box_grip_penetration = 0.0
        self.box_grip_palm_weight = 0.0  # > 0: turn each palm flat onto the face it holds
        self.box_grip_palm_normal = (0.0, 0.0, -1.0)  # the way the palm faces, in the palm keypoint body's frame
        self.palm_ground_weight = 0.0  # > 0: turn a palm flat onto the ground while its source hand is down
        # source hand height (m) at which that pull is full, and where it is gone
        self.palm_ground_height = (0.10, 0.20)
        self.palm_ground_hands: tuple[tuple[str, str], ...] = ()  # (source keypoint, robot palm body) per hand
        self.palm_ground_press_weight = 0.0  # > 0: also lower a down palm body to palm_ground_lift
        self.palm_ground_lift = 0.027  # palm body height (m) when its palm lies flat on the floor
        self.box_grip_gain: np.ndarray | None = None  # (T,) in [0, 1]: the palm terms' weight, eased around a hold
        self.hug_arm_weight = 0.0  # > 0: hold the arms' hug closure while the box is held
        self.hug_center_weight = 0.0  # pull of the palms onto the box center (hug) or their faces' middles (flat palms)
        self.stance_floor_seq: np.ndarray | None = None  # (T, 2) bool: source [left, right] foot is on the floor
        self.stance_floor_weight = 0.0  # exact penalty holding a stance foot's sole spheres on the floor
        self.stance_floor_rate = 0.01  # m per SQP iteration a stance foot above the floor must descend
        self.balance_weight = 0.0  # exact penalty keeping the centre of mass over the feet in double stance
        self.balance_margin = 0.0  # m the centre of mass stays inside the sole spheres' hull
        self.hug_gain: np.ndarray | None = None  # (T,) in [0, 1]: the hug terms' weight, eased around the held span
        self.hug_roll = (0.252, 1.43, 0.296, 1.36)  # box height m, shoulder roll rad, at two heights
        self.hug_elbow = (0.16, 0.98)  # elbow pitch and elbow yaw magnitude of the hug, rad
        self.object_slack_weight = 0.0  # 0 = hard robot-object non-penetration
        self.object_clearance = 0.0
        self._hand_object_bodies: tuple[frozenset[int], int] | None = None
        self.box_grip_center_band = 0.3  # flat palms: how far off a face's middle a palm may sit, of the half extent
        self._held_faces: np.ndarray | None = None  # (T, 2) face axis and the left palm's side, one choice per hold
        self.box_grip_held: np.ndarray | None = None  # (T,) frames the box must be held whatever the source hands do
        self._box_local: tuple[np.ndarray, np.ndarray] | None = None
        self.foot_orient_weight = 0.0  # stance-engagement foot angular-rate damping (0 = off, see _foot_orient_damp)
        self.joint_limit_barrier_weight = 0.0  # one-sided hinge inside `margin` of an actuated stop
        self.joint_limit_barrier_margin = 0.0  # absolute cap (rad), 0 disables the barrier
        self.joint_limit_barrier_margin_frac = 0.15  # and never more than this fraction of the range
        self.joint_limit_barrier_min_range = 0.15  # rad, a narrower range is a deliberate clamp and is skipped
        self.joint_limit_barrier_joints: tuple[str, ...] | None = (
            None  # optional (name, ...): barrier only these joints
        )
        self.pelvis_track_weight = 0.0  # source-pelvis position prior (kills the pelvis<->waist null space)
        self.arm_reg_weight = 0.0  # source-arm position prior (stops the solver parking a redundant arm)
        self.joint_angle_weight = 0.0  # track source anatomical joint angles, not just keypoint positions
        self.keypoint_track_weight = 0.0  # absolute position prior on every mapped keypoint
        self.ball_track: np.ndarray | None = None  # (T, 3) ball positions in the solve frame (scaled + shifted)
        self.ball_contacts: tuple[
            tuple[str, int, int, float], ...
        ] = ()  # tuples (toe_link_name, start, end, r0) in solve scale
        self.ball_tolerance = 0.005  # m, slack either side of r0
        self.joint_angle_targets: dict[str, np.ndarray] | None = None  # {joint name: (T,) target angle in rad}
        self.swing_ankle_weight = 0.0  # neutral-ankle prior while a foot is in free swing
        # Source foot heading (T, 2) [left, right], rad about +z: an ankle and a toe point leave the
        # sole's yaw to a 0.13 m lever, so the robot foot's own forward axis is steered to it.
        self.foot_yaw_seq: np.ndarray | None = None
        self.foot_yaw_weight = 0.0
        self.toe_kp_indices: list[int] | None = (
            None  # positions of the toe keypoints in the joint mapping (ground anchoring)
        )
        self.hip_kp_indices: list[int] | None = (
            None  # (left, right) hip keypoint positions in the mapping (lateral axis)
        )
        self.ankle_kp_indices: list[int] | None = None
        self.foot_min_sep = 0.0  # minimum lateral toe separation (m) the targets are widened to
        self.ankle_kp_cols: np.ndarray | None = None  # (left, right) ankle columns in the source joints
        self.ground_kp_offset = 0.0  # planted toe target height above the robot toe (m)
        self.limb_retarget = False  # rescale source keypoints to the robot's segment lengths
        self.toe_floor_clamp = True  # never command a toe target below the sole on flat ground
        self.solve_n_iter = 0  # SQP iterations per frame, 0 = the solver's default
        self.debug_terms = False  # log each objective term's value every debug_terms_every frames
        self.debug_terms_every = 25
        self._dump_targets: list | None = None  # per-frame solver targets, when dumping them
        self.self_collision_escape = 0.02  # m per SQP iteration a violated pair may separate
        self.self_collision_margin = 0.0  # soft repulsion starts inside this distance (m, 0 = off)
        self.self_collision_margin_weight = 0.0
        self.self_collision_weight = 500.0  # penalty per metre a pair stays closer than the tolerance
        self.ground_margin = 0.0  # soft cushion above the ground for non-foot bodies (m, 0 = off)
        self.body_contact_gain = 0.0  # temporal smoothing x (1 + gain * non-foot bodies on the ground)
        self.body_contact_root = 0.0  # root-orientation smoothing added per non-foot body on the ground
        self.ground_margin_weight = 200.0
        self.foot_stack_clearance = 0.0  # m of extra vertical gap a crossing foot keeps over the stance foot
        self.foot_stack_thickness = 0.035  # foot body origin to its top surface (m)
        self.foot_stack_half_width = 0.05  # footprint half extents (m) for the plan-overlap test
        self.foot_stack_half_length = 0.11
        self.foot_stack_weight = 100.0
        # Per-frame posture cost on the upper-arm twist rows: (T, 2) weights, used when the source elbow is
        # nearly straight and the swivel is undefined, so the twist does not wander into a branch.
        self.twist_prior_seq: np.ndarray | None = None
        self.twist_rows: list[int] | None = None
        # Arm-plane matching: (shoulder, elbow, wrist) keypoint-name triples whose plane normal is
        # steered to the source's, which fixes the elbow swivel branch without a joint target.
        self.arm_plane_triples: tuple[tuple[str, str, str], ...] = ()
        self.arm_plane_weight = 0.0
        # Tolerance for foot sticking constraints in x, y.
        self.foot_sticking_tolerance = foot_sticking_tolerance
        self.stick_tol_seq: np.ndarray | None = None  # optional (T, 2) per-frame [left, right] sticking band, metres
        self._init_foot_lock(foot_lock)
        self._self_collision_config = self_collision

        # Setup visualization if requested
        if self.visualize:
            self._setup_visualization()

        # Load Mujoco model
        if self.object_name == "ground":
            robot_xml_path = self.robot_model_path.replace(".urdf", ".xml")
        elif self.object_name == "multi_boxes" or getattr(self.task_constants, "SCENE_XML_FILE", ""):
            robot_xml_path = self.task_constants.SCENE_XML_FILE
        else:
            robot_xml_path = self.robot_model_path.replace(".urdf", "_w_" + self.object_name + ".xml")

        self.robot_model = mujoco.MjModel.from_xml_path(robot_xml_path)
        print("Loading robot model from: ", robot_xml_path)

        self.robot_data = mujoco.MjData(self.robot_model)
        self._init_self_collision(self._self_collision_config)

        if self.robot_data.qpos.shape[0] > 7 + self.task_constants.ROBOT_DOF:
            self.has_dynamic_object = True
        else:
            self.has_dynamic_object = False
        self.nq = self.robot_model.nq

        self.q_a_init_idx = q_a_init_idx
        self.q_a_indices = np.arange(7 + self.q_a_init_idx, 7 + self.task_constants.ROBOT_DOF)

        self.nq_a = len(self.q_a_indices)

        # Create complete limits with floating base (-inf, inf) and actuated joint limits
        n_floating_base = 7
        # by type, not by name: some models name their floating base
        hinges = np.flatnonzero(self.robot_model.jnt_type != mujoco.mjtJoint.mjJNT_FREE)
        if not np.array_equal(self.robot_model.jnt_qposadr[hinges], n_floating_base + np.arange(len(hinges))):
            raise ValueError("the robot's joints must directly follow its floating base in qpos")

        large_number = 1e6
        complete_lower_limits = np.concatenate(
            [-large_number * np.ones(n_floating_base), self.robot_model.jnt_range[hinges, 0]]
        )
        complete_upper_limits = np.concatenate(
            [large_number * np.ones(n_floating_base), self.robot_model.jnt_range[hinges, 1]]
        )

        self.q_a_lb = complete_lower_limits[self.q_a_indices]
        self.q_a_ub = complete_upper_limits[self.q_a_indices]

        self.q_a_lb[np.array(list(self.task_constants.MANUAL_LB.keys())).astype(int)] = list(
            self.task_constants.MANUAL_LB.values()
        )
        self.q_a_ub[np.array(list(self.task_constants.MANUAL_UB.keys())).astype(int)] = list(
            self.task_constants.MANUAL_UB.values()
        )

        # dqa rows that are actuated joints: qpos < 7 is the floating base (free translation + a
        # quaternion whose MANUAL_LB/UB box is +-1), which must never see the joint-limit barrier.
        self._actuated_rows = np.flatnonzero(self.q_a_indices >= 7)
        self._ankle_rows = {
            side: self._resolve_joint_rows(tuple(joints)) for side, joints in self.task_constants.ANKLE_JOINTS.items()
        }
        # Keypoint priors index the joint mapping, whose order and names vary by source format.
        match_names = list(self.laplacian_match_links.keys())
        self._pelvis_kp = match_names.index(root_keypoint(match_names))
        self._arm_kps = tuple(
            i for i, name in enumerate(match_names) if any(part in name.lower() for part in _ARM_KEYPOINT_PARTS)
        )

        # Prevent too much waist twist
        self.Q_diag = np.zeros(self.nq_a) * 1e-3
        self.Q_diag[np.array(list(self.task_constants.MANUAL_COST.keys())).astype(int)] = list(
            self.task_constants.MANUAL_COST.values()
        )

        self.w_nominal_tracking_init = w_nominal_tracking_init
        self.nominal_tracking_tau = nominal_tracking_tau
        self.track_nominal_indices = task_constants.NOMINAL_TRACKING_INDICES

    def _barrier_rows_and_margins(self) -> tuple[np.ndarray, np.ndarray]:
        """Select the actuated dqa rows that get a joint-limit barrier, with each one's margin.

        Returns:
            ``(rows, margins)``: the barrier rows (``joint_limit_barrier_joints`` when set, minus deliberate
            clamps) and each margin in rad, a fraction of the joint's range capped by the absolute margin.
        """
        rows = (
            self._actuated_rows
            if self.joint_limit_barrier_joints is None
            else self._resolve_joint_rows(tuple(self.joint_limit_barrier_joints))
        )
        rng = self.q_a_ub[rows] - self.q_a_lb[rows]
        keep = rng > self.joint_limit_barrier_min_range
        rows, rng = rows[keep], rng[keep]
        # relative margins, so a narrow joint such as ankle roll keeps most of its range
        margins = np.minimum(float(self.joint_limit_barrier_margin), self.joint_limit_barrier_margin_frac * rng)
        return rows, margins

    def _resolve_joint_rows(self, joint_names: tuple[str, ...]) -> np.ndarray:
        """Map joint names to their dqa rows (positions within ``q_a_indices``).

        Args:
            joint_names: Robot joint names; names the model lacks are skipped.

        Returns:
            The rows, in ``joint_names`` order.
        """
        rows = []
        for name in joint_names:
            try:
                joint = self.robot_model.joint(name)
            except KeyError:
                continue
            adr = self.robot_model.jnt_qposadr[joint.id]
            hit = np.flatnonzero(self.q_a_indices == adr)
            if hit.size:
                rows.append(int(hit[0]))
        return np.array(rows, dtype=int)

    def _init_foot_lock(self, foot_lock: FootLockConfig | None) -> None:
        """Initialize foot lock configuration and normalize window mappings."""
        self.foot_lock = foot_lock or FootLockConfig()
        self._foot_lock_windows: dict[str, tuple[tuple, ...]] = {"left": (), "right": ()}
        if self.foot_lock.windows is None:
            return
        for key, windows in self.foot_lock.windows.items():
            key_lower = key.lower()
            side = None
            if key_lower.startswith("l") or ("left" in key_lower):
                side = "left"
            elif key_lower.startswith("r") or ("right" in key_lower):
                side = "right"
            if side is None:
                continue
            # (start, end[, z_floor]) or (start, end, x, y, z[, yaw, pitch]), normalized to
            # (start, end, x|None, y|None, z|None, yaw|None, pitch|None)
            normalized_windows: list[tuple] = []
            for window in windows:
                if len(window) not in (2, 3, 5, 7):
                    raise ValueError(f"Invalid foot lock window for {key}: {window}")
                start, end = int(window[0]), int(window[1])
                if end < start:
                    raise ValueError(f"Invalid foot lock window with end < start for {key}: {window}")
                if len(window) == 7:
                    normalized_windows.append((start, end, *(float(v) for v in window[2:7])))
                elif len(window) == 5:
                    normalized_windows.append(
                        (start, end, float(window[2]), float(window[3]), float(window[4]), None, None)
                    )
                elif len(window) == 3:
                    normalized_windows.append((start, end, None, None, float(window[2]), None, None))
                else:
                    normalized_windows.append((start, end, None, None, None, None, None))
            self._foot_lock_windows[side] = tuple(normalized_windows)

    def _init_self_collision(self, self_collision: SelfCollisionConfig | None) -> None:
        """Initialize self-collision configuration and precompute geom pairs."""
        sc = self_collision or SelfCollisionConfig()
        self._self_collision_enabled = sc.enable and len(sc.pairs) > 0
        self._self_collision_tolerance = sc.tolerance
        self._self_collision_windows: list[tuple[int, int]] | None = sc.windows
        self._self_collision_geom_pairs: list[tuple[int, int]] = []

        self._sc_last_vis_frame = -1

        if not self._self_collision_enabled:
            return

        m = self.robot_model

        # Build body_name → [geom_ids] mapping (only geoms with collision enabled)
        body_to_geoms: dict[str, list[int]] = {}
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            body_id = m.geom_bodyid[g]
            body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            body_to_geoms.setdefault(body_name, []).append(g)

        # Build geom pairs from body name pairs
        for body_a, body_b in sc.pairs:
            geoms_a = body_to_geoms.get(body_a, [])
            geoms_b = body_to_geoms.get(body_b, [])
            if not geoms_a:
                print(f"[SelfCollision] Warning: no collision geoms found for body '{body_a}'")
            if not geoms_b:
                print(f"[SelfCollision] Warning: no collision geoms found for body '{body_b}'")
            for ga in geoms_a:
                for gb in geoms_b:
                    self._self_collision_geom_pairs.append((ga, gb))

        print(
            f"[SelfCollision] Initialized with {len(self._self_collision_geom_pairs)} geom pairs "
            f"from {len(sc.pairs)} body pairs, tolerance={sc.tolerance}m"
        )

    def _setup_visualization(self):
        """Setup Viser visualization components."""
        self.server = viser.ViserServer()

        # 1) Ensure a world frame exists (absolute path!)
        try:
            self.server.scene.add_frame("/world", show_axes=False)
        except Exception:
            print("Starting viser")

        # Create parent frames for robot and object
        self.robot_base = self.server.scene.add_frame("/world/robot", show_axes=False)

        print("robot_model_path: ", self.robot_model_path)

        # Load robot URDF
        self.robot_urdf = yourdfpy.URDF.load(
            self.robot_model_path,
            load_meshes=True,
            build_scene_graph=True,
        )

        print("Viser using robot URDF: ", self.robot_model_path)

        # Create ViserUrdf instance for robot, attaching it to the robot_base frame
        self.viser_robot = ViserUrdf(
            self.server,
            urdf_or_path=self.robot_urdf,
            root_node_name="/world/robot",  # This links to the robot_base frame we created
        )

        # Similarly for object
        if self.object_model_path:
            self.object_base = self.server.scene.add_frame("/world/object", show_axes=False)

            self.object_urdf = yourdfpy.URDF.load(
                self.object_model_path,
                load_meshes=True,
                build_scene_graph=True,
            )

            # Create ViserUrdf instance for object, attaching it to the object_base frame
            self.viser_object = ViserUrdf(
                self.server,
                urdf_or_path=self.object_urdf,
                root_node_name="/world/object",  # This links to the object_base frame we created
            )
            print("Viser using object URDF: ", self.object_model_path)

        else:
            self.viser_object = None

        # Check the number of actuated joints and their names
        robot_joint_limits = self.viser_robot.get_actuated_joint_limits()
        print("\nRobot joints:")
        print("Number of actuated joints:", len(robot_joint_limits))
        print("Joint names:", list(robot_joint_limits.keys()))

        # Initialize robot with this configuration
        robot_initial_config = np.zeros(len(robot_joint_limits))
        self.viser_robot.update_cfg(robot_initial_config)

        # Add grid
        self.server.scene.add_grid(
            "/world/grid",
            width=8,
            height=8,
            position=(0.0, 0.0, 0.0),
        )

    def draw_mesh_from_geom(self, model, data, geom_id, geom_name, name="/mesh", color=(50, 150, 255), opacity=0.5):
        """
        Draw a single MuJoCo mesh geom (already baked to world coords) in viser.
        color is [0, 255] RGB ints; opacity is [0,1].
        """
        if not hasattr(self, "server"):
            return
        V, F = _world_mesh_from_geom(model, data, geom_id, geom_name)
        self.server.scene.add_mesh_simple(
            name,
            vertices=V.astype(np.float32),
            faces=F.astype(np.int32),
            position=(0.0, 0.0, 0.0),  # already world-frame
            color=tuple(int(c) for c in color),
            opacity=float(opacity),
        )

    def draw_mesh_pair_with_contact(
        self,
        model,
        data,
        geom_id1,
        geom_id2,
        geom1_name,
        geom2_name,
        fromto=None,
        group_name="pair",
        color1=(50, 150, 255),
        color2=(255, 120, 60),
        opacity=0.45,
        show_segment=True,
    ):
        """
        Draw two meshes and (optionally) a contact/query segment.
        Uses the existing self.draw_keypoints(...) to visualize points.
        """
        # Note: sometime geom does not have mesh, mesh_id will be -1
        if int(model.geom_dataid[geom_id1]) == -1 or int(model.geom_dataid[geom_id2]) == -1:
            return

        base = f"/{group_name}"
        # meshes
        self.draw_mesh_from_geom(model, data, geom_id1, geom1_name, name=f"{base}/mesh1", color=color1, opacity=opacity)
        self.draw_mesh_from_geom(model, data, geom_id2, geom2_name, name=f"{base}/mesh2", color=color2, opacity=opacity)

        # contact points (q: green, c: red) via your draw_keypoints
        if fromto is not None:
            q = np.asarray(fromto[:3], dtype=float)
            c = np.asarray(fromto[3:], dtype=float)

            # your existing helper (rgba expects floats 0..1)
            self.draw_keypoints(q, name=f"{group_name}_q", rgba=(0.0, 1.0, 0.0, 1.0))
            self.draw_keypoints(c, name=f"{group_name}_c", rgba=(1.0, 0.0, 0.0, 1.0))

    def _apply_limb_retarget(self, human_joint_motions):
        """Shape the source targets for the robot: limb rescale, ground offset, foot widening, toe clamp.

        Args:
            human_joint_motions: ``(T, J, 3)`` source joints.

        Returns:
            ``(T, J, 3)`` joints lowered by ``ground_kp_offset``, with the mapped keypoints rescaled to the
            robot's segment lengths when ``limb_retarget`` is set.
        """
        offset = float(getattr(self, "ground_kp_offset", 0.0))  # planted toe target height above the robot toe
        if not getattr(self, "limb_retarget", False):
            return human_joint_motions - np.array([0.0, 0.0, offset])
        import mujoco as mj

        from holosoma_retargeting.src.limb_retarget import rescale_to_robot_limbs, robot_segment_lengths

        if getattr(self, "_limb_cache", None) is None:
            parent, length, rigid = robot_segment_lengths(
                self.robot_model, self.robot_data, self.laplacian_match_links, mj
            )
            self._limb_cache = (parent, length, rigid)
            span = ", ".join(
                f"{k}:{v:.3f}{'' if rigid.get(k) else '(cap)'}" for k, v in sorted(length.items()) if v > 0
            )
            print(f"[limb-retarget] robot segments: {span}", flush=True)
        parent, length, rigid = self._limb_cache
        names = list(self.laplacian_match_links.keys())
        out = human_joint_motions.copy()
        kp = out[:, self.smplh_mapped_joint_indices]
        toe_names = [names[i] for i in (self.toe_kp_indices or ())]
        new_kp = rescale_to_robot_limbs(kp, names, parent, length, rigid, horizontal=toe_names)
        # The rescale grows from the root and would lift the feet, so keep the lower toe's height (less the
        # toe offset), one toe per frame so the body cannot hop when the lowest point switches feet.
        if self.toe_kp_indices:
            toes = np.asarray(self.toe_kp_indices)
            lo = toes[np.argmin(kp[:, toes, 2], axis=1)]
            rows = np.arange(len(kp))
            dz = kp[rows, lo, 2] - offset - new_kp[rows, lo, 2]
        else:
            dz = kp[:, :, 2].min(axis=1) - offset - new_kp[:, :, 2].min(axis=1)
        out += dz[:, None, None] * np.array([0.0, 0.0, 1.0])
        out[:, self.smplh_mapped_joint_indices] = new_kp + (out[:, self.smplh_mapped_joint_indices] - kp)
        # Human feet pass closer than the robot's feet are wide, so widen each foot's targets laterally by
        # half the shortfall rather than leave self-collision to resolve it at contact.
        min_sep = float(getattr(self, "foot_min_sep", 0.0))
        if (
            min_sep > 0
            and self.toe_kp_indices
            and len(self.toe_kp_indices) == 2
            and getattr(self, "hip_kp_indices", None)
        ):
            mapped = np.asarray(self.smplh_mapped_joint_indices)
            hl, hr = (mapped[i] for i in self.hip_kp_indices)
            lat = out[:, hl, :2] - out[:, hr, :2]  # left-pointing lateral axis
            lat /= np.linalg.norm(lat, axis=1, keepdims=True) + 1e-9
            tl, tr = (mapped[i] for i in self.toe_kp_indices)
            sep = ((out[:, tl, :2] - out[:, tr, :2]) * lat).sum(1)  # left toe minus right toe, along lateral
            shortfall = np.clip(min_sep - sep, 0.0, None)  # >0 when the feet are closer than allowed
            shift = (0.5 * shortfall)[:, None] * lat
            cols_l = [tl] + ([mapped[self.ankle_kp_indices[0]]] if getattr(self, "ankle_kp_indices", None) else [])
            cols_r = [tr] + ([mapped[self.ankle_kp_indices[1]]] if getattr(self, "ankle_kp_indices", None) else [])
            for c in cols_l:
                out[:, c, :2] += shift
            for c in cols_r:
                out[:, c, :2] -= shift
        # On flat ground a toe target below the sole is source noise that non-penetration refuses anyway,
        # and asking for it drags the body down at foot strike.
        if (
            self.toe_kp_indices
            and self.object_name == "ground"
            and offset != 0.0
            and getattr(self, "toe_floor_clamp", True)
        ):
            toe_cols = np.asarray(self.smplh_mapped_joint_indices)[np.asarray(self.toe_kp_indices)]
            lift = np.maximum(0.005 - out[:, toe_cols, 2], 0.0)  # (T, 2)
            out[:, toe_cols, 2] += lift
            # lift the ankle with its toe, or the foot target pitches toe-up whenever the toe is clamped
            ankle_cols = getattr(self, "ankle_kp_cols", None)
            if ankle_cols is not None:
                out[:, ankle_cols, 2] += lift
        return out

    def retarget_motion(
        self,
        human_joint_motions,
        object_poses,
        object_poses_augmented,
        object_points_local_demo,
        object_points_local,
        foot_sticking_sequences,
        q_a_init=None,
        q_nominal_list=None,
        original=True,
        dest_res_path=None,
    ):
        """
        The main function to retarget an entire motion sequence frame by frame.

        Args:
            human_joint_motions (np.ndarray): (num_frames, num_joints, 3) array.
            object_poses (np.ndarray): (num_frames, 7) array of demo object poses (quat, trans).
            object_poses_augmented (np.ndarray): (num_frames, 7) array of augmented object poses (quat, trans).
            object_points_local_demo (np.ndarray | list[np.ndarray]): Demo object points in local frame.
                Single array for static points, or list of num_frames arrays for per-frame points.
            object_points_local (np.ndarray | list[np.ndarray]): Current object points in local frame.
                Single array for static points, or list of num_frames arrays for per-frame points.
            foot_sticking_sequences (list): List of foot sticking sequences for each frame.
            q_a_init (np.ndarray, optional): Initial robot configuration.
            q_a_nominal (np.ndarray, optional): Nominal robot configuration.

        Returns:
            tuple: (retargeted_motions, obj_pts_demo_list, obj_pts_list, tetrahedra)
        """
        human_joint_motions = self._apply_limb_retarget(human_joint_motions)
        self._warn_inert_terms()
        self._check_velocity_map()

        num_frames = human_joint_motions.shape[0]
        if isinstance(object_points_local_demo, list):
            assert len(object_points_local_demo) == num_frames, (
                f"object_points_local_demo length {len(object_points_local_demo)} != num_frames {num_frames}"
            )
        if isinstance(object_points_local, list):
            assert len(object_points_local) == num_frames, (
                f"object_points_local length {len(object_points_local)} != num_frames {num_frames}"
            )
        if q_nominal_list is not None:
            q_locked_list = q_nominal_list
        else:
            q_locked_list = np.zeros((num_frames, self.nq))
            q_locked_list[0, self.q_a_indices] = q_a_init

        # Only a dynamic object owns the last 7 qpos slots. On a ground scene they are the right leg, which
        # an identity object pose would seed at Right_Hip_Yaw's stop.
        if self.has_dynamic_object:
            q_locked_list[:, -7:] = object_poses_augmented
        q = np.copy(q_locked_list[0])
        retargeted_motions = [q]

        tetrahedra = []
        obj_pts_demo_list = []  # scaled object pts
        obj_pts_list = []  # original size object pts

        if self.box_grip_palm_weight > 0 and self.box_grip_gain is not None:
            self._held_faces = self._choose_held_faces(human_joint_motions, object_poses, num_frames)

        print(f"\nStarting motion retargeting for {num_frames} frames...")

        with tqdm(range(num_frames)) as pbar:
            for i in pbar:
                # Get object poses and transform points
                object_quat_demo = object_poses[i, 3:]
                object_trans_demo = object_poses[i, :3]

                # Get human joint positions and create interaction mesh in object frame
                human_mapped_joints = human_joint_motions[i, self.smplh_mapped_joint_indices]
                if getattr(self, "_dump_targets", None) is not None:
                    self._dump_targets.append(np.asarray(human_mapped_joints, dtype=np.float32).copy())

                if self.object_name == "ground":
                    human_mapped_joints_in_object = human_mapped_joints
                else:
                    human_mapped_joints_in_object = transform_points_world_to_local(
                        object_quat_demo, object_trans_demo, human_mapped_joints
                    )

                # Per-frame or static object points
                obj_pts_demo_i = (
                    object_points_local_demo[i]
                    if isinstance(object_points_local_demo, list)
                    else object_points_local_demo
                )
                obj_pts_i = object_points_local[i] if isinstance(object_points_local, list) else object_points_local

                source_vertices, source_tetrahedra = create_interaction_mesh(
                    np.vstack([human_mapped_joints_in_object, obj_pts_demo_i])
                )
                tetrahedra.append(source_tetrahedra)

                if self.debug:
                    # Only for visualization
                    object_quat = object_poses_augmented[i, 3:]
                    object_trans = object_poses_augmented[i, :3]
                    obj_pts_demo = transform_points_local_to_world(object_quat_demo, object_trans_demo, obj_pts_demo_i)
                    obj_pts = transform_points_local_to_world(object_quat, object_trans, obj_pts_i)

                    obj_pts_demo_list.append(obj_pts_demo)
                    obj_pts_list.append(obj_pts)
                    human_kpts_handle_list = self.draw_keypoints(human_mapped_joints, name="human_kpts")  # 15 X 3
                    obj_kpts_demo_handle_list = self.draw_keypoints(
                        obj_pts_demo, name="object_demo_kpts", rgba=(1, 0, 0, 1)
                    )  # 100 X 3
                    obj_kpts_handle_list = self.draw_keypoints(
                        obj_pts, name="object_kpts", rgba=(0, 1, 1, 1)
                    )  # 100 X 3

                # Create adjacency list and calculate target Laplacian coordinates
                adj_list = get_adjacency_list(source_tetrahedra, len(source_vertices))
                target_laplacian = calculate_laplacian_coordinates(source_vertices, adj_list)

                # Run optimization
                if original:
                    w_nominal_tracking = self.w_nominal_tracking_init
                else:
                    w_nominal_tracking = self.w_nominal_tracking_init * np.exp(-i / self.nominal_tracking_tau)

                q, cost = self.iterate(
                    q_locked=q_locked_list[i],
                    q_n=q,
                    q_t_last=retargeted_motions[-1],
                    target_laplacian=target_laplacian,
                    adj_list=adj_list,
                    obj_pts_local=obj_pts_i,
                    foot_sticking=foot_sticking_sequences[i],
                    w_nominal_tracking=w_nominal_tracking,
                    q_a_nominal=(q_nominal_list[i, self.q_a_indices] if q_nominal_list is not None else None),
                    init_t=i == 0,
                    n_iter=50 if i == 0 else 10,
                    frame_idx=i,
                    # the first entry is the initial guess, not a frame: the step from it is no velocity
                    q_t_last2=retargeted_motions[-2] if len(retargeted_motions) >= 3 else None,
                    human_src_pts=human_mapped_joints_in_object,
                )
                # frame 0 solves without the terms that need a previous frame or a hold: repeat it with them on until
                # it stands still, or the next frames spend their steps catching up
                for _ in range(self.settle_rounds if i == 0 else 0):
                    before = q
                    q, cost = self.iterate(
                        q_locked=q_locked_list[i],
                        q_n=q,
                        q_t_last=before,
                        target_laplacian=target_laplacian,
                        adj_list=adj_list,
                        obj_pts_local=obj_pts_i,
                        foot_sticking=foot_sticking_sequences[i],
                        w_nominal_tracking=w_nominal_tracking,
                        q_a_nominal=(q_nominal_list[i, self.q_a_indices] if q_nominal_list is not None else None),
                        init_t=False,
                        n_iter=10,
                        frame_idx=i,
                        q_t_last2=None,
                        human_src_pts=human_mapped_joints_in_object,
                    )
                    if np.abs(q - before).max() < SETTLED_STEP:
                        break
                if self.debug:
                    robot_link_positions = self._get_robot_link_positions(
                        q, self.laplacian_match_links.values()
                    )  # 15 X 3
                    robot_kpts_handle_list = self.draw_keypoints(
                        robot_link_positions, name="robot_kpts", rgba=(0, 1, 0, 1)
                    )

                retargeted_motions.append(q)
                if self.visualize and self.debug:
                    self.draw_q(q)

                pbar.set_postfix(cost=cost)

        # Remove previous debug visualization
        if self.debug:
            for handle in human_kpts_handle_list:
                handle.remove()
            human_kpts_handle_list.clear()

            for handle in obj_kpts_demo_handle_list:
                handle.remove()
            obj_kpts_demo_handle_list.clear()

            for handle in obj_kpts_handle_list:
                handle.remove()
            obj_kpts_handle_list.clear()

            for handle in robot_kpts_handle_list:
                handle.remove()
            robot_kpts_handle_list.clear()

        # Save results, with the ball centres the clearance term solved against for downstream contact checks
        extras = {} if self.ball_seq is None else {"ball": np.asarray(self.ball_seq, dtype=np.float32)}
        np.savez(
            dest_res_path,
            qpos=np.array(retargeted_motions)[1:],
            human_joints=human_joint_motions,
            fps=30,
            cost=cost,
            solver_versions=np.array(" ".join(f"{p}=={version(p)}" for p in SOLVER_PACKAGES)),
            **extras,
        )
        print("Saving results to path:", dest_res_path)

        if self.visualize:
            robot_dof = len(self.viser_robot.get_actuated_joint_limits())

            create_motion_control_sliders(
                server=self.server,
                viser_robot=self.viser_robot,
                robot_base_frame=self.robot_base,
                motion_sequence=np.asarray(retargeted_motions)[1:],
                robot_dof=robot_dof,
                viser_object=self.viser_object,
                object_base_frame=getattr(self, "object_base", None) if self.viser_object else None,
                contains_object_in_qpos=bool(self.viser_object) and bool(self.has_dynamic_object),
                initial_fps=30,
                initial_interp_mult=2,
                loop=False,
            )

            # 4) optional: visibility toggle
            with self.server.gui.add_folder("Visibility"):
                show_meshes_cb = self.server.gui.add_checkbox("Show meshes", self.viser_robot.show_visual)

                @show_meshes_cb.on_update
                def _(_):
                    self.viser_robot.show_visual = show_meshes_cb.value
                    if self.viser_object is not None:
                        self.viser_object.show_visual = show_meshes_cb.value

        return (
            np.array(retargeted_motions)[1:],
            obj_pts_demo_list,
            obj_pts_list,
            tetrahedra,
        )

    def solve_single_iteration(
        self,
        q_locked: np.ndarray,
        q_a_n_last: np.ndarray,
        q_t_last: np.ndarray,
        target_laplacian: np.ndarray,
        adj_list: list[list[int]],
        obj_pts_local: np.ndarray,
        foot_sticking: tuple[bool, bool],
        w_nominal_tracking: float = 0.0,
        q_a_nominal: np.ndarray | None = None,
        verbose=False,
        init_t=False,
        frame_idx: int = 0,
        q_t_last2: np.ndarray | None = None,
        human_src_pts: np.ndarray | None = None,
    ):
        """The main function to solve a single iteration of the DiffIK problem.
        Args:
            q_locked: the locked robot and object configuration.
            q_a_n_last: the last optimized robot configuration at current time step.
            q_t_last: the robot and object configuration at the last time step.
            foot_sticking: a sequence of booleans indicating whether the foot [left, right] is sticking to the ground.
            smpl_joints: the (possibly scaled) SMPL joint positions to match for IK.
            q_ref: the reference robot configuration.
            smpl_joints_original: the original SMPL joint positions (used for contact matching).
            obj_original: the original object pose (used for contact matching).
            init_t: the current time step is the first time step.
            frame_idx: frame index used by explicit foot lock window constraints.
            human_src_pts: (15, 3) scaled source keypoints for this frame, in the same (object) frame as
                ``p_OC_dict``, i.e. what the Laplacian target was built from.
        """
        assert len(q_a_n_last) == self.nq_a

        # Lock the object pose and set the current robot slice to last accepted solution
        q = np.copy(q_locked)
        q[self.q_a_indices] = q_a_n_last

        # Compute Laplacian pieces
        J_OC_dict, p_OC_dict, _ = self._calc_manipulator_jacobians(
            q, links=self.laplacian_match_links, obj_frame=(self.object_name != "ground")
        )
        robot_link_keys = list(self.laplacian_match_links.keys())
        V_r = len(robot_link_keys)
        V_o = len(obj_pts_local)
        V = V_r + V_o

        # Stack Jacobians for robot points
        J_V = np.zeros((3 * V, self.nq_a))
        for i, key in enumerate(robot_link_keys):
            J_V[3 * i : 3 * (i + 1), :] = J_OC_dict[key]

        robot_pts_local = np.array([p_OC_dict[k] for k in robot_link_keys])
        vertices = np.vstack([robot_pts_local, obj_pts_local])  # (V x 3)

        use_lap = float(np.max(np.atleast_1d(self.laplacian_weights))) > 0.0

        # Decision variables
        dqa = cp.Variable(len(self.q_a_indices), name="dqa")

        # Constraints list
        constraints = []
        guard_constraints = []

        if use_lap:
            L = calculate_laplacian_matrix(vertices, adj_list)  # (V x V), EXPECT SPARSE OR SMALL
            if not sp.issparse(L):
                L = sp.csr_matrix(L)

            Kron = sp.kron(L, sp.eye(3, format="csr"), format="csr")
            J_L = Kron @ J_V

            lap0 = L @ vertices
            lap0_vec = lap0.reshape(-1)  # (3V,)
            target_lap_vec = target_laplacian.reshape(-1)  # (3V,)

            w_v = (self.laplacian_weights * np.ones(V)).astype(float)  # (V,)
            sqrt_w3 = np.sqrt(np.repeat(w_v, 3))

            lap_var = cp.Variable(3 * V, name="laplacian")

            # Linear equality
            constraints += [cp.Constant(J_L[:, self.q_a_indices]) @ dqa - lap_var == -lap0_vec]

        # Foot constraints (sticking + foot lock window Z pinning)
        apply_foot_sticking = (self.q_a_init_idx < 12) and self.activate_foot_sticking
        apply_foot_lock = (self.q_a_init_idx < 12) and self.foot_lock.enable
        foot_anchor_terms: list = []
        foot_orient_terms = []
        if apply_foot_sticking or apply_foot_lock:
            J_WF_dict, p_WF_dict, _ = self._calc_manipulator_jacobians(q, links=self.foot_links, obj_frame=False)

            # Hard per-frame Cartesian toe-step cap, so constraint releases and mesh pulls cannot teleport
            # a foot regardless of contact detection.
            if self.teleport_guard and not init_t:
                _, p_last_all, _ = self._calc_manipulator_jacobians(q_t_last, links=self.foot_links, obj_frame=False)
                for key, J_WF in J_WF_dict.items():
                    if self.foot_lock.lock_links_substr and self.foot_lock.lock_links_substr not in key:
                        continue
                    step_max = self._foot_step_cap(frame_idx, key) - 0.005  # in-QP slightly under backtrack
                    already = p_WF_dict[key] - p_last_all[key]  # displacement accrued at linearization pt
                    Jc = J_WF[:3, self.q_a_indices]
                    for axis in range(3):
                        guard_constraints += [
                            Jc[axis] @ dqa >= -step_max - already[axis],
                            Jc[axis] @ dqa <= step_max - already[axis],
                        ]
                    constraints += guard_constraints[-6:]

            # Foot sticking: constrain XY to stay near previous frame position
            if apply_foot_sticking:
                _, p_WF_t_last_dict, _ = self._calc_manipulator_jacobians(
                    q_t_last, links=self.foot_links, obj_frame=False
                )
                left_key = right_key = None
                for key in foot_sticking:
                    if key.lower().startswith("l"):
                        left_key = key
                    elif key.lower().startswith("r"):
                        right_key = key
                if left_key is None or right_key is None:
                    raise ValueError("foot_sticking must include one left* and one right* key")

                for key, J_WF in J_WF_dict.items():
                    anchor_active = self.foot_lock.enable and self._foot_lock_anchor(key, frame_idx) is not None
                    apply_left = ("left" in key) and foot_sticking[left_key] and not anchor_active
                    apply_right = ("right" in key) and foot_sticking[right_key] and not anchor_active
                    if apply_left or apply_right:
                        # let the stance foot move as far as the source foot moved this frame, since a fixed
                        # 1 mm band stops a settling foot dead and releases it with a jump
                        tol = self.foot_sticking_tolerance
                        if self.stick_tol_seq is not None:
                            tol = float(
                                self.stick_tol_seq[min(frame_idx, len(self.stick_tol_seq) - 1), 0 if apply_left else 1]
                            )
                        p_lb = p_WF_t_last_dict[key] - p_WF_dict[key] - tol
                        p_ub = p_lb + 2 * tol  # symmetric window

                        Jxy = J_WF[:2, self.q_a_indices]  # (2 x nq_act)
                        constraints += [
                            Jxy @ dqa >= p_lb[:2],
                            Jxy @ dqa <= p_ub[:2],
                        ]

            # Foot lock windows: pin Z to floor within configured frame ranges
            if apply_foot_lock:
                foot_anchor_terms = []
                for key, J_WF in J_WF_dict.items():
                    if self.foot_lock.lock_links_substr and self.foot_lock.lock_links_substr not in key:
                        continue
                    anchor = self._foot_lock_anchor(key, frame_idx)
                    if anchor is None:
                        # pull the last swing frames toward the upcoming anchor so the foot arrives settled
                        a_ramp, approach = self._foot_approach_anchor(key, frame_idx)
                        if approach is not None and not init_t:
                            p_now = p_WF_dict[key]
                            for axis, a_val in enumerate(approach):
                                delta = float(np.clip(a_val - p_now[axis], -0.04, 0.04))
                                Ja = J_WF[axis, self.q_a_indices]
                                foot_anchor_terms.append(a_ramp * cp.square(Ja @ dqa - delta))
                        continue

                    # soft pull to the source plant (<= 4 cm/frame/axis): a hard band turns infeasible when
                    # the path to the anchor grazes terrain, while a cost lets non-penetration steer around it
                    p_now = p_WF_dict[key]
                    for axis, a_val in enumerate(anchor):
                        if a_val is None:
                            continue
                        delta = float(np.clip(a_val - p_now[axis], -0.04, 0.04))
                        Ja = J_WF[axis, self.q_a_indices]
                        foot_anchor_terms.append(cp.square(Ja @ dqa - delta))

            # damp the foot's rotation from the previous frame (not the iterate) as a stance window binds
            if apply_foot_lock and self.foot_orient_weight > 0 and not init_t:
                for side in ("left", "right"):
                    w_damp = self._foot_orient_damp(side, frame_idx)
                    bid = self._body_id(self.task_constants.FOOT_LINKS[side])
                    if w_damp <= 0 or bid < 0:
                        continue
                    R_last = self._body_rot(q_t_last, bid)
                    R_now = self._body_rot(q, bid)  # also restores FK(q) for the Jacobian below
                    Jr = self._calc_rot_jacobian(bid)[:, self.q_a_indices]
                    accrued = Rotation.from_matrix(R_now @ R_last.T).as_rotvec()
                    foot_orient_terms.append(w_damp * cp.sum_squares(Jr @ dqa + accrued))

        # Stance floor: a foot the source plants rests flat on the floor, every sole sphere down. Hand and object
        # targets a shorter robot cannot reach otherwise lift the whole body, since no other term fixes its height.
        stance_slacks = []
        if self.stance_floor_weight > 0 and self.stance_floor_seq is not None and not init_t:
            t = min(max(frame_idx, 0), len(self.stance_floor_seq) - 1)
            for k, side in enumerate(("left", "right")):
                if not self.stance_floor_seq[t, k]:
                    continue
                self._body_rot(q, self._sole_body_ids(side)[0])  # restores FK(q)
                for b in self._sole_body_ids(side):
                    clearance = float(self.robot_data.xpos[b][2]) - self._body_sphere_radius(b)
                    if clearance <= self.penetration_tolerance:
                        continue
                    Jz = self._calc_pos_jacobian(b)[2, self.q_a_indices]
                    sl = cp.Variable(nonneg=True)
                    stance_slacks.append(sl)
                    # capped descent with a slack: the toe-step guard or the trust region may forbid the full step
                    constraints += [Jz @ dqa <= -min(clearance, self.stance_floor_rate) + sl]

        # Balance: with both source feet planted the robot stands on them, so its centre of mass stays over the
        # hull of its sole spheres; single support is left free, as in walking.
        balance_slack = None
        if self.balance_weight > 0 and self.stance_floor_seq is not None and not init_t:
            t = min(max(frame_idx, 0), len(self.stance_floor_seq) - 1)
            if bool(self.stance_floor_seq[t].all()):
                root = int(self.robot_model.jnt_bodyid[0])
                self._body_rot(q, root)  # restores FK(q)
                soles = np.array(
                    [self.robot_data.xpos[b][:2] for side in ("left", "right") for b in self._sole_body_ids(side)]
                )
                com = self.robot_data.subtree_com[root][:2].copy()
                Jc = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
                mujoco.mj_jacSubtreeCom(self.robot_model, self.robot_data, Jc, root)
                Jc = (Jc @ self._build_transform_qdot_to_qvel_fast())[:2, self.q_a_indices]
                balance_slack = cp.Variable(nonneg=True)
                for a, b, c in ConvexHull(soles).equations:  # a x + b y + c <= 0 inside the hull
                    normal = np.array([a, b])
                    outside = float(normal @ com + c) + self.balance_margin
                    constraints += [normal @ Jc @ dqa <= -outside + balance_slack]

        # Non-penetration constraints with a capped per-iteration escape, because a source can start inside
        # geometry and full escape in one linearized step is infeasible.
        Js, phis = self._update_jacobians_and_phis_from_q(q)
        ground_soft = []
        # bodies other than the feet touching the ground: a body lying on the floor is held by many
        # contacts against targets it cannot reach, and the root rocks as the active set switches
        n_body_ground = sum(
            1
            for key, phi in phis.items()
            if phi < 0.01
            and any("ground" in self._geom_names[g] for g in key)
            and not any(self._is_foot_geom(g) for g in key)
        )
        contact_gain = 1.0 + self.body_contact_gain * n_body_ground
        obj_slacks = []
        for key, phi in phis.items():
            Ja_n_full = Js[key]
            Ja_n = Ja_n_full[self.q_a_indices]
            tol = self.penetration_tolerance
            if self.box_grip_penetration > 0 and self._is_hand_object_pair(key):
                tol += self.box_grip_penetration
            on_object = any(self.object_name in self._geom_names[g] for g in key)
            if on_object:
                tol -= self.object_clearance
            rhs = min(-phi - tol, 0.02)
            if self.object_slack_weight > 0 and on_object:
                sl = cp.Variable(nonneg=True)
                obj_slacks.append(sl)
                constraints += [Ja_n @ dqa >= rhs - sl]
            else:
                constraints += [Ja_n @ dqa >= rhs]
            # cushion: a body lying on the ground otherwise rides the hard boundary while the targets
            # pull it into the floor, and rocks as the active contact set switches
            if self.ground_margin > 0:
                names = (self._geom_names[key[0]], self._geom_names[key[1]])
                if any("ground" in n for n in names) and not any(self._is_foot_geom(g) for g in key):
                    ground_soft.append(cp.square(cp.pos(self.ground_margin - (phi + Ja_n @ dqa))))

        # Self-collision: phi + J @ dqa >= tol, with an exact-penalty slack because a pair can start
        # overlapping while foot sticking or the trust region forbids the separating step.
        Js_sc, phis_sc = self._compute_self_collision_constraints(frame_idx)
        sc_slacks, sc_soft = [], []
        for key, phi in phis_sc.items():
            Ja_n_full = Js_sc[key]
            Ja_n = Ja_n_full[self.q_a_indices]
            rhs = min(self._self_collision_tolerance - phi, self.self_collision_escape)
            sl = cp.Variable(nonneg=True)
            sc_slacks.append(sl)
            constraints += [Ja_n @ dqa >= rhs - sl]
            # smooth repulsion inside `margin`: the pair is pushed apart as it approaches, so the
            # separation is anticipated over frames rather than paid at contact
            if self.self_collision_margin > 0:
                sc_soft.append(cp.square(cp.pos(self.self_collision_margin - (phi + Ja_n @ dqa))))

        # Joint limits constraints (actuated)
        if self.activate_joint_limits:
            constraints += [
                dqa >= (self.q_a_lb - q_a_n_last),
                dqa <= (self.q_a_ub - q_a_n_last),
            ]

        # Step size constraints (Lorentz cone)
        constraints += [cp.SOC(self.step_size, dqa)]

        # Objective
        obj_terms = []
        term_labels = []

        def _add_term(label, expr):
            obj_terms.append(expr)
            term_labels.append(label)

        if use_lap:
            _add_term("laplacian", cp.sum_squares(cp.multiply(sqrt_w3, lap_var - target_lap_vec)))

        if sc_slacks:
            _add_term("self_collision_slack", self.self_collision_weight * cp.sum(cp.hstack(sc_slacks)))
        if obj_slacks:
            _add_term("object_slack", self.object_slack_weight * cp.sum(cp.hstack(obj_slacks)))
        if stance_slacks:
            _add_term("stance_floor", self.stance_floor_weight * cp.sum(cp.hstack(stance_slacks)))
        if balance_slack is not None:
            _add_term("balance", self.balance_weight * balance_slack)
        if sc_soft:
            _add_term("self_collision_margin", self.self_collision_margin_weight * cp.sum(cp.hstack(sc_soft)))
        if ground_soft:
            _add_term("ground_margin", self.ground_margin_weight * cp.sum(cp.hstack(ground_soft)))

        # Foot stacking: feet overlapping in plan keep a vertical gap that ramps with the overlap, so the
        # crossing foot descends as it slides off instead of dropping when contact releases.
        if self.foot_stack_clearance > 0 and not init_t:
            ids = [
                mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, self.task_constants.FOOT_LINKS[s])
                for s in ("left", "right")
            ]
            if min(ids) >= 0:
                self.robot_data.qpos[:] = q
                mujoco.mj_forward(self.robot_model, self.robot_data)
                pl, pr = (self.robot_data.xpos[b].copy() for b in ids)
                hi, lo_ = (0, 1) if pl[2] >= pr[2] else (1, 0)
                # overlap in the lower foot's own frame: side-by-side feet (lateral offset beyond the
                # foot's half-width) do not overlap however close their centres are
                R_lo = self.robot_data.xmat[ids[lo_]].reshape(3, 3)
                rel = R_lo.T @ ((pl if hi == 0 else pr) - (pr if hi == 0 else pl))
                lat = float(np.clip((self.foot_stack_half_width + 0.02 - abs(rel[1])) / 0.02, 0.0, 1.0))
                lon = float(np.clip((self.foot_stack_half_length + 0.03 - abs(rel[0])) / 0.03, 0.0, 1.0))
                overlap = lat * lon
                if overlap > 0.0:
                    J_hi = self._calc_pos_jacobian(ids[hi])[:, self.q_a_indices]
                    J_lo = self._calc_pos_jacobian(ids[lo_])[:, self.q_a_indices]
                    dz_now = float((pl if hi == 0 else pr)[2] - (pr if hi == 0 else pl)[2])
                    need = self.foot_stack_thickness + overlap * self.foot_stack_clearance
                    _add_term(
                        "foot_stack",
                        self.foot_stack_weight * cp.square(cp.pos(need - (dz_now + (J_hi[2] - J_lo[2]) @ dqa))),
                    )

        # foot anchor pull (see foot-lock block): heavily weighted so stance feet land and stay planted
        if apply_foot_lock and foot_anchor_terms:
            _add_term("foot_anchor", 200.0 * cp.sum(cp.hstack(foot_anchor_terms)))

        # stance foot-orientation engagement (see foot-lock block): ramped, slew-limited, soft
        if foot_orient_terms:
            _add_term("foot_orient", self.foot_orient_weight * cp.sum(cp.hstack(foot_orient_terms)))

        # nominal tracking for selected indices
        if (w_nominal_tracking > 0) and (q_a_nominal is not None):
            idx = np.array(self.track_nominal_indices, dtype=int)
            if idx.size > 0:
                z = dqa[idx] - (q_a_nominal[idx] - q_a_n_last[idx])
                _add_term("nominal", w_nominal_tracking * cp.sum_squares(z))

        # Q_diag cost
        Qd = np.asarray(self.Q_diag, dtype=float).reshape(-1)
        _add_term("posture_Qd", cp.sum_squares(cp.multiply(np.sqrt(Qd), dqa + q_a_n_last)))
        if self.twist_prior_seq is not None and self.twist_rows is not None:
            _t = min(frame_idx, len(self.twist_prior_seq) - 1)
            for k, row in enumerate(self.twist_rows):
                w_t = float(self.twist_prior_seq[_t, k])
                if w_t > 0:
                    _add_term("twist_prior", w_t * cp.square(dqa[row] + q_a_n_last[row]))

        # Acceleration damping: penalize deviation from the constant-velocity extrapolation. Unlike the
        # velocity term it costs nothing on smooth motion, so it suppresses 2-frame QP-tie flips only.
        if np.any(self.accel_damp_weight) and (q_t_last2 is not None) and not init_t:
            dqa_cv = 2 * q_t_last[self.q_a_indices] - q_t_last2[self.q_a_indices] - q_a_n_last
            w_ad = contact_gain * np.broadcast_to(np.asarray(self.accel_damp_weight, dtype=float), (self.nq_a,))
            _add_term("accel_damp", cp.sum_squares(cp.multiply(np.sqrt(w_ad), dqa - dqa_cv)))

        # Smoothness cost. Frame 0 has no previous frame -- q_t_last is the initial guess (a T-pose),
        # and pulling toward it makes the first solved frame a swing away from it.
        dqa_smooth = q_t_last[self.q_a_indices] - q_a_n_last
        # additive root-orientation damping per body-ground contact: the lying-body rock is in the
        # root, and a route without absolute position terms cannot afford to slow every joint
        root_extra = self.body_contact_root * n_body_ground
        if root_extra > 0 and not init_t and self.q_a_init_idx == -7:
            _add_term("root_contact_damp", root_extra * cp.sum_squares(dqa[3:7] - dqa_smooth[3:7]))
        if init_t:
            pass
        elif np.isscalar(self.smooth_weight):
            _add_term("smooth_scalar", contact_gain * self.smooth_weight * cp.sum_squares(dqa - dqa_smooth))
        else:
            Wsmooth = contact_gain * np.asarray(self.smooth_weight, dtype=float)
            if Wsmooth.ndim == 1:
                _add_term("smooth_vec", cp.sum_squares(cp.multiply(np.sqrt(Wsmooth), dqa - dqa_smooth)))
            else:
                # if a full matrix was supplied, fall back to quad_form
                _add_term("smooth_quad", cp.quad_form(dqa - dqa_smooth, Wsmooth))

        # Joint speed: a term that switches on can move a joint its whole way in one frame. Soft, so always feasible.
        if self.joint_speed_weight > 0 and not init_t:
            step = dqa[self.joint_speed_rows] - dqa_smooth[self.joint_speed_rows]
            excess = cp.pos(cp.abs(step) - self.joint_speed_steps)
            _add_term("joint_speed", self.joint_speed_weight * cp.sum_squares(excess))

        # Joint-limit barrier: the hard box admits solutions pinned at a stop, with no control headroom
        # left. The one-sided hinge is zero outside `margin` of a stop, so the range interior is undistorted.
        if self.joint_limit_barrier_weight > 0 and self.joint_limit_barrier_margin > 0:
            rows, m = self._barrier_rows_and_margins()
            if rows.size:
                q_new = dqa[rows] + q_a_n_last[rows]
                over = cp.pos(q_new - (self.q_a_ub[rows] - m))
                under = cp.pos((self.q_a_lb[rows] + m) - q_new)
                _add_term(
                    "joint_limit_barrier",
                    self.joint_limit_barrier_weight * (cp.sum_squares(over) + cp.sum_squares(under)),
                )

        # Sole orientation: the mapped ankle and toe leave the sole's pitch and roll free, so rotate the sole
        # toward the source plane, with the residual projected off the normal to leave foot yaw free.
        if self.sole_normal_weight > 0 and self.sole_normal_seq is not None and not init_t:
            t = min(max(frame_idx, 0), len(self.sole_normal_seq) - 1)
            for k, side in enumerate(("left", "right")):
                bid = mujoco.mj_name2id(
                    self.robot_model, mujoco.mjtObj.mjOBJ_BODY, self.task_constants.FOOT_LINKS[side]
                )
                if bid < 0:
                    continue
                normal_now = self._body_rot(q, bid)[:, 2]  # sole plane normal is the foot body's local +z
                target = np.asarray(self.sole_normal_seq[t, k], dtype=np.float64)
                axis = np.cross(normal_now, target)
                sin_a = float(np.linalg.norm(axis))
                if sin_a < 1e-8:
                    continue
                error = axis / sin_a * float(np.arctan2(sin_a, float(np.dot(normal_now, target))))
                keep_tilt = np.eye(3) - np.outer(normal_now, normal_now)
                Jr = self._calc_rot_jacobian(bid)[:, self.q_a_indices]
                _add_term("sole_normal", self.sole_normal_weight * cp.sum_squares(keep_tilt @ (Jr @ dqa - error)))

                # pull a planted source sole's robot sole down too, since flattening a toe-down sole lifts it
                if self.sole_height_weight > 0 and self.sole_height_seq is not None:
                    target_height = float(self.sole_height_seq[t, k])
                    if target_height < self.sole_planted_height:
                        sole_now = min(self.robot_data.xpos[b][2] for b in self._sole_body_ids(side))
                        Jp = self._calc_pos_jacobian(bid)[:, self.q_a_indices]
                        # one-sided, so it only pushes down onto the floor that non-penetration holds
                        _add_term(
                            "foot_approach",
                            self.sole_height_weight * cp.square(cp.pos(Jp[2] @ dqa + (sole_now - target_height))),
                        )

        # foot heading: steer the foot body's forward axis (toward its toe sphere) to the source ankle->toe
        # heading, yaw only so it never fights the sole-normal term
        if self.foot_yaw_weight > 0 and self.foot_yaw_seq is not None and not init_t:
            t = min(max(frame_idx, 0), len(self.foot_yaw_seq) - 1)
            for k, side in enumerate(("left", "right")):
                bid = self._body_id(self.task_constants.FOOT_LINKS[side])
                toe = self._body_id(self.task_constants.SOLE_LINKS[side][-1])
                if bid < 0 or toe < 0:
                    continue
                self._body_rot(q, bid)  # restores FK(q) for the Jacobian
                fwd = self.robot_data.xpos[toe] - self.robot_data.xpos[bid]
                err = float(self.foot_yaw_seq[t, k]) - float(np.arctan2(fwd[1], fwd[0]))
                err = float(np.arctan2(np.sin(err), np.cos(err)))
                Jr = self._calc_rot_jacobian(bid)[:, self.q_a_indices]
                _add_term("foot_yaw", self.foot_yaw_weight * cp.square(Jr[2] @ dqa - err))

        # Arm plane: the upper-arm twist is unobserved by positions, so match the shoulder-elbow-wrist plane
        # normal to the source's (relative shape only, no joint target).
        if self.arm_plane_weight > 0 and human_src_pts is not None and self.arm_plane_triples:
            for triple in self.arm_plane_triples:
                if not all(n in J_OC_dict for n in triple):
                    continue
                s_, e_, w_ = (p_OC_dict[n] for n in triple)
                Js_, Je_, Jw_ = (J_OC_dict[n] for n in triple)
                u, vv = e_ - s_, w_ - e_
                n_now = np.cross(u, vv)
                mag = float(np.linalg.norm(n_now))
                if mag < 1e-4:
                    continue
                i_s, i_e, i_w = (robot_link_keys.index(n) for n in triple)
                u_s, v_s = human_src_pts[i_e] - human_src_pts[i_s], human_src_pts[i_w] - human_src_pts[i_e]
                n_src = np.cross(u_s, v_s)
                sin_bend = float(np.linalg.norm(n_src) / (np.linalg.norm(u_s) * np.linalg.norm(v_s) + 1e-9))
                # the plane is undefined for a straight arm, so fade the term in between 15 and 35 deg of bend
                gate = float(
                    np.clip(
                        (sin_bend - np.sin(np.radians(15))) / (np.sin(np.radians(35)) - np.sin(np.radians(15))),
                        0.0,
                        1.0,
                    )
                )
                if gate <= 0.0:
                    continue
                n_tgt = n_src / np.linalg.norm(n_src) * mag  # same bend magnitude, source direction

                # d(u x v) = [u]x dv - [v]x du, with du = Je - Js, dv = Jw - Je (dqa)
                def skew(a):
                    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

                dn = skew(u) @ (Jw_ - Je_) - skew(vv) @ (Je_ - Js_)
                # normalize by segment lengths, not |n|, which nears zero at small bends and blows up the curvature
                scale = float(np.linalg.norm(u) * np.linalg.norm(vv) + 1e-9)
                _add_term(
                    "arm_plane", gate * self.arm_plane_weight * cp.sum_squares((dn @ dqa + (n_now - n_tgt)) / scale)
                )

        # Ball clearance: each foot keeps the human's own clearance from the unscaled ball, one-sided because
        # the ball track is registered to the mocap only to within a few cm.
        if self.ball_weight > 0 and self.ball_seq is not None and not init_t:
            t = min(max(frame_idx, 0), len(self.ball_seq) - 1)
            centre = np.asarray(self.ball_seq[t], dtype=np.float64)
            sides = ("left", "right") if np.isfinite(centre).all() else ()
            for k, side in enumerate(sides):
                bid = mujoco.mj_name2id(
                    self.robot_model, mujoco.mjtObj.mjOBJ_BODY, self.task_constants.FOOT_LINKS[side]
                )
                if bid < 0:
                    continue
                rot = self._body_rot(q, bid)
                origin = self.robot_data.xpos[bid].astype(np.float64)
                assert self.ball_foot_points is not None, "ball_seq is set without ball_foot_points"
                points = origin + self.ball_foot_points[side] @ rot.T
                offset = points - centre
                dist = np.maximum(np.linalg.norm(offset, axis=1), 1e-9)
                keep_out = self.ball_radius + (
                    0.0 if self.ball_clearance_seq is None else float(self.ball_clearance_seq[t, k])
                )
                deepest = np.argsort(dist)[:BALL_CONTACT_POINTS]
                deepest = deepest[dist[deepest] < keep_out]
                if not deepest.size:
                    continue
                Jp = self._calc_pos_jacobian(bid)[:, self.q_a_indices]
                Jr = self._calc_rot_jacobian(bid)[:, self.q_a_indices]
                rows = np.stack(
                    [offset[i] / dist[i] @ self._point_jacobian(Jp, Jr, points[i] - origin) for i in deepest]
                )
                _add_term(
                    "ball_clearance",
                    self.ball_weight * cp.sum_squares(cp.pos(-(rows @ dqa + (dist[deepest] - keep_out)))),
                )

        # Palm on the ground: source data without finger joints leaves the hand's roll free, so a robot hand meets the
        # floor on its fingertips or edge. Turn the palm normal down, fading in as the source hand nears the floor.
        if self.palm_ground_weight > 0 and human_src_pts is not None and self.object_name == "ground" and not init_t:
            low, high = self.palm_ground_height
            for key, body in self.palm_ground_hands:
                if key not in robot_link_keys:
                    continue
                gain = float(np.clip((high - human_src_pts[robot_link_keys.index(key)][2]) / (high - low), 0.0, 1.0))
                if gain <= 0:
                    continue
                bid = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, body)
                normal_now = self._body_rot(q, bid) @ np.array([0.0, 0.0, -1.0])
                if self.palm_ground_press_weight > 0 and gain >= 1.0:
                    # a palm turned flat lifts the hand off the floor unless the arm lowers it back down; only
                    # once the source hand is fully down, so the robot hand does not land early
                    drop = self.palm_ground_lift - float(self.robot_data.xpos[bid][2])
                    Jz = self._calc_pos_jacobian(bid)[2, self.q_a_indices]
                    _add_term("palm_press", gain * self.palm_ground_press_weight * cp.square(Jz @ dqa - drop))
                target = np.array([0.0, 0.0, -1.0])
                turn = np.cross(normal_now, target)
                sin_a = float(np.linalg.norm(turn))
                if sin_a < 1e-8:
                    continue
                error = turn / sin_a * float(np.arctan2(sin_a, float(np.dot(normal_now, target))))
                keep_tilt = np.eye(3) - np.outer(normal_now, normal_now)
                Jr = self._calc_rot_jacobian(bid)[:, self.q_a_indices]
                _add_term(
                    "palm_ground", gain * self.palm_ground_weight * cp.sum_squares(keep_tilt @ (Jr @ dqa - error))
                )

        # Box grip: the source's hands float off or sink into its box, so a palm only touching the face exerts no
        # squeeze. While a source hand touches a face, hold the palm a set depth inside that face, along its normal.
        if self.box_grip_weight > 0 and human_src_pts is not None and self.object_name != "ground" and not init_t:
            center, half = self._object_box()
            keys = [hand for hand in self.box_grip_keys if hand in J_OC_dict]
            src = {hand: human_src_pts[robot_link_keys.index(hand)] - center for hand in keys}
            touching = {hand: self._box_surface_distance(src[hand], half) <= self.box_grip_contact for hand in keys}
            faces = {}
            grip_gain = 1.0
            if self.box_grip_mode == "sides":
                held = self.box_grip_held is not None and bool(
                    self.box_grip_held[min(frame_idx, len(self.box_grip_held) - 1)]
                )
                if self.box_grip_eased and self.box_grip_gain is not None:
                    grip_gain = float(self.box_grip_gain[min(frame_idx, len(self.box_grip_gain) - 1)])
                    gripping = grip_gain > self.box_grip_gain_min
                else:
                    gripping = all(touching.values()) or held
                if len(keys) == 2 and gripping:
                    # the horizontal axis the hands straddle; the left hand takes the face on its own side
                    axis, sign = self._straddled_faces(src[keys[0]] - src[keys[1]], frame_idx)
                    faces = {keys[0]: (axis, sign), keys[1]: (axis, -sign)}
            else:
                for hand in keys:
                    if touching[hand]:
                        axis = int(np.argmax(np.abs(src[hand]) / half))
                        faces[hand] = (axis, 1.0 if src[hand][axis] >= 0 else -1.0)
            for hand, (axis, sign) in faces.items():
                along = sign * (J_OC_dict[hand][axis] @ dqa + p_OC_dict[hand][axis] - center[axis])
                error = along - (half[axis] - self.box_grip_depth)
                _add_term("box_grip", grip_gain * self.box_grip_weight * cp.square(error))
            # Flat palms: a wrist is free to turn about the palm point, so an edge or the back of the hand can meet the
            # box. Rotate the palm normal onto the held face's inward normal, leaving the spin about it free.
            if self.box_grip_palm_weight > 0 and self.box_grip_gain is not None and len(keys) == 2:
                gain = float(self.box_grip_gain[min(frame_idx, len(self.box_grip_gain) - 1)])
                if gain > self.box_grip_gain_min:
                    axis, sign = self._straddled_faces(src[keys[0]] - src[keys[1]], frame_idx)
                    w, x, y, z = q[-4:]
                    side_axis = Rotation.from_quat([x, y, z, w]).as_matrix()[:, axis] * sign
                    # palms at different heights would tip the box as they squeeze: keep each near its face's middle
                    in_face = [i for i in range(3) if i != axis]
                    for hand, hand_sign in zip(keys, (sign, -sign)):
                        # only once it is beside its face: pulled from in front of the box, it would stick there
                        if hand_sign * (p_OC_dict[hand][axis] - center[axis]) < half[axis]:
                            continue
                        off = J_OC_dict[hand][in_face] @ dqa + p_OC_dict[hand][in_face] - center[in_face]
                        excess = cp.pos(cp.abs(off) - self.box_grip_center_band * half[in_face])
                        _add_term("box_grip_center", gain * self.hug_center_weight * cp.sum_squares(excess))
                    for hand, target in ((keys[0], -side_axis), (keys[1], side_axis)):
                        bid = mujoco.mj_name2id(
                            self.robot_model, mujoco.mjtObj.mjOBJ_BODY, self.laplacian_match_links[hand]
                        )
                        normal_now = self._body_rot(q, bid) @ np.asarray(self.box_grip_palm_normal)
                        turn = np.cross(normal_now, target)
                        sin_a = float(np.linalg.norm(turn))
                        if sin_a < 1e-8:
                            continue
                        error = turn / sin_a * float(np.arctan2(sin_a, float(np.dot(normal_now, target))))
                        keep_tilt = np.eye(3) - np.outer(normal_now, normal_now)
                        Jr = self._calc_rot_jacobian(bid)[:, self.q_a_indices]
                        _add_term(
                            "box_grip_palm",
                            gain * self.box_grip_palm_weight * cp.sum_squares(keep_tilt @ (Jr @ dqa - error)),
                        )
            # Hug: a robot without wrists holds a box by a fixed closure of the shoulder roll and the elbows, loaded
            # in every joint. With the closure held, the palms reach the faces only by the trunk, legs and shoulder
            # pitch moving, so the robot bends to the box rather than stretching its arms to it.
            hug_gain = 0.0
            if self.hug_arm_weight > 0 and len(keys) == 2 and self.hug_gain is not None:
                hug_gain = float(self.hug_gain[min(frame_idx, len(self.hug_gain) - 1)])
            if hug_gain > self.box_grip_gain_min:
                roll = float(np.interp(2.0 * half[2], self.hug_roll[::2], self.hug_roll[1::2]))
                targets = {
                    "Left_Shoulder_Roll": -roll,
                    "Right_Shoulder_Roll": roll,
                    "Left_Elbow_Pitch": self.hug_elbow[0],
                    "Right_Elbow_Pitch": self.hug_elbow[0],
                    "Left_Elbow_Yaw": -self.hug_elbow[1],
                    "Right_Elbow_Yaw": self.hug_elbow[1],
                }
                hug_terms = []
                for jname, value in targets.items():
                    rows = self._resolve_joint_rows((jname,))
                    if len(rows):
                        hug_terms.append(cp.square(dqa[rows[0]] + q_a_n_last[rows[0]] - value))
                if hug_terms:
                    _add_term("hug_arms", hug_gain * self.hug_arm_weight * cp.sum(cp.hstack(hug_terms)))
                # the closed arms keep the palms a box width apart wherever they are: center them on the box
                left, right = keys
                middle = 0.5 * ((J_OC_dict[left] + J_OC_dict[right]) @ dqa + p_OC_dict[left] + p_OC_dict[right])
                _add_term("hug_center", hug_gain * self.hug_center_weight * cp.sum_squares(middle - center))

        # Pelvis prior: the Laplacian objective leaves the absolute root pose in its null space, so the solver
        # could lean the pelvis back and cancel it with waist pitch. Anchoring the pelvis removes that freedom.
        if self.pelvis_track_weight > 0 and human_src_pts is not None:
            k = robot_link_keys[self._pelvis_kp]
            _add_term(
                "pelvis_track",
                self.pelvis_track_weight
                * cp.sum_squares(J_OC_dict[k] @ dqa - (human_src_pts[self._pelvis_kp] - p_OC_dict[k])),
            )

        # Joint-angle tracking: position matching distorts joint angles when the proportions differ, and the
        # 1-DOF hinges have an unambiguous source angle to track.
        if self.joint_angle_weight > 0 and self.joint_angle_targets:
            ja_terms = []
            for jname, track in self.joint_angle_targets.items():
                rows = self._resolve_joint_rows((jname,))
                if len(rows) == 0:
                    continue
                _t = min(frame_idx, len(track) - 1)
                ja_terms.append(cp.square(dqa[rows[0]] + q_a_n_last[rows[0]] - float(track[_t])))
            if ja_terms:
                _add_term("joint_angle", self.joint_angle_weight * cp.sum(cp.hstack(ja_terms)))

        # Ball-contact radius: during a detected contact the toe is held at its entry distance r0 from the
        # ball centre, radially only so the foot can roll around the ball surface.
        if self.ball_track is not None and not init_t:
            _bt = min(frame_idx, len(self.ball_track) - 1)
            _finite = bool(np.isfinite(self.ball_track[_bt]).all())  # NaN centre = track dropout
            for _link, _s0, _e0, _r0 in self.ball_contacts if _finite else ():
                if not (_s0 <= frame_idx < _e0) or _link not in J_OC_dict:
                    continue
                _u = p_OC_dict[_link] - self.ball_track[_bt]
                _nu = float(np.linalg.norm(_u))
                if _nu < 1e-6:
                    continue
                _u = _u / _nu
                _radial = _u @ (p_OC_dict[_link] + J_OC_dict[_link] @ dqa - self.ball_track[_bt])
                # exact-penalty slack: hard whenever reachable, never infeasible on entry frames where
                # the toe starts outside r0 +- tol (one linearized step may not close the gap)
                _sl = cp.Variable(nonneg=True)
                constraints += [
                    _radial <= _r0 + self.ball_tolerance + _sl,
                    _radial >= _r0 - self.ball_tolerance - _sl,
                ]
                _add_term("ball_contact_slack", 500.0 * _sl)

        # Keypoint tracking: the mesh term matches relative shape only, so without an absolute prior the
        # hips, knees, ankles and feet settle away from their targets.
        if self.keypoint_track_weight > 0 and human_src_pts is not None:
            kp_terms = [
                cp.sum_squares(J_OC_dict[robot_link_keys[i]] @ dqa - (human_src_pts[i] - p_OC_dict[robot_link_keys[i]]))
                for i in range(len(robot_link_keys))
            ]
            _add_term("keypoint_track", self.keypoint_track_weight * cp.sum(cp.hstack(kp_terms)))

        # Arm prior: arms rarely carry contact, so the mesh leaves them under-determined and the solver
        # parks them wherever the null space lands.
        if self.arm_reg_weight > 0 and human_src_pts is not None:
            arm_terms = [
                cp.sum_squares(J_OC_dict[robot_link_keys[i]] @ dqa - (human_src_pts[i] - p_OC_dict[robot_link_keys[i]]))
                for i in self._arm_kps
            ]
            _add_term("arm_reg", self.arm_reg_weight * cp.sum(cp.hstack(arm_terms)))

        # Neutral-ankle prior: ankle pitch/roll drift onto their stops in free swing. It is off through the
        # approach ramp and engagement window, so it never fights the attitude the foot settles into.
        if self.swing_ankle_weight > 0 and apply_foot_lock and not init_t:
            for side in ("left", "right"):
                key = self.task_constants.FOOT_LINKS[side]
                free_swing = (
                    self._is_foot_locked_in_window(key, frame_idx) is None
                    and self._foot_orient_damp(side, frame_idx) <= 0.0
                    and self._foot_approach_anchor(key, frame_idx)[1] is None
                )
                rows_a = self._ankle_rows[side]
                if free_swing and rows_a.size:
                    _add_term("swing_ankle", self.swing_ankle_weight * cp.sum_squares(dqa[rows_a] + q_a_n_last[rows_a]))

        problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)

        # -------- Solve with Clarabel --------
        solver_kwargs = {"verbose": verbose}
        problem.solve(solver=cp.CLARABEL, **solver_kwargs)
        if (problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)) and init_t:
            constraints = [c for c in constraints if not isinstance(c, cp.constraints.second_order.SOC)]
            problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)
            problem.solve(solver=cp.CLARABEL, **solver_kwargs)

        # a foot still deep in the floor after the init frame must escape faster than the guard allows, so
        # drop the guard for this iteration rather than abort
        if (problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)) and guard_constraints:
            guard_ids = {id(c) for c in guard_constraints}
            problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), [c for c in constraints if id(c) not in guard_ids])
            problem.solve(solver=cp.CLARABEL, **solver_kwargs)
            if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                print(f"[teleport-guard] frame {frame_idx}: infeasible with the foot step cap, solved without it")

        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            # report which hard constraints are already violated at dqa = 0
            print(f"[infeasible-debug] frame {frame_idx}: step_size={self.step_size}")
            for key, phi in phis.items():
                if phi < 0.05:
                    print(f"  pen pair {self._geom_names[key[0]]} vs {self._geom_names[key[1]]}: phi={phi:.4f}")
            if self.activate_joint_limits:
                lb_gap = (self.q_a_lb - q_a_n_last).max()
                ub_gap = (q_a_n_last - self.q_a_ub).max()
                print(f"  joint-limit worst gaps: lb {lb_gap:.4f}, ub {ub_gap:.4f} (>0 == already out of limits)")
            raise RuntimeError(f"CVXPY solve failed: {problem.status}")

        dqa_star = dqa.value
        cost = problem.value
        if getattr(self, "debug_terms", False) and frame_idx % int(getattr(self, "debug_terms_every", 25)) == 0:
            vals = [(lab, float(t.value)) for lab, t in zip(term_labels, obj_terms)]
            tot = sum(v for _, v in vals) or 1.0
            top = sorted(vals, key=lambda kv: -kv[1])
            print(
                f"[terms] frame {frame_idx} total={tot:.3f}: "
                + "  ".join(f"{k}={v:.3f}({100 * v / tot:.0f}%)" for k, v in top if v > 1e-4),
                flush=True,
            )

        q_star = np.copy(q)
        q_star[self.q_a_indices] = dqa_star + q_a_n_last
        q_star[3:7] /= np.linalg.norm(q_star[3:7]) + 1e-12

        return q_star, cost

    def _foot_orient_damp(self, side: str, frame_idx: int) -> float:
        """Foot angular-rate damping weight while a stance window engages.

        Args:
            side: ``left`` or ``right``.
            frame_idx: Solver frame.

        Returns:
            Weight in [0, 1]: ramping in over the 3 swing frames before a window, 1 for its first 4 frames,
            fading to 0 by frame 9, and 0 elsewhere.
        """
        for w in self._foot_lock_windows.get(side, ()):
            start, end = w[0], w[1]
            if start - 3 <= frame_idx < start:
                return 0.5 * (1 - np.cos(np.pi * (frame_idx - start + 4) / 3))  # 0.25 / 0.75 / 1.0 into t0
            if start <= frame_idx <= min(end, start + 9):
                k = frame_idx - start
                return 1.0 if k <= 3 else 0.5 * (1 + np.cos(np.pi * (k - 3) / 6))
        return 0.0

    def _foot_approach_anchor(self, foot_link_key: str, frame_idx: int) -> tuple[float, tuple | None]:
        """Approach weight and anchor for the last 4 swing frames before a stance window.

        Args:
            foot_link_key: Foot link name, whose ``left``/``right`` substring picks the side.
            frame_idx: Solver frame.

        Returns:
            ``(weight, anchor xyz)``, the weight a cosine ramp reaching 1 the frame before contact, or
            ``(0.0, None)`` outside an approach.
        """
        key_lower = foot_link_key.lower()
        side = "left" if "left" in key_lower else ("right" if "right" in key_lower else None)
        if side is None:
            return 0.0, None
        for w in self._foot_lock_windows.get(side, ()):
            start = w[0]
            if start - 4 <= frame_idx < start and w[2] is not None:
                p = (frame_idx - (start - 5)) / 4.0  # reaches full anchor weight the frame before contact
                return 0.5 * (1 - np.cos(np.pi * p)), (w[2], w[3], w[4])
        return 0.0, None

    def _body_rot(self, q: np.ndarray, body_id: int) -> np.ndarray:
        """World rotation of a body at configuration ``q``, leaving ``robot_data`` at q's FK.

        Args:
            q: Full robot configuration.
            body_id: Mujoco body id.

        Returns:
            Rotation matrix, shape (3, 3).
        """
        self.robot_data.qpos[:] = q
        mujoco.mj_forward(self.robot_model, self.robot_data)
        return self.robot_data.xmat[body_id].reshape(3, 3).copy()

    def _body_sphere_radius(self, body_id: int) -> float:
        """Radius of a body's collision sphere.

        Args:
            body_id: MuJoCo body id.

        Returns:
            The largest sphere radius among the body's colliding geoms, or 0 without one.
        """
        m = self.robot_model
        radii = [
            float(m.geom_size[g][0])
            for g in range(m.ngeom)
            if m.geom_bodyid[g] == body_id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g]
        ]
        return max(radii, default=0.0)

    def _sole_body_ids(self, side: str) -> list[int]:
        """Body ids of one foot's sole spheres, resolved on first use.

        Args:
            side: ``left`` or ``right``.

        Returns:
            Body ids in ``SOLE_LINKS`` order.
        """
        if side not in self._sole_body_id_cache:
            self._sole_body_id_cache[side] = [
                mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, name)
                for name in self.task_constants.SOLE_LINKS[side]
            ]
        return self._sole_body_id_cache[side]

    def _body_id(self, name: str) -> int:
        """Look up a body id by name.

        Args:
            name: Body name.

        Returns:
            The body id, or -1 when the robot has no such body.
        """
        return mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, name)

    def _check_velocity_map(self) -> None:
        """Raise if a hinge or slide joint has no entry in the qdot -> qvel map, which would freeze it."""
        m = self.robot_model
        movable = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        rows = self._build_transform_qdot_to_qvel_fast()
        frozen = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            for j in range(m.njnt)
            if int(m.jnt_type[j]) in movable and not rows[m.jnt_dofadr[j]].any()
        ]
        if frozen:
            raise RuntimeError(f"qdot -> qvel map leaves {len(frozen)} joints frozen, e.g. {frozen[:3]}")

    def _warn_inert_terms(self) -> None:
        """Log each positive-weight term whose bodies, keypoints or joints this robot and source lack."""
        links = self.task_constants.SOLE_LINKS
        feet_missing = any(self._body_id(n) < 0 for n in self.task_constants.FOOT_LINKS.values())
        soles_missing = any(self._body_id(n) < 0 for side in links.values() for n in side)
        unresolved_hinges = [n for n in (self.joint_angle_targets or {}) if not len(self._resolve_joint_rows((n,)))]
        inert = {
            "foot_yaw": self.foot_yaw_weight > 0 and (feet_missing or soles_missing),
            "foot_orient": self.foot_orient_weight > 0 and feet_missing,
            "sole_normal": self.sole_normal_weight > 0 and (feet_missing or soles_missing),
            "sole_height": self.sole_height_weight > 0 and (feet_missing or soles_missing),
            "arm_reg": self.arm_reg_weight > 0 and not self._arm_kps,
            "swing_ankle": self.swing_ankle_weight > 0 and any(not len(r) for r in self._ankle_rows.values()),
            "joint_angle": self.joint_angle_weight > 0 and bool(unresolved_hinges),
        }
        for term, is_inert in inert.items():
            if is_inert:
                logger.warning("%s has a positive weight but resolves to nothing on this robot and source", term)

    def _is_foot_geom(self, geom_id: int) -> bool:
        """Check whether a geom belongs to a foot body or one of its sole spheres.

        Args:
            geom_id: Mujoco geom id.

        Returns:
            True for a foot geom.
        """
        if self._foot_geoms is None:
            links = self.task_constants.SOLE_LINKS
            names = {*self.task_constants.FOOT_LINKS.values(), *(n for side in links.values() for n in side)}
            bodies = [b for b in (self._body_id(n) for n in names) if b >= 0]
            self._foot_geoms = frozenset(np.flatnonzero(np.isin(self.robot_model.geom_bodyid, bodies)).tolist())
        return geom_id in self._foot_geoms

    def _is_hand_object_pair(self, key: tuple[int, int]) -> bool:
        """Whether a contact pair is a hand geom against the manipulated object."""
        if self._hand_object_bodies is None:
            m = self.robot_model
            hands = frozenset(
                b for b in range(m.nbody) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")
            )
            obj = int(m.geom_bodyid[self._object_geom()])
            self._hand_object_bodies = (hands, obj)
        hands, obj = self._hand_object_bodies
        bodies = {int(self.robot_model.geom_bodyid[g]) for g in key}
        return obj in bodies and bool(bodies & hands)

    @staticmethod
    def _box_surface_distance(point: np.ndarray, half: np.ndarray) -> float:
        """Signed distance from a box-centered point to the surface of a box with these half extents (inside < 0)."""
        excess = np.abs(point) - half
        return float(np.linalg.norm(np.maximum(excess, 0.0)) + min(excess.max(), 0.0))

    def _object_geom(self) -> int:
        """The manipulated object's geom: the one referencing its mesh, or its box stand-in (same name)."""
        m = self.robot_model
        mesh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, f"{self.object_name}_mesh")
        by_mesh = [g for g in range(m.ngeom) if mesh >= 0 and m.geom_dataid[g] == mesh]
        return by_mesh[0] if by_mesh else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, self.object_name)

    def _choose_held_faces(self, human_joints: np.ndarray, object_poses: np.ndarray, num_frames: int) -> np.ndarray:
        """Per frame, the horizontal box axis the source hands straddle and the left hand's side, fixed within a hold.

        Args:
            human_joints: Source keypoints, ``(T, J, 3)``.
            object_poses: Source object poses (translation, quaternion), ``(T, 7)``.
            num_frames: Frames to solve.
        """
        names = list(self.laplacian_match_links)
        hands = [self.smplh_mapped_joint_indices[names.index(key)] for key in self.box_grip_keys]
        gaps = np.zeros((num_frames, 3))
        for t in range(num_frames):
            left, right = transform_points_world_to_local(
                object_poses[t, 3:], object_poses[t, :3], human_joints[t, hands]
            )
            gaps[t] = left - right
        gain = np.asarray(self.box_grip_gain)
        num_frames = min(num_frames, len(gain))
        faces = np.zeros((num_frames, 2))
        edges = np.flatnonzero(np.diff(np.r_[0, (gain[:num_frames] > self.box_grip_gain_min).astype(int), 0])).reshape(
            -1, 2
        )
        for start, end in edges:
            mean = (gaps[start:end] * gain[start:end, None]).sum(axis=0)
            axis = int(np.argmax(np.abs(mean[:2])))
            faces[start:end] = axis, 1.0 if mean[axis] >= 0 else -1.0
        return faces

    def _straddled_faces(self, gap: np.ndarray, frame_idx: int) -> tuple[int, float]:
        """The horizontal axis the hands straddle and the left hand's side: the hold's choice, else this frame's."""
        if self._held_faces is not None and self._held_faces[min(frame_idx, len(self._held_faces) - 1), 1] != 0:
            axis, sign = self._held_faces[min(frame_idx, len(self._held_faces) - 1)]
            return int(axis), float(sign)
        axis = int(np.argmax(np.abs(gap[:2])))
        return axis, 1.0 if gap[axis] >= 0 else -1.0

    def _object_box(self) -> tuple[np.ndarray, np.ndarray]:
        """Center and half extents of the object's mesh in its body frame, as the (possibly scaled) model has it."""
        if self._box_local is None:
            geom = self._object_geom()
            if self.robot_model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                self._box_local = (self.robot_model.geom_pos[geom].copy(), self.robot_model.geom_size[geom].copy())
                return self._box_local
            mesh = self.robot_model.mesh(f"{self.object_name}_mesh")
            verts = self.robot_model.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]].astype(np.float64)
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, self.robot_model.geom_quat[geom])
            pts = verts @ rot.reshape(3, 3).T + self.robot_model.geom_pos[geom]
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            self._box_local = (0.5 * (lo + hi), 0.5 * (hi - lo))
        return self._box_local

    @staticmethod
    def _point_jacobian(jac_pos: np.ndarray, jac_rot: np.ndarray, arm: np.ndarray) -> np.ndarray:
        """Jacobian of a point rigidly offset from a body origin: v_p = v_body + w x arm.

        Args:
            jac_pos: Positional Jacobian of the body origin, shape (3, n).
            jac_rot: Rotational Jacobian of the body, shape (3, n).
            arm: World-frame offset from the body origin to the point, shape (3,).

        Returns:
            Positional Jacobian of the point, shape (3, n).
        """
        skew = np.array([[0.0, -arm[2], arm[1]], [arm[2], 0.0, -arm[0]], [-arm[1], arm[0], 0.0]])
        return jac_pos - skew @ jac_rot

    def _calc_pos_jacobian(self, body_id: int) -> np.ndarray:
        """Positional Jacobian of a body origin at the current ``robot_data`` FK state.

        Args:
            body_id: Mujoco body id.

        Returns:
            ``Jp`` of shape (3, nq), with ``v_world = Jp @ qdot``.
        """
        Jp = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        Jr = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        p = self.robot_data.xpos[body_id].astype(np.float64).reshape(3, 1)
        mujoco.mj_jac(self.robot_model, self.robot_data, Jp, Jr, p, int(body_id))
        return Jp @ self._build_transform_qdot_to_qvel_fast()

    def _calc_rot_jacobian(self, body_id: int) -> np.ndarray:
        """Rotational Jacobian of a body at the current ``robot_data`` FK state.

        Args:
            body_id: Mujoco body id.

        Returns:
            ``Jr`` of shape (3, nq), with ``w_world = Jr @ qdot``.
        """
        Jp = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        Jr = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        p = self.robot_data.xpos[body_id].astype(np.float64).reshape(3, 1)
        mujoco.mj_jac(self.robot_model, self.robot_data, Jp, Jr, p, int(body_id))
        return Jr @ self._build_transform_qdot_to_qvel_fast()

    def _foot_step_cap(self, frame_idx: int, foot_link_key: str) -> float:
        """Toe step cap for one foot at one frame.

        Args:
            frame_idx: Solver frame.
            foot_link_key: Foot link name, whose ``right`` substring picks the side.

        Returns:
            The per-clip ``foot_step_max_seq`` entry, or 0.075 m (about a natural swing peak) without one.
        """
        if self.foot_step_max_seq is None:
            return 0.075
        k = 1 if "right" in foot_link_key.lower() else 0
        t = min(max(frame_idx, 0), len(self.foot_step_max_seq) - 1)
        return float(self.foot_step_max_seq[t, k])

    def _is_foot_locked_in_window(self, foot_link_key: str, frame_idx: int) -> float | None:
        """Return z_floor if foot is locked at this frame, else None."""
        anchor = self._foot_lock_anchor(foot_link_key, frame_idx)
        return None if anchor is None else anchor[2]

    def _foot_lock_anchor(self, foot_link_key: str, frame_idx: int) -> tuple | None:
        """Anchor of a locked foot at one frame.

        Args:
            foot_link_key: Foot link name, whose ``left``/``right`` substring picks the side.
            frame_idx: Solver frame.

        Returns:
            ``(x | None, y | None, z)`` with z falling back to the global floor, or None when unlocked.
        """
        key_lower = foot_link_key.lower()
        side = "left" if "left" in key_lower else ("right" if "right" in key_lower else None)
        if side is None:
            return None
        for start, end, x, y, z, *_ in self._foot_lock_windows.get(side, ()):
            if start <= frame_idx <= end:
                return (x, y, z if z is not None else float(self.foot_lock.z_floor))
        return None

    def _compute_self_collision_constraints(self, frame_idx: int):
        """Compute Jacobians and distances for self-collision body pairs.

        Assumes ``mj_forward`` has already been called with the current q
        (done by ``_update_jacobians_and_phis_from_q`` which runs first).

        Returns:
            Js: dict mapping (geom_a, geom_b) -> relative Jacobian (1 x nq)
            phis: dict mapping (geom_a, geom_b) -> signed distance
        """
        if not self._self_collision_enabled:
            return {}, {}

        # Check frame windows
        if self._self_collision_windows is not None:
            if not any(start <= frame_idx <= end for start, end in self._self_collision_windows):
                return {}, {}

        m, d = self.robot_model, self.robot_data
        # a pair farther than this cannot close within one step of the solve
        threshold = min(float(self.collision_detection_threshold), self.self_collision_margin + 0.05)

        Js, phis = {}, {}
        fromto = np.zeros(6, dtype=float)

        if not hasattr(self, "_geom_names"):
            raise RuntimeError(
                "[SelfCollision] _geom_names not initialized. Please run _prefilter_pairs_with_mj_collision first."
            )

        _first_iter = self._sc_last_vis_frame != frame_idx
        if _first_iter:
            self._sc_last_vis_frame = frame_idx

        for geom_a, geom_b in self._self_collision_geom_pairs:
            fromto[:] = 0.0
            dist = mujoco.mj_geomDistance(m, d, geom_a, geom_b, threshold, fromto)
            if dist <= threshold:
                J_rel = self._compute_jacobian_for_contact_relative(
                    m.geom(geom_a),
                    m.geom(geom_b),
                    self._geom_names[geom_a],
                    self._geom_names[geom_b],
                    fromto,
                    dist,
                )
                key = ("self", geom_a, geom_b)
                Js[key] = J_rel
                phis[key] = float(dist)

        if _first_iter and self.visualize:
            self._draw_self_collision_geoms()

        return Js, phis

    def iterate(
        self,
        q_locked: np.ndarray,
        q_n: np.ndarray,
        q_t_last: np.ndarray,
        target_laplacian: np.ndarray,
        adj_list: list[list[int]],
        obj_pts_local: np.ndarray,
        foot_sticking: tuple[bool, bool],
        w_nominal_tracking: float = 0.0,
        q_a_nominal: np.ndarray | None = None,
        init_t: bool = False,
        n_iter: int = 10,  # overridden by self.solve_n_iter when set
        frame_idx: int = 0,
        q_t_last2: np.ndarray | None = None,
        human_src_pts: np.ndarray | None = None,
    ):
        """Iterate the solver for multiple iterations."""
        last_cost = np.inf
        n_iter = int(getattr(self, "solve_n_iter", 0) or n_iter)
        for _ in range(n_iter):
            q_a_n_last = q_n[self.q_a_indices]
            q_n, cost = self.solve_single_iteration(
                q_locked=q_locked,
                q_a_n_last=q_a_n_last,
                q_t_last=q_t_last,
                target_laplacian=target_laplacian,
                adj_list=adj_list,
                obj_pts_local=obj_pts_local,
                foot_sticking=foot_sticking,
                q_a_nominal=q_a_nominal,
                w_nominal_tracking=w_nominal_tracking,
                init_t=init_t,
                frame_idx=frame_idx,
                q_t_last2=q_t_last2,
                human_src_pts=human_src_pts,
            )
            if np.isclose(cost, last_cost):
                break
            last_cost = cost

        # The in-QP cap bounds only the linearized step, so backtrack the whole frame update until no toe
        # moves more than its cap from the previous frame (nonlinear FK check).
        if self.teleport_guard and not init_t:

            def _step_excess(q_test: np.ndarray) -> float:
                """Largest toe step beyond its cap.

                Args:
                    q_test: Candidate configuration.

                Returns:
                    Max over toes of (step - cap), positive when some toe exceeds its cap.
                """
                _, p_now, _ = self._calc_manipulator_jacobians(q_test, links=self.foot_links, obj_frame=False)
                _, p_prev, _ = self._calc_manipulator_jacobians(q_t_last, links=self.foot_links, obj_frame=False)
                ex = [
                    float(np.linalg.norm(p_now[k] - p_prev[k])) - self._foot_step_cap(frame_idx, k)
                    for k in p_now
                    if (not self.foot_lock.lock_links_substr) or self.foot_lock.lock_links_substr in k
                ]
                return max(ex) if ex else 0.0

            if _step_excess(q_n) > 0:
                lo, hi = 0.0, 1.0
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    q_mid = q_t_last + mid * (q_n - q_t_last)
                    q_mid[3:7] /= np.linalg.norm(q_mid[3:7])  # keep the base quat unit under blending
                    if _step_excess(q_mid) > 0:
                        hi = mid
                    else:
                        lo = mid
                q_n = q_t_last + lo * (q_n - q_t_last)
                q_n[3:7] /= np.linalg.norm(q_n[3:7])
        return q_n, cost

    def _draw_self_collision_geoms(self):
        """Draw collision cylinders for self-collision geom pairs in viser."""
        if not hasattr(self, "server") or not self._self_collision_enabled:
            return
        m, d = self.robot_model, self.robot_data
        seen_geoms: set[int] = set()
        colors = [(255, 80, 80), (80, 80, 255)]  # red for first body, blue for second
        for geom_a, geom_b in self._self_collision_geom_pairs:
            for idx, gid in enumerate([geom_a, geom_b]):
                if gid in seen_geoms:
                    continue
                seen_geoms.add(gid)
                gtype = int(m.geom_type[gid])
                if gtype not in (3, 5):  # 3 = capsule, 5 = cylinder
                    continue
                radius = float(m.geom_size[gid][0])
                half_len = float(m.geom_size[gid][1])
                cyl = trimesh.creation.capsule(radius=radius, height=2 * half_len, count=[16, 16])
                # World transform from MuJoCo data
                pos = d.geom_xpos[gid]
                rot_mat = d.geom_xmat[gid].reshape(3, 3)
                transform = np.eye(4)
                transform[:3, :3] = rot_mat
                transform[:3, 3] = pos
                cyl.apply_transform(transform)
                body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or ""
                self.server.scene.add_mesh_simple(
                    f"/world/sc_geom/{body_name}_g{gid}",
                    vertices=cyl.vertices.astype(np.float32),
                    faces=cyl.faces.astype(np.int32),
                    color=colors[idx % 2],
                    opacity=0.35,
                )

    def draw_q(self, q: np.ndarray):
        """Draw a single robot configuration."""
        # Update robot joint configurations
        robot_joint_positions = q[7 : 7 + self.task_constants.ROBOT_DOF]
        self.viser_robot.update_cfg(robot_joint_positions)

        # Update robot base pose using set_transform
        robot_quat = q[3:7]  # Base orientation
        robot_pos = q[:3]  # Base position

        # Update robot base frame
        self.robot_base.position = robot_pos
        self.robot_base.wxyz = robot_quat  # Assuming quaternion is in wxyz order

        # Update object pose if it exists
        if hasattr(self, "viser_object") and self.viser_object is not None:
            if self.has_dynamic_object:
                object_quat = q[-4:]
                object_pos = q[-7:-4]
            else:
                object_quat = np.asarray([1, 0, 0, 0])
                object_pos = np.zeros(3)

            # Update object base frame
            self.object_base.position = object_pos
            self.object_base.wxyz = object_quat  # Assuming quaternion is in wxyz order

    def draw_keypoints(self, p, name="keypoint", rgba=(0, 0, 1, 1)):
        """Draw keypoints in visualization."""
        if not hasattr(self, "server"):
            return None

        # Create a sphere mesh using trimesh
        sphere = trimesh.primitives.Sphere(radius=0.02)
        vertices = sphere.vertices
        faces = sphere.faces

        color = tuple(int(c * 255) for c in rgba[:3])
        opacity = float(rgba[3])

        kpts_handle_list = []

        # Draw keypoints
        if len(p.shape) == 1:
            # Single point
            kpts_handle = self.server.scene.add_mesh_simple(
                f"/{name}",
                vertices=vertices,
                faces=faces,
                position=p,
                color=color,
                opacity=opacity,
            )
            kpts_handle_list.append(kpts_handle)
        elif len(p.shape) == 2:
            # Multiple points
            kpts_handle = self.server.scene.add_batched_meshes_simple(
                f"/{name}",
                vertices=vertices,
                faces=faces,
                batched_positions=p,
                batched_wxyzs=np.tile(np.array([1, 0, 0, 0]), (p.shape[0], 1)),
                batched_colors=color,
                opacity=opacity,
            )
            kpts_handle_list.append(kpts_handle)

        return kpts_handle_list

    def visualize_motion(
        self,
        human_joint_motions,
        obj_pts_demo,
        obj_pts,
        retargeted_motions,
        tetrahedra,
        dt=1 / 30,
        visualize_tetrahedra=False,
    ):
        for i in range(len(human_joint_motions)):
            object_pts_demo = obj_pts_demo[i]
            object_pts = obj_pts[i]
            self.draw_keypoints(human_joint_motions[i, self.smplh_mapped_joint_indices], name="human")
            self.draw_keypoints(object_pts_demo, name="object_demo", rgba=(1, 0, 0, 1))
            self.draw_keypoints(object_pts, name="object", rgba=(0, 1, 0, 1))
            self.draw_q(retargeted_motions[i])
            robot_link_positions = self._get_robot_link_positions(
                retargeted_motions[i], self.laplacian_match_links.values()
            )
            self.draw_keypoints(robot_link_positions, name="robot", rgba=(0, 1, 0, 1))
            input()
            if visualize_tetrahedra:
                self.visualize_tetrahedra(
                    np.vstack(
                        [
                            human_joint_motions[i, self.smplh_mapped_joint_indices],
                            object_pts_demo,
                        ]
                    ),
                    tetrahedra[i],
                    name="human_tetrahedra",
                )
                self.visualize_tetrahedra(
                    np.vstack([robot_link_positions, object_pts]),
                    tetrahedra[i],
                    name="robot_tetrahedra",
                    rgba=(0, 1, 1, 1),
                )
            else:
                time.sleep(dt)

    def visualize_tetrahedra(self, vertices, tetrahedra, name="tetrahedra", color=(0, 0, 0, 1)):
        # Convert color to 0-255 range
        color_255 = np.array(color[:3]) * 255

        # Prepare points and colors for all edges
        points = []
        colors = []

        for tet in tetrahedra:
            for i in range(4):
                for j in range(i + 1, 4):
                    u, v = tet[i], tet[j]
                    points.extend([vertices[u], vertices[v]])
                    colors.extend([color_255, color_255])

        # Convert to numpy arrays
        points = np.array(points)
        colors = np.array(colors)

        # Add line segments for all edges at once
        self.server.scene.add_line_segments(
            f"/{name}",
            points=points,
            colors=colors,
            line_width=0.01,
        )

    def _compute_jacobian_for_contact_relative(self, geom1, geom2, geom1_name, geom2_name, fromto, dist):
        # Get closest points from fromto buffer
        pos1 = fromto[:3]  # closest point on geom1
        pos2 = fromto[3:]  # closest point on geom2

        v = pos1 - pos2
        norm_v = np.linalg.norm(v)

        if norm_v > 1e-12:
            nhat_BA_W = np.sign(dist) * (v / norm_v)
        # Degenerate: points coincide. Heuristics fallback.
        # If one side is a plane/ground, use its known normal.
        elif "ground" in geom2_name.lower():
            nhat_BA_W = np.array([0.0, 0.0, 1.0]) * (1.0 if dist >= 0 else -1.0)
        elif "ground" in geom1_name.lower():
            nhat_BA_W = np.array([0.0, 0.0, -1.0]) * (1.0 if dist >= 0 else -1.0)
        else:
            nhat_BA_W = np.array([0.0, 0.0, 0.0])

        J_bodyA = self._calc_contact_jacobian_from_point(geom1.bodyid, pos1, input_world=True)
        J_bodyB = self._calc_contact_jacobian_from_point(geom2.bodyid, pos2, input_world=True)

        # Compute relative Jacobian
        Jc = J_bodyA - J_bodyB

        return nhat_BA_W @ Jc

    def _prefilter_pairs_with_mj_collision(self, threshold: float):
        m, d = self.robot_model, self.robot_data
        ngeom = m.ngeom

        self._geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(ngeom)]

        if not hasattr(self, "_saved_margins"):
            self._saved_margins = np.empty_like(m.geom_margin)
        self._saved_margins[:] = m.geom_margin

        m.geom_margin[:] = threshold

        # Run collision. This runs broad→narrow and fills d.contact.
        mujoco.mj_collision(m, d)

        # Collect unique candidate pairs that involve at least one masked geom
        candidates = set()
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 < 0 or g2 < 0:
                continue
            candidates.add((min(g1, g2), max(g1, g2)))

        # Restore margins to keep physics untouched
        m.geom_margin[:] = self._saved_margins

        return candidates

    def _update_jacobians_and_phis_from_q(self, q: np.ndarray):
        self.robot_data.qpos[:] = q

        mujoco.mj_forward(self.robot_model, self.robot_data)  # kinematics & AABBs valid

        m, d = self.robot_model, self.robot_data
        threshold = float(self.collision_detection_threshold)

        # 1) Fast prefilter via mj_collision with temporary margins
        candidates = self._prefilter_pairs_with_mj_collision(threshold)

        Js, phis = {}, {}
        fromto = np.zeros(6, dtype=float)

        # 2) Precise distance only on candidates (early-exit at threshold)
        contype, conaff = m.geom_contype, m.geom_conaffinity

        def masks_ok(g1, g2):
            if contype[g1] == 0 and conaff[g1] == 0:
                return False
            if contype[g2] == 0 and conaff[g2] == 0:
                return False
            if self.object_name in self._geom_names[g1] and "ground" in self._geom_names[g2]:
                return False
            if "ground" in self._geom_names[g1] and self.object_name in self._geom_names[g2]:
                return False
            return (
                self.object_name in self._geom_names[g1]
                or self.object_name in self._geom_names[g2]
                or "ground" in self._geom_names[g1]
                or "ground" in self._geom_names[g2]
            )

        for g1, g2 in candidates:
            # Optional: keep your own filters here (e.g., skip object-ground, only keep interaction with object/ground)
            if not masks_ok(g1, g2):
                continue

            fromto[:] = 0.0
            dist = mujoco.mj_geomDistance(m, d, g1, g2, threshold, fromto)
            if dist <= threshold:
                J_rel = self._compute_jacobian_for_contact_relative(
                    m.geom(g1), m.geom(g2), self._geom_names[g1], self._geom_names[g2], fromto, dist
                )
                Js[(g1, g2)] = J_rel
                phis[(g1, g2)] = float(dist)

                # For debug
                # self.draw_mesh_pair_with_contact(self.robot_model, self.robot_data, g1, g2,   \
                #     self._geom_names[g1], self._geom_names[g2], fromto=fromto)

        return Js, phis

    def _world_to_body_frame(self, p_w: np.ndarray, body_idx: int) -> np.ndarray:
        """Transform point from world frame to body frame."""
        p_w = np.asarray(p_w).reshape(3)
        body_pos = self.robot_data.xpos[body_idx].reshape(3)
        body_mat = self.robot_data.xmat[body_idx].reshape(3, 3)
        return body_mat.T @ (p_w - body_pos)

    def _get_geometry_name(self, geom_id: int) -> str:
        """Get geometry name from ID."""
        return mujoco.mj_id2name(self.robot_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)

    def _build_transform_qdot_to_qvel_fast(self, use_world_omega=True):
        """
        Return T(q) (nv x nq) such that v = T(q) @ qdot.
        - Free root: qpos=[x,y,z, qw,qx,qy,qz], qvel=[vx,vy,vz, ωx,ωy,ωz]
        where ω and v are WORLD-expressed in MuJoCo.
        - 23 hinge joints: v = qdot.

        If use_world_omega=False, uses BODY-omega mapping (for debugging).
        """
        nq, nv = self.robot_model.nq, self.robot_model.nv
        T = np.zeros((nv, nq), dtype=float)

        # ---- root free joint (assumed joint 0) ----
        j0 = 0
        assert int(self.robot_model.jnt_type[j0]) == mujoco.mjtJoint.mjJNT_FREE
        qadr = self.robot_model.jnt_qposadr[j0]  # 0
        dadr = self.robot_model.jnt_dofadr[j0]  # 0

        # Linear block: v_lin = xyz_dot
        T[dadr : dadr + 3, qadr : qadr + 3] = np.eye(3)

        # Angular block: ω_* = 2 * E_*(q) * quat_dot
        w, x, y, z = self.robot_data.qpos[qadr + 3 : qadr + 7]

        def get_e_world(qw, qx, qy, qz):
            return np.array(
                [
                    [-qx, qw, qz, -qy],
                    [-qy, -qz, qw, qx],
                    [-qz, qy, -qx, qw],
                ]
            )

        def get_e_body(qw, qx, qy, qz):
            return np.array(
                [
                    [-qx, qw, -qz, qy],
                    [-qy, qz, qw, -qx],
                    [-qz, -qy, qx, qw],
                ]
            )

        E_fn = get_e_world if use_world_omega else get_e_body

        # ---- FREE joint #1 (human/root): use model addresses, but this should be the first joint ----
        j_free1 = 0
        assert int(self.robot_model.jnt_type[j_free1]) == mujoco.mjtJoint.mjJNT_FREE
        qadr1 = int(self.robot_model.jnt_qposadr[j_free1])  # expect 0
        dadr1 = int(self.robot_model.jnt_dofadr[j_free1])  # start of its 6 qvel dofs

        qw, qx, qy, qz = self.robot_data.qpos[qadr1 + 3 : qadr1 + 7]
        E1 = 2.0 * E_fn(qw, qx, qy, qz)
        # linear-first: v_W = rdot, ω_W = 2E(q) * quat_dot
        T[dadr1 + 0 : dadr1 + 3, qadr1 + 0 : qadr1 + 3] = np.eye(3)  # v block
        T[dadr1 + 3 : dadr1 + 6, qadr1 + 3 : qadr1 + 7] = E1  # ω block

        if self.has_dynamic_object:
            # ---- FREE joint #2 (object): assume it's the last FREE joint; fill its 6x7 block ----
            # Find it by type (safer than hardcoding tail indices)
            free_joints = [
                j
                for j in range(self.robot_model.njnt)
                if int(self.robot_model.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE
            ]
            assert len(free_joints) >= 2, "Expected two FREE joints (human + object)."
            j_free2 = free_joints[1]  # second FREE joint
            qadr2 = int(self.robot_model.jnt_qposadr[j_free2])  # expect nq-7
            dadr2 = int(self.robot_model.jnt_dofadr[j_free2])  # its 6 qvel dofs (often at nv-6)

            qw, qx, qy, qz = self.robot_data.qpos[qadr2 + 3 : qadr2 + 7]
            E2 = 2.0 * E_fn(qw, qx, qy, qz)
            T[dadr2 + 0 : dadr2 + 3, qadr2 + 0 : qadr2 + 3] = np.eye(3)  # v block
            T[dadr2 + 3 : dadr2 + 6, qadr2 + 3 : qadr2 + 7] = E2  # ω block

        # ---- remaining hinge/slide joints: v = qdot ----
        for j in range(1, self.robot_model.njnt):
            jt = int(self.robot_model.jnt_type[j])
            if jt in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                qa = self.robot_model.jnt_qposadr[j]
                da = self.robot_model.jnt_dofadr[j]
                T[da, qa] = 1.0
            elif jt == mujoco.mjtJoint.mjJNT_BALL:
                raise NotImplementedError("BALL joint block not implemented.")

        return T

    def _calc_contact_jacobian_from_point(self, body_idx: int, p_body: np.ndarray, input_world=False):
        """
        Translational Jacobian J(q) (3 x nq) such that
        v_point_world = J(q) @ qdot.

        Fast analytic version: J_qdot = J_v @ T(q)
        """

        p_body = np.asarray(p_body, dtype=float).reshape(3)

        # 1) Make sure kinematics are current once
        mujoco.mj_forward(self.robot_model, self.robot_data)

        # 2) World point (3,1) for mj_jac
        R_WB = self.robot_data.xmat[body_idx].reshape(3, 3)
        p_WB = self.robot_data.xpos[body_idx]

        if input_world:
            p_W = p_body.astype(np.float64).reshape(3, 1)
        else:
            p_W = (p_WB + R_WB @ p_body).astype(np.float64).reshape(3, 1)

        # 3) J_v: translational Jacobian wrt generalized velocities (3 x nv)
        Jp = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        Jr = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        mujoco.mj_jac(self.robot_model, self.robot_data, Jp, Jr, p_W, int(body_idx))  # Jp = J_v

        T = self._build_transform_qdot_to_qvel_fast()

        return Jp @ T

    def _calc_manipulator_jacobians(
        self,
        q: np.ndarray,
        links: dict[str, str],
        obj_frame: bool = False,
        point_offsets: np.ndarray | None = None,
    ):
        """Compute position-based Jacobians using MuJoCo."""
        J_XC_dict = {}
        p_XC_dict = {}

        if obj_frame:
            if self.has_dynamic_object:
                obj_quat = q[-4:]
                obj_pos = q[-7:-4]
                obj_rot = Rotation.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]]).as_matrix()
                obj_rot_inv = obj_rot.T
            else:
                obj_rot = Rotation.from_quat([0, 0, 0, 1]).as_matrix()
                obj_rot_inv = obj_rot.T
                obj_pos = np.zeros(3)

        q_mujoco = q.copy()
        self.robot_data.qpos[:] = q_mujoco

        mujoco.mj_forward(self.robot_model, self.robot_data)

        for name, link_name in links.items():
            body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)

            if point_offsets is not None:
                pC_B = point_offsets
            else:
                pC_B = np.zeros(3)

            J = self._calc_contact_jacobian_from_point(body_id, pC_B)
            pos_world = self.robot_data.xpos[body_id]

            if obj_frame:
                p_XC = obj_rot_inv @ (pos_world - obj_pos)
                J_XC = obj_rot_inv @ J
            else:
                p_XC = pos_world
                J_XC = J

            # Store reduced Jacobian and position with hard copies to avoid aliasing
            J_XC_dict[name] = np.array(J_XC[:, self.q_a_indices], dtype=float, copy=True)  # FIX (copy)
            p_XC_dict[name] = np.array(p_XC, dtype=float, copy=True)

        P_WO = {"position": obj_pos, "rotation": obj_rot} if obj_frame else None

        return J_XC_dict, p_XC_dict, P_WO

    def _get_robot_link_positions(self, q, link_names):
        """Get robot link positions for given configuration using Mujoco."""
        mujoco_q = q.copy()

        # Set the configuration
        if mujoco_q.shape != self.robot_data.qpos.shape:
            self.robot_data.qpos = mujoco_q[:-7]  # Exclude object information from q
        else:
            self.robot_data.qpos = mujoco_q
        # Forward kinematics to update all positions
        mujoco.mj_forward(self.robot_model, self.robot_data)

        robot_link_positions = []

        for link_name in link_names:
            # Get body ID from name
            body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)
            if body_id == -1:
                raise ValueError(f"Body {link_name} not found in Mujoco model")

            # Get position in world frame
            # xpos gives us the position of the body's center of mass in world coordinates
            pos = self.robot_data.xpos[body_id].copy()
            robot_link_positions.append(pos)

        return np.array(robot_link_positions)
