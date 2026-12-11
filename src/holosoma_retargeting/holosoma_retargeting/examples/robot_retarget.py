"""
Unified robot retargeting script for all task types:
- robot_only: Robot-only retargeting with ground interaction
- object_interaction: Object manipulation retargeting (InterMimic)
- climbing: Climbing retargeting with dynamic terrain
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import mujoco
import numpy as np
import tyro

src_root = Path(__file__).resolve().parents[2]
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))

from holosoma_retargeting.config_types.data_type import (  # noqa: E402
    DEMO_JOINTS_REGISTRY,
    MotionDataConfig,
    root_keypoint,
)
from holosoma_retargeting.config_types.retargeter import RetargeterConfig  # noqa: E402
from holosoma_retargeting.config_types.retargeting import RetargetingConfig  # noqa: E402
from holosoma_retargeting.config_types.robot import RobotConfig  # noqa: E402
from holosoma_retargeting.config_types.task import TaskConfig  # noqa: E402
from holosoma_retargeting.config_types.terms import SolverTerms, preset_terms  # noqa: E402
from holosoma_retargeting.config_values.joint_roles import JOINT_ROLES  # noqa: E402
from holosoma_retargeting.src import ball_contact  # noqa: E402
from holosoma_retargeting.src.interaction_mesh_retargeter import (  # noqa: E402
    InteractionMeshRetargeter,  # type: ignore[import-not-found]
)
from holosoma_retargeting.src.source_angles import joint_angle_targets  # noqa: E402
from holosoma_retargeting.src.utils import (  # noqa: E402
    augment_object_poses,
    calculate_scale_factor,
    create_new_scene_xml_file,
    create_scaled_multi_boxes_urdf,
    create_scaled_multi_boxes_xml,
    estimate_human_orientation,
    extract_foot_sticking_sequence_velocity,
    extract_object_first_moving_frame,
    load_intermimic_data,
    load_object_data,
    preprocess_motion_data,
    transform_from_human_to_world,
    transform_y_up_to_z_up,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ----------------------------- Constants -----------------------------

# Task-specific defaults
DEFAULT_DATA_FORMATS = {
    "robot_only": "smplh",
    "object_interaction": "smplh",
    "climbing": "mocap",
}

DEFAULT_SAVE_DIRS = {
    "robot_only": "demo_results/{robot}/robot_only/omomo",
    "object_interaction": "demo_results/{robot}/object_interaction/omomo",
    "climbing": "demo_results/{robot}/climbing/mocap_climb",
}


# Constants for numpy arrays (not in dataclass to avoid tyro parsing issues)
_OBJECT_SCALE_AUGMENTED = np.array([1.0, 1.0, 1.2])
_OBJECT_SCALE_NORMAL = np.array([1.0, 1.0, 1.0])
_AUGMENTATION_TRANSLATION = np.array([0.2, 0.0, 0.0])

# Toe-step cap floor (m/frame at 30 fps) and how far the source's own toe speed may be exceeded.
DEFAULT_TOE_STEP_CAP = 0.075
TOE_STEP_CAP_SOURCE_SCALE = 1.2


# Type aliases
TaskType = Literal["robot_only", "object_interaction", "climbing"]
# DataFormat is imported from config_types.data_type


# ----------------------------- Helper Functions -----------------------------


def create_task_constants(
    robot_config: RobotConfig,
    motion_data_config: MotionDataConfig,
    task_config: TaskConfig,
    task_type: str,
) -> SimpleNamespace:
    """Create combined task constants from robot and motion data configs.

    Args:
        robot_config: Robot configuration
        motion_data_config: Motion data format configuration
        task_config: Task-specific configuration
        task_type: Type of task ("robot_only", "object_interaction", "climbing")

    Returns:
        SimpleNamespace with all task constants
    """
    task_constants = SimpleNamespace()

    # Copy all attributes from robot_config
    for attr in dir(robot_config):
        if attr.isupper() and not attr.startswith("_"):
            setattr(task_constants, attr, getattr(robot_config, attr))

    # Copy legacy motion data constants (upper-case for compatibility)
    for attr, value in motion_data_config.legacy_constants().items():
        setattr(task_constants, attr, value)

    # Task-specific object setup
    if task_type == "robot_only":
        obj_name = task_config.object_name or "ground"
        task_constants.OBJECT_NAME = obj_name
        task_constants.OBJECT_URDF_FILE = None
        task_constants.OBJECT_MESH_FILE = None
    elif task_type == "object_interaction":
        obj_name = task_config.object_name or "largebox"
        task_constants.OBJECT_NAME = obj_name
        task_constants.OBJECT_URDF_FILE = f"models/{obj_name}/{obj_name}.urdf"
        task_constants.OBJECT_MESH_FILE = f"models/{obj_name}/{obj_name}.obj"
        task_constants.OBJECT_URDF_TEMPLATE = f"models/templates/{obj_name}.urdf.jinja"
    elif task_type == "climbing":
        obj_name = task_config.object_name or "multi_boxes"
        task_constants.OBJECT_NAME = obj_name
        object_dir = task_config.object_dir
        task_constants.OBJECT_DIR = str(object_dir) if object_dir else ""
        task_constants.OBJECT_URDF_FILE = str(object_dir / f"{obj_name}.urdf") if object_dir else f"{obj_name}.urdf"
        task_constants.OBJECT_MESH_FILE = str(object_dir / f"{obj_name}.obj") if object_dir else f"{obj_name}.obj"
        task_constants.SCENE_XML_FILE = ""  # Will be set later

    return task_constants


def validate_config(cfg: RetargetingConfig) -> None:
    """Validate configuration consistency.

    Args:
        cfg: Configuration arguments

    Raises:
        ValueError: If configuration is invalid
    """
    # Validate that data_format exists in registry (if provided)
    if cfg.data_format is not None and cfg.data_format not in DEMO_JOINTS_REGISTRY:
        available = ", ".join(sorted(DEMO_JOINTS_REGISTRY.keys()))
        raise ValueError(
            f"Unknown data_format: '{cfg.data_format}'. "
            f"Available formats: {available}. "
            f"Add your format to DEMO_JOINTS_REGISTRY in config_types/data_type.py"
        )

    # Task-specific format requirements
    if cfg.task_type == "climbing" and cfg.data_format not in (None, "mocap", "g1fk"):
        raise ValueError("Climbing task requires 'mocap' data format")
    # smplx is the 22-joint body layout of the OMOMO sources, while smplh assumes the 52-joint set
    if cfg.task_type == "object_interaction" and cfg.data_format not in (None, "smplh", "smplx"):
        raise ValueError("Object interaction requires 'smplh' data format")
    # robot_only accepts any format in the registry (already validated above)


def create_ground_points(x_range: tuple[float, float], y_range: tuple[float, float], size: int) -> np.ndarray:
    """Create ground point meshgrid.

    Args:
        x_range: (min, max) x-coordinate range
        y_range: (min, max) y-coordinate range
        size: Number of points per dimension

    Returns:
        (N, 3) array of ground points
    """
    x = np.linspace(x_range[0], x_range[1], size)
    y = np.linspace(y_range[0], y_range[1], size)
    X, Y = np.meshgrid(x, y)
    return np.stack([X.flatten(), Y.flatten(), np.zeros_like(X.flatten())], axis=1)


def load_motion_data(
    task_type: TaskType,
    data_format: str,
    data_path: Path,
    task_name: str,
    constants: SimpleNamespace,
    motion_data_config: MotionDataConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Load motion data based on task type and format.

    Args:
        task_type: Type of task
        data_format: Data format ("lafan", "smplh", "mocap")
        data_path: Path to data directory
        task_name: Name of the task/sequence
        constants: Task constants
        motion_data_config: Motion data configuration

    Returns:
        Tuple of (human_joints, object_poses, smpl_scale)
        - human_joints: (T, J, 3) array of joint positions
        - object_poses: (T, 7) array of object poses [qw, qx, qy, qz, x, y, z]
        - smpl_scale: Scaling factor for SMPL compatibility

    Raises:
        FileNotFoundError: If required data files are not found
    """
    logger.info("Loading motion data for task: %s, format: %s", task_name, data_format)

    if task_type == "robot_only":
        if data_format == "lafan":
            npy_path = data_path / f"{task_name}.npy"
            if not npy_path.exists():
                raise FileNotFoundError(f"LAFAN data file not found: {npy_path}")

            human_joints = np.load(str(npy_path))
            human_joints = transform_y_up_to_z_up(human_joints)
            spine_joint_idx = constants.DEMO_JOINTS.index(root_keypoint(constants.DEMO_JOINTS))
            # LAFAN-specific spine adjustment
            human_joints[:, spine_joint_idx, -1] -= 0.06
            smpl_scale = motion_data_config.default_scale_factor or 1.0
        elif data_format == "smplh":  # smplh
            pt_path = data_path / f"{task_name}.pt"
            if not pt_path.exists():
                raise FileNotFoundError(f"InterMimic data file not found: {pt_path}")

            human_joints, object_poses = load_intermimic_data(str(pt_path))
            smpl_scale = calculate_scale_factor(task_name, constants.ROBOT_HEIGHT)
        elif data_format == "mocap":
            downsample = 4
            npy_file = data_path / f"{task_name}.npy"
            if not npy_file.exists():
                raise FileNotFoundError(f"MOCAP data file not found: {npy_file}")

            human_joints = np.load(str(npy_file))[::downsample]

            default_human_height = motion_data_config.default_human_height or 1.78
            smpl_scale = constants.ROBOT_HEIGHT / default_human_height
        elif data_format == "smplx":
            npz_file = data_path / f"{task_name}.npz"

            human_data = np.load(str(npz_file))
            human_joints = human_data["global_joint_positions"]
            human_height = human_data["height"]
            smpl_scale = constants.ROBOT_HEIGHT / human_height
        else:
            # For other custom data format, if it uses consistent .npz file like SMPLX,
            # you can use the same logic as SMPLX.
            npz_file = data_path / f"{task_name}.npz"

            human_data = np.load(str(npz_file))
            human_joints = human_data["global_joint_positions"]
            human_height = human_data["height"]
            smpl_scale = constants.ROBOT_HEIGHT / human_height

        # Create dummy object poses for robot_only
        num_frames = human_joints.shape[0]
        object_poses = np.tile(np.array([[1, 0, 0, 0, 0, 0, 0]]), (num_frames, 1))

    elif task_type == "object_interaction":
        npz_path = data_path / f"{task_name}.npz"
        pt_path = data_path / f"{task_name}.pt"
        if npz_path.exists():
            # OMOMO: the source npz carries the object pose track alongside the human joints, already in
            # the same frame (see data_utils/omomo_objects.py).
            human_data = np.load(str(npz_path), allow_pickle=True)
            human_joints = human_data["global_joint_positions"]
            object_poses = human_data["object_poses"]
            smpl_scale = constants.ROBOT_HEIGHT / float(human_data["height"])
        elif pt_path.exists():
            human_joints, object_poses = load_intermimic_data(str(pt_path))
            smpl_scale = calculate_scale_factor(task_name, constants.ROBOT_HEIGHT)
        else:
            raise FileNotFoundError(f"No object-interaction data for {task_name} at {npz_path} or {pt_path}")

    elif task_type == "climbing":
        task_dir = data_path / task_name
        exact = task_dir / f"{task_name}.npy"
        npy_files = [exact] if exact.exists() else [f for f in task_dir.glob("*.npy") if not f.stem.endswith("_q0")]
        if not npy_files:
            raise FileNotFoundError(f"No .npy file found in {task_dir}")

        npy_file = npy_files[0]
        # MOCAP-specific downsample factor
        downsample = 4
        human_joints = np.load(str(npy_file))[::downsample]
        num_frames = human_joints.shape[0]
        object_poses = np.tile(np.array([[1, 0, 0, 0, 0, 0, 0]]), (num_frames, 1))
        default_human_height = motion_data_config.default_human_height or 1.78
        smpl_scale = constants.ROBOT_HEIGHT / default_human_height

    logger.debug(
        "Loaded %d frames, scale factor: %.4f",
        human_joints.shape[0],
        smpl_scale,
    )
    return human_joints, object_poses, smpl_scale


def setup_object_data(
    task_type: TaskType,
    constants: SimpleNamespace,
    object_dir: Path | None,
    smpl_scale: float,
    task_config: TaskConfig,
    augmentation: bool,
    object_scale_augmented: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Setup object-specific data (ground, object mesh, climbing terrain).
    Args:
        task_type: Type of task
        constants: Task constants
        object_dir: Object directory path (for climbing)
        smpl_scale: SMPL scaling factor
        task_config: Task configuration
        augmentation: Whether augmentation is enabled
        object_scale_augmented: Scale factor for augmented objects (default: [1.0, 1.0, 1.2])
    Returns:
        Tuple of (object_local_pts, object_local_pts_demo, object_urdf_path)
    """
    object_scale_normal = np.array([1.0, 1.0, 1.0])
    if object_scale_augmented is None:
        object_scale_augmented = np.array([1.0, 1.0, 1.2])  # For climbing task augmentation
    logger.info("Setting up object data for task: %s", task_type)

    if task_type == "robot_only":
        # Create ground points meshgrid
        ground_pts = create_ground_points(task_config.ground_range, task_config.ground_range, task_config.ground_size)
        return ground_pts, ground_pts, None

    if task_type == "object_interaction":
        # Load object data
        if constants.OBJECT_MESH_FILE is None:
            raise ValueError("OBJECT_MESH_FILE not set for object_interaction task")

        object_local_pts, object_local_pts_demo = load_object_data(
            constants.OBJECT_MESH_FILE, smpl_scale=smpl_scale, sample_count=100
        )
        return object_local_pts, object_local_pts_demo, constants.OBJECT_URDF_FILE

    if task_type == "climbing":
        if object_dir is None:
            raise ValueError("object_dir must be provided for climbing task")

        # Setup climbing-specific object
        box_asset_xml = object_dir / "box_assets.xml"
        scene_xml_name = Path(constants.ROBOT_URDF_FILE).name.replace(".urdf", f"_w_{constants.OBJECT_NAME}.xml")
        scene_xml_file = object_dir / scene_xml_name
        # Set SCENE_XML_FILE in constants BEFORE creating retargeter (needed for temp_retargeter)
        constants.SCENE_XML_FILE = str(scene_xml_file)

        np.random.seed(0)
        print("object mesh file: ", constants.OBJECT_MESH_FILE)
        object_local_pts, object_local_pts_demo_original = load_object_data(
            constants.OBJECT_MESH_FILE,
            smpl_scale=smpl_scale,
            surface_weights=lambda p: (
                task_config.surface_weight_high
                if p[2] > task_config.surface_weight_threshold
                else task_config.surface_weight_low
            ),
            sample_count=100,
        )

        if augmentation:
            ground_pts = create_ground_points(
                task_config.climbing_ground_range, task_config.climbing_ground_range, task_config.climbing_ground_size
            )
            object_local_pts_demo = np.concatenate([object_local_pts_demo_original, ground_pts], axis=0)
            object_scale = object_scale_augmented
            object_local_pts = object_scale * object_local_pts_demo
        else:
            object_scale = object_scale_normal
            object_local_pts_demo = object_local_pts_demo_original
            object_local_pts = object_local_pts_demo

        # Create scaled URDF and XML files
        scale_factors = tuple(float(value) for value in (object_scale * smpl_scale))
        object_urdf_file = create_scaled_multi_boxes_urdf(constants.OBJECT_URDF_FILE, scale_factors)
        object_asset_xml_path = create_scaled_multi_boxes_xml(str(box_asset_xml), scale_factors)
        new_scene_xml_path = create_new_scene_xml_file(str(scene_xml_file), scale_factors, object_asset_xml_path)
        constants.SCENE_XML_FILE = new_scene_xml_path

        return object_local_pts, object_local_pts_demo, object_urdf_file

    raise ValueError(f"Unknown task type: {task_type}")


def _compute_q_init_base(
    task_type: TaskType,
    data_format: str,
    human_joints: np.ndarray,
    object_poses: np.ndarray,
    constants: SimpleNamespace,
    retargeter: InteractionMeshRetargeter | None = None,
) -> np.ndarray:
    """Compute base robot pose initialization (q_init_base).
    This is a shared helper function used by both single and parallel processing.
    Args:
        task_type: Type of task
        data_format: Data format
        human_joints: Human joint positions
        object_poses: Object poses in format [qw, qx, qy, qz, x, y, z]
        constants: Task constants
        retargeter: Optional retargeter instance (needed for climbing)
    Returns:
        q_init_base in MuJoCo order: [0:3] position, [3:7] quaternion, [7:] joints
    """
    if task_type == "robot_only":
        if data_format == "lafan":
            spine_joint_idx = constants.DEMO_JOINTS.index(root_keypoint(constants.DEMO_JOINTS))
            human_quat_init = estimate_human_orientation(human_joints, constants.DEMO_JOINTS)
            # MuJoCo order: pos first, then quat
            q_init_base = np.concatenate(
                [human_joints[0, spine_joint_idx, :3], human_quat_init, np.zeros(constants.ROBOT_DOF)]
            )
        else:  # smplh
            _, human_quat_init = transform_from_human_to_world(
                human_joints[0, 0, :], object_poses[0], np.array([0.0, 0.0, 0.0])
            )
            # MuJoCo order: pos first, then quat
            q_init_base = np.concatenate([human_joints[0, 0, :3], human_quat_init, np.zeros(constants.ROBOT_DOF)])
    elif task_type == "object_interaction":
        _, human_quat_init = transform_from_human_to_world(
            human_joints[0, 0, :], object_poses[0], np.array([0.0, 0.0, 0.0])
        )
        # MuJoCo order: pos first, then quat
        q_init_base = np.concatenate([human_joints[0, 0, :3], human_quat_init, np.zeros(constants.ROBOT_DOF)])
    elif task_type == "climbing":
        if retargeter is None:
            raise ValueError("retargeter is required for climbing task")
        if data_format == "g1fk":
            # the robot-FK pseudo-source carries its full initial pose, while zero joints would sink the
            # feet into thin terrain
            seq_dir = Path(constants.OBJECT_DIR)
            q0_path = seq_dir / f"{seq_dir.name}_q0.npy"
            if q0_path.exists():
                return np.load(q0_path)
            human_quat_init = estimate_human_orientation(human_joints, retargeter.demo_joints)
        else:
            _, human_quat_init = transform_from_human_to_world(
                human_joints[0, 0, :], object_poses[0], np.array([0.0, 0.0, 0.0])
            )
        spine_joint_idx = retargeter.demo_joints.index(root_keypoint(retargeter.demo_joints))
        # MuJoCo order: pos first, then quat
        q_init_base = np.concatenate(
            [
                human_joints[0, spine_joint_idx],
                human_quat_init,
                np.zeros(constants.ROBOT_DOF),
            ]
        )
    else:
        raise ValueError(f"Invalid task type: {task_type}")

    return q_init_base


def convert_object_poses_to_mujoco_order(object_poses: np.ndarray) -> np.ndarray:
    """Convert object poses from [qw, qx, qy, qz, x, y, z] to MuJoCo order [x, y, z, qw, qx, qy, qz].
    Args:
        object_poses: Object poses array of shape (T, 7) in format [qw, qx, qy, qz, x, y, z]
    Returns:
        Object poses array in MuJoCo order [x, y, z, qw, qx, qy, qz]
    """
    return object_poses[:, [4, 5, 6, 0, 1, 2, 3]]


def _smooth_rows(retargeter: InteractionMeshRetargeter) -> np.ndarray:
    """The retargeter's velocity-smoothing weight as a per-row vector, converting a scalar in place.

    Args:
        retargeter: The retargeter whose ``smooth_weight`` to read.

    Returns:
        ``smooth_weight`` itself, shape ``(nq_a,)``; writes into it change the solve.
    """
    if np.isscalar(retargeter.smooth_weight):
        retargeter.smooth_weight = np.full(retargeter.nq_a, float(retargeter.smooth_weight))
    return retargeter.smooth_weight


def build_retargeter_kwargs_from_config(
    retargeter_config: RetargeterConfig,
    constants: SimpleNamespace,
    object_urdf_path: str | None,
    task_type: str,
    terms: SolverTerms | None = None,
) -> dict:
    """Build kwargs for InteractionMeshRetargeter from a RetargeterConfig.
    This is a convenience function that allows building kwargs directly from
    a RetargeterConfig without needing a full RetargetingConfig.
    Args:
        retargeter_config: Retargeter configuration
        constants: Task constants
        object_urdf_path: Path to object URDF file
        task_type: Type of task
    Returns:
        Dictionary of kwargs for InteractionMeshRetargeter
    """
    kwargs = {
        "task_constants": constants,
        "object_urdf_path": object_urdf_path,
        "q_a_init_idx": retargeter_config.q_a_init_idx,
        "activate_joint_limits": retargeter_config.activate_joint_limits,
        "activate_obj_non_penetration": retargeter_config.activate_obj_non_penetration,
        "activate_foot_sticking": retargeter_config.activate_foot_sticking,
        "foot_lock": retargeter_config.foot_lock,
        "penetration_tolerance": retargeter_config.penetration_tolerance,
        "foot_sticking_tolerance": retargeter_config.foot_sticking_tolerance,
        "self_collision": retargeter_config.self_collision,
        "step_size": retargeter_config.step_size,
        "visualize": retargeter_config.visualize,
        "debug": retargeter_config.debug,
        "w_nominal_tracking_init": retargeter_config.w_nominal_tracking_init,
    }
    if task_type == "climbing":
        kwargs["nominal_tracking_tau"] = retargeter_config.nominal_tracking_tau
    # body pairs kept apart, since the non-penetration constraint only pairs the robot with the ground or
    # object and the feet could otherwise cross
    _sc_pairs = (terms.self_collision if terms is not None else "").strip()
    if terms is not None and _sc_pairs:
        from holosoma_retargeting.config_types.retargeter import SelfCollisionConfig

        kwargs["self_collision"] = SelfCollisionConfig(
            enable=True,
            pairs=[(a, b) for a, b in (p.split(":") for p in _sc_pairs.split(","))],
            tolerance=terms.self_collision_tol,
        )
    return kwargs


def _hand_contact_specs(retargeter, terms: SolverTerms, roles: dict[str, tuple[str, ...]]) -> tuple:
    """Per-hand keypoints, collision geoms and wrist rows for the hand-on-thigh contact term.

    Returns:
        One ``(hand kp, ((hip kp, knee kp), ...), hand geoms, leg geoms, wrist rows, arm rows)`` per hand the source
        has; arm rows are the joints that move the hand but not the legs, the only ones the term may move.
    """
    names = list(retargeter.laplacian_match_links.keys())
    m = retargeter.robot_model
    # (hand, hip, knee) keypoint names per side, in the SMPL-H or the LAFAN1 naming
    chains = {}
    for side, a, b in (("left", "L", "Left"), ("right", "R", "Right")):
        for chain in ((f"{a}_Wrist", f"{a}_Hip", f"{a}_Knee"), (f"{b}Hand", f"{b}UpLeg", f"{b}Leg")):
            if all(n in names for n in chain):
                chains[side] = chain
                break
    thighs = tuple((names.index(u), names.index(k)) for _, u, k in chains.values())

    def geoms(side_bodies: list[str]) -> tuple[int, ...]:
        ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in side_bodies}
        missing = [b for b in side_bodies if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) < 0]
        if missing:
            raise ValueError(f"hand-contact bodies missing from the robot: {missing}")
        return tuple(g for g in range(m.ngeom) if m.geom_bodyid[g] in ids and m.geom_contype[g])

    hand_parts = [b.strip() for b in terms.hand_contact_hand_bodies.split(",") if b.strip()]
    leg_parts = [b.strip() for b in terms.hand_contact_leg_bodies.split(",") if b.strip()]
    legs = geoms([f"{s}_{b}" for s in ("left", "right") for b in leg_parts])

    def ancestors(bodies: list[str]) -> set[int]:
        out = set()
        for b in bodies:
            i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            while i > 0:
                out.add(i)
                i = m.body_parentid[i]
        return out

    leg_chain = ancestors([f"{s}_{b}" for s in ("left", "right") for b in leg_parts])
    specs = []
    for side, chain in chains.items():
        wrist = tuple(j for j in roles.get("wrist", ()) if j.startswith(side))
        arm_bodies = ancestors([f"{side}_{b}" for b in hand_parts]) - leg_chain
        arm = tuple(
            m.joint(j).name
            for j in range(m.njnt)
            if m.jnt_bodyid[j] in arm_bodies and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
        )
        specs.append(
            (
                names.index(chain[0]),
                thighs,
                geoms([f"{side}_{b}" for b in hand_parts]),
                legs,
                retargeter._resolve_joint_rows(wrist),
                retargeter._resolve_joint_rows(arm),
            )
        )
    return tuple(specs)


def initialize_robot_pose(
    task_type: TaskType,
    data_format: str,
    human_joints: np.ndarray,
    object_poses: np.ndarray,
    constants: SimpleNamespace,
    retargeter: InteractionMeshRetargeter,
    task_config: TaskConfig,
    augmentation: bool,
    save_dir: Path,
    task_name: str,
    augmentation_translation: np.ndarray | None = None,
    augmentation_rotation: float | None = 0.0,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Initialize robot pose (q_init, q_nominal) based on task.
    Returns qpos in MuJoCo order: [0:3] position, [3:7] quaternion, [7:] joints.
    Object poses are returned in MuJoCo order: [0:3] position, [3:7] quaternion.
    Args:
        task_type: Type of task
        data_format: Data format
        human_joints: Human joint positions
        object_poses: Object poses (assumed to be in format: [quat, pos] or [pos, quat])
        constants: Task constants
        retargeter: Retargeter instance
        task_config: Task configuration
        augmentation: Whether augmentation is enabled
        save_dir: Save directory path
        task_name: Task name
        augmentation_translation: Translation vector for augmentation (default: [0.2, 0.0, 0.0])
    Returns:
        Tuple of (q_init, q_nominal, object_poses_augmented, human_joints_modified, object_poses_modified)
        where qpos is in MuJoCo order and object_poses are in MuJoCo order
    """
    # Use default if not provided
    if augmentation_translation is None:
        augmentation_translation = _AUGMENTATION_TRANSLATION
    logger.info("Initializing robot pose")

    if task_type == "robot_only":
        q_init = _compute_q_init_base(task_type, data_format, human_joints, object_poses, constants)
        object_poses = convert_object_poses_to_mujoco_order(object_poses)
        return q_init, None, object_poses, human_joints, object_poses

    if task_type == "object_interaction":
        if augmentation:
            object_moving_frame_idx = extract_object_first_moving_frame(object_poses)
            object_poses_augmented = augment_object_poses(
                object_poses,
                object_moving_frame_idx,
                human_joints[0, 0, :],
                augmentation_translation,
                augmentation_rotation,
            )
            # Convert object_poses to MuJoCo order
            object_poses_augmented = convert_object_poses_to_mujoco_order(object_poses_augmented)
            object_poses = convert_object_poses_to_mujoco_order(object_poses)

            original_path = save_dir / f"{task_name}_original.npz"
            if not original_path.exists():
                raise FileNotFoundError(f"Original file not found: {original_path}. Run without --augmentation first.")

            data = np.load(str(original_path))
            q_nominal = data["qpos"]
            return q_nominal[0], q_nominal, object_poses_augmented, human_joints, object_poses
        object_poses_augmented = object_poses.copy()
        q_init = _compute_q_init_base(task_type, data_format, human_joints, object_poses, constants)
        # Convert object_poses to MuJoCo order
        object_poses = convert_object_poses_to_mujoco_order(object_poses)
        object_poses_augmented = convert_object_poses_to_mujoco_order(object_poses_augmented)
        return q_init, None, object_poses_augmented, human_joints, object_poses

    if task_type == "climbing":
        if augmentation:
            original_path = save_dir / f"{task_name}_original.npz"
            if not original_path.exists():
                raise FileNotFoundError(f"Original file not found: {original_path}. Run without --augmentation first.")

            data = np.load(str(original_path))
            q_nominal = data["qpos"]
            # Convert object_poses to MuJoCo order
            object_poses = convert_object_poses_to_mujoco_order(object_poses)
            return q_nominal[0], q_nominal, object_poses, human_joints, object_poses
        q_init = _compute_q_init_base(task_type, data_format, human_joints, object_poses, constants, retargeter)
        # Convert object_poses to MuJoCo order
        object_poses = convert_object_poses_to_mujoco_order(object_poses)
        return q_init, None, object_poses, human_joints, object_poses

    raise ValueError(f"Unknown task type: {task_type}")


def determine_output_path(
    task_type: TaskType,
    save_dir: Path,
    task_name: str,
    augmentation: bool,
) -> str:
    """Determine output file path based on task and augmentation.
    Args:
        task_type: Type of task
        save_dir: Save directory path
        task_name: Task name
        augmentation: Whether this is an augmentation run
    Returns:
        Output file path
    """
    if task_type == "robot_only":
        return str(save_dir / f"{task_name}.npz")
    if task_type in ("object_interaction", "climbing"):
        suffix = "_augmented" if augmentation else "_original"
        return str(save_dir / f"{task_name}{suffix}.npz")
    raise ValueError(f"Unknown task type: {task_type}")


# ----------------------------- Main -----------------------------


def main(cfg: RetargetingConfig) -> None:
    """Main retargeting pipeline.
    Args:
        cfg: Configuration arguments
    """
    # Validate configuration
    validate_config(cfg)

    robot = cfg.robot
    task_name = cfg.task_name
    task_type = cfg.task_type

    # Set defaults based on task type
    data_format: str = cfg.data_format or DEFAULT_DATA_FORMATS[task_type]
    save_dir = cfg.save_dir if cfg.save_dir is not None else Path(DEFAULT_SAVE_DIRS[task_type].format(robot=robot))
    data_path = cfg.data_path

    os.makedirs(save_dir, exist_ok=True)
    logger.info("Task: %s, Type: %s, Format: %s", task_name, task_type, data_format)
    logger.info("Data path: %s, Save dir: %s", data_path, save_dir)

    # Ensure configs match top-level selections
    if cfg.robot_config.robot_type != robot:
        cfg.robot_config = RobotConfig(robot_type=robot)

    if cfg.motion_data_config.robot_type != robot or cfg.motion_data_config.data_format != data_format:
        cfg.motion_data_config = MotionDataConfig(data_format=data_format, robot_type=robot)

    # Task-specific object setup: set default object_dir for climbing if not provided
    if task_type == "climbing" and cfg.task_config.object_dir is None:
        from dataclasses import replace

        cfg.task_config = replace(cfg.task_config, object_dir=data_path / task_name)

    constants = create_task_constants(
        robot_config=cfg.robot_config,
        motion_data_config=cfg.motion_data_config,
        task_config=cfg.task_config,
        task_type=task_type,
    )

    # Load motion data
    human_joints, object_poses, smpl_scale = load_motion_data(
        task_type, data_format, data_path, task_name, constants, cfg.motion_data_config
    )

    # Get toe names from motion data config (depends only on data_format)
    toe_names = cfg.motion_data_config.toe_names

    # Setup object data
    object_local_pts, object_local_pts_demo, object_urdf_path = setup_object_data(
        task_type,
        constants,
        cfg.task_config.object_dir,
        smpl_scale,
        cfg.task_config,
        cfg.augmentation,
        object_scale_augmented=_OBJECT_SCALE_AUGMENTED,
    )

    # Create retargeter
    terms = cfg.terms
    logger.info("Solver terms%s: %s", f" (preset {cfg.preset})" if cfg.preset else "", terms)
    retargeter_kwargs = build_retargeter_kwargs_from_config(
        cfg.retargeter, constants, object_urdf_path, task_type, terms
    )
    # per-window foot z-lock from precomputed stance windows (src/stance_windows.py), since xy sticking
    # alone never pulls a hovering source foot down to the surface
    _stick_path = data_path / task_name / f"{task_name}_foot_sticking.npz" if task_type == "climbing" else None
    if _stick_path is not None and _stick_path.exists():
        _sw = np.load(_stick_path, allow_pickle=True)
        if "windows_left" in _sw and "windows_right" in _sw:
            from holosoma_retargeting.config_types.retargeter import FootLockConfig

            # the anchored toe spheres (the stance detector's keypoint) must be in the sticking-link set
            # the Jacobians are built for
            _tc = retargeter_kwargs["task_constants"]
            for _toe in ("left_ankle_roll_sphere_5_link", "right_ankle_roll_sphere_5_link"):
                if _toe not in _tc.FOOT_STICKING_LINKS:
                    _tc.FOOT_STICKING_LINKS = [*_tc.FOOT_STICKING_LINKS, _toe]

            retargeter_kwargs["foot_lock"] = FootLockConfig(
                enable=True,
                windows={
                    "left": [tuple(w) for w in _sw["windows_left"]],
                    "right": [tuple(w) for w in _sw["windows_right"]],
                },
                tolerance=0.01,
                lock_links_substr="sphere_5",  # the toe sphere: one 3D-anchored point per foot, ankle roll stays free
            )
            logger.info("Foot z-lock windows: L %d / R %d", len(_sw["windows_left"]), len(_sw["windows_right"]))

    retargeter = InteractionMeshRetargeter(**retargeter_kwargs)
    retargeter.limb_retarget = terms.limb_retarget
    logger.info("Retargeter created")
    retargeter.teleport_guard = terms.teleport_guard
    if not terms.foot_sticking:
        retargeter.activate_foot_sticking = False
    roles = JOINT_ROLES.get(robot)
    # the G1 config's hand-tuned regularizers translated to the T1 and T2: a waist posture cost, and elbow
    # flexion capped to the same 2/3 of its range the G1's elbow gets
    if terms.manual_posture and roles is not None:
        _rows = retargeter._resolve_joint_rows(roles["waist"])
        retargeter.Q_diag[_rows] = terms.waist_cost
        # hip yaw's axis is nearly collinear with the thigh, so keypoints barely observe it
        _hy = terms.hip_yaw_cost
        if _hy > 0:
            retargeter.Q_diag[retargeter._resolve_joint_rows(roles["hip_yaw"])] = _hy
        # Shoulder_Pitch runs to -190 deg, so a hand in front is also reachable with the arm swung over
        # the back, and a posture cost makes that branch pay
        _sc = terms.shoulder_cost
        if _sc > 0:
            retargeter.Q_diag[retargeter._resolve_joint_rows(roles["shoulder_pitch"])] = _sc
        # Elbow_Pitch is the upper-arm twist: same hand position with the elbow apex either way
        _tw = terms.twist_cost
        if _tw > 0:
            retargeter.Q_diag[retargeter._resolve_joint_rows(roles["twist"])] = _tw
        # the T2's wrists sit past the last keypoint, so only this cost holds them
        if terms.wrist_cost > 0 and roles["wrist"]:
            retargeter.Q_diag[retargeter._resolve_joint_rows(roles["wrist"])] = terms.wrist_cost
        # a hip yaw range far past a human's lets the solve twist a leg around and make it up with roll and pitch
        if terms.hip_yaw_cap is not None:
            _rows_hy = retargeter._resolve_joint_rows(roles["hip_yaw"])
            retargeter.q_a_lb[_rows_hy] = np.maximum(retargeter.q_a_lb[_rows_hy], -terms.hip_yaw_cap)
            retargeter.q_a_ub[_rows_hy] = np.minimum(retargeter.q_a_ub[_rows_hy], terms.hip_yaw_cap)
        # past ~70 deg of extension the leg reaches its keypoints again flipped behind, with roll at its stop
        if terms.hip_extension_cap is not None:
            _rows_hp = retargeter._resolve_joint_rows(roles["hip_pitch"])
            retargeter.q_a_ub[_rows_hp] = np.minimum(retargeter.q_a_ub[_rows_hp], terms.hip_extension_cap)
        _cap = terms.elbow_cap
        if _cap is not None:
            _left = retargeter._resolve_joint_rows(roles["elbow"][:1])
            _right = retargeter._resolve_joint_rows(roles["elbow"][1:])
            retargeter.q_a_lb[_left] = np.maximum(retargeter.q_a_lb[_left], -_cap)
            retargeter.q_a_ub[_right] = np.minimum(retargeter.q_a_ub[_right], _cap)
        logger.info(
            "%s manual regularizers: waist cost %.2f, elbow flexion cap %s, hip yaw cap %s, hip extension cap %s",
            robot.upper(),
            retargeter.Q_diag[_rows][0],
            "the robot limit" if _cap is None else f"{_cap:.2f}",
            terms.hip_yaw_cap,
            terms.hip_extension_cap,
        )
    elif terms.hip_yaw_cap is not None or terms.hip_extension_cap is not None:
        logger.warning("Hip caps are off: they apply only with manual_posture on a robot with joint roles")

    # the root quaternion rows (qpos 3..6) otherwise get a knee's scalar smoothing, which lets the torso
    # swing frame to frame while the joints look smooth
    if terms.smooth_weight is not None:
        retargeter.smooth_weight = float(terms.smooth_weight)
    _rootw = terms.root_smooth
    if _rootw > 0 and retargeter.q_a_init_idx == -7:
        _sv = _smooth_rows(retargeter)
        _sv[3:7] = _rootw
        logger.info("Root-orientation smoothing weight: %.1f (joints %.2f)", _rootw, float(_sv[7]))

    # uniform velocity smoothing on every actuated joint (the per-joint weights below still override)
    _jsm = terms.joint_smooth
    if _jsm > 0 and retargeter.q_a_init_idx == -7:
        _smooth_rows(retargeter)[7:] = _jsm
        logger.info("Joint smoothing weight (all actuated): %.1f", _jsm)

    # the upper-arm twist (T1 Elbow_Pitch) is unobserved by keypoints and can flip between the two
    # elbow-swivel solutions in one frame
    _tws = terms.twist_smooth
    if _tws > 0 and retargeter.q_a_init_idx == -7:
        _smooth_rows(retargeter)[retargeter._resolve_joint_rows(roles["twist"] if roles else ())] = _tws
        logger.info("Twist-joint smoothing weight: %.1f", _tws)

    # self-collision shaping: per-iteration escape cap, soft margin repulsion
    retargeter.self_collision_escape = terms.self_collision_escape
    retargeter.self_collision_margin = terms.self_collision_margin
    retargeter.self_collision_margin_weight = terms.self_collision_margin_weight
    retargeter.foot_stack_clearance = terms.foot_stack_clearance
    retargeter.foot_stack_weight = terms.foot_stack_weight
    retargeter.ground_margin = terms.ground_margin
    retargeter.ground_margin_weight = terms.ground_margin_weight
    retargeter.body_contact_gain = terms.body_contact_gain
    retargeter.body_contact_root = terms.body_contact_root
    # straight-arm twist prior: weight fades to zero once the source elbow bends past ~25 deg
    _tp = terms.straight_twist_weight
    if _tp > 0 and roles is not None:
        _ang = joint_angle_targets(human_joints, retargeter.demo_joints, robot)
        _el, _er = roles["elbow"]
        if _el in _ang and _er in _ang:
            _bend = np.stack([np.abs(_ang[_el]), np.abs(_ang[_er])], 1)
            retargeter.twist_prior_seq = _tp * np.clip(1.0 - np.degrees(_bend) / 25.0, 0.0, 1.0)
            retargeter.twist_rows = [int(retargeter._resolve_joint_rows((n,))[0]) for n in roles["twist"]]
            logger.info(
                "Straight-arm twist prior: w=%.1f, active on %.0f%% of frames",
                _tp,
                100 * (retargeter.twist_prior_seq > 0).any(1).mean(),
            )
        else:
            logger.warning("Straight-arm twist prior is off: the %s source has no elbow chain", data_format)

    _apw = terms.arm_plane_weight
    if _apw > 0:
        _names = list(retargeter.laplacian_match_links.keys())
        _tri = [
            t
            for t in (
                ("L_Shoulder", "L_Elbow", "L_Wrist"),
                ("R_Shoulder", "R_Elbow", "R_Wrist"),
                ("LeftArm", "LeftForeArm", "LeftHand"),
                ("RightArm", "RightForeArm", "RightHand"),
            )
            if all(n in _names for n in t)
        ]
        retargeter.arm_plane_triples = tuple(_tri)
        retargeter.arm_plane_weight = _apw
        logger.info("Arm-plane term: w=%.1f on %d arms", _apw, len(_tri))

    if terms.leg_plane_weight > 0:
        _names = list(retargeter.laplacian_match_links.keys())
        _legs = [
            t
            for t in (
                ("L_Hip", "L_Knee", "L_Ankle"),
                ("R_Hip", "R_Knee", "R_Ankle"),
                ("LeftUpLeg", "LeftLeg", "LeftFoot"),
                ("RightUpLeg", "RightLeg", "RightFoot"),
            )
            if all(n in _names for n in t)
        ]
        retargeter.leg_plane_triples = tuple(_legs)
        retargeter.leg_plane_weight = terms.leg_plane_weight
        logger.info("Leg-plane term: w=%.1f on %d legs", terms.leg_plane_weight, len(_legs))
        if not _legs:
            logger.warning("Leg-plane term is off: the %s source has no hip-knee-ankle chain", data_format)

    if terms.pelvis_tilt_weight > 0:
        _pk = ("Hips", "Spine", "LeftUpLeg", "RightUpLeg")
        _hip_link = retargeter.laplacian_match_links.get("LeftUpLeg")
        if all(n in retargeter.demo_joints for n in _pk) and _hip_link is not None:
            _h, _s, _l, _r = (human_joints[:, retargeter.demo_joints.index(n)] for n in _pk)
            _lat = _l - _r
            _lat /= np.linalg.norm(_lat, axis=1, keepdims=True) + 1e-9
            _up = _s - _h
            _up -= (_up * _lat).sum(1, keepdims=True) * _lat
            _up /= np.linalg.norm(_up, axis=1, keepdims=True) + 1e-9
            _c = terms.pelvis_pitch_offset
            retargeter.pelvis_up_seq = np.cos(_c) * _up + np.sin(_c) * np.cross(_lat, _up)
            _bid = retargeter._body_id(_hip_link)
            retargeter.pelvis_body = retargeter.robot_model.body(retargeter.robot_model.body_parentid[_bid]).name
            retargeter.pelvis_tilt_weight = terms.pelvis_tilt_weight
            retargeter.pelvis_lat_seq = _lat
            retargeter.pelvis_yaw_weight = terms.pelvis_yaw_weight
            logger.info("Pelvis-tilt term: w=%.1f on %s", terms.pelvis_tilt_weight, retargeter.pelvis_body)
        else:
            logger.warning("Pelvis-tilt term is off: the %s source has no hips-spine and hip keypoints", data_format)

    if terms.arm_branch_err > 0:
        _map = retargeter.laplacian_match_links
        retargeter.arm_branch_pairs = tuple(
            (s, e, _map[s], _map[e])
            for s, e in (
                ("L_Shoulder", "L_Elbow"),
                ("R_Shoulder", "R_Elbow"),
                ("LeftArm", "LeftForeArm"),
                ("RightArm", "RightForeArm"),
            )
            if s in _map and e in _map
        )
        retargeter.arm_branch_err = terms.arm_branch_err
        retargeter.arm_branch_lookback = terms.arm_branch_lookback
        retargeter.arm_branch_weight = terms.arm_branch_weight
        logger.info("Arm-branch repair: %.0f deg on %d arms", terms.arm_branch_err, len(retargeter.arm_branch_pairs))

    if terms.hand_contact_weight > 0:
        retargeter.hand_contact_specs = _hand_contact_specs(retargeter, terms, JOINT_ROLES.get(robot, {}))
        retargeter.hand_contact_weight = terms.hand_contact_weight
        retargeter.hand_contact_range = terms.hand_contact_range
        retargeter.hand_contact_wrist_relax = terms.hand_contact_wrist_relax
        logger.info(
            "Hand-contact term: w=%.1f on %d hands", terms.hand_contact_weight, len(retargeter.hand_contact_specs)
        )

    # shoulder pitch/roll can overshoot the source arm's angular rate on fast arm motion
    _shs = terms.shoulder_smooth
    if _shs > 0 and retargeter.q_a_init_idx == -7:
        _shoulders = roles["shoulders"] if roles else ()
        _smooth_rows(retargeter)[retargeter._resolve_joint_rows(_shoulders)] = _shs
        logger.info("Shoulder smoothing weight: %.1f", _shs)

    _jaw = terms.joint_angle_weight
    if _jaw > 0 and roles is not None:
        retargeter.joint_angle_weight = _jaw
        retargeter.joint_angle_targets = joint_angle_targets(human_joints, retargeter.demo_joints, robot)
        # no keypoint observes the head (its joints lie on the neck axis), so lafan_source writes its angles
        _head = Path(data_path) / f"{task_name}_head.npy"
        if data_format == "lafan" and _head.exists():
            _yaw_pitch = np.load(_head)
            if len(_yaw_pitch) != len(human_joints):
                raise ValueError(f"{_head.name} has {len(_yaw_pitch)} frames but the source has {len(human_joints)}")
            _head_yaw, _head_pitch = roles["head"]
            retargeter.joint_angle_targets[_head_yaw] = _yaw_pitch[:, 0]
            retargeter.joint_angle_targets[_head_pitch] = _yaw_pitch[:, 1]
        if retargeter.joint_angle_targets:
            _m = {k: round(float(np.abs(v).mean()), 2) for k, v in retargeter.joint_angle_targets.items()}
            logger.info("Joint-angle tracking w=%.1f, source |angle| means: %s", _jaw, _m)
        else:
            logger.warning("Joint-angle tracking is off: the %s source has no hinge chains", data_format)

    # debug: record the mapped source points the solver actually optimizes against, so an overlay
    # shows the real targets rather than a reconstruction of them
    _dump = terms.dump_targets
    if _dump:
        retargeter._dump_targets = []
        logger.info("Dumping solver targets to %s", _dump)

    # convergence knobs, to tell under-convergence (fixed by more or larger steps) from the cost's optimum
    _ni = int(terms.n_iter)
    if _ni > 0:
        retargeter.solve_n_iter = _ni
    _ss = terms.step_size
    if _ss > 0:
        retargeter.step_size = _ss
    logger.info("Solve: n_iter=%s step_size=%.2f", _ni or "default", retargeter.step_size)

    retargeter.keypoint_track_weight = terms.keypoint_weight
    if terms.laplacian_weight is not None:
        retargeter.laplacian_weights = float(terms.laplacian_weight)
    retargeter.debug_terms = terms.debug_terms

    # acceleration damping costs nothing at constant velocity, so it smooths without dragging motion
    if not retargeter.foot_lock.enable and terms.accel_damp > 0:
        retargeter.accel_damp_weight = float(terms.accel_damp)
        logger.info(
            "Temporal smoothing: accel_damp=%.2f smooth=%s", retargeter.accel_damp_weight, retargeter.smooth_weight
        )

    # redundancy priors: without them the solve parks the arm and pelvis wherever the null space lands
    retargeter.joint_limit_barrier_weight = terms.joint_limit_weight
    retargeter.joint_limit_barrier_margin = terms.joint_limit_margin
    retargeter.joint_limit_barrier_margin_frac = terms.joint_limit_margin_frac
    _jl_joints = terms.joint_limit_joints.strip()
    retargeter.joint_limit_barrier_joints = tuple(_jl_joints.split(",")) if _jl_joints else None
    retargeter.pelvis_track_weight = terms.pelvis_weight
    retargeter.arm_reg_weight = terms.arm_weight
    retargeter.swing_ankle_weight = terms.swing_ankle_weight
    logger.info(
        "Redundancy priors: jl_w=%.1f margin=%.3f/%.2f pelvis=%.1f arm=%.1f swing_ankle=%.2f",
        retargeter.joint_limit_barrier_weight,
        retargeter.joint_limit_barrier_margin,
        retargeter.joint_limit_barrier_margin_frac,
        retargeter.pelvis_track_weight,
        retargeter.arm_reg_weight,
        retargeter.swing_ankle_weight,
    )

    if retargeter.foot_lock.enable and retargeter.q_a_init_idx == -7:
        # stance ankle roll gets velocity damping: with the toe anchored the lateral-lean null space flips
        _rolls = tuple(joints[-1] for joints in retargeter.task_constants.ANKLE_JOINTS.values())
        _smooth_rows(retargeter)[retargeter._resolve_joint_rows(_rolls)] = 3.0
        # heavier damping carries momentum through landings, overshooting the foot and root
        retargeter.accel_damp_weight = 1.0
        # position pins alone snap the ankle attitude the frame a stance window binds
        retargeter.foot_orient_weight = 30.0

    # Preprocess motion data
    if task_type == "robot_only":
        human_joints = preprocess_motion_data(human_joints, retargeter, toe_names, smpl_scale)
    elif task_type in {"object_interaction", "climbing"}:
        human_joints, object_poses, object_moving_frame_idx = preprocess_motion_data(
            human_joints,
            retargeter,
            toe_names,
            scale=smpl_scale,
            object_poses=object_poses,
            object_full_scale=terms.object_full_scale,
        )

    # Initialize robot pose
    q_init, q_nominal, object_poses_augmented, human_joints, object_poses = initialize_robot_pose(
        task_type,
        data_format,
        human_joints,
        object_poses,
        constants,
        retargeter,
        cfg.task_config,
        cfg.augmentation,
        save_dir,
        task_name,
        augmentation_translation=_AUGMENTATION_TRANSLATION,
    )

    # Per-clip toe-step cap from the source, so a genuinely fast kick or jump is not flattened while a toe
    # moving faster than the source itself counts as a teleport.
    _toe_idx = [retargeter.demo_joints.index(t) for t in toe_names]
    _steps = np.zeros((len(human_joints), 2))
    _steps[1:] = np.linalg.norm(np.diff(human_joints[:, _toe_idx], axis=0), axis=2)
    _steps = np.maximum(_steps, np.roll(_steps, 1, axis=0))  # 2-frame max: tolerate phase offsets
    toe_step_cap = np.maximum(DEFAULT_TOE_STEP_CAP, TOE_STEP_CAP_SOURCE_SCALE * _steps)

    # a precomputed stance file overrides the velocity heuristic, which misses stance feet that skate
    sticking_file = data_path / task_name / f"{task_name}_foot_sticking.npz" if task_type == "climbing" else None
    if sticking_file is not None and sticking_file.exists():
        _stick = np.load(sticking_file, allow_pickle=True)
        _mask = _stick["sticking"]  # (T, 2) bool for [left, right] toes at solver rate
        _toes = [str(t) for t in _stick["toe_names"]]
        foot_sticking_sequences = [
            {_toes[0]: bool(_mask[min(t, len(_mask) - 1), 0]), _toes[1]: bool(_mask[min(t, len(_mask) - 1), 1])}
            for t in range(len(human_joints))
        ]
        logger.info(
            "Loaded foot sticking override: %s (L %.0f%% / R %.0f%%)",
            sticking_file.name,
            100 * _mask[:, 0].mean(),
            100 * _mask[:, 1].mean(),
        )

        # Stance frames get the tight default cap: a planted foot has no licence to move fast.
        for _side, _k in (("windows_left", 0), ("windows_right", 1)):
            for _win in _stick[_side]:
                _s0, _s1 = max(int(_win[0]) - 1, 0), min(int(_win[1]) + 1, len(toe_step_cap) - 1)
                toe_step_cap[_s0 : _s1 + 1, _k] = DEFAULT_TOE_STEP_CAP
    else:
        foot_sticking_sequences = extract_foot_sticking_sequence_velocity(
            human_joints, retargeter.demo_joints, toe_names
        )

    retargeter.foot_step_max_seq = toe_step_cap
    # stance band follows the source toe's own per-frame travel (else a fixed 1 mm band)
    if terms.stick_band:
        retargeter.stick_tol_seq = np.maximum(_steps, retargeter.foot_sticking_tolerance)
    retargeter.toe_floor_clamp = terms.toe_clamp
    _map_names = list(retargeter.laplacian_match_links.keys())
    retargeter.toe_kp_indices = [_map_names.index(t) for t in toe_names if t in _map_names]
    retargeter.hip_kp_indices = [_map_names.index(n) for n in ("L_Hip", "R_Hip") if n in _map_names] or None
    retargeter.ankle_kp_indices = [_map_names.index(n) for n in ("L_Ankle", "R_Ankle") if n in _map_names] or None
    retargeter.foot_min_sep = terms.foot_min_sep
    _ankles = [n for n in ("L_Ankle", "R_Ankle", "LeftFoot", "RightFoot") if n in retargeter.demo_joints]
    if len(_ankles) == 2:
        retargeter.ankle_kp_cols = np.array([retargeter.demo_joints.index(n) for n in _ankles])
    # source foot heading from the ankle->toe direction, for the retargeter's foot-yaw term
    _fyw = terms.foot_yaw_weight
    if _fyw > 0 and len(_ankles) == 2:
        _fwd = human_joints[:, _toe_idx] - human_joints[:, retargeter.ankle_kp_cols]
        retargeter.foot_yaw_seq, retargeter.foot_yaw_scale_seq = InteractionMeshRetargeter.foot_heading(
            _fwd, terms.foot_yaw_fade
        )
        retargeter.foot_yaw_weight = _fyw
        logger.info("Foot heading term: w=%.1f", _fyw)
    logger.info(
        "Toe-step cap: default %.3f, per-clip max L %.3f / R %.3f m/frame",
        DEFAULT_TOE_STEP_CAP,
        toe_step_cap[:, 0].max(),
        toe_step_cap[:, 1].max(),
    )

    # Source sole planes, when the format supplies them, pin the foot pitch and roll the joint mapping
    # leaves free. Scaling and translation preserve normal directions, so they need no transform.
    sole_normal_file = data_path / f"{task_name}.npz"
    if sole_normal_file.exists():
        with np.load(str(sole_normal_file)) as source_npz:
            sole_normal = source_npz.get("sole_normal")
            source_npz_height = source_npz.get("sole_height")
        if sole_normal is not None:
            # The SMPL-derived sole normal reads toe-up on a planted foot: remove each foot's planted median
            # pitch (calib), force planted soles flat (flat), or leave it (off).
            _mode = terms.sole_planted
            if _mode != "off" and source_npz_height is not None:
                sole_normal = np.array(sole_normal, dtype=np.float64)
                _pl = (source_npz_height[: len(human_joints)] * smpl_scale) < 0.03
                _ank = [retargeter.demo_joints.index(n) for n in ("L_Ankle", "R_Ankle") if n in retargeter.demo_joints]
                for _kk in range(2):
                    _n = sole_normal[: len(human_joints), _kk]
                    if _mode == "flat":
                        _w = np.convolve(_pl[:, _kk].astype(np.float64), np.ones(5) / 5.0, mode="same")[:, None]
                        _n[:] = (1 - _w) * _n + _w * np.array([0.0, 0.0, 1.0])
                        continue
                    _fwd = human_joints[:, _toe_idx[_kk], :2] - human_joints[:, _ank[_kk], :2]
                    _fwd = np.concatenate([_fwd, np.zeros((len(_fwd), 1))], 1)
                    _fwd /= np.linalg.norm(_fwd, axis=1, keepdims=True) + 1e-9
                    _lat = np.cross(np.array([0.0, 0.0, 1.0]), _fwd)  # left-pointing lateral axis
                    _pitch = np.arcsin(np.clip(-(_n * _fwd).sum(1), -1.0, 1.0))  # toe-up positive
                    if _pl[:, _kk].sum() >= 5:
                        _bias = float(np.median(_pitch[_pl[:, _kk]]))
                        _c, _s = np.cos(_bias), np.sin(_bias)
                        # Rodrigues rotation of each normal about its own lateral axis by -bias
                        _n[:] = _n * _c + np.cross(_lat, _n) * _s + _lat * (_lat * _n).sum(1, keepdims=True) * (1 - _c)
                        logger.info(
                            "Sole-normal calibration: foot %d planted median pitch %.1f deg removed",
                            _kk,
                            np.degrees(_bias),
                        )
                sole_normal /= np.linalg.norm(sole_normal, axis=-1, keepdims=True) + 1e-9
            retargeter.sole_normal_seq = sole_normal
            retargeter.sole_normal_weight = terms.sole_weight
            # heights are source-scale like the keypoints, and the clamp keeps a noisy source frame from
            # commanding the sole below the floor
            retargeter.sole_height_seq = np.maximum(source_npz_height * smpl_scale, 0.0)
            retargeter.sole_height_weight = terms.sole_height_weight
            tilt = np.degrees(np.arccos(np.clip(sole_normal[..., 2], -1.0, 1.0)))
            logger.info(
                "Sole-orientation matching: weight %.1f, source tilt median %.1f deg",
                retargeter.sole_normal_weight,
                float(np.median(tilt)),
            )

        # the SMPL toe joint sits above the sole while the robot's toe sphere is the sole, so the targets
        # drop by the planted source toe's height above the robot's (after any limb rescale)
        if terms.foot_calib and source_npz_height is not None:
            planted = (source_npz_height[: len(human_joints)] * smpl_scale) < 0.03
            _rm, _rd = retargeter.robot_model, retargeter.robot_data
            _rd.qpos[:] = 0.0
            _rd.qpos[3] = 1.0
            mujoco.mj_forward(_rm, _rd)
            _bz = lambda n: float(_rd.xpos[mujoco.mj_name2id(_rm, mujoco.mjtObj.mjOBJ_BODY, n), 2])  # noqa: E731
            toe_z = []
            for k, side in enumerate(("left", "right")):
                sole_z = min(_bz(n) for n in constants.SOLE_LINKS[side]) - 0.005
                robot_toe = retargeter.laplacian_match_links.get(toe_names[k])
                if robot_toe is not None and planted[:, k].sum() >= 5:
                    j = retargeter.demo_joints.index(toe_names[k])
                    toe_z.append(float(np.median(human_joints[planted[:, k], j, 2])) - (_bz(robot_toe) - sole_z))
            if toe_z:
                retargeter.ground_kp_offset = float(np.mean(toe_z))
                logger.info(
                    "Foot keypoint calibration: planted toe target %.1f mm above the robot toe",
                    1000 * retargeter.ground_kp_offset,
                )

    # The ball keeps its real radius while the human shrinks, so scaled feet would end up inside it. A
    # splined sidecar is preferred over the low-fidelity raw Soccer-X track.
    ball_file = data_path / f"{task_name}.ball_smooth.npz"
    if not ball_file.exists():
        ball_file = data_path / f"{task_name}.ball.npz"
    if ball_file.exists():
        with np.load(str(ball_file)) as ball_npz:
            ball_pos = ball_npz["soccer_pos"].astype(np.float64)
            ball_gap = ball_npz.get("ball_gap")
        raw_file = data_path / f"{task_name}.ball.npz"
        if ball_gap is None and ball_file != raw_file and raw_file.exists():
            with np.load(str(raw_file)) as raw_npz:
                ball_gap = raw_npz.get("ball_gap")
        if len(ball_pos) == len(human_joints):
            retargeter.ball_radius = ball_contact.BALL_RADIUS_M
            retargeter.ball_seq = ball_contact.to_solver_frame(ball_pos, smpl_scale, retargeter.ball_radius)
            retargeter.ball_foot_points = ball_contact.foot_surface_points(retargeter.robot_model, constants.FOOT_LINKS)
            retargeter.ball_weight = terms.ball_weight
            if ball_gap is not None:
                retargeter.ball_clearance_seq = ball_contact.target_clearance(
                    ball_gap.astype(np.float64),
                    terms.ball_band if terms.ball_band is not None else ball_contact.BALL_CLEARANCE_BAND_M,
                )
            tracked = np.isfinite(retargeter.ball_seq).all(axis=1)
            logger.info(
                "Ball clearance: weight %.0f, radius %.3f m, source clearance %s, %.0f%% of frames tracked",
                retargeter.ball_weight,
                retargeter.ball_radius,
                "yes" if ball_gap is not None else "missing (non-penetration only)",
                100 * float(tracked.mean()),
            )
            # optionally hold the entry distance through each detected dribble contact with a hard radial
            # band, which the soft clearance cost cannot enforce against solver noise
            if terms.ball_constraint:
                _segs = []
                # J_OC_dict in the solver is keyed by source keypoint names, not robot links
                for _toe_j, _toe_link in ((10, "L_Foot"), (11, "R_Foot")):
                    _d = np.linalg.norm(human_joints[:, _toe_j] - retargeter.ball_seq, axis=1)
                    _enter, _exit = 0.16 * smpl_scale, 0.22 * smpl_scale
                    _in, _s0, _r0, _n = False, 0, 0.0, len(_d)
                    for _t in range(_n):
                        if not np.isfinite(_d[_t]):
                            continue  # dropout frames neither enter nor leave a contact
                        if not _in and _d[_t] < _enter:
                            _in, _s0, _r0 = True, _t, float(_d[_t])
                        elif _in and (_d[_t] > _exit or _t == _n - 1):
                            _segs.append((_toe_link, _s0, _t if _d[_t] > _exit else _t + 1, _r0))
                            _in = False
                retargeter.ball_track = retargeter.ball_seq
                retargeter.ball_contacts = tuple(_segs)
                logger.info(
                    "Ball contact hold: %d segment(s): %s",
                    len(_segs),
                    [(link.split("_")[0], a, b, round(r, 3)) for link, a, b, r in _segs],
                )
        else:
            logger.warning(
                "Ball sidecar has %d frames for %d source frames; skipping the ball term",
                len(ball_pos),
                len(human_joints),
            )

    # Task-specific foot sticking adjustments
    if task_type == "object_interaction":
        # Disable initial sticking
        foot_sticking_sequences[0][toe_names[0]] = False
        foot_sticking_sequences[0][toe_names[1]] = False

    # Determine output path
    dest_res_path = determine_output_path(task_type, save_dir, task_name, cfg.augmentation)

    # Retarget motion
    logger.info("Starting retargeting...")
    retargeter.retarget_motion(
        human_joint_motions=human_joints,
        object_poses=object_poses,
        object_poses_augmented=object_poses_augmented,
        object_points_local_demo=object_local_pts_demo,
        object_points_local=object_local_pts,
        foot_sticking_sequences=foot_sticking_sequences,
        q_a_init=q_init,
        q_nominal_list=q_nominal,
        original=not cfg.augmentation,
        dest_res_path=dest_res_path,
    )
    if terms.dump_targets and retargeter._dump_targets is not None:
        np.save(terms.dump_targets, np.asarray(retargeter._dump_targets))
        logger.info("Wrote %d target frames", len(retargeter._dump_targets))
    logger.info("Retargeting complete. Results saved to: %s", dest_res_path)

    if cfg.retargeter.debug:
        input("Press Enter to exit ...")


def parse_config(argv: list[str] | None = None) -> RetargetingConfig:
    """Parse the CLI with ``--preset``'s terms as the defaults, so every explicit ``--terms.*`` value wins.

    Args:
        argv: Command-line arguments, or None for ``sys.argv[1:]``.

    Returns:
        The parsed config.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", default=None)
    preset = pre.parse_known_args(argv)[0].preset
    default = RetargetingConfig(preset=preset, terms=preset_terms(preset))
    return tyro.cli(RetargetingConfig, default=default, args=argv)


if __name__ == "__main__":
    main(parse_config())
