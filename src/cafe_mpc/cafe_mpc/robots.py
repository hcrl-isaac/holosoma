"""The Booster T1 and T2 as MPC plants: motor constants, contact frames and tracking weights."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin
from scipy.spatial import ConvexHull, Delaunay

from cafe_mpc._core import Plant

MODELS = Path(__file__).resolve().parents[2] / "holosoma_retargeting/holosoma_retargeting/models"
SOLE_RADIUS = 0.005
"""Radius (m) of the sole spheres whose centers are the contact frames, in both robots' models."""


@dataclass(frozen=True)
class RobotCfg:
    """What the MPC needs to know about a robot; dict keys are joint-name regexes."""

    urdf: Path
    xml: Path
    palms: tuple[str, str]
    armature: dict[str, float]
    joint_weight: dict[str, float]
    """Pose tracking weight per joint; unmatched joints take 1."""
    wrist_joints: str = ""
    """Regex over the wrist joints that bend the hand, pulled toward straight while the hands hold nothing."""
    effort: dict[str, float] = field(default_factory=dict)
    """Torque limits (N m) that replace the URDF's."""
    palm_links: tuple[str, str] | None = None
    """Left and right links that carry the palms, for robots that hold boxes between them."""
    grip_points: tuple[tuple[float, float, float], ...] = ()
    """Four points of the left hand that rest on a flat face, in its palm link with the face toward -z; the right
    hand mirrors y."""
    self_parts: dict[str, str] = field(default_factory=dict)
    """Body parts the planner keeps apart, as a regex over link names; ``{s}`` stands for left or right."""
    self_pairs: tuple[tuple[str, str], ...] = ()
    """Pairs of parts to keep apart; a part paired with itself means its left copy against its right."""
    self_cross_pairs: tuple[tuple[str, str], ...] = ()
    """Pairs of parts kept apart only across sides, for parts joined on the same side."""
    self_radius: dict[str, float] = field(default_factory=dict)
    """Largest self-contact sphere (m) per part, smaller for thin parts it would stick far out of; default 0.045."""
    hand_link: str = ""
    """Link carrying the fist the robot can stand on, with ``{s}`` for left or right; empty for none."""
    fist_points: tuple[tuple[float, float, float], ...] = ()
    """Four points just inside the left fist's end face, in its ``hand_link``, taken as two edges of two; the right
    fist mirrors y."""
    rest_edges: dict[str, tuple[tuple[str, tuple[float, float, float]], ...]] = field(default_factory=dict)
    """Edges the planner can rest on besides soles and fists, as two (link, point) each that touch the floor together,
    points 5 mm inside the surface; a ``{s}`` link gives a left edge and a right one mirrored in y."""
    heel: tuple[int, int] = (1, 2)
    toe: tuple[int, int] = (3, 4)

    def sole_frames(self) -> list[list[str]]:
        """Contact frames grouped by the edge that lands together: left heel, left toe, right heel, right toe."""
        return [
            [f"{side}_foot_sphere_{i}_link" for i in edge]
            for side in ("left", "right")
            for edge in (self.heel, self.toe)
        ]

    def fist_frames(self) -> list[list[str]]:
        """Contact frames of the fists' end faces, two edges per side, left first; empty for robots without."""
        if not self.fist_points:
            return []
        return [[f"{side}_fist_{k}", f"{side}_fist_{k + 1}"] for side in ("left", "right") for k in (0, 2)]

    def rest_points(self) -> list[tuple[str, str, np.ndarray]]:
        """(frame, link, point) of every fist and rest-edge frame, in contact-frame order."""
        out = []
        for side in ("left", "right") if self.fist_points else ():
            for k, point in enumerate(self.fist_points):
                out.append((f"{side}_fist_{k}", self.hand_link.format(s=side), _mirror(point, side)))
        for name, edge in self.rest_edges.items():
            sided = any("{s}" in link for link, _ in edge)
            for side in ("left", "right") if sided else ("left",):
                for k, (link, point) in enumerate(edge):
                    frame = f"{side}_{name}_{k}" if sided else f"{name}_{k}"
                    out.append((frame, link.format(s=side), _mirror(point, side)))
        return out

    def contact_frames(self) -> list[list[str]]:
        """Every edge the planner can stand on: the soles, the fists, then the rest edges."""
        extra = [f for f, _, _ in self.rest_points()]
        return self.sole_frames() + [extra[k : k + 2] for k in range(0, len(extra), 2)]


def _mirror(point: tuple[float, float, float], side: str) -> np.ndarray:
    return np.array(point) * [1, 1 if side == "left" else -1, 1]


def pin_model(cfg: RobotCfg) -> pin.Model:
    """The robot's URDF as a floating-base Pinocchio model, with its fist and rest-edge contact frames added."""
    model = pin.buildModelFromUrdf(str(cfg.urdf), pin.JointModelFreeFlyer())
    for name, link, point in cfg.rest_points():
        parent = model.getFrameId(link)
        frame = model.frames[parent]
        placement = frame.placement * pin.SE3(np.eye(3), point)
        model.addFrame(pin.Frame(name, frame.parentJoint, parent, placement, pin.FrameType.OP_FRAME))
    return model


def per_joint(names: list[str], table: dict[str, float], default: np.ndarray | float) -> np.ndarray:
    """Values of the first regex in ``table`` that fully matches each joint, or ``default``."""
    out = np.broadcast_to(np.asarray(default, dtype=float), len(names)).copy()
    for i, name in enumerate(names):
        for pattern, value in table.items():
            if re.fullmatch(pattern, name):
                out[i] = value
                break
    return out


# motor constants: hcrl_isaaclab assets/t1.py (MUJOCO_ARMATURE, left-right means) and assets/t2.py (T2_MOTORS)
ROBOTS: dict[str, RobotCfg] = {
    "t1": RobotCfg(
        urdf=MODELS / "t1/t1_23dof.urdf",
        xml=MODELS / "t1/t1_23dof.xml",
        palms=("left_hand_sphere_link", "right_hand_sphere_link"),
        hand_link="{s}_hand_link",
        # 5 mm inside the end face of the fist mesh, which reaches y = 0.246
        fist_points=((0.015, 0.241, 0.015), (-0.015, 0.241, 0.015), (0.015, 0.241, -0.015), (-0.015, 0.241, -0.015)),
        armature={
            "AAHead_yaw": 0.0483,
            "Head_pitch": 0.0089,
            ".*_Shoulder_Pitch": 0.036,
            ".*_Shoulder_Roll": 0.035,
            ".*_Elbow_Pitch": 0.0316,
            ".*_Elbow_Yaw": 0.0295,
            ".*_Hip_Pitch": 0.0587,
            ".*_Hip_Roll": 0.0625,
            ".*_Knee_Pitch": 0.0525,
            ".*_Ankle_Pitch": 0.07,
            ".*_Ankle_Roll": 0.0215,
        },
        effort={".*_Ankle_Pitch": 24.0, ".*_Ankle_Roll": 12.0},
        joint_weight={".*_Ankle_.*": 0.2, "Waist": 2.0},
    ),
    "t2": RobotCfg(
        urdf=MODELS / "t2/t2_31dof.urdf",
        xml=MODELS / "t2/t2_31dof.xml",
        palms=("left_palm_link", "right_palm_link"),
        palm_links=("left_wrist_roll_link", "right_wrist_roll_link"),
        hand_link="{s}_wrist_roll_link",
        fist_points=(
            (0.001, 0.0704, -0.0151),
            (0.0935, 0.1073, -0.0145),
            (0.0335, 0.2088, -0.0184),
            (-0.033, 0.2013, -0.0163),
        ),
        # heel of the palm, then the tips of the thumb, index and pinky
        grip_points=(
            (0.001, 0.0704, -0.0201),
            (0.0935, 0.1073, -0.0195),
            (0.0335, 0.2088, -0.0234),
            (-0.033, 0.2013, -0.0213),
        ),
        armature={
            ".*head.*": 0.007209,
            ".*_shoulder_pitch_joint": 0.017,
            ".*_shoulder_roll_joint|.*_elbow_.*": 0.0137,
            ".*_wrist_.*": 0.007209,
            "waist_pitch_joint": 0.03951,
            "waist_roll_joint": 0.05241,
            "waist_yaw_joint|.*_hip_.*|.*_knee_.*": 0.0281,
            ".*_ankle_pitch_joint": 0.03589,
            ".*_ankle_roll_joint": 0.01334,
        },
        joint_weight={".*_ankle_.*": 0.2, "waist_.*": 2.0},
        wrist_joints=r".*_wrist_(pitch|yaw)_joint",
        self_parts={
            "hand": r"{s}_(wrist_.*|.*_(metacarpal|proximal|distal))_link",
            "elbow": r"{s}_elbow_.*_link",
            "head": r"head_.*_link",
            "trunk": r"trunk|waist_.*_link",
            "chest": r"trunk",
            "thigh": r"{s}_hip_.*_link",
            "shin": r"{s}_knee_.*_link",
            "foot": r"{s}_ankle_.*_link",
        },
        self_pairs=(
            ("hand", "head"),
            ("hand", "trunk"),
            ("hand", "thigh"),
            ("hand", "shin"),
            ("hand", "foot"),
            ("hand", "hand"),
            ("elbow", "thigh"),
            ("elbow", "shin"),
            ("shin", "shin"),
            ("foot", "foot"),
            ("thigh", "chest"),
            ("thigh", "thigh"),
        ),
        self_cross_pairs=(("foot", "shin"),),
        self_radius={"foot": 0.025},
        # kneecaps and buttocks, where the LAFAN1 retargets kneel and sit; each edge is a pair across the body part,
        # since a pair along a limb would pin its far end to the floor as well
        rest_edges={
            "kneecap": (
                ("{s}_knee_pitch_link", (0.063, -0.015, 0.002)),
                ("{s}_knee_pitch_link", (0.063, 0.025, 0.002)),
            ),
            "seat": (
                ("left_hip_pitch_link", (-0.053, 0.06, -0.034)),
                ("right_hip_pitch_link", (-0.053, -0.06, -0.034)),
            ),
        },
    ),
}


def _solid_points(model: mujoco.MjModel, g: int, step: float) -> np.ndarray:
    """Grid points inside collision shape ``g`` (a mesh's convex hull), in its body's frame."""
    kind, size = mujoco.mjtGeom(int(model.geom_type[g])), model.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        a = model.mesh_vertadr[model.geom_dataid[g]]
        hull = model.mesh_vert[a : a + model.mesh_vertnum[model.geom_dataid[g]]].astype(float)
        lo, hi = hull.min(0), hull.max(0)
    else:
        r, h = size[0], size[1]
        lo = -np.array({mujoco.mjtGeom.mjGEOM_BOX: size, mujoco.mjtGeom.mjGEOM_SPHERE: [r, r, r]}.get(kind, [r, r, h]))
        lo = lo - (r if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0) * np.array([0, 0, 1])
        hi = -lo
    axes = [np.linspace(lo[k], hi[k], max(2, int(np.ceil((hi[k] - lo[k]) / step)) + 1)) for k in range(3)]
    p = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        p = np.vstack([p[Delaunay(hull).find_simplex(p) >= 0], hull])
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        p = p[np.linalg.norm(p, axis=1) <= size[0] + 1e-9]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        p = p[np.linalg.norm(p[:, :2], axis=1) <= size[0] + 1e-9]
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        p = p[np.linalg.norm(p - np.clip(p, [0, 0, -size[1]], [0, 0, size[1]]), axis=1) <= size[0] + 1e-9]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[g])
    return p @ rot.reshape(3, 3).T + model.geom_pos[g]


def _cover(points: np.ndarray, radius: float) -> list[tuple[np.ndarray, float]]:
    """Spheres covering ``points``, split along their longest spread until each is at most ``radius``."""
    center = points.mean(0)
    r = np.linalg.norm(points - center, axis=1).max()
    if r <= radius or len(points) < 2:
        return [(center, float(r))]
    axis = np.linalg.svd(points - center, full_matrices=False)[2][0]
    t = (points - center) @ axis
    cut = np.median(t)
    if not (t < cut).any() or not (t >= cut).any():
        return [(center, float(r))]
    return _cover(points[t < cut], radius) + _cover(points[t >= cut], radius)


@functools.lru_cache
def fit_spheres(xml: Path, radius: float = 0.045, step: float = 0.008) -> dict[str, list[tuple[np.ndarray, float]]]:
    """Spheres covering every collision shape of every link, in that link's frame.

    Args:
        xml: The robot's MJCF; collision shapes are its geoms with a nonzero contype.
        radius: Largest sphere (m); larger shapes are split.
        step: Grid spacing (m) of the points the spheres must cover.

    Returns:
        Spheres (center, radius) by link name.
    """
    model = mujoco.MjModel.from_xml_path(str(xml))
    out: dict[str, list[tuple[np.ndarray, float]]] = {}
    for g in range(model.ngeom):
        if model.geom_contype[g] and model.geom_bodyid[g]:
            name = model.body(model.geom_bodyid[g]).name
            points = _solid_points(model, g, step)
            hull = ConvexHull(points, qhull_options="QJ").equations
            # a sphere wholly inside its shape is never the first thing touched
            out.setdefault(name, []).extend(
                (c, r) for c, r in _cover(points, radius) if -(hull[:, :3] @ c + hull[:, 3]).max() < r
            )
    return out


def add_spheres(plant: Plant, cfg: RobotCfg) -> int:
    """Add spheres covering the robot's self-contact parts, and the pairs to keep apart.

    Returns:
        The number of sphere pairs.
    """
    ids: dict[str, list[tuple[str, int]]] = {}
    for part, pattern in cfg.self_parts.items():
        spheres = fit_spheres(cfg.xml, cfg.self_radius.get(part, 0.045))
        for side in ("left", "right") if "{s}" in pattern else ("",):
            for link in [n for n in spheres if re.fullmatch(pattern.format(s=side), n)]:
                ids.setdefault(part, []).extend((side, plant.add_sphere(link, c, r)) for c, r in spheres[link])
    n = 0
    pairs = [(a, b, a == b) for a, b in cfg.self_pairs] + [(a, b, True) for a, b in cfg.self_cross_pairs]
    for a, b, cross in pairs:
        for side_a, i in ids[a]:
            for side_b, j in ids[b]:
                if (side_a == side_b) if cross and a != b else (cross and not (side_a == "left" and side_b == "right")):
                    continue
                plant.add_sphere_pair(i, j)
                n += 1
    return n


def make_plant(
    cfg: RobotCfg, friction: float = 0.7, object_mass: float = 0.0, object_inertia: np.ndarray | None = None
) -> tuple[Plant, list[list[int]]]:
    """Build the plant with its sole contacts.

    Args:
        cfg: The robot.
        friction: Sole friction coefficient the forces must respect.
        object_mass: Mass (kg) of a free object to add; 0 adds none.
        object_inertia: Its principal moments (kg m^2).

    Returns:
        The plant, tracking every sole frame then both palms as points, and contact ids grouped as
        :meth:`RobotCfg.sole_frames`.
    """
    plant = Plant(str(cfg.urdf), object_mass, np.zeros(3) if object_inertia is None else object_inertia)
    names = plant.joint_names
    plant.armature = per_joint(names, cfg.armature, 0.0)
    plant.effort_limit = per_joint(names, cfg.effort, plant.effort_limit)
    floor = np.array([0.0, 0.0, SOLE_RADIUS])
    for name, link, point in cfg.rest_points():
        plant.add_frame(name, link, point)
    edges = [[plant.add_contact(f, point2=floor, friction=friction) for f in edge] for edge in cfg.contact_frames()]
    for frame in [f for edge in cfg.contact_frames() for f in edge] + list(cfg.palms):
        plant.add_point(frame)
    add_spheres(plant, cfg)
    return plant, edges
