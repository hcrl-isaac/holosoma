"""Kinematic retargets as MPC references: resampling, velocities, and a contact schedule read off the soles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation, RotationSpline

from cafe_mpc.robots import SOLE_RADIUS, RobotCfg, pin_model


@dataclass
class ContactCfg:
    """When a sole edge counts as planted."""

    height: float = 0.025
    """Height (m) of the edge's lower corner below which it may be planted."""
    speed: float = 0.35
    """Speed (m/s) of the edge below which it may be planted."""
    flat_height: float = 0.05
    """Height (m) below which an edge follows its foot's other, planted edge, if it is also hardly moving."""
    flat_speed: float = 0.12
    """Vertical speed (m/s) that counts as hardly moving: a hovering heel, not one rolling up or down."""
    support: float = 0.5
    """Vertical force (body weights) the center of mass needs above which some edge must be planted."""
    support_height: float = 0.06
    """Height (m) up to which the lowest edge is planted to supply it, however fast the retarget slides it."""
    brace_margin: float = 0.03
    """How far (m) inside the planted edges the center of mass must be in floor work before no more are planted."""
    min_time: float = 0.08
    """Shortest stance or swing (s) of an edge; shorter ones merge into their surroundings."""
    drag: float = 0.1
    """Distance (m) a planted foot's corners may slide or pivot in the retarget before a step is added for it."""
    step_time: float = 0.24
    """Duration (s) of an added step."""
    step_height: float = 0.03
    """Height (m) of an added step."""


@dataclass
class BoxTrack:
    """When and where a box is touched."""

    held: np.ndarray
    """Palms on the box, both at once, shape (T,)."""
    resting: np.ndarray
    """Box corners on the floor, shape (T, 8), ordered as ``box.corners``."""
    faces: tuple[tuple[int, int], tuple[int, int]]
    """Axis and sign of the face each palm holds."""
    grip: np.ndarray
    """Where each pad sits on its face, in the box's frame, per step: where it lands as the current or next grasp
    starts, shape (T, 2, 4, 3)."""


@dataclass
class Reference:
    """A clip at the MPC step, in Pinocchio's convention (quaternion xyzw, base velocity in the base frame)."""

    dt: float
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    points: np.ndarray
    """Tracked points, shape (T, points, 3): the sole frames, then the palms."""
    planted: np.ndarray
    """Planted edges, shape (T, edges), ordered as ``RobotCfg.contact_frames``."""
    box: BoxTrack | None = None
    """The box's contacts; ``q``, ``v`` and ``a`` then end with its free-floating pose and motion."""

    def __len__(self) -> int:
        return len(self.q)


def load_qpos(path: Path, cfg: RobotCfg, joint_names: list[str]) -> tuple[np.ndarray, float]:
    """Read a retarget as (T, 7 + joints) in Pinocchio order.

    Args:
        path: A holosoma ``.npz`` (MuJoCo ``qpos``) or a ``.csv`` with named columns at 30 fps.
        cfg: The robot, whose MJCF gives an ``.npz``'s joint order.
        joint_names: Joint order to return.

    Returns:
        The configurations and their frame rate.
    """
    if path.suffix == ".csv":
        with path.open() as f:
            columns = f.readline().strip().split(",")
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        return data[:, [columns.index(c) for c in ("x", "y", "z", "qx", "qy", "qz", "qw", *joint_names)]], 30.0
    data = np.load(path, allow_pickle=False)
    qpos = data["qpos"]
    model = mujoco.MjModel.from_xml_path(str(cfg.xml))
    order = [model.joint(i).name for i in range(1, model.njnt)]
    joints = qpos[:, 7 : 7 + len(order)][:, [order.index(n) for n in joint_names]]
    return np.hstack([qpos[:, :3], qpos[:, [4, 5, 6, 3]], joints]), float(data["fps"])


def load_object(path: Path, n_joints: int) -> np.ndarray:
    """Object position and quaternion xyzw, shape (T, 7), that follow the joints in a holosoma ``.npz``."""
    pose = np.load(path, allow_pickle=False)["qpos"][:, 7 + n_joints :]
    if pose.shape[1] != 7:
        raise ValueError(f"{path} has no object")
    return pose[:, [0, 1, 2, 4, 5, 6, 3]]


# SMPL-H joint indices of each hand's index, middle, pinky and ring knuckles, left first: nearest the pads' center
SOURCE_PALMS = ((18, 21, 24, 27), (37, 40, 43, 46))


def load_hands(path: Path) -> np.ndarray:
    """Source hand centers (mean knuckle), shape (T, 2, 3), from the scaled SMPL-H joints a holosoma ``.npz`` keeps."""
    joints = np.load(path, allow_pickle=False)["human_joints"]
    if joints.shape[1] != 52:
        raise ValueError(f"{path} has {joints.shape[1]} source joints, not the 52 of SMPL-H with hands")
    return np.stack([joints[:, list(idx)].mean(1) for idx in SOURCE_PALMS], axis=1)


def _inside(points: np.ndarray, at: np.ndarray, margin: float) -> bool:
    """Whether ``at`` lies at least ``margin`` inside the convex hull of the 2D ``points``."""
    if len(points) < 3:
        return False
    try:
        eq = ConvexHull(points).equations
    except QhullError:
        return False
    return bool((eq[:, :2] @ at + eq[:, 2] <= -margin).all())


def _brace(
    planted: np.ndarray, points: np.ndarray, height: np.ndarray, com: np.ndarray, n_paired: int, contact: ContactCfg
) -> None:
    """In floor work, plant the lowest free edges until the center of mass is over what is planted.

    Args:
        planted: (T, E) flags, changed in place.
        points: (T, E, 2, 3) edge points; height: (T, E) edge heights (m); com: (T, 3).
        n_paired: Edges that are soles or fists; the rest are rest edges, whose nearness to the floor marks floor work.
    """
    for t in np.flatnonzero((height[:, n_paired:] < contact.support_height).any(1)):
        while not _inside(points[t, planted[t], :, :2].reshape(-1, 2), com[t, :2], contact.brace_margin):
            free = np.flatnonzero(~planted[t] & (height[t] < contact.support_height))
            if not len(free):
                break
            planted[t, free[np.argmin(height[t, free])]] = True


def _debounce(flag: np.ndarray, length: int) -> np.ndarray:
    """Flip runs shorter than ``length``, shortest first, leaving the first and last runs alone."""
    flag = flag.copy()
    while True:
        edges = np.flatnonzero(np.diff(flag.astype(int))) + 1
        if len(edges) < 2:
            return flag
        runs = np.diff(edges)
        i = int(np.argmin(runs))
        if runs[i] >= length:
            return flag
        flag[edges[i] : edges[i + 1]] = ~flag[edges[i]]


def _add_steps(planted: np.ndarray, points: np.ndarray, com: np.ndarray, dt: float, cfg: ContactCfg) -> None:
    """Replace long drags of a planted foot by steps, taken while the other foot stands; edits both arrays in place."""
    n = round(cfg.step_time / dt)
    margin = round(cfg.min_time / dt)
    lift = cfg.step_height * np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2
    corners = points[:, :8].reshape(-1, 2, 4, 3).copy()
    stand = lambda foot: planted[:, 2 * foot : 2 * foot + 2].any(1)  # noqa: E731
    anchor = [0, 0]
    for t in range(1, len(planted)):
        for foot in (0, 1):
            if not planted[t, 2 * foot : 2 * foot + 2].any():
                anchor[foot] = t + 1
                continue
            path = corners[t, foot, :, :2] - corners[min(anchor[foot], t), foot, :, :2]
            if np.linalg.norm(path, axis=1).max() < cfg.drag:
                continue
            # lift where the center of mass is nearest the standing foot
            other = stand(1 - foot)
            starts = [
                a
                for a in range(anchor[foot] + margin, t - n // 2)
                if a + n + margin < len(planted) and other[a - margin : a + n + margin].all()
            ]
            if not starts:
                continue
            away = np.linalg.norm(com[:, :2] - corners[:, 1 - foot, :, :2].mean(1), axis=1)
            a = min(starts, key=lambda a: away[a : a + n].mean())
            planted[a : a + n, 2 * foot : 2 * foot + 2] = False
            points[a : a + n, 4 * foot : 4 * foot + 4, 2] += lift[:, None]
            anchor[foot] = a + n


def make_reference(
    qpos: np.ndarray,
    fps: float,
    cfg: RobotCfg,
    dt: float,
    limits: tuple[np.ndarray, np.ndarray],
    smooth: float = 1.0,
    contact: ContactCfg | None = None,
) -> Reference:
    """Resample a retarget to the MPC step and read its contact schedule.

    Args:
        qpos: Configurations from :func:`load_qpos`.
        fps: Their frame rate.
        cfg: The robot.
        dt: The MPC's whole-body step (s).
        limits: Lower and upper joint limits the reference is clipped to.
        smooth: Standard deviation (frames) of the smoothing applied before differentiating.
        contact: Contact detection thresholds.

    Returns:
        The reference.
    """
    contact = contact or ContactCfg()
    t = np.arange(len(qpos)) / fps
    ts = np.arange(0.0, t[-1] + 1e-9, dt)
    over = np.degrees(np.maximum(qpos[:, 7:] - limits[1], limits[0] - qpos[:, 7:]).max(0))
    if over.max() > 5:
        raise ValueError(
            f"joint {int(over.argmax())} is {over.max():.0f} degrees past its limit: not this robot's clip"
        )
    joints = np.clip(qpos[:, 7:], *limits)
    quat = qpos[:, 3:7].copy()
    flips = np.cumprod(np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1.0, 1.0))
    quat[1:] *= flips[:, None]
    flat = np.hstack([qpos[:, :3], joints, quat])
    if smooth > 0:
        flat = gaussian_filter1d(flat, smooth, axis=0, mode="nearest")
    nj = joints.shape[1]
    lin = CubicSpline(t, flat[:, : 3 + nj])(ts)
    rot = RotationSpline(t, Rotation.from_quat(flat[:, 3 + nj :]))(ts).as_quat()
    q = np.hstack([lin[:, :3], rot, lin[:, 3:]])

    model = pin_model(cfg)
    data = model.createData()
    v = np.array([pin.difference(model, q[i], q[i + 1]) / dt for i in range(len(q) - 1)])
    v = np.vstack([v, v[-1]])
    a = np.gradient(v, dt, axis=0)

    frames = [model.getFrameId(f) for edge in cfg.contact_frames() for f in edge] + [
        model.getFrameId(f) for f in cfg.palms
    ]
    points = np.empty((len(q), len(frames), 3))
    com = np.empty((len(q), 3))
    for i, qi in enumerate(q):
        com[i] = pin.centerOfMass(model, data, qi)
        pin.updateFramePlacements(model, data)
        points[i] = [data.oMf[f].translation for f in frames]

    n_edges = len(cfg.contact_frames())
    height = points[:, : 2 * n_edges, 2].reshape(len(q), n_edges, 2).min(2) - SOLE_RADIUS
    vel = np.gradient(points[:, : 2 * n_edges].reshape(len(q), n_edges, 2, 3).mean(2), dt, axis=0)
    planted = (height < contact.height) & (np.linalg.norm(vel, axis=2) < contact.speed)
    hovering = (height < contact.flat_height) & (np.abs(vel[..., 2]) < contact.flat_speed)
    # a sole or fist edge hovering by its planted partner (heel by toe) is down too; rest edges have no partner
    n_paired = len(cfg.sole_frames()) + len(cfg.fist_frames())
    partner = np.r_[np.arange(n_paired) ^ 1, np.arange(n_paired, n_edges)]
    planted |= hovering & planted[:, partner] & (partner != np.arange(n_edges))
    lift = 1 + gaussian_filter1d(np.gradient(np.gradient(com[:, 2], dt), dt), 0.02 / dt) / 9.81
    # only soles stand in for missing support; a fist must be down on its own
    soles = height[:, :4]
    lowest = soles.min(1, keepdims=True)
    unsupported = ~planted.any(1, keepdims=True) & (lift[:, None] > contact.support)
    planted[:, :4] |= unsupported & (lowest < contact.support_height) & (soles < lowest + 0.01)
    _brace(planted, points[:, : 2 * n_edges].reshape(len(q), n_edges, 2, 3), height, com, n_paired, contact)
    planted = np.stack([_debounce(p, round(contact.min_time / dt)) for p in planted.T], axis=1)
    # two planted edges on one link pin it in five directions over a lever of centimeters, which the solver cannot meet
    link = {f: lk for f, lk, _ in cfg.rest_points()}
    owner = [link.get(e[0], e[0]) + link.get(e[1], e[1]) for e in cfg.contact_frames()]
    for t in np.flatnonzero(planted[:, n_paired:].sum(1) > 1):
        for o in {owner[e] for e in range(n_paired, n_edges)}:
            same = [e for e in range(n_paired, n_edges) if owner[e] == o and planted[t, e]]
            for e in sorted(same, key=lambda e: height[t, e])[1:]:
                planted[t, e] = False
    _add_steps(planted, points, com, dt, contact)
    return Reference(dt, q, v, a, points, planted)
