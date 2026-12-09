"""A box carried between two palms: its contacts in the plant, and its reference."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, RotationSpline

from cafe_mpc._core import Plant
from cafe_mpc.reference import BoxTrack, Reference
from cafe_mpc.robots import RobotCfg

if TYPE_CHECKING:
    from cafe_mpc.mpc import MpcCfg

PAD_RADIUS = 0.005
"""Depth (m) inside the hand's surface at which its contacts act."""


@dataclass(frozen=True)
class BoxCfg:
    """A uniform box whose frame is centered and aligned with its faces."""

    size: tuple[float, float, float]
    mass: float = 1.25
    friction: float = 0.7
    """Between palm and box, and box and floor."""

    @property
    def half(self) -> np.ndarray:
        return 0.5 * np.array(self.size)

    @property
    def inertia(self) -> np.ndarray:
        sq = np.array(self.size) ** 2
        return self.mass / 12 * (sq.sum() - sq)

    def corners(self) -> np.ndarray:
        """Corner offsets, shape (8, 3)."""
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * self.half


def pads(robot: RobotCfg, side: int) -> np.ndarray:
    """Pad centers of one palm in its link, shape (4, 3); side 0 is left."""
    return (np.array(robot.grip_points) + [0, 0, PAD_RADIUS]) * [1, 1 if side == 0 else -1, 1]


class BoxContacts:
    """The contact ids a box adds to a plant: four pads per palm, then its eight corners on the floor."""

    count = 16

    def __init__(
        self, robot: RobotCfg, plant: Plant, box: BoxCfg, track: BoxTrack, friction_margin: float, barrier: float
    ):
        assert robot.palm_links is not None
        self.robot, self.box, self.track = robot, box, track
        self._closes: dict[tuple[str, int], int] = {}
        mu, weight = box.friction * friction_margin, 9.81 * box.mass
        self.palm: list[int] = []
        for side, (axis, sign) in enumerate(track.faces):
            normal = sign * np.eye(3)[axis]
            frame = np.column_stack([np.roll(np.eye(3)[axis], 1), np.zeros(3), normal])
            frame[:, 1] = np.cross(normal, frame[:, 0])
            for k, offset in enumerate(pads(robot, side)):
                name = f"pad_{side}_{k}"
                plant.add_frame(name, robot.palm_links[side], offset)
                spot = self._surface(side, track.grip[0, side, k])
                self.palm.append(plant.add_contact(name, "object", spot, frame, mu, 4 * weight, barrier))
        self.corner: list[int] = []
        for k, offset in enumerate(box.corners()):
            plant.add_frame(f"corner_{k}", "object", offset)
            self.corner.append(plant.add_contact(f"corner_{k}", friction=mu, force_scale=4 * weight))

    def _surface(self, side: int, spot: np.ndarray) -> np.ndarray:
        axis, sign = self.track.faces[side]
        out = spot.copy()
        out[axis] = sign * (self.box.half[axis] + PAD_RADIUS)
        return out

    def reset(self) -> None:
        """Forget the contact times chosen in an earlier run."""
        self._closes.clear()

    def place(self, plant: Plant, model: pin.Model, data: pin.Data, x: np.ndarray | None, i: int = 0) -> None:
        """Put the palm contacts where the pads are on the box in state ``x``, or at the grip for step ``i``."""
        # a contact held to a spot the pad is not at would drag it along the face as the box turns
        spots = self.track.grip[min(i, len(self.track.grip) - 1)]
        if x is not None:
            pin.framesForwardKinematics(model, data, x[: model.nq])
            pose = x[model.nq : model.nq + 7]
            inv = Rotation.from_quat(pose[3:]).inv()
            links = [data.oMf[model.getFrameId(f)] for f in self.robot.palm_links or ()]
            spots = np.array(
                [[inv.apply(m.act(p) - pose[:3]) for p in pads(self.robot, s)] for s, m in enumerate(links)]
            )
        for side in range(2):
            for k in range(4):
                plant.move_contact(self.palm[4 * side + k], self._surface(side, spots[side, k]))

    def _gaps(self, model: pin.Model, data: pin.Data, x: np.ndarray) -> tuple[float, np.ndarray]:
        """The farther palm's mean pad distance from its face, and each corner's height (m)."""
        pose = x[model.nq : model.nq + 7]
        rot = Rotation.from_quat(pose[3:])
        pin.framesForwardKinematics(model, data, x[: model.nq])
        far = 0.0
        for s, (axis, sign) in enumerate(self.track.faces):
            link = data.oMf[model.getFrameId(self.robot.palm_links[s])]  # type: ignore[index]
            local = rot.inv().apply(np.array([link.act(p) for p in pads(self.robot, s)]) - pose[:3])
            far = max(far, float((sign * local[:, axis]).mean() - self.box.half[axis] - PAD_RADIUS))
        return far, rot.apply(self.box.corners())[:, 2] + pose[2]

    def measured(
        self, model: pin.Model, data: pin.Data, track: BoxTrack, i: int, x: np.ndarray, cfg: MpcCfg
    ) -> tuple[BoxTrack, range]:
        """The schedule at step ``i`` with grasps and put-downs no sooner than the gaps left allow.

        Returns:
            The schedule, and the steps at which it differs.
        """
        n, none = len(track.held), range(0)
        window = range(max(i - cfg.touch_delay, 1), min(i + cfg.whole_body_steps, n - 1) + 1)
        grasp = [j for j in window if track.held[j] and not track.held[j - 1]]
        down = [j for j in window if track.resting[j].any() and not track.resting[j - 1].any()]
        if not grasp and not down:
            return track, none
        far, height = self._gaps(model, data, x)
        held, resting, changed = track.held.copy(), track.resting.copy(), []

        def late(kind: str, j: int, gap: float, close: float) -> int:
            k = self._closes.get((kind, j), j)
            # a time chosen earlier stands while it can be met, or each replan would put the contact off again
            if gap > close and gap > 2 * cfg.touch_speed * cfg.dt * (k - i):
                k = max(k, i + int(np.ceil(gap / cfg.touch_speed / cfg.dt)))
            self._closes[kind, j] = k = min(k, j + cfg.touch_delay, n - 1)
            return k

        for j in grasp:
            k = late("grasp", j, far, cfg.palm_close)
            if k > j:
                held[j:k] = False
                # a box nobody holds yet stays on the floor
                resting[j:k] |= track.resting[j - 1]
                changed += [j, k]
        for j in down:
            k = late("down", j, float(height[track.resting[j]].max()), 0.002)
            if k > j:
                resting[j:k] = False
                held[j:k] |= track.held[j - 1]
                changed += [j, k]
        if not changed:
            return track, none
        near = cfg.palm_near + 1
        return replace(track, held=held, resting=resting), range(min(changed) - near, max(changed) + near + 1)

    def schedule(self, track: BoxTrack, i: int, near: int, hold: bool) -> tuple[list[int], list[int], list[int]]:
        """Contact ids that are active, closing and open at step ``i``; with ``hold`` nothing closes."""
        j = i if hold else max(i - 1, 0)
        corner = np.array(self.corner)
        active = corner[track.resting[i]].tolist()
        closing = corner[track.resting[i] & ~track.resting[j]].tolist()
        opened = corner[~track.resting[i]].tolist()
        if track.held[i]:
            active = self.palm + active
            closing = closing if track.held[j] else self.palm + closing
        elif track.held[max(i - near, 0) : i + near + 1].any():
            # elsewhere the hand may be past the face's plane without touching the box
            opened = opened + self.palm
        return active, closing, opened

    def load(self, model: pin.Model, data: pin.Data, ref: Reference, i: int) -> np.ndarray:
        """Generalized force on the robot from carrying the box with both palms, for the first torque guess."""
        rot = Rotation.from_quat(ref.q[i, model.nq + 3 : model.nq + 7])
        acc = rot.apply(ref.a[i, model.nv : model.nv + 3]) + [0, 0, 9.81]
        if ref.box is not None and ref.box.resting[i].any():
            acc = np.zeros(3)
        carry = 0.5 * self.box.mass * acc
        squeeze = np.linalg.norm(carry) / self.box.friction * 1.5
        out = np.zeros(model.nv)
        pin.computeJointJacobians(model, data, ref.q[i, : model.nq])
        pin.updateFramePlacements(model, data)
        for side, (axis, sign) in enumerate(self.track.faces):
            frame = model.getFrameId(self.robot.palm_links[side])  # type: ignore[index]
            jac = pin.getFrameJacobian(model, data, frame, pin.LOCAL_WORLD_ALIGNED)
            arm = data.oMf[frame].rotation @ pads(self.robot, side).mean(0)
            force = squeeze * rot.apply(sign * np.eye(3)[axis]) - carry
            out += jac[:3].T @ force + jac[3:].T @ np.cross(arm, force)
        return out


def _flat(pose: np.ndarray, box: BoxCfg) -> np.ndarray:
    """The pose with its lowest face flat on the floor; position then quaternion xyzw."""
    rot = Rotation.from_quat(pose[3:]).as_matrix()
    axis = int(np.argmax(np.abs(rot[2])))
    up = np.sign(rot[2, axis]) * rot[:, axis]
    angle = np.cross(up, [0, 0, 1.0])
    fix = Rotation.from_rotvec(angle / max(np.linalg.norm(angle), 1e-12) * np.arccos(np.clip(up[2], -1, 1)))
    return np.r_[pose[:2], box.half[axis], (fix * Rotation.from_matrix(rot)).as_quat()]


def _runs(flag: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def attach_box(
    ref: Reference,
    model: pin.Model,
    pose: np.ndarray,
    fps: float,
    robot: RobotCfg,
    box: BoxCfg,
    hands: np.ndarray | None = None,
    lift: float = 0.005,
    reach: float = 0.01,
    hand_reach: float = 0.02,
    ease: float = 0.4,
    smooth: float = 1.0,
) -> Reference:
    """Append a box to a reference and read when the palms hold it, where, and when it rests on the floor.

    Args:
        ref: The robot's reference.
        model: The robot.
        pose: Box position and quaternion xyzw, shape (T, 7), from the same frames as the robot's clip.
        fps: Their frame rate.
        robot: The robot's cfg.
        box: The box.
        hands: Source hand centers, shape (T, 2, 3), from the same frames and scaled with the box; given, they decide
            which face each palm holds and when, otherwise the robot's palms do.
        lift: Height (m) of the lowest corner below which the box rests.
        reach: Distance (m) of a palm's surface from its face below which it holds.
        hand_reach: The same for a source hand center.
        ease: Time (s) over which the correction that levels a resting box fades in and out.
        smooth: Standard deviation (frames) of the smoothing applied before differentiating.

    Returns:
        The reference with the box in it.
    """
    assert robot.palm_links is not None
    dt, n = ref.dt, len(ref)
    t, ts = np.arange(len(pose)) / fps, np.arange(n) * dt
    quat = pose[:, 3:] * np.cumprod(np.r_[1.0, np.where((pose[1:, 3:] * pose[:-1, 3:]).sum(1) < 0, -1.0, 1.0)])[:, None]
    track = gaussian_filter1d(np.hstack([pose[:, :3], quat]), smooth, axis=0, mode="nearest")
    pos = CubicSpline(t, track[:, :3])(ts)
    rot = RotationSpline(t, Rotation.from_quat(track[:, 3:]))(ts)
    hand = None if hands is None else CubicSpline(t, gaussian_filter1d(hands, smooth, axis=0, mode="nearest"))(ts)

    corners = np.einsum("tij,kj->tki", rot.as_matrix(), box.corners()) + pos[:, None]
    low = corners[..., 2].min(1) < lift
    for a, b in _runs(low):
        if b - a < round(0.1 / dt):
            low[a:b] = False
    # each rest keeps one level pose, so the box does not creep before it is lifted or after it is put down
    pose_out = np.hstack([pos, rot.as_quat()])
    blend = round(ease / dt)
    resting = np.zeros((n, 8), dtype=bool)
    for a, b in _runs(low):
        level = _flat(pose_out[a if a > 0 and b == n else b - 1 if a == 0 else (a + b) // 2].copy(), box)
        level_rot = Rotation.from_quat(level[3:])
        # only the correction at touchdown fades, so the box keeps its own speed on the way down
        for edge, steps in ((a, range(max(a - blend, 0), a)), (b - 1, range(b, min(b + blend, n)))):
            shift = level[:3] - pose_out[edge, :3]
            turn = (level_rot * Rotation.from_quat(pose_out[edge, 3:]).inv()).as_rotvec()
            for i in steps:
                w = 0.5 + 0.5 * np.cos(np.pi * abs(i - edge) / (blend + 1))
                pose_out[i, :3] += w * shift
                pose_out[i, 3:] = (Rotation.from_rotvec(w * turn) * Rotation.from_quat(pose_out[i, 3:])).as_quat()
        pose_out[a:b] = level
        world = level_rot.apply(box.corners())
        resting[a:b] = world[:, 2] < 0

    data = model.createData()
    links = [model.getFrameId(f) for f in robot.palm_links]
    layout = np.empty((n, 2, 4, 3))
    source = np.zeros((n, 2, 3))
    center = np.empty((n, 2, 3))
    facing = np.empty((n, 2, 3))
    for i in range(n):
        pin.framesForwardKinematics(model, data, ref.q[i, : model.nq])
        inv = Rotation.from_quat(pose_out[i, 3:]).inv()
        if hand is not None:
            source[i] = inv.apply(hand[i] - pose_out[i, :3])
        for s, f in enumerate(links):
            layout[i, s] = [inv.apply(data.oMf[f].act(p) - pose_out[i, :3]) for p in pads(robot, s)]
            surface = pads(robot, s).mean(0) - [0, 0, PAD_RADIUS]
            center[i, s] = inv.apply(data.oMf[f].act(surface) - pose_out[i, :3])
            facing[i, s] = inv.apply(-data.oMf[f].rotation[:, 2])
    carried = ~low
    if not carried.any():
        raise ValueError("the box is never lifted")
    faces = []
    mean = -facing[carried].mean(0) if hand is None else np.median(source[carried], axis=0) / box.half
    for s in range(2):
        axis = int(np.argmax(np.abs(mean[s])))
        faces.append((axis, int(np.sign(mean[s, axis]))))
    if faces[0][0] != faces[1][0] or faces[0][1] == faces[1][1]:
        # a hand under the box or on a neighboring face: squeeze across the side pair the hands are most apart on
        axis = int(np.argmax(np.abs(mean[0, :2] - mean[1, :2])))
        sign = int(np.sign(mean[0, axis] - mean[1, axis]))
        faces = [(axis, sign), (axis, -sign)]
    near = np.ones(n, dtype=bool)
    at, within = (center, reach) if hand is None else (source, hand_reach)
    for s, (axis, sign) in enumerate(faces):
        inside = (np.abs(np.delete(at[:, s], axis, axis=1)) < np.delete(box.half, axis)).all(1)
        near &= inside & (np.abs(sign * at[:, s, axis] - box.half[axis]) < within)
    held = carried.copy()
    for a, b in _runs(near | carried):
        if carried[a:b].any():
            held[a:b] = True
    # each grasp grips where the robot's pads land on its face, so closing does not drag a palm across the face
    grip = np.empty((n, 2, 4, 3))
    end = 0
    for a, b in _runs(held):
        for s, (axis, sign) in enumerate(faces):
            spot = layout[a, s] - layout[a, s].mean(0)
            room = box.half - np.abs(spot).max(0)
            mid = np.clip(layout[a, s].mean(0), -room, room)
            mid[axis] = sign * (box.half[axis] + PAD_RADIUS)
            spot[:, axis] = 0.0
            grip[end:b, s] = spot + mid
        end = b
    grip[end:] = grip[end - 1]

    joint = pin.Model()
    joint.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "object")
    v = np.array([pin.difference(joint, pose_out[i], pose_out[i + 1]) / dt for i in range(n - 1)])
    v = np.vstack([v, v[-1]])
    a = np.gradient(v, dt, axis=0)
    return Reference(
        dt,
        np.hstack([ref.q, pose_out]),
        np.hstack([ref.v, v]),
        np.hstack([ref.a, a]),
        ref.points,
        ref.planted,
        BoxTrack(held, resting, (faces[0], faces[1]), grip),
    )
