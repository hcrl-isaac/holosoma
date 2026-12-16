"""Physical checks of a humanoid box motion, kinematic or simulated: support, contact, limits and wrist bend.

Each frame asks whether friction-only, push-only contacts within ``GAP`` of the floor, the robot and the box can supply
what the motion's inverse dynamics needs, for the robot's floating base and for the box at once.

    python -m cafe_mpc.box_gate clips/*_original.npz --box-size 0.335 0.338 0.360 --scales report.json --out gate
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import nnls
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

from cafe_mpc.robots import ROBOTS, make_plant
from cafe_mpc.self_collision import audit as self_audit
from cafe_mpc.self_collision import resample, robot_model

GAP = 0.01
"""Largest gap (m) at which two surfaces still count as touching."""
EDGE = 2
"""Frames skipped at each end by the force checks, where the finite-difference accelerations are one-sided."""
SMPLH = {"L_Elbow": 16, "L_Wrist": 17, "L_Middle1": 21, "R_Elbow": 35, "R_Wrist": 36, "R_Middle1": 40}
"""Indices into holosoma's ``human_joints`` (``SMPLH_DEMO_JOINTS`` order)."""


@dataclass(frozen=True)
class Box:
    """The carried box: full size (m), mass (kg) and friction against the robot and the floor."""

    size: tuple[float, float, float]
    mass: float = 1.25
    friction: float = 0.8

    @property
    def half(self) -> np.ndarray:
        return 0.5 * np.asarray(self.size)


@dataclass(frozen=True)
class Limits:
    """Per-clip failure bounds; frame counts are at the clip's own rate."""

    free_frames: int = 2
    box_residual: float = 0.25
    """Unexplained box force, as a fraction of its weight."""
    robot_residual: float = 0.25
    """Unexplained floating-base force, as a fraction of body weight (moments at a 0.3 m arm)."""
    residual_frames: int = 3
    box_penetration_mm: float = 20.0
    floor_penetration_mm: float = 20.0
    slip_m_s: float = 0.3
    joint_limit_deg: float = 2.0
    speed_ratio: float = 1.0
    torque_ratio: float = 1.0
    torque_frames: int = 3
    self_penetration_mm: float = 10.0
    self_frames: int = 3


def _cone(normal: np.ndarray, mu: float) -> np.ndarray:
    """Four edge rays (3, 4) of the friction pyramid inscribed in the cone about ``normal``."""
    t1 = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(normal, t1)
    k = mu / np.sqrt(2.0)
    return np.stack([normal + k * (a * t1 + b * t2) for a in (1, -1) for b in (1, -1)], axis=1)


class Scene:
    """The robot's MJCF with a free box, for distance queries and inverse dynamics without contact."""

    def __init__(self, xml: Path, box: Box):
        spec = mujoco.MjSpec.from_file(str(xml))
        body = spec.worldbody.add_body(name="box")
        body.add_freejoint(name="box")
        body.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=box.half, mass=box.mass)
        model = spec.compile()
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.model, self.data, self.box = model, mujoco.MjData(model), box
        self.box_geom, self.box_body = model.geom("box").id, model.body("box").id
        self.ground = model.geom("ground").id
        self.robot_geoms = [
            g for g in range(model.ngeom) if model.geom_contype[g] and model.geom_bodyid[g] not in (0, self.box_body)
        ]
        joint = model.joint("box")
        self.box_q, self.box_v = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.free = np.r_[np.arange(6), self.box_v + np.arange(6)]
        self.act = np.array([i for i in range(6, model.nv) if i < self.box_v or i >= self.box_v + 6])
        self.joint_names = [model.joint(model.dof_jntid[i]).name for i in self.act]
        self.robot_mass = float(model.body_subtreemass[1])

    def contacts(self) -> tuple[list[tuple[int, int, np.ndarray, np.ndarray]], float, float]:
        """Touching pairs as (robot body or -1, box body or -1, point, normal on the first), with the deepest
        robot-box and box-floor penetrations (m)."""
        m, d, out = self.model, self.data, []
        fromto = np.zeros(6)
        center, rot = d.xpos[self.box_body], d.xmat[self.box_body].reshape(3, 3)
        deepest = 0.0
        for g in self.robot_geoms:
            body = int(m.geom_bodyid[g])
            if mujoco.mj_geomDistance(m, d, g, self.ground, 4 * GAP, fromto) <= GAP:
                out.append((body, -1, fromto[:3].copy(), np.array([0.0, 0.0, 1.0])))
            dist = mujoco.mj_geomDistance(m, d, g, self.box_geom, 4 * GAP, fromto)
            if dist <= GAP:
                local = rot.T @ (fromto[3:] - center)
                axis = int(np.argmax(np.abs(local) / self.box.half))
                normal = rot[:, axis] * np.sign(local[axis])
                out.append((body, self.box_body, fromto[3:].copy(), normal))
                deepest = max(deepest, -dist)
        corners = (
            center + (np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * self.box.half) @ rot.T
        )
        out.extend((-1, self.box_body, c, np.array([0.0, 0.0, -1.0])) for c in corners[corners[:, 2] <= GAP])
        return out, deepest, max(0.0, -float(corners[:, 2].min()))

    def wrench(self, contacts: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Residuals of robot base and box (fractions of their weights) and joint torques after the best forces.

        ``data`` must hold qpos, qvel and qacc; each contact force acts on its first body, pushing along its normal.
        """
        m, d = self.model, self.data
        mujoco.mj_inverse(m, d)
        need = d.qfrc_inverse.copy()
        g = 9.81
        scale = np.r_[
            np.full(3, 1 / (self.robot_mass * g)),
            np.full(3, 1 / (self.robot_mass * g * 0.3)),
            np.full(3, 1 / (self.box.mass * g)),
            np.full(3, 1 / (self.box.mass * g * 0.1)),
        ]
        jacp, cols = np.zeros((3, m.nv)), []
        for one, two, point, normal in contacts:
            mu = self.box.friction if self.box_body in (one, two) else 0.8
            jac = np.zeros((3, m.nv))
            for body, sign in ((one, 1.0), (two, -1.0)):
                if body >= 0:
                    mujoco.mj_jac(m, d, jacp, None, point, body)
                    jac += sign * jacp
            cols.append(jac.T @ _cone(normal, mu))
        if cols:
            gen = np.hstack(cols)
            a = np.vstack([scale[:, None] * gen[self.free], 1e-3 / (self.robot_mass * g) * np.eye(gen.shape[1])])
            coef, _ = nnls(a, np.r_[scale * need[self.free], np.zeros(gen.shape[1])], maxiter=2000)
            supplied = gen @ coef
        else:
            supplied = np.zeros(m.nv)
        miss = scale * (need[self.free] - supplied[self.free])
        return np.linalg.norm(miss[:6]), np.linalg.norm(miss[6:]), need[self.act] - supplied[self.act]


def _bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle (deg) between segments a->b and b->c."""
    u, v = b - a, c - b
    cos = (u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _name(path: Path) -> str:
    """Clip name: the file name without ``_original.npz`` or ``.npz``."""
    name = path.name
    for suffix in ("_original.npz", ".npz"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _runs(flag: np.ndarray) -> int:
    """Longest run of True."""
    best = run = 0
    for f in flag:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def smooth(qpos: np.ndarray, fps: float, hz: float, robot_cols: int) -> np.ndarray:
    """Zero-phase 4th-order low-pass of the robot's base and joints at ``hz``; the box columns are left as they are.

    Args:
        qpos: (T, robot_cols + 7) with the base quaternion wxyz at columns 3:7.
        fps: frame rate.
        hz: cutoff.
        robot_cols: robot columns (base 7 plus joints).
    """
    b, a = butter(4, hz / (0.5 * fps))
    out = qpos.copy()
    quat = qpos[:, 3:7].copy()
    flips = np.concatenate([[0], np.cumsum(np.einsum("ij,ij->i", quat[1:], quat[:-1]) < 0)])
    quat[flips % 2 == 1] *= -1
    cols = [*range(3), *range(7, robot_cols)]
    out[:, cols] = filtfilt(
        b, a, qpos[:, cols], axis=0, padtype="odd", padlen=min(len(qpos) - 1, 3 * max(len(a), len(b)))
    )
    quat = filtfilt(b, a, np.concatenate([quat[:1], quat]), axis=0)[1:]
    out[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return out


def gate_clip(
    path: Path, scene: Scene, z_shift: float, scale: float, limits: Limits, smooth_hz: float | None = None
) -> tuple[dict, dict]:
    """Per-clip summary row and per-frame arrays for one holosoma ``<clip>_original.npz`` (box last, wxyz)."""
    data = np.load(path, allow_pickle=False)
    fps = float(data["fps"])
    m, d = scene.model, scene.data
    qpos = np.asarray(data["qpos"], dtype=float).copy()
    qpos[:, scene.box_q + 2] += z_shift
    if smooth_hz:
        qpos = smooth(qpos, fps, smooth_hz, scene.box_q)
    n = len(qpos)
    qvel = np.zeros((n, m.nv))
    for t in range(n):
        lo, hi = max(t - 1, 0), min(t + 1, n - 1)
        mujoco.mj_differentiatePos(m, qvel[t], (hi - lo) / fps, qpos[lo], qpos[hi])
    qacc = np.gradient(qvel, axis=0) * fps
    plant = make_plant(ROBOTS["t2"])[0]
    order = [plant.joint_names.index(j) for j in scene.joint_names]
    lower, upper = plant.lower[order], plant.upper[order]
    vmax, effort = plant.velocity_limit[order], plant.effort_limit[order]

    frames = {k: np.zeros(n) for k in ("lifted", "free", "box_res", "robot_res", "box_pen", "floor_pen", "torque")}
    palm = [m.body(f"{s}_palm_link").id for s in ("left", "right")]
    held = np.zeros((n, 2), dtype=bool)
    spot = np.zeros((n, 2, 3))
    for t in range(n):
        d.qpos[:], d.qvel[:], d.qacc[:] = qpos[t], qvel[t], qacc[t]
        mujoco.mj_fwdPosition(m, d)
        contacts, pen, floor_pen = scene.contacts()
        on_floor = any(one == -1 for one, *_ in contacts)
        touched = {one for one, two, *_ in contacts if two == scene.box_body and one >= 0}
        rot, center = d.xmat[scene.box_body].reshape(3, 3), d.xpos[scene.box_body]
        for s, b in enumerate(palm):
            held[t, s] = bool(touched & {b, m.body_parentid[b]})
            spot[t, s] = rot.T @ (d.xpos[b] - center)
        robot_res, box_res, tau = scene.wrench(contacts)
        frames["lifted"][t] = not on_floor
        frames["free"][t] = not on_floor and not touched
        frames["box_res"][t], frames["robot_res"][t] = box_res, robot_res
        frames["box_pen"][t], frames["floor_pen"][t] = 1e3 * pen, 1e3 * floor_pen
        frames["torque"][t] = np.max(np.abs(tau) / effort)

    joints = qpos[:, 7 : 7 + len(lower)]
    over = np.degrees(np.maximum(joints - upper, lower - joints))
    worst = int(np.argmax(over.max(0)))
    speed = np.abs(qvel[:, 6 : 6 + len(lower)]) / vmax
    slide = np.linalg.norm(np.diff(spot, axis=0), axis=-1) * fps
    gripped = held[1:] & held[:-1] & (frames["lifted"][1:, None] > 0) & (frames["lifted"][:-1, None] > 0)
    slide = np.where(gripped, slide, 0.0).max(1)
    frames["slip"] = np.r_[0.0, slide]

    sm = robot_model(ROBOTS["t2"].xml)
    hits = self_audit(sm, resample(qpos[:, :38], fps))
    deep = {p: max(h.depth) * 1e3 for p, h in hits.items()}
    bad_self = {p: h for p, h in hits.items() if deep[p] > limits.self_penetration_mm}
    self_frames = max((len(h.frames) for h in bad_self.values()), default=0)

    human = np.asarray(data["human_joints"], dtype=float) if "human_joints" in data.files else np.zeros((0, 52, 3))
    hb = [
        _bend(human[:, SMPLH[f"{s}_Elbow"]], human[:, SMPLH[f"{s}_Wrist"]], human[:, SMPLH[f"{s}_Middle1"]])
        for s in "LR"
    ]
    hb = hb if len(human) else [np.full(1, np.nan)]
    cols = {
        a: [7 + scene.joint_names.index(f"{s}_wrist_{a}_joint") for s in ("left", "right")] for a in ("roll", "yaw")
    }

    row = {
        "clip": _name(path),
        "frames": n,
        "root_acc_p95": round(float(np.percentile(np.linalg.norm(qacc[:, :3], axis=1), 95)), 1),
        "fps": fps,
        "scale": round(scale, 4),
        "lifted_frac": round(frames["lifted"].mean(), 3),
        "free_frames": int(frames["free"].sum()),
        "free_run": _runs(frames["free"] > 0),
        "box_res_p95": round(float(np.percentile(frames["box_res"], 95)), 3),
        "box_res_run": _runs(frames["box_res"][EDGE:-EDGE] > limits.box_residual),
        "robot_res_p95": round(float(np.percentile(frames["robot_res"], 95)), 3),
        "robot_res_run": _runs(frames["robot_res"][EDGE:-EDGE] > limits.robot_residual),
        "box_pen_mm": round(float(frames["box_pen"].max()), 1),
        "floor_pen_mm": round(float(frames["floor_pen"].max()), 1),
        "slip_m_s": round(float(slide.max(initial=0.0)), 3),
        "slip_run": _runs(slide > limits.slip_m_s),
        "joint_over_deg": round(float(over.max()), 2),
        "joint_over_name": scene.joint_names[worst] if over.max() > 0 else "",
        "joint_over_frames": int((over > limits.joint_limit_deg).any(1).sum()),
        "speed_ratio": round(float(speed.max()), 3),
        "torque_ratio_p95": round(float(np.percentile(frames["torque"], 95)), 3),
        "torque_run": _runs(frames["torque"][EDGE:-EDGE] > limits.torque_ratio),
        "self_pairs": len(bad_self),
        "self_frames": self_frames,
        "self_max_mm": round(max(deep.values(), default=0.0), 1),
        "self_worst": "|".join(max(deep.items(), key=lambda kv: kv[1])[0]) if deep else "",
        "wrist_roll_deg": round(float(np.degrees(np.abs(qpos[:, cols["roll"]])).mean()), 1),
        "wrist_yaw_deg": round(float(np.degrees(np.abs(qpos[:, cols["yaw"]])).mean()), 1),
        "wrist_roll_max": round(float(np.degrees(np.abs(qpos[:, cols["roll"]])).max()), 1),
        "human_bend_deg": round(float(np.mean(hb)), 1),
        "human_bend_max": round(float(np.max(hb)), 1),
    }
    checks = {
        "box_free_flight": row["free_run"] > limits.free_frames,
        "box_force": row["box_res_run"] > limits.residual_frames,
        "robot_force": row["robot_res_run"] > limits.residual_frames,
        "box_penetration": row["box_pen_mm"] > limits.box_penetration_mm,
        "floor_penetration": row["floor_pen_mm"] > limits.floor_penetration_mm,
        "slip": row["slip_run"] > limits.residual_frames,
        "joint_limit": row["joint_over_frames"] > 0,
        "joint_speed": row["speed_ratio"] > limits.speed_ratio,
        "torque": row["torque_run"] > limits.torque_frames,
        "self_collision": self_frames > limits.self_frames,
    }
    row["failed"] = " ".join(k for k, v in checks.items() if v)
    row["pass"] = not row["failed"]
    return row, frames


def z_shifts(paths: list[Path], scales: dict[str, float], half: np.ndarray) -> float:
    """Height added to every box track: minus the median resting bottom height over clips (one per object)."""
    rest = []
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    for path in paths:
        q = np.load(path)["qpos"][:, -7:]
        h = half * scales[_name(path)]
        rot = Rotation.from_quat(q[:, [4, 5, 6, 3]])
        bottom = np.array([(q[t, :3] + rot[t].apply(corners * h))[:, 2].min() for t in range(len(q))])
        rest.append(float(np.median(bottom[q[:, 2] < q[:, 2].min() + 0.05])))
    return -float(np.median(rest))


def _work(job: tuple) -> dict:
    path, size, scale, z_shift, mass, friction, smooth_hz, out = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    scene = Scene(ROBOTS["t2"].xml, Box(tuple(np.asarray(size) * scale), mass, friction))
    row, frames = gate_clip(path, scene, z_shift, scale, Limits(), smooth_hz)
    np.savez_compressed(out / "frames" / f"{row['clip']}.npz", **frames)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--box-size", nargs=3, type=float, required=True, help="unscaled full size, m")
    p.add_argument("--scales", type=Path, required=True, help="json {clip: {scale: s}} of per-clip box scales")
    p.add_argument("--mass", type=float, default=1.25)
    p.add_argument("--friction", type=float, default=0.8)
    p.add_argument("--z-shift", type=float, default=None, help="default: from the clips' resting heights")
    p.add_argument("--smooth-hz", type=float, default=None, help="low-pass the robot's motion first (cutoff, Hz)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    scales = {k: float(v["scale"]) for k, v in json.loads(a.scales.read_text()).items()}
    half = 0.5 * np.asarray(a.box_size)
    z_shift = z_shifts(a.clips, scales, half) if a.z_shift is None else a.z_shift
    print(f"box z shift {z_shift:+.4f} m")
    jobs = [(c, a.box_size, scales[_name(c)], z_shift, a.mass, a.friction, a.smooth_hz, a.out) for c in a.clips]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_work, jobs))
    with (a.out / "gate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(r['pass'] for r in rows)}/{len(rows)} pass")


if __name__ == "__main__":
    main()
