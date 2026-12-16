"""Self-collision audit of a recorded humanoid motion: which link pairs interpenetrate, in which frames.

Needs only MuJoCo and the robot's MJCF, so any motion file (kinematic retarget or simulator rollout) can be checked.

    python -m cafe_mpc.self_collision motion.npz [more.npz ...] --xml t2_31dof.xml --out pairs.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HZ = 50.0


@dataclass
class PairHits:
    """Frames (at ``HZ``) in which two links interpenetrate, and the depth (m) in each."""

    frames: list[int] = field(default_factory=list)
    depth: list[float] = field(default_factory=list)


def robot_model(xml: Path, skip_neighbors: bool = True) -> mujoco.MjModel:
    """The MJCF with only robot-robot contacts on, optionally excluding links two joints apart.

    Args:
        xml: The robot's MJCF; its collision shapes are the geoms with a nonzero contype.
        skip_neighbors: Exclude links two joints apart, whose shapes overlap across the small link between them,
            as ``cafe_mpc.sim.MujocoPlant`` does.
    """
    spec = mujoco.MjSpec.from_file(str(xml))
    if skip_neighbors:
        model = spec.compile()
        weld = model.body_weldid
        for b in {int(w) for w in weld[1:]}:
            parent = weld[model.body_parentid[b]]
            grand = weld[model.body_parentid[parent]]
            if parent and grand:
                for one in np.flatnonzero(weld == b):
                    for two in np.flatnonzero(weld == grand):
                        spec.add_exclude(bodyname1=model.body(one).name, bodyname2=model.body(two).name)
    model = spec.compile()
    on = (model.geom_contype > 0) & (model.geom_bodyid > 0)
    model.geom_contype[:] = on
    model.geom_conaffinity[:] = on
    model.geom_margin[:] = 0.0
    return model


def load_motion(path: Path, model: mujoco.MjModel, quat: str = "wxyz") -> tuple[np.ndarray, float]:
    """The motion's robot qpos in the model's joint order (base quaternion wxyz), and its frame rate.

    Args:
        path: An npz with ``qpos`` (T, 7 + joints [+ extra columns, ignored]) and ``fps``; with ``joint_names`` the
            joint columns are reordered by name.
        quat: Order of the base quaternion in the file, ``wxyz`` (MuJoCo, holosoma) or ``xyzw`` (Pinocchio).
    """
    data = np.load(path, allow_pickle=False)
    qpos, fps = np.asarray(data["qpos"], dtype=float), float(data["fps"])
    joints = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    if "joint_names" in data.files:
        index = {str(n): k for k, n in enumerate(data["joint_names"])}
        cols = qpos[:, 7:][:, [index[n] for n in joints]]
    else:
        cols = qpos[:, 7 : 7 + len(joints)]
    base = qpos[:, :7].copy()
    if quat == "xyzw":
        base[:, 3:] = base[:, [6, 3, 4, 5]]
    return np.concatenate([base, cols], axis=1), fps


def resample(qpos: np.ndarray, fps: float, hz: float = HZ) -> np.ndarray:
    """The motion at ``hz``: joints and base position linear, base orientation slerped. An empty motion stays empty."""
    if len(qpos) == 0:
        return qpos.copy()
    t = np.arange(len(qpos)) / fps
    s = np.minimum(np.arange(0.0, t[-1] + 1e-9, 1.0 / hz), t[-1])
    out = np.stack([np.interp(s, t, qpos[:, k]) for k in range(qpos.shape[1])], axis=1)
    if len(t) > 1:
        out[:, 3:7] = Slerp(t, Rotation.from_quat(qpos[:, [4, 5, 6, 3]]))(s).as_quat()[:, [3, 0, 1, 2]]
    return out


def audit(model: mujoco.MjModel, qpos: np.ndarray, tol: float = 0.0) -> dict[tuple[str, str], PairHits]:
    """Link pairs that interpenetrate by more than ``tol`` (m) in any frame, keyed by body names in sorted order."""
    data = mujoco.MjData(model)
    hits: dict[tuple[str, str], PairHits] = {}
    for f, q in enumerate(qpos):
        data.qpos[: len(q)] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        deepest: dict[tuple[str, str], float] = {}
        for c in data.contact[: data.ncon]:
            if c.dist >= -tol:
                continue
            pair = tuple(sorted(model.body(model.geom_bodyid[g]).name for g in c.geom))
            deepest[pair] = max(deepest.get(pair, 0.0), -float(c.dist))
        for pair, depth in deepest.items():
            entry = hits.setdefault(pair, PairHits())
            entry.frames.append(f)
            entry.depth.append(depth)
    return hits


def spans(frames: list[int]) -> str:
    """Frames as runs, e.g. ``3-7 12 20-21``."""
    breaks = [k + 1 for k in range(len(frames) - 1) if frames[k + 1] != frames[k] + 1]
    runs = [frames[a:b] for a, b in zip([0, *breaks], [*breaks, len(frames)])]
    return " ".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else f"{r[0]}" for r in runs)


FIELDS = ["clip", "frames", "pair", "frames_in_contact", "frac_of_frames", "max_penetration_mm", "frame_spans"]


def rows(clip: str, hits: dict[tuple[str, str], PairHits], n: int) -> list[dict]:
    """One CSV row per interpenetrating pair, deepest first; a clip with none gets one row with an empty pair."""
    if not hits:
        return [
            {
                "clip": clip,
                "frames": n,
                "pair": "",
                "frames_in_contact": 0,
                "frac_of_frames": 0.0,
                "max_penetration_mm": 0.0,
            }
        ]
    out = [
        {
            "clip": clip,
            "frames": n,
            "pair": f"{a}|{b}",
            "frames_in_contact": len(h.frames),
            "frac_of_frames": round(len(h.frames) / n, 4),
            "max_penetration_mm": round(1e3 * max(h.depth), 2),
            "frame_spans": spans(h.frames),
        }
        for (a, b), h in hits.items()
    ]
    return sorted(out, key=lambda r: -r["max_penetration_mm"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("motions", nargs="+", type=Path)
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--quat", choices=["wxyz", "xyzw"], default="wxyz")
    p.add_argument("--hz", type=float, default=HZ)
    p.add_argument("--tol-mm", type=float, default=0.0, help="ignore penetrations this shallow")
    p.add_argument("--keep-neighbors", action="store_true", help="also check links two joints apart")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = robot_model(a.xml, skip_neighbors=not a.keep_neighbors)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for path in a.motions:
            qpos = resample(*load_motion(path, model, a.quat), hz=a.hz)
            clip = path.stem.removesuffix("_original")
            w.writerows(rows(clip, audit(model, qpos, a.tol_mm / 1e3), len(qpos)))


if __name__ == "__main__":
    main()
