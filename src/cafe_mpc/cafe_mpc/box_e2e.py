"""Kinematic T2 box retargets through CAFE-MPC in MuJoCo and the physical gate, with a pass/fail table and videos.

Each clip's kinematic retarget (``<kin>/<clip>_original.npz``, made by ``--retarget`` when missing) is gated, tracked
by CAFE-MPC at a fine MuJoCo step, and the simulated motion is gated again. A clip passes when the MPC reaches the
clip's end and the simulated motion passes ``box_gate``. Clips whose box never leaves the floor run without it.

    python -m cafe_mpc.box_e2e tune.txt --kin kin/out --scales report.json --out box_e2e/tune
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import shlex
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # read when mujoco is first imported

import numpy as np

from cafe_mpc.box import BoxCfg
from cafe_mpc.box_gate import Box, Limits, Scene, gate_clip
from cafe_mpc.box_render import render
from cafe_mpc.mpc import MpcCfg
from cafe_mpc.retarget import mujoco_qpos, retarget
from cafe_mpc.robots import ROBOTS, make_plant

BOX = (0.335, 0.338, 0.360)
"""Unscaled OMOMO large box (m), aligned to its own frame."""
PARK = (5.0, 5.0)
"""Floor spot (m) for the box of a clip that runs without it."""


@dataclasses.dataclass
class Job:
    clip: str
    kin: Path
    scale: float
    out: Path
    sim_dt: float
    mass: float
    friction: float
    mpc: dict


def _gate(path: Path, scale: float, mass: float, friction: float, frames_dir: Path) -> tuple[dict, dict]:
    scene = Scene(ROBOTS["t2"].xml, Box(tuple(np.asarray(BOX) * scale), mass, friction))
    row, frames = gate_clip(path, scene, 0.0, scale, Limits())
    np.savez_compressed(frames_dir / f"{row['clip']}.npz", **frames)
    return row, frames


def _lifted(path: Path) -> bool:
    """Whether the kinematic box's center ever rises 2 cm above its lowest height."""
    z = np.load(path)["qpos"][:, -5]
    return bool(z.max() - z.min() > 0.02)


def run_clip(job: Job) -> dict:
    """Gate the kinematic clip, track it with CAFE-MPC in MuJoCo, gate the simulated motion.

    Returns:
        One table row: the MPC's audit, both gates' verdicts, and the overall pass.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for d in ("sim", "frames_kin", "frames_sim", "videos"):
        (job.out / d).mkdir(parents=True, exist_ok=True)
    kin, _ = _gate(job.kin, job.scale, job.mass, job.friction, job.out / "frames_kin")
    size = tuple(np.asarray(BOX) * job.scale)
    with_box = _lifted(job.kin)
    cfg = dataclasses.replace(MpcCfg(threads=4), **job.mpc)
    box = BoxCfg(size, job.mass) if with_box else None
    ref, roll, metrics = retarget("t2", job.kin, 0.0, 0.0, cfg, 0.7, True, box, None, "robot", job.sim_dt)
    names = make_plant(ROBOTS["t2"])[0].joint_names
    sim, ref_q = mujoco_qpos(roll.q, len(names)), mujoco_qpos(ref.q, len(names))
    if not with_box:
        park = np.tile([*PARK, size[2] / 2, 1.0, 0.0, 0.0, 0.0], (len(sim), 1))
        sim, ref_q = np.hstack([sim, park]), np.hstack([ref_q, park[: len(ref_q)]])
    path = job.out / "sim" / f"{job.clip}_original.npz"
    np.savez_compressed(
        path, qpos=sim, ref_qpos=ref_q, fps=1 / ref.dt, box_size=np.array(size), metrics=json.dumps(metrics)
    )
    gate, frames = _gate(path, job.scale, job.mass, job.friction, job.out / "frames_sim")
    finished = metrics.get("diverged_at_s") is None
    verdict = "PASS" if finished and gate["pass"] else "FAIL"
    why = "" if finished else f"MPC lost it at {metrics['diverged_at_s']:.2f}s "
    title = f"{job.clip} {verdict} {why}{gate['failed']}".strip()
    video = job.out / "videos" / f"{verdict.lower()}_{job.clip}.mp4"
    render(sim, 1 / ref.dt, np.array(size), title, str(video), ref_q, frames)
    row = {
        "clip": job.clip,
        "with_box": with_box,
        "pass": finished and gate["pass"],
        "mpc_finished": finished,
        "diverged_at_s": metrics.get("diverged_at_s"),
        "sim_failed": gate["failed"],
        "kin_pass": kin["pass"],
        "kin_failed": kin["failed"],
    }
    row.update({f"mpc_{k}": v for k, v in metrics.items() if k != "diverged_at_s" and np.isscalar(v)})
    row.update(
        {f"sim_{k}": gate[k] for k in ("joint_over_deg", "joint_over_name", "self_pairs", "self_worst", "slip_m_s")}
    )
    row.update({f"sim_{k}": gate[k] for k in ("free_run", "robot_res_run", "box_res_run", "torque_ratio_p95")})
    return row


def _retarget(cmd: str, clip: str, kin: Path, log: Path) -> None:
    """Make a missing kinematic clip with ``cmd``, a shell template given ``{clip}`` and ``{out}`` (its directory)."""
    with log.open("w") as f:
        subprocess.run(shlex.split(cmd.format(clip=clip, out=kin.parent)), stdout=f, stderr=f, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("clips", type=Path, help="text file of clip names, one per line")
    p.add_argument("--kin", type=Path, required=True, help="directory of kinematic <clip>_original.npz")
    p.add_argument("--scales", type=Path, required=True, help="json {clip: {scale: s}} of per-clip box scales")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--retarget", default="", help="command template that writes a missing {clip} into {out}")
    p.add_argument("--sim-dt", type=float, default=1e-4)
    p.add_argument("--mass", type=float, default=1.25)
    p.add_argument("--friction", type=float, default=0.8, help="palm-box friction for the gate")
    p.add_argument("--mpc", default="{}", help="json of MpcCfg overrides")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    clips = [c.strip() for c in a.clips.read_text().split() if c.strip()]
    scales = {k: float(v["scale"]) for k, v in json.loads(a.scales.read_text()).items()}
    mpc = json.loads(a.mpc)
    mpc.update({k: tuple(v) for k, v in mpc.items() if isinstance(v, list)})
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for c in clips:
        kin = a.kin / f"{c}_original.npz"
        if not kin.exists() and a.retarget:
            _retarget(a.retarget, c, kin, a.out / f"retarget_{c}.log")
        jobs.append(Job(c, kin, scales[c], a.out, a.sim_dt, a.mass, a.friction, mpc))
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_safe, jobs))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (a.out / "e2e.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(bool(r.get('pass')) for r in rows)}/{len(rows)} pass")


def _safe(job: Job) -> dict:
    try:
        return run_clip(job)
    except Exception as e:  # one clip's crash is that clip's failure, not the set's
        return {"clip": job.clip, "pass": False, "sim_failed": f"error: {type(e).__name__}: {e}"}


if __name__ == "__main__":
    main()
