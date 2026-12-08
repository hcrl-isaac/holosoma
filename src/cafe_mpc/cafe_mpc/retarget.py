"""Make a kinematic retarget dynamically feasible.

python -m cafe_mpc.retarget --robot t2 --clip walk1_subject1.npz --start 10 --seconds 5 --out out.npz
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from cafe_mpc.audit import audit
from cafe_mpc.mpc import CafeMpc, MpcCfg, Rollout
from cafe_mpc.reference import Reference, load_qpos, make_reference
from cafe_mpc.robots import ROBOTS, make_plant


def retarget(
    robot: str, clip: Path, start: float, seconds: float, cfg: MpcCfg, friction: float = 0.7
) -> tuple[Reference, Rollout, dict]:
    """Run the MPC over a window of a clip.

    Args:
        robot: Key of ``ROBOTS``.
        clip: Retarget file, see :func:`cafe_mpc.reference.load_qpos`.
        start: Window start (s).
        seconds: Window length (s); 0 runs to the end.
        cfg: MPC settings.
        friction: Sole friction coefficient.

    Returns:
        The reference, the rollout and its audit.
    """
    rc = ROBOTS[robot]
    plant, edges = make_plant(rc, friction)
    qpos, fps = load_qpos(clip, rc, plant.joint_names)
    end = len(qpos) if seconds <= 0 else round((start + seconds) * fps) + 1
    ref = make_reference(qpos[round(start * fps) : end], fps, rc, cfg.dt, (plant.lower, plant.upper))
    roll = CafeMpc(rc, plant, edges, cfg).run(ref, [f for edge in rc.sole_frames() for f in edge])
    return ref, roll, audit(rc, plant, ref, roll, friction)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=list(ROBOTS), required=True)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 runs to the end of the clip")
    ap.add_argument("--friction", type=float, default=0.7)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="MpcCfg fields, as JSON values")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = dataclasses.replace(MpcCfg(), **{k: json.loads(v) for k, v in (s.split("=", 1) for s in args.set)})
    ref, roll, metrics = retarget(args.robot, args.clip, args.start, args.seconds, cfg, args.friction)
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=1))
    if args.out:
        # MuJoCo convention, like the retargets this reads: root position, quaternion wxyz, joints
        to_mj = lambda q: np.hstack([q[:, :3], q[:, [6, 3, 4, 5]], q[:, 7:]])  # noqa: E731
        np.savez_compressed(
            args.out,
            qpos=to_mj(roll.q),
            ref_qpos=to_mj(ref.q),
            qvel_pin=roll.v,
            torque=roll.u,
            sole_force=roll.force,
            planted=ref.planted,
            joint_names=np.array(make_plant(ROBOTS[args.robot])[0].joint_names),
            fps=1.0 / ref.dt,
            metrics=json.dumps(metrics),
        )


if __name__ == "__main__":
    main()
