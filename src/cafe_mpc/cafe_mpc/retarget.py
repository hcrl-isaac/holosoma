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
from cafe_mpc.box import BoxCfg, BoxContacts, attach_box
from cafe_mpc.mpc import CafeMpc, MpcCfg, Rollout
from cafe_mpc.plan import PlanCfg, plan_clip
from cafe_mpc.reference import Reference, load_hands, load_object, load_qpos, make_reference
from cafe_mpc.robots import ROBOTS, make_plant, pin_model
from cafe_mpc.sim import MujocoPlant


def retarget(
    robot: str,
    clip: Path,
    start: float,
    seconds: float,
    cfg: MpcCfg,
    friction: float = 0.7,
    simulate: bool = True,
    box: BoxCfg | None = None,
    plan: PlanCfg | None = None,
    grasp_from: str = "robot",
    sim_timestep: float = 0.001,
) -> tuple[Reference, Rollout, dict]:
    """Run the MPC over a window of a clip.

    Args:
        robot: Key of ``ROBOTS``.
        clip: Retarget file, see :func:`cafe_mpc.reference.load_qpos`.
        start: Window start (s).
        seconds: Window length (s); 0 runs to the end.
        cfg: MPC settings.
        friction: Sole friction coefficient.
        box: The box the clip carries, if it has one.
        plan: Solve the whole clip with this first, and have the MPC track the result.
        grasp_from: ``robot`` reads which box face each palm holds and when from the retarget's palms, ``source``
            from the source hands it keeps.
        simulate: Control MuJoCo, so the result is a simulated motion, not the solver's own model.
        sim_timestep: MuJoCo step (s); a finer step keeps fast limbs from gaining momentum through integration error.

    Returns:
        The reference, the rollout and its audit.
    """
    rc = ROBOTS[robot]
    load = (box.mass, box.inertia) if box else ()
    plant, edges = make_plant(rc, friction * cfg.friction_margin, *load)
    qpos, fps = load_qpos(clip, rc, plant.joint_names)
    pose = load_object(clip, plant.nu) if box else None
    window = slice(round(start * fps), None)
    steps = None
    if seconds > 0:
        steps = round(seconds / cfg.dt)
        horizon = cfg.whole_body_steps * cfg.dt + cfg.tail_steps * cfg.tail_dt
        window = slice(window.start, window.start + round((seconds + horizon) * fps) + 2)
    ref = make_reference(qpos[window], fps, rc, cfg.dt, (plant.lower, plant.upper))
    contacts = None
    if box and pose is not None:
        model = pin_model(rc)
        hands = load_hands(clip)[window] if grasp_from == "source" else None
        ref = attach_box(ref, model, pose[window], fps, rc, box, hands)
        assert ref.box is not None
        contacts = BoxContacts(
            rc, plant, box, ref.box, cfg.friction_margin * cfg.palm_friction_margin, cfg.palm_barrier
        )
    sim = MujocoPlant(rc, plant, friction, box, timestep=sim_timestep) if simulate else None
    target = ref
    if plan and plan.dt > cfg.dt:
        assert not box, "a coarser plan step is not supported with a box"
        coarse = make_reference(qpos[window], fps, rc, plan.dt, (plant.lower, plant.upper))
        q = plan_clip(rc, plant, edges, coarse, dataclasses.replace(cfg, dt=plan.dt), None, plan).ref.q.copy()
        q[:, 7:] = np.clip(q[:, 7:], plant.lower, plant.upper)  # the plan's joint limits are soft
        fine = make_reference(q, 1 / plan.dt, rc, cfg.dt, (plant.lower, plant.upper), smooth=0.0)
        n = min(len(fine), len(ref))
        # the contact schedule stays the source's, read at the MPC step
        target = Reference(ref.dt, fine.q[:n], fine.v[:n], fine.a[:n], fine.points[:n], ref.planted[:n])
    elif plan:
        target = plan_clip(rc, plant, edges, ref, cfg, contacts, plan).ref
    soles = [f for e in rc.contact_frames() for f in e]
    roll = CafeMpc(rc, plant, edges, cfg, contacts).run(target, soles, steps, sim=sim)
    return ref, roll, audit(rc, plant, ref, roll, friction, box)


def mujoco_qpos(q: np.ndarray, n_joints: int) -> np.ndarray:
    """Root position, quaternion wxyz and joints, then the box's pose the same way, as in the retargets this reads."""
    n = 7 + n_joints
    robot = [q[:, :3], q[:, [6, 3, 4, 5]], q[:, 7:n]]
    box = [q[:, n : n + 3], q[:, [n + 6, n + 3, n + 4, n + 5]]] if q.shape[1] > n else []
    return np.hstack(robot + box)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=list(ROBOTS), required=True)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 runs to the end of the clip")
    ap.add_argument("--friction", type=float, default=0.7)
    ap.add_argument("--box", type=float, nargs=3, metavar=("X", "Y", "Z"), help="size (m) of the box the clip carries")
    ap.add_argument("--box-mass", type=float, default=1.25)
    ap.add_argument("--model-only", action="store_true", help="run the plans through the solver's model, not MuJoCo")
    ap.add_argument("--plan", action="store_true", help="solve the whole clip first and track that")
    ap.add_argument("--grasp-from", choices=("robot", "source"), default="robot", help="what times the grasps")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="MpcCfg fields, as JSON values")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = dataclasses.replace(MpcCfg(), **{k: json.loads(v) for k, v in (s.split("=", 1) for s in args.set)})
    box = BoxCfg(tuple(args.box), args.box_mass) if args.box else None
    ref, roll, metrics = retarget(
        args.robot,
        args.clip,
        args.start,
        args.seconds,
        cfg,
        args.friction,
        not args.model_only,
        box,
        PlanCfg() if args.plan else None,
        args.grasp_from,
    )
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=1))
    if args.out:
        names = make_plant(ROBOTS[args.robot])[0].joint_names
        np.savez_compressed(
            args.out,
            qpos=mujoco_qpos(roll.q, len(names)),
            ref_qpos=mujoco_qpos(ref.q, len(names)),
            qvel_pin=roll.v,
            torque=roll.u,
            contact_force=roll.force,
            planted=ref.planted,
            joint_names=np.array(names),
            fps=1.0 / ref.dt,
            box_size=np.array(box.size if box else []),
            held=ref.box.held if ref.box else np.array([]),
            metrics=json.dumps(metrics),
        )


if __name__ == "__main__":
    main()
