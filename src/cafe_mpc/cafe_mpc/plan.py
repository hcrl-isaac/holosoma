"""Whole-clip trajectory optimization, whose plan the MPC then tracks in the simulator."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pinocchio as pin

from cafe_mpc._core import Plant
from cafe_mpc.box import BoxContacts
from cafe_mpc.mpc import CafeMpc, MpcCfg
from cafe_mpc.reference import Reference
from cafe_mpc.robots import RobotCfg


@dataclass
class PlanCfg:
    """Solver passes over the clip, each starting from the last one's result."""

    passes: tuple[tuple[tuple[float, float], float], ...] = (
        ((0.02, 0.01), 0.0),
        ((0.01, 0.003), 0.005),
        ((0.005, 0.001), 0.005),
    )
    """``MpcCfg.friction_barrier`` and ``min_force`` of each pass, softest first."""
    iters: int = 80
    from_rest: bool = False
    """Start the plan at rest rather than at the reference's velocity."""
    cone_rho: float = 0.0
    """Augmented-Lagrangian penalty that makes the friction cones hard after the barrier passes; 0 skips it."""
    cone_rounds: int = 0
    """Multiplier updates, each followed by a solve from the last result."""
    dt: float = 0.0
    """Plan step (s), resampled to the MPC step afterwards; 0 plans at the MPC step. Bounds memory on long takes."""


@dataclass
class Plan:
    """A whole clip solved at once."""

    ref: Reference
    """The planned motion with the source's contact schedule."""
    u: np.ndarray
    gap: float
    """Summed dynamics error left in the plan; large means the solver stopped early."""
    converged: bool
    cone_violation: list[float] | None = None
    """Worst friction-cone row before each multiplier update, as a fraction of body weight (negative is outside)."""
    cone_mult: list[np.ndarray] | None = None
    """Each step's settled multipliers, 5 x active contacts."""


def plan_clip(
    robot: RobotCfg,
    plant: Plant,
    edges: list[list[int]],
    ref: Reference,
    cfg: MpcCfg,
    box: BoxContacts | None = None,
    plan: PlanCfg | None = None,
) -> Plan:
    """Solve every step of a clip together, so that later contacts shape the motion before them.

    Args:
        robot: The robot's cfg.
        plant: The robot, and the box if there is one.
        edges: Contact ids of each sole edge.
        ref: The source motion.
        cfg: Weights, shared with the MPC.
        box: The box's contacts.
        plan: The solver passes.

    Returns:
        The plan.
    """
    plan = plan or PlanCfg()
    soles = [f for e in robot.contact_frames() for f in e]
    n = len(ref)
    xs: list[np.ndarray] = []
    us: list[np.ndarray] = []
    for barrier, min_force in plan.passes:
        mpc = CafeMpc(robot, plant, edges, replace(cfg, friction_barrier=barrier, min_force=min_force), box)
        mpc.prepare(ref, soles)
        if box:
            box.place(plant, mpc.model, mpc.data, None)
        if not xs:
            first = [mpc.guess(i) for i in range(n)]
            xs, us = [g[0] for g in first], [g[1] for g in first[:-1]]
            xs[0] = np.r_[ref.q[0], np.zeros(plant.nv) if plan.from_rest else ref.v[0]]
        options = mpc.solver.options
        options.max_iters = plan.iters
        mpc.solver.options = options
        result = mpc.solver.solve(mpc.whole, xs[0], xs, us)
        xs, us = list(result.xs), list(result.us)

    worst, mults = [], None
    if plan.cone_rho > 0 and plan.cone_rounds > 0:
        w = mpc.solver.weights
        w.cone_rho = plan.cone_rho
        mpc.solver.weights = w
        for _ in range(plan.cone_rounds):
            zs = [mpc.solver.cone(mpc.whole[i], xs[i], us[i]) for i in range(n - 1)]
            worst.append(min((float(z.min()) for z in zs if z.size), default=0.0))
            for i, z in enumerate(zs):
                mu = mpc.whole[i].cone_mult if mpc.whole[i].cone_mult.shape == z.shape else np.zeros_like(z)
                mpc.whole[i].cone_mult = np.maximum(0.0, mu - plan.cone_rho * z)
            result = mpc.solver.solve(mpc.whole, xs[0], xs, us)
            xs, us = list(result.xs), list(result.us)
        zs = [mpc.solver.cone(mpc.whole[i], xs[i], us[i]) for i in range(n - 1)]
        worst.append(min((float(z.min()) for z in zs if z.size), default=0.0))
        mults = [np.array(s.cone_mult) for s in mpc.whole]

    x = np.array(xs)
    q, v = x[:, : plant.nq], x[:, plant.nq :]
    frames = [mpc.model.getFrameId(f) for f in (*soles, *robot.palms)]
    points = np.empty_like(ref.points)
    for i in range(n):
        pin.framesForwardKinematics(mpc.model, mpc.data, q[i, : mpc.model.nq])
        points[i] = [mpc.data.oMf[f].translation for f in frames]
    planned = replace(ref, q=q, v=v, a=np.gradient(v, ref.dt, axis=0), points=points)
    return Plan(planned, np.array(us), result.gap, result.converged, worst or None, mults)
