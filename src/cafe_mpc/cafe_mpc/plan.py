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
    from_rest: bool = True
    """Start the plan at rest, as a clip that begins standing does; a window cut mid-motion starts at the reference's
    velocity instead."""


@dataclass
class Plan:
    """A whole clip solved at once."""

    ref: Reference
    """The planned motion with the source's contact schedule."""
    u: np.ndarray
    gap: float
    """Summed dynamics error left in the plan; large means the solver stopped early."""
    converged: bool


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

    x = np.array(xs)
    q, v = x[:, : plant.nq], x[:, plant.nq :]
    frames = [mpc.model.getFrameId(f) for f in (*soles, *robot.palms)]
    points = np.empty_like(ref.points)
    for i in range(n):
        pin.framesForwardKinematics(mpc.model, mpc.data, q[i, : mpc.model.nq])
        points[i] = [mpc.data.oMf[f].translation for f in frames]
    planned = replace(ref, q=q, v=v, a=np.gradient(v, ref.dt, axis=0), points=points)
    return Plan(planned, np.array(us), result.gap, result.converged)
