"""How physically possible a trajectory is, for a kinematic reference and for an MPC rollout alike."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
from scipy.optimize import nnls

from cafe_mpc._core import Plant
from cafe_mpc.mpc import Rollout
from cafe_mpc.reference import Reference
from cafe_mpc.robots import SOLE_RADIUS, RobotCfg


def _cone_rays(friction: float) -> np.ndarray:
    mu = friction / np.sqrt(2.0)
    return np.array([[mu, mu, 1], [mu, -mu, 1], [-mu, mu, 1], [-mu, -mu, 1]], dtype=float).T


def missing_wrench(model: pin.Model, q, v, a, frames, planted, friction: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """What no contact force on the planted soles can supply: the help a motion needs from nowhere.

    Args:
        model: The robot.
        q: Configurations, shape (T, nq).
        v: Velocities.
        a: Accelerations.
        frames: Frame ids of the eight sole corners.
        planted: Which corners may push, shape (T, 8).
        friction: Friction coefficient.

    Returns:
        Residual force as a fraction of body weight, and the joint torques that go with the best forces.
    """
    data, rays = model.createData(), _cone_rays(friction)
    weight = pin.computeTotalMass(model) * 9.81
    scale = np.r_[np.ones(3), np.full(3, 1 / 0.3)] / weight  # moments at a 0.3 m arm
    residual, torque = np.zeros(len(q)), np.zeros((len(q), model.nv - 6))
    for t in range(len(q)):
        tau = pin.rnea(model, data, q[t], v[t], a[t])
        torque[t] = tau[6:]
        on = np.flatnonzero(planted[t])
        if not len(on):
            residual[t] = np.linalg.norm(scale * tau[:6])
            continue
        pin.computeJointJacobians(model, data, q[t])
        pin.updateFramePlacements(model, data)
        gen = np.hstack(
            [pin.getFrameJacobian(model, data, frames[c], pin.LOCAL_WORLD_ALIGNED)[:3].T @ rays for c in on]
        )
        coef, residual[t] = nnls(scale[:, None] * gen[:6], scale * tau[:6])
        torque[t] -= gen[6:] @ coef
    return residual, torque


def audit(robot: RobotCfg, plant: Plant, ref: Reference, roll: Rollout, friction: float = 0.7) -> dict:
    """Compare a rollout with its reference.

    Args:
        robot: The robot.
        plant: Its plant, for the limits.
        ref: The kinematic reference.
        roll: The MPC's rollout.
        friction: Friction coefficient the forces are judged by.

    Returns:
        Flat metrics; ``ref_`` ones describe the reference.
    """
    model = pin.buildModelFromUrdf(str(robot.urdf), pin.JointModelFreeFlyer())
    model.armature[6:] = plant.armature
    data = model.createData()
    frames = [model.getFrameId(f) for edge in robot.sole_frames() for f in edge]
    palms = [model.getFrameId(f) for f in robot.palms]
    n = len(roll.u)
    planted = np.repeat(ref.planted[:n], 2, axis=1)
    res, tau = missing_wrench(model, ref.q[:n], ref.v[:n], ref.a[:n], frames, planted, friction)
    limit = plant.effort_limit

    soles, hands = np.empty((n, 8, 3)), np.empty((n, 2, 3))
    for t in range(n):
        pin.framesForwardKinematics(model, data, roll.q[t])
        soles[t] = [data.oMf[f].translation for f in frames]
        hands[t] = [data.oMf[f].translation for f in palms]
    base = np.array([pin.difference(model, ref.q[t], roll.q[t]) for t in range(n)])
    normal = roll.force[..., 2]
    tangent = np.linalg.norm(roll.force[..., :2], axis=-1)
    weight = pin.computeTotalMass(model) * 9.81
    slip = np.linalg.norm(np.diff(soles[..., :2], axis=0), axis=-1) / ref.dt
    held = planted[1:] & planted[:-1]
    pct = lambda x, p: float(np.percentile(x, p)) if np.size(x) else 0.0  # noqa: E731
    return {
        "seconds": n * ref.dt,
        "diverged_at_s": None if roll.diverged_at is None else roll.diverged_at * ref.dt,
        "ref_missing_force_p50_bw": pct(res, 50),
        "ref_missing_force_p95_bw": pct(res, 95),
        "ref_infeasible_frac": float((res > 0.05).mean()),
        "ref_torque_over_limit_frac": float((np.abs(tau) > limit).any(1).mean()),
        "pulling_frac": float((normal < -0.005 * weight).any(1).mean()),
        "pull_max_bw": float(max(0.0, -normal.min()) / weight),
        "cone_violation_frac": float((tangent > friction * np.maximum(normal, 0) + 0.005 * weight).any(1).mean()),
        "torque_at_limit_frac": float((np.abs(roll.u) > 0.999 * limit).any(1).mean()),
        "torque_frac_p99": pct(np.abs(roll.u) / limit, 99),
        "torque_jitter_p95": pct(np.abs(np.diff(roll.u, axis=0)) / limit, 95),
        "joint_limit_over_deg": float(
            np.degrees(np.maximum(roll.q[:, 7:] - plant.upper, plant.lower - roll.q[:, 7:]).max())
        ),
        "joint_speed_over_frac": float((np.abs(roll.v[:, 6:]) > plant.velocity_limit).any(1).mean()),
        "floor_penetration_max_mm": float(1e3 * max(0.0, SOLE_RADIUS - soles[..., 2].min())),
        "planted_slip_p95_cm_s": pct(100 * slip[held], 95),
        "base_pos_err_mean_cm": float(100 * np.linalg.norm(roll.q[:n, :3] - ref.q[:n, :3], axis=1).mean()),
        "base_pos_err_max_cm": float(100 * np.linalg.norm(roll.q[:n, :3] - ref.q[:n, :3], axis=1).max()),
        "base_rot_err_mean_deg": float(np.degrees(np.linalg.norm(base[:, 3:6], axis=1)).mean()),
        "joint_err_mean_deg": float(np.degrees(np.abs(base[:, 6:])).mean()),
        "sole_err_mean_cm": float(100 * np.linalg.norm(soles - ref.points[:n, :8], axis=-1).mean()),
        "palm_err_mean_cm": float(100 * np.linalg.norm(hands - ref.points[:n, 8:], axis=-1).mean()),
        "plan_gap_p50": pct(roll.gaps, 50),
        "plan_gap_p95": pct(roll.gaps, 95),
        "solve_ms_p50": pct(roll.solve_ms[1:], 50),
        "compute_s_per_s": float(sum(roll.solve_ms) / 1e3 / max(n * ref.dt, 1e-9)),
    }
