"""The receding-horizon loop: track a kinematic reference through the contact dynamics and keep what the plant does."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from cafe_mpc._core import Barrier, Options, Plant, Solver, Stage, StageKind, Weights
from cafe_mpc.reference import Reference
from cafe_mpc.robots import RobotCfg, per_joint


@dataclass
class MpcCfg:
    """Horizon, tracking weights and constraint softness. Costs are integrals over time, so steps can change freely."""

    dt: float = 0.01
    whole_body_steps: int = 50
    tail_steps: int = 10
    tail_dt: float = 0.05
    replan: int = 2
    """Whole-body steps executed per solve."""
    first_iters: int = 60
    iters: int = 3
    threads: int = 8

    base_pos: tuple[float, float, float] = (100.0, 100.0, 200.0)
    base_rot: float = 100.0
    joint: float = 10.0
    base_vel: float = 2.0
    joint_vel: float = 0.05
    torque: float = 0.5
    sole: float = 500.0
    planted_sole: float = 5.0
    """Replaces ``sole`` while a corner is planted, where the retarget may slide and the plant may not."""
    palm: float = 50.0
    landing: float = 1000.0
    terminal: float = 10.0
    """Multiplies the tracking weights of the last whole-body stage, over one step."""

    com: float = 200.0
    momentum: float = 10.0
    angular_momentum: float = 20.0
    tail_force: float = 1.0

    torque_barrier: tuple[float, float] = (0.05, 0.02)
    joint_barrier: tuple[float, float] = (0.05, 0.01)
    joint_vel_barrier: tuple[float, float] = (0.02, 0.05)
    friction_barrier: tuple[float, float] = (0.02, 0.01)
    clearance_barrier: tuple[float, float] = (0.01, 0.001)
    tail_friction_barrier: tuple[float, float] = (0.02, 0.01)


@dataclass
class Rollout:
    """What the plant did: ``q`` and ``v`` have one more row than ``u`` and ``force``."""

    q: np.ndarray
    v: np.ndarray
    u: np.ndarray
    force: np.ndarray
    """World force on each sole corner (N), shape (T, 8, 3)."""
    solve_ms: list[float] = field(default_factory=list)
    iters: list[int] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)
    diverged_at: int | None = None
    """Step at which the solver failed or the base left the reference, if it did."""


class CafeMpc:
    """Cascaded-fidelity MPC over one reference: whole-body stages, then centroidal ones."""

    def __init__(self, robot: RobotCfg, plant: Plant, edges: list[list[int]], cfg: MpcCfg):
        self.plant, self.edges, self.cfg = plant, edges, cfg
        w = Weights()
        w.q = np.concatenate(
            [cfg.base_pos, np.full(3, cfg.base_rot), cfg.joint * per_joint(plant.joint_names, robot.joint_weight, 1.0)]
        )
        w.v = np.concatenate([np.full(6, cfg.base_vel), np.full(plant.nu, cfg.joint_vel)])
        w.u = np.full(plant.nu, cfg.torque)
        w.point = np.ones(3)
        w.landing = cfg.landing
        w.centroidal = np.repeat([cfg.com, cfg.momentum, cfg.angular_momentum], 3)
        w.centroidal_force = cfg.tail_force
        w.torque = Barrier(*cfg.torque_barrier)
        w.joint = Barrier(*cfg.joint_barrier)
        w.joint_vel = Barrier(*cfg.joint_vel_barrier)
        w.friction = Barrier(*cfg.friction_barrier)
        w.clearance = Barrier(*cfg.clearance_barrier)
        w.centroidal_friction = Barrier(*cfg.tail_friction_barrier)
        opt = Options()
        opt.threads = cfg.threads
        self.solver = Solver(plant, w, opt)
        self.model = pin.buildModelFromUrdf(str(robot.urdf), pin.JointModelFreeFlyer())
        self.model.armature[6:] = plant.armature
        self.data = self.model.createData()

    def _active(self, planted: np.ndarray) -> list[int]:
        return [c for e, on in zip(self.edges, planted) if on for c in e]

    def _torque_guess(self, ref: Reference, i: int) -> np.ndarray:
        """Torques that track the reference with the least contact force that balances the base."""
        tau = pin.rnea(self.model, self.data, ref.q[i], ref.v[i], ref.a[i])
        active = np.flatnonzero(np.repeat(ref.planted[i], 2))
        u = tau[6:].copy()
        if len(active):
            pin.computeJointJacobians(self.model, self.data, ref.q[i])
            pin.updateFramePlacements(self.model, self.data)
            rows = [
                pin.getFrameJacobian(self.model, self.data, f, pin.LOCAL_WORLD_ALIGNED)[:3]
                for f in (self._sole_ids[c] for c in active)
            ]
            jac = np.vstack(rows)
            force = np.linalg.lstsq(jac[:, :6].T, tau[:6], rcond=1e-6)[0]
            u -= jac[:, 6:].T @ force
        return np.clip(u, -0.8 * self.plant.effort_limit, 0.8 * self.plant.effort_limit)

    def _prepare(self, ref: Reference, sole_frames: list[str]) -> None:
        self._sole_ids = [self.model.getFrameId(f) for f in sole_frames]
        self.ref = ref
        n = len(ref)
        self.u_guess = np.array([self._torque_guess(ref, i) for i in range(n)])
        self.c_ref = np.array([self.plant.centroidal(ref.q[i], ref.v[i]) for i in range(n)])
        self.whole = [self._whole_body_stage(i) for i in range(n)]

    def _whole_body_stage(self, i: int) -> Stage:
        ref, cfg = self.ref, self.cfg
        prev = ref.planted[max(i - 1, 0)]
        s = Stage()
        s.dt = cfg.dt
        s.active = self._active(ref.planted[i])
        s.closing = self._active(ref.planted[i] & ~prev)
        s.open = self._active(~ref.planted[i])
        s.q_ref, s.v_ref, s.u_ref = ref.q[i], ref.v[i], np.zeros(self.plant.nu)
        s.point_ref = ref.points[i].T
        s.point_weight = np.r_[np.where(np.repeat(ref.planted[i], 2), cfg.planted_sole, cfg.sole), np.full(2, cfg.palm)]
        return s

    def _tail(self, start: int) -> list[Stage]:
        """The projection and centroidal stages from step ``start`` on, at the reference's footholds."""
        cfg, ref = self.cfg, self.ref
        proj = Stage()
        proj.kind = StageKind.PROJECTION
        out, stride = [proj], round(cfg.tail_dt / cfg.dt)
        for k in range(cfg.tail_steps + 1):
            i = min(start + k * stride, len(ref) - 1)
            s = Stage()
            s.kind, s.dt = StageKind.CENTROIDAL, cfg.tail_dt
            s.active = self._active(ref.planted[i])
            s.c_ref = self.c_ref[i]
            s.contact_pos = ref.points[i, :8][np.repeat(ref.planted[i], 2)].T
            out.append(s)
        return out

    def _horizon(self, i: int) -> list[Stage]:
        last = len(self.ref) - 1
        stages = [self.whole[min(i + k, last)] for k in range(self.cfg.whole_body_steps + 1)]
        if self.cfg.tail_steps:
            return stages[:-1] + self._tail(min(i + self.cfg.whole_body_steps, last))
        end = self._whole_body_stage(min(i + self.cfg.whole_body_steps, last))
        end.weight = self.cfg.terminal
        return stages[:-1] + [end]

    def _guess(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        j = min(i, len(self.ref) - 1)
        return np.r_[self.ref.q[j], self.ref.v[j]], self.u_guess[j]

    def _tail_guess(self, tail: list[Stage], last: tuple[list, list, list] | None = None) -> tuple[list, list]:
        """The last solution's offset from its reference, and its forces where the contacts are unchanged."""
        weight = np.array([0.0, 0.0, 9.81 * self.solver.mass])
        xs = [s.c_ref for s in tail[1:]]
        us = [np.zeros(0)] + [np.tile(weight / max(len(s.active), 1), len(s.active)) for s in tail[1:-1]]
        if last:
            stages, old_x, old_u = last
            xs = [x + old - s.c_ref for x, old, s in zip(xs, old_x, stages[1:])]
            us = [o if s.active == t.active else u for u, o, s, t in zip(us, old_u, stages, tail)]
        return xs, us

    def run(self, ref: Reference, sole_frames: list[str], max_drift: float = 0.5) -> Rollout:
        """Track a whole reference.

        Args:
            ref: The clip; its first state is where the plant starts.
            sole_frames: The sole contact frames, in contact-id order.
            max_drift: Base distance from the reference (m) that counts as a failure.

        Returns:
            The plant's trajectory, up to the failure if there was one.
        """
        self._prepare(ref, sole_frames)
        cfg, n_wb, nq = self.cfg, self.cfg.whole_body_steps, self.plant.nq
        x = self._guess(0)[0]
        xs = [self._guess(k)[0] for k in range(n_wb + 1)]
        us = [self._guess(k)[1] for k in range(n_wb)]
        states, controls, forces = [x], [], []
        last = None
        out = Rollout(*(np.empty(0),) * 4)
        for i in range(0, len(ref) - 1, cfg.replan):
            stages = self._horizon(i)
            # the projection stage holds the whole-body state the tail starts from
            guess_x, guess_u = list(xs), list(us)
            if cfg.tail_steps:
                tail_x, tail_u = self._tail_guess(stages[n_wb:], last)
                guess_x, guess_u = guess_x + tail_x, guess_u + tail_u
            opt = self.solver.options
            opt.max_iters = cfg.first_iters if i == 0 else cfg.iters
            self.solver.options = opt
            start = time.perf_counter()
            try:
                res = self.solver.solve(stages, x, guess_x, guess_u)
            except RuntimeError:
                out.diverged_at = i
                break
            out.solve_ms.append(1e3 * (time.perf_counter() - start))
            out.iters.append(res.iters)
            out.gaps.append(res.gap)
            for k in range(min(cfg.replan, len(ref) - 1 - i)):
                u = res.us[k] + res.K[k] @ self.solver.difference(stages[k], res.xs[k], x)
                u = np.clip(u, -self.plant.effort_limit, self.plant.effort_limit)
                _, lam = self.plant.forward(x[:nq], x[nq:], u, stages[k].active)
                force = np.zeros((8, 3))
                force[stages[k].active] = lam.reshape(-1, 3)
                x = self.solver.eval(stages[k], stages[k + 1], x, u, False)["xnext"]
                states.append(x)
                controls.append(u)
                forces.append(force)
            if not np.isfinite(x).all() or np.linalg.norm(x[:3] - ref.q[len(states) - 1, :3]) > max_drift:
                out.diverged_at = i
                break
            last = (stages[n_wb:], res.xs[n_wb + 1 :], res.us[n_wb:])
            # shift the plan; the steps it lacks start from the reference
            r = cfg.replan
            xs = res.xs[r : n_wb + 1] + [self._guess(i + n_wb + 1 + k)[0] for k in range(r)]
            us = res.us[r:n_wb] + [self._guess(i + n_wb + k)[1] for k in range(r)]
        path = np.array(states)
        out.q, out.v, out.u, out.force = path[:, :nq], path[:, nq:], np.array(controls), np.array(forces)
        return out
