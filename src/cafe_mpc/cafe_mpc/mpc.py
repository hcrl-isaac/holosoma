"""The receding-horizon loop: track a kinematic reference through the contact dynamics and keep what the plant does."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from cafe_mpc._core import Barrier, Options, Plant, Result, Solver, Stage, StageKind, Weights
from cafe_mpc.box import BoxContacts
from cafe_mpc.reference import BoxTrack, Reference
from cafe_mpc.robots import SOLE_RADIUS, RobotCfg, per_joint, pin_model
from cafe_mpc.sim import MujocoPlant


@dataclass
class MpcCfg:
    """Horizon, tracking weights and constraint softness. Costs are integrals over time, so steps can change freely."""

    dt: float = 0.01
    whole_body_steps: int = 50
    tail_steps: int = 10
    tail_dt: float = 0.05
    replan: int = 2
    """Whole-body steps executed per solve."""
    pd_frequency: float = 10.0
    """Natural frequency (Hz) of the joint PD that follows a plan in the simulator, on the motor armature alone."""
    pd_damping: float = 2.0
    """Its damping ratio. A frequency of 0 uses the solver's own feedback gains, which assume soles never lift."""
    friction_margin: float = 1.0
    """Share of the floor's friction coefficient that plans may use."""
    palm_friction_margin: float = 0.6
    """Further share of it that palms may use on a box, which sets how hard they squeeze."""
    min_force: float = 0.0
    """Normal force the friction barrier keeps on every contact point, as a share of its force scale."""
    late_height: float = 0.003
    """Height (m) above which a sole edge the schedule has planted is planned as still landing."""
    late_speed: float = 0.5
    """Descent speed (m/s) that sets how soon it lands."""
    late_steps: tuple[int, int] = (2, 15)
    """Bounds on that delay, in whole-body steps."""
    early_steps: int = 8
    """An edge already on the floor this many steps or fewer before its landing counts as landed; 0 disables."""
    tip_height: float = 0.0
    """Height (m) above which one corner of a planted, landed sole edge is planned as lifted; 0 disables."""
    first_iters: int = 60
    iters: int = 3
    threads: int = 8

    base_pos: tuple[float, float, float] = (100.0, 100.0, 200.0)
    base_rot: float = 100.0
    joint: float = 10.0
    base_vel: float = 2.0
    joint_vel: float = 0.05
    torque: float = 0.5
    torque_smooth: float = 0.0
    ff_interp: bool = False
    """Ramp the feedforward torque linearly to the next stage's within each step, instead of holding it."""
    plan_blend: int = 0
    """Steps over which a new plan's feedforward fades in from the previous plan's."""
    """On each torque's distance from the last plan's at the same time, normalized like ``torque``."""
    sole: float = 500.0
    planted_sole: float = 5.0
    """Replaces ``sole`` while a corner is planted, where the retarget may slide and the plant may not."""
    palm: float = 50.0
    rest_point: float = 50.0
    """Replaces ``sole`` for rest-edge points (knees, seat) while they are not planted."""
    landing: float = 1000.0
    touch: float = 10.0
    """On the speed of every contact point just before it closes."""
    terminal: float = 10.0
    """Multiplies the tracking weights of the last whole-body stage, over one step."""

    box_pos: float = 500.0
    box_rot: float = 50.0
    box_vel: float = 2.0
    grasp: float = 500.0
    """On each palm pad's distance from its spot on the box as the palms close."""
    palm_barrier: float = 0.1
    """Multiplies the friction barrier of the palm pads; the squeeze grows with its square root."""
    touch_speed: float = 0.2
    """Speed (m/s) at which palms and box may close what is left of their gap; slower ones close later."""
    touch_delay: int = 20
    """Most steps that they may be late."""
    palm_close: float = 0.005
    """Mean pad distance (m) at which a palm may grasp; a tilted palm flattens as it closes."""
    palm_near: int = 40
    """Steps around a grasp during which an open palm must stay outside its box face."""
    standoff: float = 0.0
    """Distance (m) along its face's outward normal that an open palm's target is held off the box while it
    reaches; eased to 0 at the grasp and release."""
    standoff_steps: int = 15
    """Steps from a grasp over which the standoff eases in."""
    reach_base: float = 1.0
    """Multiplies the base position weights within ``palm_near`` steps of a grasp, while the palms are open."""
    wrist_rest: float = 0.3
    """Fraction of the way the wrist targets move toward straight while the hands hold nothing; reached
    ``palm_near`` steps after a grasp window ends."""

    com: float = 200.0
    momentum: float = 10.0
    angular_momentum: float = 20.0
    tail_force: float = 1.0

    torque_barrier: tuple[float, float] = (0.05, 0.02)
    joint_barrier: tuple[float, float] = (0.05, 0.01)
    joint_vel_barrier: tuple[float, float] = (0.02, 0.05)
    friction_barrier: tuple[float, float] = (0.02, 0.01)
    cone_rho: float = 0.0
    """Augmented-Lagrangian penalty on the friction cones; each replan updates the multipliers of the stages it
    solved, so a stage's cone is near hard by the time it executes. 0 leaves only the barrier."""
    clearance_barrier: tuple[float, float] = (0.01, 0.001)
    palm_clearance_barrier: tuple[float, float] = (1e-4, 0.001)
    """Far weaker than the soles', which would hold open hands centimeters off the box against ``palm``."""
    tail_friction_barrier: tuple[float, float] = (0.02, 0.01)
    self_contact: float = 1e3
    """Quadratic weight on how far two of the robot's self-contact spheres overlap."""
    self_margin: float = 0.0
    """Gap (m) between two self-contact spheres at which the cost starts."""


@dataclass
class Rollout:
    """What the plant did: ``q`` and ``v`` have one more row than ``u`` and ``force``."""

    q: np.ndarray
    v: np.ndarray
    u: np.ndarray
    force: np.ndarray
    """World force on each sole corner, then each palm pad and box corner if there are any (N), shape (T, n, 3)."""
    solve_ms: list[float] = field(default_factory=list)
    iters: list[int] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)
    diverged_at: int | None = None
    """Step at which the solver failed or the base left the reference, if it did."""


class CafeMpc:
    """Cascaded-fidelity MPC over one reference: whole-body stages, then centroidal ones."""

    def __init__(
        self, robot: RobotCfg, plant: Plant, edges: list[list[int]], cfg: MpcCfg, box: BoxContacts | None = None
    ):
        self.plant, self.edges, self.cfg, self.box, self.robot = plant, edges, cfg, box, robot
        extra = 6 if box else 0
        w = Weights()
        w.q = np.concatenate(
            [cfg.base_pos, np.full(3, cfg.base_rot), cfg.joint * per_joint(plant.joint_names, robot.joint_weight, 1.0)]
            + ([np.full(3, cfg.box_pos), np.full(3, cfg.box_rot)] if box else [])
        )
        w.v = np.concatenate([np.full(6, cfg.base_vel), np.full(plant.nu, cfg.joint_vel), np.full(extra, cfg.box_vel)])
        w.u = np.full(plant.nu, cfg.torque + cfg.torque_smooth)
        w.point = np.ones(3)
        w.landing, w.grasp = cfg.landing, cfg.grasp
        w.min_force, w.touch = cfg.min_force, cfg.touch
        w.self_contact, w.self_margin = cfg.self_contact, cfg.self_margin
        w.centroidal = np.repeat([cfg.com, cfg.momentum, cfg.angular_momentum], 3)
        w.centroidal_force = cfg.tail_force
        w.torque = Barrier(*cfg.torque_barrier)
        w.joint = Barrier(*cfg.joint_barrier)
        w.joint_vel = Barrier(*cfg.joint_vel_barrier)
        w.friction = Barrier(*cfg.friction_barrier)
        w.cone_rho = cfg.cone_rho
        w.clearance = Barrier(*cfg.clearance_barrier)
        w.palm_clearance = Barrier(*cfg.palm_clearance_barrier)
        w.centroidal_friction = Barrier(*cfg.tail_friction_barrier)
        omega = 2 * np.pi * cfg.pd_frequency
        free, rest = np.zeros((plant.nu, 6)), np.zeros((plant.nu, extra))
        stiffness = plant.armature * omega**2
        self.pd = -np.hstack(
            [free, np.diag(stiffness), rest, free, np.diag(2 * cfg.pd_damping * plant.armature * omega), rest]
        )
        opt = Options()
        opt.threads = cfg.threads
        self.solver = Solver(plant, w, opt)
        self.model = pin_model(robot)
        self.model.armature[6:] = plant.armature
        self.data = self.model.createData()
        self.n_contacts = sum(map(len, edges)) + (box.count if box else 0)
        n_points = sum(map(len, edges))
        n_held = 2 * (len(robot.sole_frames()) + len(robot.fist_frames()))
        self._free_weight = np.where(np.arange(n_points) < n_held, cfg.sole, cfg.rest_point)
        # the forces a rollout reports, as MujocoPlant reports them: sole corners, then the box's contacts
        self._reported = np.r_[np.arange(2 * len(robot.sole_frames())), np.arange(n_points, self.n_contacts)]

    def _active(self, planted: np.ndarray) -> list[int]:
        return [c for e, on in zip(self.edges, planted) if on for c in e]

    def _torque_guess(self, ref: Reference, i: int) -> np.ndarray:
        """Torques that track the reference with the least contact force that balances the base."""
        q = ref.q[i, : self.model.nq]
        tau = pin.rnea(self.model, self.data, q, ref.v[i, : self.model.nv], ref.a[i, : self.model.nv])
        if self.box and ref.box and ref.box.held[i]:
            tau -= self.box.load(self.model, self.data, ref, i)
        active = np.flatnonzero(np.repeat(ref.planted[i], 2))
        u = tau[6:].copy()
        if len(active):
            pin.computeJointJacobians(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            rows = [
                pin.getFrameJacobian(self.model, self.data, f, pin.LOCAL_WORLD_ALIGNED)[:3]
                for f in (self._sole_ids[c] for c in active)
            ]
            jac = np.vstack(rows)
            force = np.linalg.lstsq(jac[:, :6].T, tau[:6], rcond=1e-6)[0]
            u -= jac[:, 6:].T @ force
        return np.clip(u, -0.8 * self.plant.effort_limit, 0.8 * self.plant.effort_limit)

    def _rest_wrists(self, ref: Reference) -> np.ndarray:
        """Pose targets with the wrists blended toward straight away from any grasp.

        Returns:
            The targets, shape like ``ref.q``.
        """
        q, near = ref.q.copy(), self.cfg.palm_near
        wrists = [i for i, n in enumerate(self.plant.joint_names) if re.fullmatch(self.robot.wrist_joints, n)]
        if not wrists or self.cfg.wrist_rest <= 0:
            return q
        free = np.ones(len(ref))
        if ref.box is not None and ref.box.held.any():
            held = np.flatnonzero(ref.box.held)
            gap = np.abs(np.arange(len(ref))[:, None] - held[None]).min(1)
            free = np.clip((gap - near) / near, 0.0, 1.0)
        cols = 7 + np.array(wrists)
        q[:, cols] *= 1.0 - self.cfg.wrist_rest * free[:, None]
        return q

    def _reach_targets(self, ref: Reference) -> None:
        """Palm targets held off their box faces, and base weights, for the steps around each grasp."""
        n, nv, cfg = len(ref), self.plant.nv, self.cfg
        self.palm_ref = ref.points[:, -2:].copy()
        self.q_weight = np.ones((n, nv))
        if ref.box is None or not ref.box.held.any():
            return
        held = np.flatnonzero(ref.box.held)
        gap = np.abs(np.arange(n)[:, None] - held[None]).min(1)
        reach = (gap > 0) & (gap <= cfg.palm_near)
        self.q_weight[reach, :3] *= cfg.reach_base
        ease = 0.5 - 0.5 * np.cos(np.pi * np.clip(gap / max(cfg.standoff_steps, 1), 0.0, 1.0))
        ease *= reach
        rot = Rotation.from_quat(ref.q[:, self.model.nq + 3 : self.model.nq + 7])
        for side, (axis, sign) in enumerate(ref.box.faces):
            out = rot.apply(sign * np.eye(3)[axis])
            self.palm_ref[:, side] += cfg.standoff * ease[:, None] * out

    def prepare(self, ref: Reference, sole_frames: list[str]) -> None:
        """Build every stage of a clip."""
        self._sole_ids = [self.model.getFrameId(f) for f in sole_frames]
        self.ref = ref
        if self.box:
            self.box.reset()
        n = len(ref)
        self.u_guess = np.array([self._torque_guess(ref, i) for i in range(n)])
        self.c_ref = np.array([self.plant.centroidal(ref.q[i], ref.v[i]) for i in range(n)])
        self.q_ref = self._rest_wrists(ref)
        self._reach_targets(ref)
        self.whole = [self._whole_body_stage(i) for i in range(n)]
        # past the clip's end the robot holds its last pose
        self.hold = self._whole_body_stage(n - 1, (ref.planted[-1], ref.planted[-1]), hold=True)
        self.hold.v_ref = np.zeros(self.plant.nv)
        self.c_hold = self.plant.centroidal(ref.q[-1], np.zeros(self.plant.nv))

    def _whole_body_stage(
        self,
        i: int,
        late: tuple[np.ndarray, np.ndarray] | None = None,
        hold: bool = False,
        track: BoxTrack | None = None,
    ) -> Stage:
        """The stage for step ``i``, with planted edges from ``late`` (this step's, the step before's) if given.

        With ``hold`` the box's contacts are as they were the step before.
        """
        ref, cfg = self.ref, self.cfg
        planted, prev = late or (ref.planted[i], ref.planted[max(i - 1, 0)])
        s = Stage()
        s.dt = cfg.dt
        s.active = self._active(planted)
        s.closing = self._active(planted & ~prev)
        s.open = self._active(~planted)
        if self.box and ref.box:
            active, closing, opened = self.box.schedule(track or ref.box, i, cfg.palm_near, hold)
            s.active, s.closing, s.open = s.active + active, s.closing + closing, s.open + opened
        s.q_ref, s.v_ref, s.u_ref = self.q_ref[i], ref.v[i], np.zeros(self.plant.nu)
        s.point_ref = np.r_[ref.points[i, :-2], self.palm_ref[i]].T
        s.q_weight = self.q_weight[i]
        free = np.where(np.repeat(planted, 2), cfg.planted_sole, self._free_weight)
        s.point_weight = np.r_[free, np.full(2, cfg.palm)]
        return s

    def _tail(self, start: int) -> list[Stage]:
        """The projection and centroidal stages from step ``start`` on, at the reference's footholds."""
        cfg, ref = self.cfg, self.ref
        proj = Stage()
        proj.kind = StageKind.PROJECTION
        out, stride = [proj], round(cfg.tail_dt / cfg.dt)
        for k in range(cfg.tail_steps + 1):
            step = start + k * stride
            i = min(step, len(ref) - 1)
            s = Stage()
            s.kind, s.dt = StageKind.CENTROIDAL, cfg.tail_dt
            s.active = self._active(ref.planted[i])
            s.c_ref = self.c_ref[i] if step == i else self.c_hold
            s.contact_pos = ref.points[i, : 2 * len(self.edges)][np.repeat(ref.planted[i], 2)].T
            out.append(s)
        return out

    def _measured_schedule(self, i: int, x: np.ndarray) -> np.ndarray | None:
        """The schedule from step ``i`` on, corrected for soles that land late or early; None if none do."""
        cfg, last = self.cfg, len(self.ref) - 1
        pin.framesForwardKinematics(self.model, self.data, x[: self.model.nq])
        corner = np.array([self.data.oMf[f].translation[2] for f in self._sole_ids]) - SOLE_RADIUS
        z = corner.reshape(-1, 2).min(1)
        self._tipped = {}
        if cfg.tip_height > 0:
            for e in np.flatnonzero(self.ref.planted[min(i, last)][: len(z)] & (z <= cfg.late_height)):
                for c, h in zip(self.edges[e], corner[2 * e : 2 * e + 2]):
                    if h > cfg.tip_height:
                        self._tipped[c] = int(np.clip(np.ceil(h / cfg.late_speed / cfg.dt), *cfg.late_steps))
        ahead = np.minimum(np.arange(i, i + cfg.whole_body_steps + 1), last)
        planted = self.ref.planted[ahead].copy()
        late = planted[0] & (z > cfg.late_height)
        soon = planted[: cfg.early_steps + 1].any(0) & ~self.ref.planted[max(i - cfg.early_steps, 0) : i + 1].any(0)
        early = soon & (z < 0.001)
        if not (late | early).any():
            return None
        for e in np.flatnonzero(late):
            steps = int(np.clip(np.ceil(z[e] / cfg.late_speed / cfg.dt), *cfg.late_steps))
            planted[:steps, e] = False
        for e in np.flatnonzero(early):
            planted[: planted[:, e].argmax(), e] = True
        return planted

    def _horizon(self, i: int, x: np.ndarray) -> list[Stage]:
        last = len(self.ref) - 1
        ahead = range(i, i + self.cfg.whole_body_steps + 1)
        track = self.ref.box
        stages = [self.whole[j] if j <= last else self.hold for j in ahead]
        if self.box and self.ref.box:
            track, late = self.box.measured(self.model, self.data, self.ref.box, i, x, self.cfg)
            holding = track.held[max(i - 1, 0) : i + 1].all()
            self.box.place(self.plant, self.model, self.data, x if holding else None, i)
            for k, j in enumerate(ahead):
                if j in late:
                    stages[k] = self._whole_body_stage(j, track=track)
        planted = self._measured_schedule(i, x)
        for steps in self._tipped.values():
            for k, j in enumerate(ahead):
                if k > steps or j > last:
                    break
                if stages[k] is self.whole[j]:
                    stages[k] = self._whole_body_stage(j, track=track)
        if planted is not None:
            before = np.vstack([planted[:1], planted[:-1]])
            for k, j in enumerate(ahead):
                changed = (planted[k] != self.ref.planted[min(j, last)]).any()
                if k and j <= last:
                    changed |= (before[k] != self.ref.planted[j - 1]).any()
                if changed and j <= last:
                    stages[k] = self._whole_body_stage(j, (planted[k], before[k]), track=track)
        for c, steps in self._tipped.items():
            for k, j in enumerate(ahead):
                if k > steps or j > last:
                    break
                s = stages[k]
                if c not in s.active:
                    continue
                if k < steps:
                    s.active, s.open = [a for a in s.active if a != c], s.open + [c]
                    s.closing = [a for a in s.closing if a != c]
                elif c not in s.closing:
                    s.closing = s.closing + [c]
        if self.cfg.tail_steps:
            return stages[:-1] + self._tail(i + self.cfg.whole_body_steps)
        end = self._whole_body_stage(min(i + self.cfg.whole_body_steps, last))
        end.weight = self.cfg.terminal
        return stages[:-1] + [end]

    def guess(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """The reference's state and torque at step ``i``."""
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

    def _ff(self, us, k: int, s: float) -> np.ndarray:
        if self.cfg.ff_interp and k + 1 < len(us):
            return (1 - s) * us[k] + s * us[k + 1]
        return us[k]

    def _execute(self, res: Result, stages: list[Stage], k: int, x: np.ndarray, sim: MujocoPlant | None, old=None):
        """Apply step ``k`` of a plan with its feedback; returns the next state, the torque and the sole forces."""
        plan, stage = res.xs, stages[k]
        offset = self.solver.difference
        if sim:
            gain = self.pd if self.cfg.pd_frequency > 0 else res.K[k]
            ahead = offset(stage, plan[k], plan[k + 1])
            blend = self.cfg.plan_blend

            def ff(s):
                u = self._ff(res.us, k, s)
                if old is not None and blend > 0 and k + s < blend:
                    w = 1 - (k + s) / blend
                    u = u + w * (self._ff(old, k, s) - u)
                return u

            u, force = sim.step(self.cfg.dt, lambda s, now: ff(s) + gain @ (offset(stage, plan[k], now) - s * ahead))
            return sim.state(), u, force
        u = res.us[k] + res.K[k] @ offset(stage, plan[k], x)
        u = np.clip(u, -self.plant.effort_limit, self.plant.effort_limit)
        _, lam = self.plant.forward(x[: self.plant.nq], x[self.plant.nq :], u, stage.active)
        force = np.zeros((self.n_contacts, 3))
        force[stage.active] = lam.reshape(-1, 3)
        return self.solver.eval(stage, stages[k + 1], x, u, False)["xnext"], u, force[self._reported]

    def run(
        self,
        ref: Reference,
        sole_frames: list[str],
        steps: int | None = None,
        max_drift: float = 0.5,
        sim: MujocoPlant | None = None,
    ) -> Rollout:
        """Track a reference.

        Args:
            ref: The clip; its first state is where the plant starts.
            sole_frames: The contact frames of every edge, in contact-id order.
            steps: How much of the reference to execute; plans see the rest. All of it by default.
            max_drift: Base distance from the reference (m) that counts as a failure.
            sim: Simulator to control; without one the plans run through the solver's own contact model.

        Returns:
            The plant's trajectory, up to the failure if there was one.
        """
        self.prepare(ref, sole_frames)
        cfg, n_wb, nq = self.cfg, self.cfg.whole_body_steps, self.plant.nq
        x = self.guess(0)[0]
        xs = [self.guess(k)[0] for k in range(n_wb + 1)]
        us = [self.guess(k)[1] for k in range(n_wb)]
        states, controls, forces = [x], [], []
        last, old_us = None, None
        if sim:
            sim.reset(x[:nq], x[nq:])
        out = Rollout(*(np.empty(0),) * 4)
        steps = min(steps or len(ref) - 1, len(ref) - 1)
        for i in range(0, steps, cfg.replan):
            stages = self._horizon(i, x)
            if cfg.torque_smooth > 0:
                # torque*|u|^2 + smooth*|u - last|^2 is one quadratic around a shrunk copy of the last plan
                share = cfg.torque_smooth / (cfg.torque + cfg.torque_smooth)
                for k in range(n_wb):
                    stages[k].u_ref = share * us[k]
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
            for k in range(min(cfg.replan, steps - i)):
                x, u, force = self._execute(res, stages, k, x, sim, old_us)
                states.append(x)
                controls.append(u)
                forces.append(force)
            if not np.isfinite(x).all() or np.linalg.norm(x[:3] - ref.q[len(states) - 1, :3]) > max_drift:
                out.diverged_at = i
                break
            if cfg.cone_rho > 0:
                for k in range(n_wb):
                    z = self.solver.cone(stages[k], res.xs[k], res.us[k])
                    mu = stages[k].cone_mult if stages[k].cone_mult.shape == z.shape else np.zeros_like(z)
                    stages[k].cone_mult = np.maximum(0.0, mu - cfg.cone_rho * z)
            last = (stages[n_wb:], res.xs[n_wb + 1 :], res.us[n_wb:])
            # shift the plan; the steps it lacks start from the reference
            r = cfg.replan
            xs = res.xs[r : n_wb + 1] + [self.guess(i + n_wb + 1 + k)[0] for k in range(r)]
            us = res.us[r:n_wb] + [self.guess(i + n_wb + k)[1] for k in range(r)]
            old_us = res.us[r:]
        path = np.array(states)
        out.q, out.v, out.u, out.force = path[:, :nq], path[:, nq:], np.array(controls), np.array(forces)
        return out
