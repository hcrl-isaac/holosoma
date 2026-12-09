"""MuJoCo as the plant the MPC controls: one-sided frictional contact that the solver's own model only plans for."""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cafe_mpc._core import Plant
from cafe_mpc.box import BoxCfg, BoxContacts, pads
from cafe_mpc.robots import RobotCfg


def _add_box(spec: mujoco.MjSpec, robot: RobotCfg, box: BoxCfg) -> None:
    body = spec.worldbody.add_body(name="box")
    body.add_freejoint(name="box")
    body.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=box.half, mass=box.mass, rgba=[0.8, 0.6, 0.4, 1])
    for side, link in enumerate(robot.palm_links or ()):
        for k, pos in enumerate(pads(robot, side)):
            spec.body(link).add_site(name=f"pad_{side}_{k}", pos=pos)


def _skip_neighbors(spec: mujoco.MjSpec) -> None:
    """Exclude links two joints apart, whose shapes overlap across the small link between them."""
    model = spec.compile()
    weld = model.body_weldid
    for b in {int(w) for w in weld[1:]}:
        parent = weld[model.body_parentid[b]]
        grand = weld[model.body_parentid[parent]]
        if parent and grand:
            for one in np.flatnonzero(weld == b):
                for two in np.flatnonzero(weld == grand):
                    spec.add_exclude(bodyname1=model.body(one).name, bodyname2=model.body(two).name)


FLOOR, BOX, ROBOT = 1, 2, 4
"""Collision bits: what a shape with the bit in its contype touches."""


def _free_state(d: mujoco.MjData, q: int, v: int) -> tuple[np.ndarray, np.ndarray]:
    """Pose (quaternion xyzw) and body-frame velocity of the free joint at these addresses."""
    quat = d.qpos[[q + 4, q + 5, q + 6, q + 3]]
    linear = Rotation.from_quat(quat).inv().apply(d.qvel[v : v + 3])
    return np.concatenate([d.qpos[q : q + 3], quat]), np.concatenate([linear, d.qvel[v + 3 : v + 6]])


class MujocoPlant:
    """The robot on a floor, in Pinocchio's state convention.

    Every link touches the floor, the box and the others. Soles meet the floor at
    their corner spheres, where the solver's model has its contacts.
    """

    def __init__(
        self, robot: RobotCfg, plant: Plant, friction: float, box: BoxCfg | None = None, timestep: float = 0.001
    ):
        spec = mujoco.MjSpec.from_file(str(robot.xml))
        if box:
            _add_box(spec, robot, box)
        _skip_neighbors(spec)
        model = spec.compile()
        soles = [model.geom(f).id for edge in robot.sole_frames() for f in edge]
        ground = self._ground = model.geom("ground").id
        feet = {model.body_weldid[model.geom_bodyid[g]] for g in soles}
        solid = model.geom_contype > 0
        for g in range(model.ngeom):
            on_foot = model.body_weldid[model.geom_bodyid[g]] in feet
            floor = FLOOR if g in soles or not on_foot else 0
            model.geom_contype[g] = (floor | BOX | ROBOT) if solid[g] else 0
            model.geom_conaffinity[g] = ROBOT if solid[g] else 0
            model.geom_condim[g], model.geom_friction[g, 0] = 3, friction
            # MuJoCo's default floor lets a landing sink centimeters
            model.geom_solref[g], model.geom_solimp[g, :3] = (0.005, 1.0), (0.95, 0.99, 0.001)
        model.geom_contype[ground], model.geom_conaffinity[ground] = 0, FLOOR
        self._box, self._hand = None, {}
        if box and robot.palm_links:
            g = model.geom("box").id
            model.geom_contype[g], model.geom_conaffinity[g] = FLOOR, BOX
            model.geom_friction[g, 0], model.geom_priority[g] = box.friction, 1
            for side, link in enumerate(robot.palm_links):
                hand = model.body_weldid[model.body(link).id]
                for h in np.flatnonzero(model.body_weldid[model.geom_bodyid] == hand):
                    self._hand[int(h)] = len(soles) + 4 * side
            self._grip = np.array([[model.site(f"pad_{s}_{k}").id for k in range(4)] for s in range(2)]).ravel()
            self._box_geom = g
            self._box = (int(model.joint("box").qposadr[0]), int(model.joint("box").dofadr[0]))
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION  # the T1 file holds its joints with servos
        model.opt.timestep = timestep
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = 10.0

        joints = [model.joint(n) for n in plant.joint_names]
        self._q = np.array([j.qposadr[0] for j in joints])
        self._v = np.array([j.dofadr[0] for j in joints])
        ids = [j.id for j in joints]
        model.dof_armature[self._v] = plant.armature
        model.dof_damping[:] = model.dof_frictionloss[:] = 0.0
        model.jnt_limited[ids] = 1
        model.jnt_solref[ids], model.jnt_solimp[ids, :3] = (0.005, 1.0), (0.95, 0.99, 0.001)
        model.jnt_range[ids] = np.stack([plant.lower, plant.upper], axis=1)
        self.model, self.data, self.limit = model, mujoco.MjData(model), plant.effort_limit
        self._sole = {g: i for i, g in enumerate(soles)}
        self._n_force = len(soles) + (BoxContacts.count if box else 0)

    def reset(self, q: np.ndarray, v: np.ndarray) -> None:
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3], d.qpos[3:7], d.qpos[self._q] = q[:3], q[[6, 3, 4, 5]], q[7 : 7 + len(self._q)]
        d.qvel[:3] = Rotation.from_quat(q[3:7]).apply(v[:3])
        d.qvel[3:6], d.qvel[self._v] = v[3:6], v[6 : 6 + len(self._v)]
        if self._box:
            a, b = self._box
            pose, vel = q[-7:], v[-6:]
            d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = pose[:3], pose[[6, 3, 4, 5]]
            d.qvel[b : b + 3], d.qvel[b + 3 : b + 6] = Rotation.from_quat(pose[3:]).apply(vel[:3]), vel[3:]
        mujoco.mj_forward(self.model, d)

    def state(self) -> np.ndarray:
        d = self.data
        q, v = _free_state(d, 0, 0)
        out = [q, d.qpos[self._q], v, d.qvel[self._v]]
        if self._box:
            box_q, box_v = _free_state(d, *self._box)
            out = [q, d.qpos[self._q], box_q, v, d.qvel[self._v], box_v]
        return np.concatenate(out)

    def _index(self, geom: int, other: int, pos: np.ndarray) -> int | None:
        """The contact point that a contact at ``pos`` on ``geom`` is reported at."""
        if geom in self._sole and other == self._ground:
            return self._sole[geom]
        if self._box and other == self._box_geom and geom in self._hand:
            first = self._hand[geom]
            k = first - len(self._sole)
            near = self.data.site_xpos[self._grip[k : k + 4]] - pos
            return first + int(np.argmin((near**2).sum(1)))
        return None

    def step(self, dt: float, control: Callable[[float, np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Advance one MPC step.

        Args:
            dt: The MPC step (s).
            control: Torques from the fraction of the step elapsed and the current state.

        Returns:
            Mean applied torque and mean world force on each sole corner, then on each palm pad; box corners read zero.
            The box's force anywhere on a hand counts toward that hand's nearest pad.
        """
        n = round(dt / self.model.opt.timestep)
        torque, force = np.zeros(len(self._v)), np.zeros((self._n_force, 3))
        wrench = np.zeros(6)
        for k in range(n):
            u = np.clip(control(k / n, self.state()), -self.limit, self.limit)
            self.data.qfrc_applied[self._v] = u
            mujoco.mj_step(self.model, self.data)
            torque += u / n
            for i in range(self.data.ncon):
                con = self.data.contact[i]
                for geom, other, sign in ((con.geom2, con.geom1, 1.0), (con.geom1, con.geom2, -1.0)):
                    point = self._index(geom, other, con.pos)
                    if point is not None:
                        mujoco.mj_contactForce(self.model, self.data, i, wrench)
                        force[point] += sign * con.frame.reshape(3, 3).T @ wrench[:3] / n
        return torque, force
