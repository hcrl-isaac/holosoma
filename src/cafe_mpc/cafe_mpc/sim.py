"""MuJoCo as the plant the MPC controls: one-sided frictional contact that the solver's own model only plans for."""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cafe_mpc._core import Plant
from cafe_mpc.box import PAD_RADIUS, BoxCfg, BoxContacts, pads
from cafe_mpc.robots import RobotCfg


def _add_box(spec: mujoco.MjSpec, robot: RobotCfg, box: BoxCfg) -> None:
    body = spec.worldbody.add_body(name="box")
    body.add_freejoint(name="box")
    body.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=box.half, mass=box.mass, rgba=[0.8, 0.6, 0.4, 1])
    for side, link in enumerate(robot.palm_links or ()):
        for k, pos in enumerate(pads(robot, side)):
            spec.body(link).add_geom(
                name=f"pad_{side}_{k}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[PAD_RADIUS, 0, 0],
                pos=pos,
                mass=0,
                group=3,
            )


def _free_state(d: mujoco.MjData, q: int, v: int) -> tuple[np.ndarray, np.ndarray]:
    """Pose (quaternion xyzw) and body-frame velocity of the free joint at these addresses."""
    quat = d.qpos[[q + 4, q + 5, q + 6, q + 3]]
    linear = Rotation.from_quat(quat).inv().apply(d.qvel[v : v + 3])
    return np.concatenate([d.qpos[q : q + 3], quat]), np.concatenate([linear, d.qvel[v + 3 : v + 6]])


class MujocoPlant:
    """The robot on a floor, in Pinocchio's state convention. Soles touch at their spheres; bodies ignore each other.

    A box is held by four pads per palm; every link but the hands and feet collides with it.
    """

    def __init__(
        self, robot: RobotCfg, plant: Plant, friction: float, box: BoxCfg | None = None, timestep: float = 0.001
    ):
        spec = mujoco.MjSpec.from_file(str(robot.xml))
        if box:
            _add_box(spec, robot, box)
        model = spec.compile()
        soles = [model.geom(f).id for edge in robot.sole_frames() for f in edge]
        ground = model.geom("ground").id
        feet = {model.body_weldid[model.geom_bodyid[g]] for g in soles}
        for g in range(model.ngeom):
            on_foot = model.body_weldid[model.geom_bodyid[g]] in feet
            solid = model.geom_contype[g] > 0 and (g in soles or not on_foot)
            model.geom_contype[g], model.geom_conaffinity[g] = int(solid), 0
            model.geom_condim[g], model.geom_friction[g, 0] = 3, friction
            # MuJoCo's default floor lets a landing sink centimeters
            model.geom_solref[g], model.geom_solimp[g, :3] = (0.005, 1.0), (0.95, 0.99, 0.001)
        for g in soles:
            model.geom_contype[g] = 1
        model.geom_contype[ground], model.geom_conaffinity[ground] = 0, 1
        self._box = None
        if box and robot.palm_links:
            hands = {model.body_weldid[model.body(b).id] for b in robot.palm_links}
            for g in range(model.ngeom):
                body = model.body_weldid[model.geom_bodyid[g]]
                if model.geom_contype[g] and body not in hands | feet:
                    model.geom_contype[g] |= 2
            body, g = model.body("box"), model.geom("box").id
            model.geom_contype[g], model.geom_conaffinity[g] = 1, 2
            model.geom_friction[g, 0], model.geom_priority[g] = box.friction, 1
            for side in range(2):
                for k in range(4):
                    model.geom_contype[model.geom(f"pad_{side}_{k}").id] = 2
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
        points = soles + ([model.geom(f"pad_{s}_{k}").id for s in range(2) for k in range(4)] if box else [])
        self._point = {g: i for i, g in enumerate(points)}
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

    def step(self, dt: float, control: Callable[[float, np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Advance one MPC step.

        Args:
            dt: The MPC step (s).
            control: Torques from the fraction of the step elapsed and the current state.

        Returns:
            Mean applied torque and mean world force on each sole corner, then on each palm pad; box corners read zero.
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
                for geom, sign in ((con.geom2, 1.0), (con.geom1, -1.0)):
                    if geom in self._point:
                        mujoco.mj_contactForce(self.model, self.data, i, wrench)
                        force[self._point[geom]] += sign * con.frame.reshape(3, 3).T @ wrench[:3] / n
        return torque, force
