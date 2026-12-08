"""MuJoCo as the plant the MPC controls: one-sided frictional contact that the solver's own model only plans for."""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cafe_mpc._core import Plant
from cafe_mpc.robots import RobotCfg


class MujocoPlant:
    """The robot on a floor, in Pinocchio's state convention. Soles touch at their spheres; bodies ignore each other."""

    def __init__(self, robot: RobotCfg, plant: Plant, friction: float, timestep: float = 0.001):
        model = mujoco.MjModel.from_xml_path(str(robot.xml))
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

    def reset(self, q: np.ndarray, v: np.ndarray) -> None:
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3], d.qpos[3:7], d.qpos[self._q] = q[:3], q[[6, 3, 4, 5]], q[7:]
        d.qvel[:3] = Rotation.from_quat(q[3:7]).apply(v[:3])
        d.qvel[3:6], d.qvel[self._v] = v[3:6], v[6:]
        mujoco.mj_forward(self.model, d)

    def state(self) -> np.ndarray:
        d = self.data
        quat = d.qpos[[4, 5, 6, 3]]
        base_vel = Rotation.from_quat(quat).inv().apply(d.qvel[:3])
        return np.concatenate([d.qpos[:3], quat, d.qpos[self._q], base_vel, d.qvel[3:6], d.qvel[self._v]])

    def step(self, dt: float, control: Callable[[float, np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Advance one MPC step.

        Args:
            dt: The MPC step (s).
            control: Torques from the fraction of the step elapsed and the current state.

        Returns:
            Mean applied torque and mean world force on each sole corner, shape (8, 3).
        """
        n = round(dt / self.model.opt.timestep)
        torque, force = np.zeros(len(self._v)), np.zeros((len(self._sole), 3))
        wrench = np.zeros(6)
        for k in range(n):
            u = np.clip(control(k / n, self.state()), -self.limit, self.limit)
            self.data.qfrc_applied[self._v] = u
            mujoco.mj_step(self.model, self.data)
            torque += u / n
            for i in range(self.data.ncon):
                con = self.data.contact[i]
                for geom, sign in ((con.geom2, 1.0), (con.geom1, -1.0)):
                    if geom in self._sole:
                        mujoco.mj_contactForce(self.model, self.data, i, wrench)
                        force[self._sole[geom]] += sign * con.frame.reshape(3, 3).T @ wrench[:3] / n
        return torque, force
