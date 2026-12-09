"""Every part of the T2 touches the box, the floor and itself in the simulator."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from cafe_mpc.box import BoxCfg
from cafe_mpc.robots import ROBOTS, make_plant
from cafe_mpc.sim import MujocoPlant

BOX = BoxCfg((0.27, 0.27, 0.28))


@pytest.fixture(scope="module")
def sim() -> MujocoPlant:
    plant, _ = make_plant(ROBOTS["t2"], 0.7, BOX.mass, BOX.inertia)
    return MujocoPlant(ROBOTS["t2"], plant, 0.7, BOX)


def touching(sim: MujocoPlant) -> set[frozenset[str]]:
    m, d = sim.model, sim.data
    return {frozenset(m.body(m.geom_bodyid[g]).name for g in d.contact[i].geom) for i in range(d.ncon)}


@pytest.mark.parametrize(
    "part", ["right_ankle_roll_link", "left_index_distal_link", "left_wrist_roll_link", "left_elbow_yaw_link", "trunk"]
)
def test_box_contact(sim, part):
    mujoco.mj_resetData(sim.model, sim.data)
    sim.data.qpos[2] = 2.0
    mujoco.mj_kinematics(sim.model, sim.data)
    geom = next(
        g
        for g in range(sim.model.ngeom)
        if sim.model.geom_contype[g] and sim.model.geom(g).bodyid == sim.model.body(part).id
    )
    adr = sim.model.joint("box").qposadr[0]
    sim.data.qpos[adr : adr + 3] = sim.data.geom_xpos[geom]
    mujoco.mj_fwdPosition(sim.model, sim.data)
    assert frozenset({"box", part}) in touching(sim)


@pytest.mark.parametrize("name", ["t1", "t2"])
def test_neutral_pose_is_free(name):
    sim = MujocoPlant(ROBOTS[name], make_plant(ROBOTS[name])[0], 0.7)
    sim.data.qpos[2] = 2.0
    mujoco.mj_fwdPosition(sim.model, sim.data)
    assert not touching(sim)


def test_self_contact(sim):
    mujoco.mj_resetData(sim.model, sim.data)
    sim.data.qpos[2] = 2.0
    for side, sign in (("left", 1), ("right", -1)):
        sim.data.qpos[sim.model.joint(f"{side}_hip_roll_joint").qposadr[0]] = -sign * 0.5
    mujoco.mj_fwdPosition(sim.model, sim.data)
    legs = [p for p in touching(sim) if any("left" in b for b in p) and any("right" in b for b in p)]
    assert legs


def test_push_with_foot(sim):
    """A foot moving through the resting box's place pushes it along the floor."""
    m, d = sim.model, sim.data
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 1.2
    mujoco.mj_kinematics(m, d)
    foot = m.geom("right_ankle_collision").id
    d.qpos[2] += 0.1 - d.geom_xpos[foot, 2]
    mujoco.mj_kinematics(m, d)
    adr = m.joint("box").qposadr[0]
    start = d.geom_xpos[foot] + [0.12 + BOX.half[0] + 0.02, 0, 0]
    d.qpos[adr : adr + 3] = [start[0], start[1], BOX.half[2]]
    pose = d.qpos[:adr].copy()
    for k in range(400):
        d.qpos[:adr], d.qvel[:] = pose, np.r_[0.5, np.zeros(len(d.qvel) - 7), d.qvel[-6:]]
        d.qpos[0] += 0.5 * k * m.opt.timestep
        mujoco.mj_step(m, d)
    assert d.qpos[adr] - start[0] > 0.1
