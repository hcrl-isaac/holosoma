"""The T2 moves a box held between its palms, through the solver's model and in MuJoCo."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin
import pytest

from cafe_mpc.box import PAD_RADIUS, BoxCfg, pads
from cafe_mpc.mpc import MpcCfg
from cafe_mpc.plan import PlanCfg
from cafe_mpc.retarget import retarget
from cafe_mpc.robots import ROBOTS, make_plant

BOX = BoxCfg((0.27, 0.27, 0.28))
FPS = 30
POSE = {
    "hip_pitch": (-0.4, -0.4),
    "knee_pitch": (0.8, 0.8),
    "ankle_pitch": (-0.4, -0.4),
    "shoulder_roll": (-1.2, 1.2),
    "elbow_yaw": (-1.4, 1.4),
}


def carry_clip(path: Path, seconds: float = 3.0) -> None:
    """Write a clip of the robot standing with bent knees while the box it holds moves around."""
    rc = ROBOTS["t2"]
    plant, _ = make_plant(rc)
    model = pin.buildModelFromUrdf(str(rc.urdf), pin.JointModelFreeFlyer())
    data, names = model.createData(), plant.joint_names
    rest = pin.neutral(model)
    for part, angles in POSE.items():
        for side, angle in zip(("left", "right"), angles):
            rest[7 + names.index(f"{side}_{part}_joint")] = angle
    soles = [model.getFrameId(f) for e in rc.sole_frames() for f in e]
    links = [model.getFrameId(f) for f in rc.palm_links or ()]
    pin.framesForwardKinematics(model, data, rest)
    rest[2] -= min(data.oMf[f].translation[2] for f in soles) - 0.005
    pin.framesForwardKinematics(model, data, rest)
    feet = np.array([data.oMf[f].translation for f in soles])
    center = feet.mean(0)
    lower, upper = np.r_[np.full(7, -np.inf), plant.lower + 0.05], np.r_[np.full(7, np.inf), plant.upper - 0.05]

    q, rows, miss = rest.copy(), [], 0.0
    for i in range(round(seconds * FPS) + 1):
        t = i / FPS
        box = np.array([center[0] + 0.33, 0.04 * np.sin(2 * np.pi * t / 3), 1.18 - 0.04 * np.cos(2 * np.pi * t / 1.5)])
        for _ in range(300 if i == 0 else 30):
            pin.computeJointJacobians(model, data, q)
            pin.updateFramePlacements(model, data)
            err = [p - data.oMf[f].translation for f, p in zip(soles, feet)]
            jac = [pin.getFrameJacobian(model, data, f, pin.LOCAL_WORLD_ALIGNED)[:3] for f in soles]
            for s, f in enumerate(links):
                # palms face each other (-z of the link) with the fingers (y, mirrored) pointing up and forward
                sign = 1 - 2 * s
                y, z = sign * np.array([0.5, 0, 0.75**0.5]), np.array([0, sign, 0])
                rot = np.column_stack([np.cross(y, z), y, z])
                target = box + [0, sign * (BOX.half[1] + PAD_RADIUS), 0]
                frame = pin.getFrameJacobian(model, data, f, pin.LOCAL_WORLD_ALIGNED)
                for p in pads(rc, s):
                    arm = data.oMf[f].rotation @ p
                    err.append(target + rot @ (p - pads(rc, s).mean(0)) - data.oMf[f].translation - arm)
                    jac.append(frame[:3] - pin.skew(arm) @ frame[3:])
            miss_now = max(np.linalg.norm(e) for e in err)
            com_jac = pin.jacobianCenterOfMass(model, data, q)
            err.append(0.1 * (center - data.com[0])[:2])
            jac.append(0.1 * com_jac[:2])
            err.append(0.005 * np.r_[np.zeros(6), (rest - q)[7:]])
            jac.append(0.005 * np.diag(np.r_[np.zeros(6), np.ones(plant.nu)]))
            e, j = np.concatenate(err), np.vstack(jac)
            step = np.linalg.solve(j.T @ j + 1e-5 * np.eye(model.nv), j.T @ e)
            # joints that would pass a limit stay put, and the others make up for them
            after = pin.integrate(model, q, step)
            j[:, np.r_[np.zeros(6, dtype=bool), ((after < lower) | (after > upper))[7:]]] = 0
            step = np.linalg.solve(j.T @ j + 1e-5 * np.eye(model.nv), j.T @ e)
            q = np.clip(pin.integrate(model, q, step), lower, upper)
        miss = max(miss, miss_now)
        rows.append(np.r_[q[:3], q[[6, 3, 4, 5]], q[7:], box, 1, 0, 0, 0])
    assert miss < 0.01, f"the pose solver missed a contact by {miss:.3f} m"
    xml = mujoco.MjModel.from_xml_path(str(rc.xml))
    order = [7 + names.index(xml.joint(i).name) for i in range(1, xml.njnt)]
    qpos = np.array(rows)
    qpos[:, 7 : 7 + plant.nu] = qpos[:, order]
    np.savez(path, qpos=qpos, fps=FPS)


@pytest.mark.parametrize(("simulate", "plan"), [(False, None), (True, None), (True, PlanCfg())])
def test_carry(tmp_path, simulate, plan):
    clip = tmp_path / "carry.npz"
    carry_clip(clip)
    _, _, m = retarget("t2", clip, 0, 0, MpcCfg(threads=4), simulate=simulate, box=BOX, plan=plan)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})
    assert m["diverged_at_s"] is None
    assert m["box_pos_err_max_cm"] < 5
    assert m["palm_slide_max_cm"] < 1
    assert m["grip_lost_frac"] == 0
