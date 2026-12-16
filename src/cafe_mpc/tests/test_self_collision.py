"""The self-collision audit finds no pairs in the standing pose and finds legs crossed through each other."""

from __future__ import annotations

import numpy as np

from cafe_mpc.robots import ROBOTS
from cafe_mpc.self_collision import audit, resample, robot_model, rows


def _pose(model, **joints):
    q = np.zeros(model.nq)
    q[2], q[3] = 1.0, 1.0
    for name, value in joints.items():
        q[model.joint(name).qposadr[0]] = value
    return q


def test_standing_pose_is_clear():
    model = robot_model(ROBOTS["t2"].xml)
    assert audit(model, _pose(model)[None]) == {}


def test_crossed_legs_hit():
    model = robot_model(ROBOTS["t2"].xml)
    crossed = _pose(model, left_hip_roll_joint=-0.6, right_hip_roll_joint=0.6)
    hits = audit(model, np.stack([_pose(model), crossed, crossed]))
    assert hits and all(h.frames == [1, 2] for h in hits.values())
    assert rows("clip", hits, 3)[0]["frame_spans"] == "1-2"


def test_resample_keeps_unit_quaternions():
    model = robot_model(ROBOTS["t2"].xml)
    qpos = np.stack([_pose(model), _pose(model)])
    qpos[1, 3:7] = [np.cos(0.5), 0, 0, np.sin(0.5)]
    out = resample(qpos, fps=10.0)
    assert len(out) == 6 and np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)


def test_empty_and_single_frame_motions():
    model = robot_model(ROBOTS["t2"].xml)
    for n in (0, 1):
        out = resample(np.tile(_pose(model), (n, 1)), fps=30.0)
        assert len(out) == n and audit(model, out) == {}
        assert rows("clip", {}, n)[0]["frames_in_contact"] == 0
