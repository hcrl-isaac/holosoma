"""The box gate passes a box resting on the floor and flags one hanging in the air untouched."""

from __future__ import annotations

import mujoco
import numpy as np

from cafe_mpc.box_gate import Box, Limits, Scene, gate_clip, smooth
from cafe_mpc.robots import ROBOTS

SIZE = (0.3, 0.3, 0.3)


def _standing(scene: Scene) -> np.ndarray:
    """Robot in its zero pose with the lowest geom on the floor, box 1 m in front."""
    m, d = scene.model, scene.data
    q = np.zeros(m.nq)
    q[2], q[3] = 1.0, 1.0
    q[scene.box_q : scene.box_q + 7] = [1.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0]
    d.qpos[:] = q
    mujoco.mj_fwdPosition(m, d)
    fromto = np.zeros(6)
    low = min(mujoco.mj_geomDistance(m, d, g, scene.ground, 2.0, fromto) for g in scene.robot_geoms)
    q[2] -= low
    return q


def _clip(tmp_path, qpos: np.ndarray):
    path = tmp_path / "clip_original.npz"
    np.savez(path, qpos=qpos, fps=30.0)
    return path


def test_resting_box_has_no_flight(tmp_path):
    scene = Scene(ROBOTS["t2"].xml, Box(SIZE))
    qpos = np.tile(_standing(scene), (20, 1))
    row, _ = gate_clip(_clip(tmp_path, qpos), scene, 0.0, 1.0, Limits())
    assert row["free_run"] == 0 and row["lifted_frac"] == 0.0
    assert "box_free_flight" not in row["failed"] and "box_force" not in row["failed"]


def test_floating_box_flies_unheld(tmp_path):
    scene = Scene(ROBOTS["t2"].xml, Box(SIZE))
    qpos = np.tile(_standing(scene), (20, 1))
    qpos[5:15, scene.box_q + 2] = 0.8
    row, _ = gate_clip(_clip(tmp_path, qpos), scene, 0.0, 1.0, Limits())
    assert row["free_run"] == 10 and "box_free_flight" in row["failed"]


def test_smooth_keeps_still_motion_and_unit_quaternions():
    scene = Scene(ROBOTS["t2"].xml, Box(SIZE))
    qpos = np.tile(_standing(scene), (40, 1))
    qpos[1::2, 3:7] *= -1
    out = smooth(qpos, 30.0, 3.0, scene.box_q)
    assert np.allclose(np.abs(out[:, 3:7] @ qpos[0, 3:7]), 1.0)
    assert np.allclose(out[:, 7:], qpos[:, 7:])
