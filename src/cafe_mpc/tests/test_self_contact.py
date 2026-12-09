"""Self-contact spheres cover the simulator's collision shapes; fist contact frames sit on the fists."""

from __future__ import annotations

import mujoco
import numpy as np
import pinocchio as pin
import pytest
from scipy.spatial import ConvexHull

from cafe_mpc.robots import ROBOTS, _solid_points, add_spheres, fit_spheres, make_plant, pin_model


@pytest.mark.parametrize("robot", ["t2"])
def test_spheres_cover_collision_shapes(robot):
    cfg = ROBOTS[robot]
    model = mujoco.MjModel.from_xml_path(str(cfg.xml))
    spheres = fit_spheres(cfg.xml)
    for g in range(model.ngeom):
        if not model.geom_contype[g] or not model.geom_bodyid[g]:
            continue
        link = model.body(model.geom_bodyid[g]).name
        centers = np.array([c for c, _ in spheres[link]])
        radii = np.array([r for _, r in spheres[link]])
        points = _solid_points(model, g, 0.008)
        # the shell a touching shape reaches first; buried spheres are dropped by design
        hull = ConvexHull(points, qhull_options="QJ").equations
        points = points[-(points @ hull[:, :3].T + hull[:, 3]).max(1) < 0.004]
        inside = np.linalg.norm(points[:, None] - centers[None], axis=-1) <= radii[None] + 1e-6
        assert inside.any(1).all(), f"{link}: {(~inside.any(1)).sum()} of {len(points)} points uncovered"


def test_t2_sphere_pairs():
    plant = make_plant(ROBOTS["t2"])[0]
    assert len(plant.spheres) > 0
    assert add_spheres(make_plant(ROBOTS["t1"])[0], ROBOTS["t1"]) == 0


def test_fist_frames_on_the_fist_ends():
    cfg = ROBOTS["t1"]
    model = pin_model(cfg)
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    mj = mujoco.MjModel.from_xml_path(str(cfg.xml))
    for side in ("left", "right"):
        hand = data.oMf[model.getFrameId(cfg.hand_link.format(s=side))]
        sphere = mj.body_pos[mj.body(f"{side}_hand_sphere_link").id]
        for k in range(4):
            p = hand.actInv(data.oMf[model.getFrameId(f"{side}_fist_{k}")].translation)
            # beyond the hand sphere toward the fist's end, on the sphere's side of the hand, inside the 4 cm face
            assert np.sign(p[1]) == np.sign(sphere[1])
            assert 0.035 < abs(p[1]) - abs(sphere[1]) < 0.046
            assert np.abs(p[[0, 2]]).max() < 0.02
