"""Finite-difference checks of every stage kind, on both robots, with and without an object."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from cafe_mpc import Barrier, Options, Plant, Solver, Stage, StageKind, Weights

MODELS = Path(__file__).resolve().parents[2] / "holosoma_retargeting/holosoma_retargeting/models"
ROBOTS = {
    "t1": (MODELS / "t1/t1_23dof.urdf", "{}_hand_sphere_link"),
    "t2": (MODELS / "t2/t2_31dof.urdf", "{}_palm_link"),
}


def build(robot: str, with_object: bool):
    urdf, palm = ROBOTS[robot]
    plant = Plant(str(urdf), 1.5 if with_object else 0.0, np.array([0.03, 0.04, 0.05]))
    plant.armature = np.full(plant.nu, 0.03)
    plant.damping = np.full(plant.nu, 0.4)
    feet = [plant.add_contact(f"{s}_foot_sphere_{i}_link") for s in ("left", "right") for i in (1, 2, 3, 4)]
    hands = []
    if with_object:
        for side, y in (("left", 0.15), ("right", -0.15)):
            rot = pin.utils.rotate("x", -np.pi / 2 if y > 0 else np.pi / 2)
            hands.append(plant.add_contact(palm.format(side), "object", np.array([0.02, y, 0.01]), rot, 0.8))
    for side in ("left", "right"):
        plant.add_point(palm.format(side))
    # large enough that the pair overlaps in any pose, so its cost is always on
    plant.add_sphere_pair(
        plant.add_sphere(palm.format("left"), np.zeros(3), 1.0),
        plant.add_sphere("trunk" if robot == "t2" else "Trunk", np.array([0.05, 0.0, 0.1]), 1.0),
    )

    w = Weights()
    rng = np.random.default_rng(1)
    w.q, w.v, w.u = rng.uniform(1, 5, plant.nv), rng.uniform(0.1, 1, plant.nv), rng.uniform(0.1, 1, plant.nu)
    w.point = np.array([10.0, 20.0, 30.0])
    w.landing, w.grasp, w.touch = 50.0, 30.0, 20.0
    w.self_contact, w.self_margin = 40.0, 0.02
    w.centroidal = rng.uniform(1, 5, 9)
    w.centroidal_force = 0.3
    for name in ("torque", "joint", "joint_vel", "friction", "clearance", "palm_clearance", "centroidal_friction"):
        setattr(w, name, Barrier(0.1, 0.05))
    return plant, Solver(plant, w, Options()), feet, hands


def random_x(plant, rng):
    lower, upper = plant.lower, plant.upper
    quat = rng.normal(size=4)
    q = np.concatenate([rng.normal(size=3), quat / np.linalg.norm(quat), rng.uniform(0.7 * lower, 0.7 * upper)])
    if plant.nq > len(q):
        quat = rng.normal(size=4)
        q = np.concatenate([q, rng.normal(size=3), quat / np.linalg.norm(quat)])
    return np.concatenate([q, rng.normal(size=plant.nv)])


def whole_body_stage(plant, rng, active, closing=(), open_=()):
    x = random_x(plant, rng)
    s = Stage()
    s.dt, s.active, s.closing, s.open = 0.01, list(active), list(closing), list(open_)
    s.q_ref, s.v_ref, s.u_ref = x[: plant.nq], x[plant.nq :], rng.normal(size=plant.nu)
    s.point_ref, s.point_weight = rng.normal(size=(3, 2)), np.array([1.0, 0.5])
    return s


def check(solver, stage, nxt, x, u, eps=1e-5):
    out = solver.eval(stage, nxt, x, u)
    out_space = nxt if nxt is not None else stage
    nx, nu = len(out["lx"]), len(u)
    steps = [("x", np.eye(nx)[i] * eps) for i in range(nx)] + [("u", np.eye(nu)[i] * eps) for i in range(nu)]
    grad, jac = [], []
    for kind, d in steps:
        args = [(solver.integrate(stage, x, s * d), u) if kind == "x" else (x, u + s * d) for s in (1, -1)]
        hi, lo = (solver.eval(stage, nxt, *a, False) for a in args)
        grad.append((hi["cost"] - lo["cost"]) / (2 * eps))
        if nxt is not None:
            up = solver.difference(out_space, out["xnext"], hi["xnext"])
            jac.append((up - solver.difference(out_space, out["xnext"], lo["xnext"])) / (2 * eps))
    got = np.concatenate([out["lx"], out["lu"]])
    np.testing.assert_allclose(got, grad, atol=1e-5 * max(1, np.abs(got).max()))
    if nxt is not None:
        want = np.array(jac).T
        np.testing.assert_allclose(np.hstack([out["Fx"], out["Fu"]]), want, atol=1e-5 * max(1, np.abs(want).max()))


@pytest.mark.parametrize("robot", list(ROBOTS))
@pytest.mark.parametrize("with_object", [False, True])
@pytest.mark.parametrize("case", ["flight", "stance", "landing"])
def test_whole_body(robot, with_object, case):
    plant, solver, feet, hands = build(robot, with_object)
    rng = np.random.default_rng(0)
    before, after = {
        "flight": ([], []),
        "stance": (feet[:4] + hands, feet[:4] + hands),
        "landing": (feet[:4], feet + hands),
    }[case]
    closing = [c for c in after if c not in before]
    stage = whole_body_stage(plant, rng, before, closing=before[:2], open_=[c for c in feet if c not in before])
    nxt = whole_body_stage(plant, rng, after, closing=closing)
    check(solver, stage, nxt, random_x(plant, rng), rng.normal(size=plant.nu))


@pytest.mark.parametrize("robot", list(ROBOTS))
def test_terminal_projection_and_centroidal(robot):
    plant, solver, feet, _ = build(robot, False)
    rng = np.random.default_rng(0)
    check(solver, whole_body_stage(plant, rng, feet), None, random_x(plant, rng), np.zeros(0))
    tail = Stage()
    tail.kind, tail.dt, tail.active = StageKind.CENTROIDAL, 0.05, feet[:4]
    tail.c_ref, tail.contact_pos = rng.normal(size=9), rng.normal(size=(3, 4))
    proj = Stage()
    proj.kind = StageKind.PROJECTION
    check(solver, proj, tail, random_x(plant, rng), np.zeros(0))
    check(solver, tail, tail, rng.normal(size=9), rng.normal(size=12) * 50)


@pytest.mark.parametrize("robot", list(ROBOTS))
def test_dynamics_match_pinocchio(robot):
    """Newton-Euler on the whole system: momentum changes only by gravity and the contact forces."""
    plant, solver, feet, _ = build(robot, False)
    plant.damping = np.zeros(plant.nu)
    rng = np.random.default_rng(3)
    x = random_x(plant, rng)
    q, v, u = x[: plant.nq], x[plant.nq :], rng.normal(size=plant.nu)
    a, lam = plant.forward(q, v, u, feet)
    model = pin.buildModelFromUrdf(str(ROBOTS[robot][0]), pin.JointModelFreeFlyer())
    data = model.createData()
    pin.computeCentroidalMomentumTimeVariation(model, data, q, v, a)
    force = lam.reshape(-1, 3).sum(0) + np.array([0, 0, -9.81 * solver.mass])
    np.testing.assert_allclose(data.dhg.linear, force, atol=1e-6 * max(1, np.abs(lam).max()))
