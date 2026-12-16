"""CPU tests for the source adapters and solver configuration (no solve, no rendering)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from holosoma_retargeting.config_types.data_type import DEMO_JOINTS_REGISTRY, G1FK_DEMO_JOINTS, TOE_NAMES_BY_FORMAT
from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.config_types.terms import SolverTerms, preset_terms
from holosoma_retargeting.data_utils import amass_source, smpl_fk
from holosoma_retargeting.src import stance_windows
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter, actuated_joint_ids
from holosoma_retargeting.src.limb_retarget import rescale_to_robot_limbs
from holosoma_retargeting.src.source_angles import joint_angle_targets

T1_MODEL = Path(__file__).resolve().parents[1] / "holosoma_retargeting" / "models" / "t1" / "t1_23dof.xml"


def test_rodrigues_rotates_x_onto_y_about_z():
    rot = smpl_fk._rodrigues(np.array([0.0, 0.0, np.pi / 2]))
    np.testing.assert_allclose(rot @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(smpl_fk._rodrigues(np.zeros(3)), np.eye(3))


def test_to_z_up_is_a_rotation_taking_y_up_to_z_up():
    assert np.linalg.det(smpl_fk._Y_UP_TO_Z_UP) == pytest.approx(1.0)
    np.testing.assert_allclose(smpl_fk.to_z_up(np.array([0.0, 1.0, 0.0])), [0.0, 0.0, 1.0])


def test_resample_picks_nearest_frames():
    values = np.arange(10.0)
    assert amass_source.resample(values, 30.0, 30.0) is values
    np.testing.assert_array_equal(amass_source.resample(values, 60.0, 30.0), [0, 2, 4, 6, 8])


@pytest.mark.parametrize("key", amass_source.FRAME_RATE_KEYS)
def test_frame_rate_reads_every_spelling(key):
    assert amass_source._frame_rate({key: np.array(120)}) == 120.0


def test_frame_rate_refuses_to_guess():
    with pytest.raises(ValueError, match="no frame rate"):
        amass_source._frame_rate({"trans": np.zeros((2, 3))})


@pytest.mark.parametrize(
    ("stored", "gender"),
    [(b"female", "female"), (np.array("Male "), "male"), ("NEUTRAL", "neutral"), ("other", "neutral"), (None, None)],
)
def test_gender_normalizes_its_storage_forms(stored, gender):
    raw = {} if stored is None else {"gender": stored}
    assert amass_source._gender(raw) == (gender or "neutral")


@pytest.mark.parametrize("axis", [1, 2])
def test_up_axis_follows_head_minus_feet(axis):
    joints = np.zeros((4, 16, 3))
    joints[:, 15, axis] = 1.7
    assert amass_source.up_axis(joints) == axis


def test_stance_windows_label_a_lifted_foot_as_swing():
    frames = 60
    src = np.zeros((frames, len(G1FK_DEMO_JOINTS), 3))
    left, right = (G1FK_DEMO_JOINTS.index(n) for n in TOE_NAMES_BY_FORMAT["g1fk"])
    src[:, left] = [0.0, 0.1, 0.02]
    src[:, right] = [0.0, -0.1, 0.02]
    src[30:, left, 2] = 0.2
    masks, windows_left, windows_right = stance_windows.compute(src, np.zeros((0, 6)), flight_tol=0.15)
    assert masks[:28, 0].all() and not masks[32:, 0].any() and masks[:, 1].all()
    assert len(windows_right) == 1 and windows_right[0][:2] == [0, frames - 1]
    assert windows_right[0][4] == pytest.approx(0.02)


def test_limb_rescale_sets_rigid_lengths_and_only_shortens_free_spans():
    names = ["root", "a", "b"]
    keypoints = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.5, 0.0]]])
    out = rescale_to_robot_limbs(
        keypoints, names, {"root": None, "a": "root", "b": "a"}, {"a": 1.0, "b": 1.0}, rigid={"a": True, "b": False}
    )
    np.testing.assert_allclose(out[0, 1], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(out[0, 2] - out[0, 1], [0.0, 0.5, 0.0])


def test_limb_rescale_keeps_a_horizontal_segments_drop():
    keypoints = np.array([[[0.0, 0.0, 0.1], [0.05, 0.0, 0.0]]])
    parent = {"ankle": None, "toe": "ankle"}
    out = rescale_to_robot_limbs(keypoints, ["ankle", "toe"], parent, {"toe": 0.2}, horizontal=["toe"])
    assert out[0, 1, 2] == pytest.approx(0.0)
    assert np.linalg.norm(out[0, 1] - out[0, 0]) == pytest.approx(0.2)


@pytest.mark.parametrize("fmt", sorted(DEMO_JOINTS_REGISTRY))
def test_joint_angle_hinges_resolve_by_name(fmt):
    names = DEMO_JOINTS_REGISTRY[fmt]
    targets = joint_angle_targets(np.random.default_rng(0).normal(size=(3, len(names), 3)), names)
    hinges = {"Left_Elbow_Yaw", "Right_Elbow_Yaw", "Left_Knee_Pitch", "Right_Knee_Pitch"}
    assert set(targets) == (set() if fmt == "g1fk" else hinges)


def test_a_right_angle_elbow_reads_pi_over_two_signed_to_its_range():
    names = ["L_Shoulder", "L_Elbow", "L_Wrist", "R_Shoulder", "R_Elbow", "R_Wrist"]
    joints = np.array([[[0, 0, 0], [0, 0, -1], [1, 0, -1], [0, 0, 0], [0, 0, -1], [1, 0, -1]]], dtype=float)
    targets = joint_angle_targets(joints, names)
    assert targets["Left_Elbow_Yaw"][0] == pytest.approx(-np.pi / 2)
    assert targets["Right_Elbow_Yaw"][0] == pytest.approx(np.pi / 2)


def test_preset_terms():
    assert preset_terms(None) == SolverTerms()
    assert preset_terms("t1_keypoint").keypoint_weight == 50.0
    with pytest.raises(ValueError, match="Unknown preset"):
        preset_terms("no_such_preset")


def test_an_explicit_default_wins_over_the_preset():
    from holosoma_retargeting.examples.robot_retarget import parse_config

    args = ["--robot", "t1", "--preset", "t1_keypoint"]
    assert parse_config(args).terms.joint_angle_weight == 20.0
    assert parse_config([*args, "--terms.joint-angle-weight", "5.0"]).terms.joint_angle_weight == 5.0


@pytest.mark.parametrize(
    ("joint", "side", "limit"),
    [
        ("Left_Knee_Pitch", 1, 2.18),
        ("Right_Knee_Pitch", 1, 2.18),
        ("Left_Elbow_Yaw", 0, -2.27),
        ("Right_Elbow_Yaw", 1, 2.27),
    ],
)
def test_t1_flexion_is_capped_at_the_urdf_limit(joint, side, limit):
    model = mujoco.MjModel.from_xml_path(str(T1_MODEL))
    config = RobotConfig(robot_type="t1")
    bounds = config.MANUAL_UB if side else config.MANUAL_LB
    adr = int(model.jnt_qposadr[model.joint(joint).id])
    assert bounds[str(adr)] == pytest.approx(limit)
    assert abs(model.jnt_range[model.joint(joint).id][side]) > abs(limit)


def _t1_solver_stub(**extra):
    model = mujoco.MjModel.from_xml_path(str(T1_MODEL))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    return SimpleNamespace(robot_model=model, robot_data=data, has_dynamic_object=False, **extra)


def test_the_velocity_map_moves_every_t1_hinge():
    stub = _t1_solver_stub()
    rows = InteractionMeshRetargeter._build_transform_qdot_to_qvel_fast(stub)
    model = stub.robot_model
    hinges = [j for j in range(model.njnt) if int(model.jnt_type[j]) == mujoco.mjtJoint.mjJNT_HINGE]
    assert len(hinges) == 23
    assert all(rows[model.jnt_dofadr[j], model.jnt_qposadr[j]] == 1.0 for j in hinges)


def test_a_frozen_velocity_map_raises():
    stub = _t1_solver_stub()
    stub._build_transform_qdot_to_qvel_fast = lambda: np.zeros((stub.robot_model.nv, stub.robot_model.nq))
    with pytest.raises(RuntimeError, match="frozen"):
        InteractionMeshRetargeter._check_velocity_map(stub)


def _t1_arm_stub():
    stub = _t1_solver_stub(arm_branch_pairs=(("RightArm", "RightForeArm", "AR1", "AR3"),), arm_branch_err=35.0)
    model = stub.robot_model
    stub.demo_joints = ["RightArm", "RightForeArm"]
    stub._branch_data = None
    stub.q_a_indices = np.arange(model.nq)
    stub.q_a_lb, stub.q_a_ub = np.full(model.nq, -np.pi), np.full(model.nq, np.pi)
    for j in range(model.njnt):
        if model.jnt_limited[j]:
            stub.q_a_lb[model.jnt_qposadr[j]], stub.q_a_ub[model.jnt_qposadr[j]] = model.jnt_range[j]
    for name in ("_body_id", "_upper_arm_err", "_shoulder_cols"):
        setattr(stub, name, getattr(InteractionMeshRetargeter, name).__get__(stub))
    return stub


def test_the_shoulder_hinges_are_pitch_then_roll():
    stub = _t1_arm_stub()
    model = stub.robot_model
    cols = stub._shoulder_cols("AR1", "AR3")
    names = [next(model.joint(j).name for j in range(model.njnt) if model.jnt_qposadr[j] == c) for c in cols]
    assert names == ["Right_Shoulder_Pitch", "Right_Shoulder_Roll"]


def test_the_arm_seed_recovers_the_source_upper_arm_direction():
    stub = _t1_arm_stub()
    cols = stub._shoulder_cols("AR1", "AR3")
    q_src = np.copy(stub.robot_model.qpos0)
    q_src[cols] = (-0.5, 1.2)
    data = mujoco.MjData(stub.robot_model)
    data.qpos[:] = q_src
    mujoco.mj_kinematics(stub.robot_model, data)
    src = np.stack([data.xpos[stub._body_id("AR1")], data.xpos[stub._body_id("AR3")]])
    q = np.copy(stub.robot_model.qpos0)
    assert stub._upper_arm_err(q, src, 0) > 35.0
    q[cols] = InteractionMeshRetargeter._arm_seed(stub, q, src, 0, cols, q[cols])
    assert stub._upper_arm_err(q, src, 0) < 8.0  # within 5 deg of the 3 deg grid's best


def _hand_contact_stub():
    # keypoints: 0 hand, 1 hip, 2 knee; one hand on one thigh, wrist rows unused here
    return SimpleNamespace(
        hand_contact_weight=1.0,
        hand_contact_range=(0.03, 0.05),
        hand_contact_specs=((0, ((1, 2),), (10, 11), (20,), np.array([], dtype=int), np.array([], dtype=int)),),
    )


def test_hand_contact_is_full_on_the_thigh_and_fades_to_zero_off_it():
    hip, knee = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.6])
    gaps = (0.0, 0.03, 0.04, 0.05, 0.2)
    src = np.stack([np.stack([knee + [0.0, d, 0.2], hip, knee]) for d in gaps])
    levels = InteractionMeshRetargeter._hand_contact_levels(_hand_contact_stub(), src)
    np.testing.assert_allclose(levels[:, 0], [1.0, 1.0, 0.5, 0.0, 0.0], atol=1e-9)


def test_hand_contact_off_has_no_levels():
    stub = _hand_contact_stub()
    stub.hand_contact_weight = 0.0
    assert InteractionMeshRetargeter._hand_contact_levels(stub, np.zeros((5, 3, 3))).size == 0


def test_only_hand_leg_pairs_take_the_contact_level():
    stub = _hand_contact_stub()
    level = np.array([0.7])
    assert InteractionMeshRetargeter._hand_contact_level_of_pair(stub, 11, 20, level) == 0.7
    assert InteractionMeshRetargeter._hand_contact_level_of_pair(stub, 20, 10, level) == 0.7
    assert InteractionMeshRetargeter._hand_contact_level_of_pair(stub, 10, 11, level) == 0.0


def test_a_pointed_foot_drops_its_heading_and_a_flat_one_keeps_it():
    fwd = np.array([[1.0, 0.0, 0.0], [0.65, 0.0, -0.76], [0.4, 0.0, -0.92], [0.0, 1.0, -0.1]])
    yaw, scale = InteractionMeshRetargeter.foot_heading(fwd, (0.5, 0.8))
    np.testing.assert_allclose(yaw, [0.0, 0.0, 0.0, np.pi / 2], atol=1e-9)
    assert scale[0] == 1.0 and 0.0 < scale[1] < 1.0 and scale[2] == 0.0 and scale[3] == 1.0


@pytest.mark.parametrize("free", ['<freejoint name="world_joint"/>', "<freejoint/>"])
def test_a_named_free_joint_does_not_shift_the_joint_limits(free):
    m = mujoco.MjModel.from_xml_string(
        f"""<mujoco><compiler angle="radian"/><worldbody><body>{free}<geom size="0.1"/>
        <body><joint name="a" range="-1 1"/><geom size="0.1"/><body><joint name="b" range="-2 2"/><geom size="0.1"/>
        </body></body></body></worldbody></mujoco>"""
    )
    assert m.jnt_range[actuated_joint_ids(m), 1].tolist() == [1.0, 2.0]
