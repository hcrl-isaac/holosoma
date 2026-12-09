"""The Booster T1 and T2 as MPC plants: motor constants, contact frames and tracking weights."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cafe_mpc._core import Plant

MODELS = Path(__file__).resolve().parents[2] / "holosoma_retargeting/holosoma_retargeting/models"
SOLE_RADIUS = 0.005
"""Radius (m) of the sole spheres whose centers are the contact frames, in both robots' models."""


@dataclass(frozen=True)
class RobotCfg:
    """What the MPC needs to know about a robot; dict keys are joint-name regexes."""

    urdf: Path
    xml: Path
    palms: tuple[str, str]
    armature: dict[str, float]
    joint_weight: dict[str, float]
    """Pose tracking weight per joint; unmatched joints take 1."""
    effort: dict[str, float] = field(default_factory=dict)
    """Torque limits (N m) that replace the URDF's."""
    palm_links: tuple[str, str] | None = None
    """Left and right links that carry the palms, for robots that hold boxes between them."""
    grip_points: tuple[tuple[float, float, float], ...] = ()
    """Four points of the left hand that rest on a flat face, in its palm link with the face toward -z; the right
    hand mirrors y."""
    heel: tuple[int, int] = (1, 2)
    toe: tuple[int, int] = (3, 4)

    def sole_frames(self) -> list[list[str]]:
        """Contact frames grouped by the edge that lands together: left heel, left toe, right heel, right toe."""
        return [
            [f"{side}_foot_sphere_{i}_link" for i in edge]
            for side in ("left", "right")
            for edge in (self.heel, self.toe)
        ]


def per_joint(names: list[str], table: dict[str, float], default: np.ndarray | float) -> np.ndarray:
    """Values of the first regex in ``table`` that fully matches each joint, or ``default``."""
    out = np.broadcast_to(np.asarray(default, dtype=float), len(names)).copy()
    for i, name in enumerate(names):
        for pattern, value in table.items():
            if re.fullmatch(pattern, name):
                out[i] = value
                break
    return out


# motor constants: hcrl_isaaclab assets/t1.py (MUJOCO_ARMATURE, left-right means) and assets/t2.py (T2_MOTORS)
ROBOTS: dict[str, RobotCfg] = {
    "t1": RobotCfg(
        urdf=MODELS / "t1/t1_23dof.urdf",
        xml=MODELS / "t1/t1_23dof.xml",
        palms=("left_hand_sphere_link", "right_hand_sphere_link"),
        armature={
            "AAHead_yaw": 0.0483,
            "Head_pitch": 0.0089,
            ".*_Shoulder_Pitch": 0.036,
            ".*_Shoulder_Roll": 0.035,
            ".*_Elbow_Pitch": 0.0316,
            ".*_Elbow_Yaw": 0.0295,
            ".*_Hip_Pitch": 0.0587,
            ".*_Hip_Roll": 0.0625,
            ".*_Knee_Pitch": 0.0525,
            ".*_Ankle_Pitch": 0.07,
            ".*_Ankle_Roll": 0.0215,
        },
        effort={".*_Ankle_Pitch": 24.0, ".*_Ankle_Roll": 12.0},
        joint_weight={".*_Ankle_.*": 0.2, "Waist": 2.0},
    ),
    "t2": RobotCfg(
        urdf=MODELS / "t2/t2_31dof.urdf",
        xml=MODELS / "t2/t2_31dof.xml",
        palms=("left_palm_link", "right_palm_link"),
        palm_links=("left_wrist_roll_link", "right_wrist_roll_link"),
        # heel of the palm, then the tips of the thumb, index and pinky
        grip_points=(
            (0.001, 0.0704, -0.0201),
            (0.0935, 0.1073, -0.0195),
            (0.0335, 0.2088, -0.0234),
            (-0.033, 0.2013, -0.0213),
        ),
        armature={
            ".*head.*": 0.007209,
            ".*_shoulder_pitch_joint": 0.017,
            ".*_shoulder_roll_joint|.*_elbow_.*": 0.0137,
            ".*_wrist_.*": 0.007209,
            "waist_pitch_joint": 0.03951,
            "waist_roll_joint": 0.05241,
            "waist_yaw_joint|.*_hip_.*|.*_knee_.*": 0.0281,
            ".*_ankle_pitch_joint": 0.03589,
            ".*_ankle_roll_joint": 0.01334,
        },
        joint_weight={".*_ankle_.*": 0.2, "waist_.*": 2.0},
    ),
}


def make_plant(
    cfg: RobotCfg, friction: float = 0.7, object_mass: float = 0.0, object_inertia: np.ndarray | None = None
) -> tuple[Plant, list[list[int]]]:
    """Build the plant with its sole contacts.

    Args:
        cfg: The robot.
        friction: Sole friction coefficient the forces must respect.
        object_mass: Mass (kg) of a free object to add; 0 adds none.
        object_inertia: Its principal moments (kg m^2).

    Returns:
        The plant, tracking every sole frame then both palms as points, and contact ids grouped as
        :meth:`RobotCfg.sole_frames`.
    """
    plant = Plant(str(cfg.urdf), object_mass, np.zeros(3) if object_inertia is None else object_inertia)
    names = plant.joint_names
    plant.armature = per_joint(names, cfg.armature, 0.0)
    plant.effort_limit = per_joint(names, cfg.effort, plant.effort_limit)
    floor = np.array([0.0, 0.0, SOLE_RADIUS])
    edges = [[plant.add_contact(f, point2=floor, friction=friction) for f in edge] for edge in cfg.sole_frames()]
    for frame in [f for edge in cfg.sole_frames() for f in edge] + list(cfg.palms):
        plant.add_point(frame)
    return plant, edges
