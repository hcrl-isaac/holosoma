"""Export whole-take MPC rollouts (run_takes.py roll/<take>.pkl) to 50 Hz csvs and cut fixed-length clips.

Each segment becomes csv/<take>__s<start_ms>.csv; clips of CLIP_S seconds are cut back to back from each segment
into clips/<take>__c<k>.csv, skipping any remainder shorter than MIN_CLIP_S. Segments that end in a fall have already
been trimmed by run_takes.py, so clips never span a fall.

Every clip is gated for dynamic feasibility: joint speeds of the exported 50 Hz motion within SPEED_TOL x the URDF
limits (the simulated peak, which includes millisecond impact spikes, is reported beside it), and in each flight
phase (nothing within GROUND_MARGIN of the floor for at least FLIGHT_STEPS steps) linear momentum plus m g t and
angular momentum about the CoM drifting less than FLIGHT_NS. Clips whose reference lies on the floor (pelvis below
LIE_Z) fail too, since the planner has no back or trunk contacts, and so do clips whose 95th-percentile mean joint
error against the reference exceeds JOINT_ERR_DEG, or that hold some joint at its torque limit for more than
TORQUE_SAT_FRAC of their steps (the robot falling behind the motion). Failing clips go to clips_failed/; clips/gate.csv
lists every clip's measures, with tracking errors against the reference.

Args: out dir (the run_takes.py out dir). Env: CLIP_S (10), MIN_CLIP_S (5), HEADER_CSV (a bundle csv for column order),
SPEED_TOL (1.0), FLIGHT_NS (2.0), FLIGHT_STEPS (3), GROUND_MARGIN (0.003 m), KIN_DIR (<out>/../kin), LIE_Z (0.12 m),
JOINT_ERR_DEG (17), TORQUE_SAT_FRAC (0.05).
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

from cafe_mpc.robots import ROBOTS, make_plant
from cafe_mpc.sim import MujocoPlant

CLIP_S = float(os.environ.get("CLIP_S", "10"))
MIN_CLIP_S = float(os.environ.get("MIN_CLIP_S", "5"))
HZ = 50
SPEED_TOL = float(os.environ.get("SPEED_TOL", "1.0"))
FLIGHT_NS = float(os.environ.get("FLIGHT_NS", "2.0"))
FLIGHT_STEPS = int(os.environ.get("FLIGHT_STEPS", "3"))
GROUND_MARGIN = float(os.environ.get("GROUND_MARGIN", "0.003"))
# T2 reference pelvis heights have a density gap at 0.05-0.15 m between lying and kneeling or sitting
LIE_Z = float(os.environ.get("LIE_Z", "0.12"))
# in the 15.8-17.8 deg gap of the T2 LAFAN1 clips' errors
JOINT_ERR_DEG = float(os.environ.get("JOINT_ERR_DEG", "17"))
# no gap in the T2 LAFAN1 clips' fractions (p90 0.05); sprint clips above it look strained on video
TORQUE_SAT_FRAC = float(os.environ.get("TORQUE_SAT_FRAC", "0.05"))


def step_measures(sim: MujocoPlant, limit: np.ndarray, s: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-step worst joint speed / limit, and per-step momentum drift (N s) within the flight phase it is in.

    Returns:
        Speed ratio and flight drift (0 outside flight), one entry per recorded step.
    """
    m, d = sim.model, sim.data
    q, v = np.asarray(s["q"]), np.asarray(s["v"])
    ratio = (np.abs(v[:, 6 : 6 + len(limit)]) / limit).max(1)
    total = m.body_subtreemass[1]
    air, mom = np.zeros(len(q), bool), np.zeros((len(q), 6))
    for k in range(len(q)):
        sim.reset(q[k], v[k])
        c = d.contact[: d.ncon]
        air[k] = not np.any((c.geom1 == sim._ground) | (c.geom2 == sim._ground))
        mujoco.mj_subtreeVel(m, d)
        mom[k, :3], mom[k, 3:] = total * d.subtree_linvel[1], d.subtree_angmom[1]
    drift = np.zeros(len(q))
    k = 0
    while k < len(q):
        e = k
        while e < len(q) and air[e]:
            e += 1
        if e - k >= FLIGHT_STEPS:
            p = mom[k:e].copy()
            p[:, 2] += total * 9.81 * np.arange(e - k) * s["dt"]
            dp = p - p[0]
            drift[k:e] = np.maximum(np.linalg.norm(dp[:, :3], axis=1), np.linalg.norm(dp[:, 3:], axis=1))
        k = max(e, k + 1)
    return ratio, drift


if __name__ == "__main__":
    out = Path(sys.argv[1])
    hdr_csv = os.environ.get("HEADER_CSV") or next((Path.home() / "datasets/lafan1_t2/csv").glob("*.csv"))
    header = Path(hdr_csv).read_text().splitlines()[0].strip().split(",")
    plant = make_plant(ROBOTS["t2"])[0]
    cols = ["x", "y", "z", "qx", "qy", "qz", "qw", *plant.joint_names]
    order = [cols.index(c) for c in header]
    (out / "csv").mkdir(exist_ok=True)
    (out / "clips").mkdir(exist_ok=True)
    (out / "clips_failed").mkdir(exist_ok=True)
    sim = MujocoPlant(ROBOTS["t2"], plant, 0.7)
    # A sample 5 ms apart can miss a touch that rests at zero penetration; count near-contact as contact.
    sim.model.geom_margin[sim._ground] = GROUND_MARGIN
    kin_dir = Path(os.environ.get("KIN_DIR") or out.parent / "kin")
    rows = [
        "clip,start_s,seconds,max_speed_ratio,sim_max_speed_ratio,sim_overspeed_frac,flight_s,max_flight_drift_ns,"
        "base_xy_err_max_m,joint_err_p95_deg,torque_sat_frac,ref_lying_s,pass"
    ]
    for pkl in sorted((out / "roll").glob("*.pkl")):
        take, k = pkl.stem, 0
        kin = np.load(kin_dir / f"{take}.npz")
        ref, fps = kin["qpos"], float(kin["fps"])
        for s in pickle.loads(pkl.read_bytes()):
            step = round(1 / (HZ * s["dt"]))
            assert abs(step * s["dt"] * HZ - 1) < 1e-6, f"dt {s['dt']} does not divide 1/{HZ} s"
            q50 = np.asarray(s["q"])[::step]
            q = q50[:, order]
            speed50 = np.r_[0.0, (np.abs(np.diff(q50[:, 7:], axis=0)) * HZ / plant.velocity_limit).max(1)]
            if not len(q):
                continue
            ratio, drift = step_measures(sim, plant.velocity_limit, s)
            full = np.asarray(s["q"])
            at = np.minimum(((s["start_s"] + np.arange(len(full)) * s["dt"]) * fps).round().astype(int), len(ref) - 1)
            xy_err = np.linalg.norm(full[:, :2] - ref[at, :2], axis=1)
            joint_err = np.degrees(np.abs(full[:, 7:] - ref[at, 7:]).mean(1))
            lying = ref[at, 2] < LIE_Z
            sat = (np.abs(np.asarray(s["u"])) > 0.999 * plant.effort_limit).any(1)
            save = {"delimiter": ",", "header": ",".join(header), "comments": "", "fmt": "%.6f"}
            np.savetxt(out / "csv" / f"{take}__s{round(s['start_s'] * 1000):07d}.csv", q, **save)
            n = round(CLIP_S * HZ)
            for a in range(0, len(q), n):
                if len(q) - a >= round(MIN_CLIP_S * HZ):
                    span = slice(a * step, (a + n) * step)
                    r, dr, lie = ratio[span], drift[span], lying[span]
                    r50 = speed50[a : a + n].max()
                    err = np.percentile(joint_err[span], 95)
                    held = sat[span].mean() if sat[span].size else 0.0
                    ok = r50 <= SPEED_TOL and dr.max() < FLIGHT_NS and not lie.any() and err <= JOINT_ERR_DEG
                    ok = ok and held <= TORQUE_SAT_FRAC
                    name = f"{take}__c{k:02d}"
                    np.savetxt(out / ("clips" if ok else "clips_failed") / f"{name}.csv", q[a : a + n], **save)
                    start = s["start_s"] + a / HZ
                    rows.append(
                        f"{name},{start:.2f},{len(r) * s['dt']:.2f},{r50:.3f},{r.max():.3f},"
                        f"{(r > SPEED_TOL).mean():.4f},{(dr > 0).sum() * s['dt']:.2f},{dr.max():.3f},"
                        f"{xy_err[span].max():.3f},{err:.2f},{held:.4f},"
                        f"{lie.sum() * s['dt']:.2f},{int(ok)}"
                    )
                    k += 1
        print(take, k, "clips", flush=True)
    (out / "clips" / "gate.csv").write_text("\n".join(rows) + "\n")
