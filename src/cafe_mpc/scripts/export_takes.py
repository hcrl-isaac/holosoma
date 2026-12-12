"""Export whole-take MPC rollouts (run_takes.py roll/<take>.pkl) to 50 Hz csvs and cut fixed-length clips.

Each segment becomes csv/<take>__s<start_ms>.csv; clips of CLIP_S seconds are cut back to back from each segment
into clips/<take>__c<k>.csv, skipping any remainder shorter than MIN_CLIP_S. Segments that end in a fall have already
been trimmed by run_takes.py, so clips never span a fall.

Every clip is gated for dynamic feasibility: joint speeds within SPEED_TOL x the URDF limits, and in each flight
phase (nothing within GROUND_MARGIN of the floor for at least FLIGHT_STEPS steps) linear momentum plus m g t and
angular momentum about the CoM drifting less than FLIGHT_NS. Failing clips go to clips_failed/; clips/gate.csv lists
every clip's measures.

Args: out dir (the run_takes.py out dir). Env: CLIP_S (10), MIN_CLIP_S (5), HEADER_CSV (a bundle csv for column order),
SPEED_TOL (1.0), FLIGHT_NS (2.0), FLIGHT_STEPS (3), GROUND_MARGIN (0.003 m).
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
    rows = ["clip,start_s,seconds,max_speed_ratio,overspeed_frac,flight_s,max_flight_drift_ns,pass"]
    for pkl in sorted((out / "roll").glob("*.pkl")):
        take, k = pkl.stem, 0
        for s in pickle.loads(pkl.read_bytes()):
            step = round(1 / (HZ * s["dt"]))
            assert abs(step * s["dt"] * HZ - 1) < 1e-6, f"dt {s['dt']} does not divide 1/{HZ} s"
            q = np.asarray(s["q"])[::step][:, order]
            if not len(q):
                continue
            ratio, drift = step_measures(sim, plant.velocity_limit, s)
            save = {"delimiter": ",", "header": ",".join(header), "comments": "", "fmt": "%.6f"}
            np.savetxt(out / "csv" / f"{take}__s{round(s['start_s'] * 1000):07d}.csv", q, **save)
            n = round(CLIP_S * HZ)
            for a in range(0, len(q), n):
                if len(q) - a >= round(MIN_CLIP_S * HZ):
                    r, dr = ratio[a * step : (a + n) * step], drift[a * step : (a + n) * step]
                    ok = r.max() <= SPEED_TOL and dr.max() < FLIGHT_NS
                    name = f"{take}__c{k:02d}"
                    np.savetxt(out / ("clips" if ok else "clips_failed") / f"{name}.csv", q[a : a + n], **save)
                    start = s["start_s"] + a / HZ
                    rows.append(
                        f"{name},{start:.2f},{len(r) * s['dt']:.2f},{r.max():.3f},{(r > SPEED_TOL).mean():.4f},"
                        f"{(dr > 0).sum() * s['dt']:.2f},{dr.max():.3f},{int(ok)}"
                    )
                    k += 1
        print(take, k, "clips", flush=True)
    (out / "clips" / "gate.csv").write_text("\n".join(rows) + "\n")
