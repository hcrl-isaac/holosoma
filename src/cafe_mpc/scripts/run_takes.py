"""CAFE-MPC over whole LAFAN1 T2 takes in MuJoCo, restarting from the reference after a fall.

Each fall is recorded; the motion from TRIM_S before the fall to the restart is dropped, and the restart
begins RESTART_S after the fall at the reference state. Valid spans are what clips may later be cut from.

Args: out dir, workers, takes file (one take per line), kinematic dir (<take>.npz).
Env: CFG_SET (MpcCfg overrides, JSON), TRIM_S (1.0), RESTART_S (0.5), MIN_SEG_S (2.0), RESTART_LONG_S and
RESTART_WINDOW_S (skip RESTART_LONG_S instead when a restart falls within RESTART_WINDOW_S; default off),
SIM_TS (MuJoCo step, 0.001), PLAN_DT (whole-take plan step, 0 = the MPC step),
KIN_WAIT (1 waits for each <take>.npz to appear, for a kinematic dir still being filled).
"""

import dataclasses
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
CFG = json.loads(os.environ.get("CFG_SET", "{}"))
TRIM_S = float(os.environ.get("TRIM_S", "1.0"))
RESTART_S = float(os.environ.get("RESTART_S", "0.5"))
RESTART_LONG_S = float(os.environ.get("RESTART_LONG_S", RESTART_S))
RESTART_WINDOW_S = float(os.environ.get("RESTART_WINDOW_S", "0"))
MIN_SEG_S = float(os.environ.get("MIN_SEG_S", "2.0"))
KIN_WAIT = os.environ.get("KIN_WAIT", "0") == "1"
SIM_TS = float(os.environ.get("SIM_TS", "0.001"))
PLAN_DT = float(os.environ.get("PLAN_DT", "0"))


def job(a):
    take, kin, out = a
    import numpy as np

    from cafe_mpc.mpc import MpcCfg
    from cafe_mpc.plan import PlanCfg
    from cafe_mpc.retarget import retarget

    cfg = dataclasses.replace(MpcCfg(), **{k: tuple(v) if isinstance(v, list) else v for k, v in CFG.items()})
    clip = kin / f"{take}.npz"
    while KIN_WAIT and not clip.exists():
        time.sleep(60)
    z = np.load(clip)
    total = (len(z["qpos"]) - 1) / float(z["fps"])
    t, segs, falls = 0.0, [], []
    t0 = time.time()
    while total - t > MIN_SEG_S:
        try:
            ref, roll, m = retarget(
                "t2", clip, t, 0, cfg, plan=PlanCfg(from_rest=False, dt=PLAN_DT), sim_timestep=SIM_TS
            )
        except Exception as e:
            falls.append({"at_s": t, "error": repr(e)[:300]})
            t += RESTART_S
            continue
        d = m["diverged_at_s"]
        n = len(roll.q) if d is None else max(0, round((d - TRIM_S) / ref.dt))
        segs.append(
            {
                "start_s": t,
                "q": np.asarray(roll.q)[:n],
                "v": np.asarray(roll.v)[:n],
                "u": np.asarray(roll.u)[:n],
                "dt": ref.dt,
                "audit": m,
            }
        )
        if d is None:
            break
        skip = RESTART_LONG_S if falls and d < RESTART_WINDOW_S else RESTART_S
        falls.append({"at_s": t + d, "segment_start_s": t, "skip_s": skip})
        print(f"{take} fell at {t + d:.2f} s, restart {skip:.1f} s later", flush=True)
        t += d + skip
    (out / "roll" / f"{take}.pkl").write_bytes(pickle.dumps(segs))
    valid = [(s["start_s"], s["start_s"] + len(s["q"]) * s["dt"]) for s in segs]
    rep = {
        "take": take,
        "seconds": total,
        "falls": falls,
        "n_falls": len(falls),
        "valid_spans_s": valid,
        "valid_frac": sum(b - a for a, b in valid) / total,
        "wall_min": (time.time() - t0) / 60,
        "segments": [
            {
                k: s["audit"][k]
                for k in (
                    "joint_err_mean_deg",
                    "base_pos_err_mean_cm",
                    "planted_slip_p95_cm_s",
                    "torque_at_limit_frac",
                    "diverged_at_s",
                )
                if k in s["audit"]
            }
            for s in segs
        ],
    }
    (out / "report" / f"{take}.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    out, workers, kin = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    (out / "roll").mkdir(parents=True, exist_ok=True)
    (out / "report").mkdir(exist_ok=True)
    names = [n.strip() for n in Path(sys.argv[3]).read_text().splitlines() if n.strip()]
    jobs = [(n, kin, out) for n in names if not (out / "report" / f"{n}.json").exists()]
    print(f"{len(jobs)} takes cfg={CFG}", flush=True)
    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(workers, max_tasks_per_child=1, mp_context=ctx) as ex:  # type: ignore[call-overload]
        for r in ex.map(job, jobs):
            print(r["take"], f"falls {r['n_falls']} valid {r['valid_frac']:.2f} {r['wall_min']:.0f} min", flush=True)
