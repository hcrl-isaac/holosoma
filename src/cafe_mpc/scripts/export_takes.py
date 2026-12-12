"""Export whole-take MPC rollouts (run_takes.py roll/<take>.pkl) to 50 Hz csvs and cut fixed-length clips.

Each segment becomes csv/<take>__s<start_ms>.csv; clips of CLIP_S seconds are cut back to back from each segment
into clips/<take>__c<k>.csv, skipping any remainder shorter than MIN_CLIP_S. Segments that end in a fall have already
been trimmed by run_takes.py, so clips never span a fall.

Args: out dir (the run_takes.py out dir). Env: CLIP_S (10), MIN_CLIP_S (5), HEADER_CSV (a bundle csv for column order).
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np

from cafe_mpc.robots import ROBOTS, make_plant

CLIP_S = float(os.environ.get("CLIP_S", "10"))
MIN_CLIP_S = float(os.environ.get("MIN_CLIP_S", "5"))
HZ = 50

if __name__ == "__main__":
    out = Path(sys.argv[1])
    hdr_csv = os.environ.get("HEADER_CSV") or next((Path.home() / "datasets/lafan1_t2/csv").glob("*.csv"))
    header = Path(hdr_csv).read_text().splitlines()[0].strip().split(",")
    plant = make_plant(ROBOTS["t2"])[0]
    cols = ["x", "y", "z", "qx", "qy", "qz", "qw", *plant.joint_names]
    order = [cols.index(c) for c in header]
    (out / "csv").mkdir(exist_ok=True)
    (out / "clips").mkdir(exist_ok=True)
    for pkl in sorted((out / "roll").glob("*.pkl")):
        take, k = pkl.stem, 0
        for s in pickle.loads(pkl.read_bytes()):
            step = round(1 / (HZ * s["dt"]))
            assert abs(step * s["dt"] * HZ - 1) < 1e-6, f"dt {s['dt']} does not divide 1/{HZ} s"
            q = np.asarray(s["q"])[::step][:, order]
            if not len(q):
                continue
            save = {"delimiter": ",", "header": ",".join(header), "comments": "", "fmt": "%.6f"}
            np.savetxt(out / "csv" / f"{take}__s{round(s['start_s'] * 1000):07d}.csv", q, **save)
            n = round(CLIP_S * HZ)
            for a in range(0, len(q), n):
                if len(q) - a >= round(MIN_CLIP_S * HZ):
                    np.savetxt(out / "clips" / f"{take}__c{k:02d}.csv", q[a : a + n], **save)
                    k += 1
        print(take, k, "clips", flush=True)
