"""Recall, precision and chance floor at every matching tolerance from 2.0 to 5.0 m.

Figure 6b of the manuscript and the statement in Section 3.4 that the recall gap between
SegmentAnyTree and AMS3D is at most 0.035 at the intermediate tolerances rest on this curve.
Recall and precision are deterministic: greedy one-to-one matching inside the scored region,
as in chance_floor.py. The SegmentAnyTree minus AMS3D gap is taken from the true-positive
counts, before rounding, as in the manuscript.

The floor is the same uniform detector, with 200 replicates per plot at every tolerance and
seed 0 (one generator, tolerances in increasing order, methods in the inner loop). The recall
of this file is the one plotted in Figure 6b, but its floor is a separate run: the figure
took the floor at 2.0, 2.5 and 3.5 m from chance_floor.json (40 replicates) and at the other
tolerances from another 200-replicate simulation, so the two differ by up to 0.003.

Usage: python3 analysis/tolerance_curve.py
Output: tolerance_curve.json in TREELEARN_ROOT
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, HERE)
from chance_floor import MET, NAME, greedy_pairs, reference, region, table  # noqa: E402

TOLERANCES = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
REPS = 200


def true_positives(det, keys, m, dmatch):
    """True positives and inventory stems of method m, pooled over the plots."""
    tp = nr = 0
    for k in keys:
        ref = reference(*k.split("/"))
        x, y = np.array(det[k][m]["x"]), np.array(det[k][m]["y"])
        inside = region(ref).contains_points(np.c_[x, y]) if len(x) else np.zeros(0, bool)
        tp += len(greedy_pairs(x[inside], y[inside], ref["x"], ref["y"], dmatch))
        nr += len(ref["x"])
    return tp, nr


def main():
    det = json.load(open(os.path.join(ROOT, "all_detections.json")))["detections"]
    keys = list(det)
    rng = np.random.default_rng(0)
    out = {"settings": dict(tolerances=list(TOLERANCES), chance_replicates=REPS, seed=0,
                            matching="greedy one to one", region="stem hull + 1.5 m",
                            pooled="both sites, 1437 stems"),
           "by_tolerance": {}}
    print(f"{'tolerance':>9} " + " ".join(f"{NAME[m][:14]:>14}" for m in MET) + "   SAT-AMS3D")
    for dm in TOLERANCES:
        rows = table(det, keys, dm, rng, REPS)
        (tp_s, nr), (tp_a, _) = (true_positives(det, keys, m, dm) for m in ("SAT", "AMS3D"))
        rows["SAT_minus_AMS3D_recall"] = round((tp_s - tp_a) / nr, 3)
        out["by_tolerance"][str(dm)] = rows
        print(f"{dm:>9.1f} " + " ".join(f"{rows[m]['recall']:>6.3f} ({rows[m]['chance']:.3f})"
                                        for m in MET) + f"   {rows['SAT_minus_AMS3D_recall']:.3f}")
    with open(os.path.join(ROOT, "tolerance_curve.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved to tolerance_curve.json (recall, with the chance floor in brackets)")


if __name__ == "__main__":
    main()
