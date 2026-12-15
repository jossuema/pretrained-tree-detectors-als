"""AMS3D scored at the top of each cluster instead of its centroid.

The AMS3D pipeline reports each tree at the centroid of its cluster, while the networks and
the watershed report the highest point of each instance. This scores AMS3D both ways with
count() of main_evaluation.py (region = hull of the stems enlarged by 1.5 m, greedy one to
one matching) at 2.5, 3.5 and 5.0 m, and gives the recall gap to SegmentAnyTree each way.

The tops come from a rerun of the mean shift on every plot with the configuration its own
protocol chose, keeping the clusters that survive its volume filter and storing, for each
cluster, its centroid and its highest return. That rerun needs the AMS3D implementation,
which is not redistributed here, so this script only reads its stored output, as the other
scripts that score AMS3D read ams_port/out/. Each AMS3D detection of all_detections.json is
paired with the rerun cluster whose centroid it is (the largest pairing distance is reported
and has to stay at a few millimetres) and moved to the top of that cluster.

The scoring with centroids is kept as a check: it must reproduce the AMS3D and SegmentAnyTree
values of main_evaluation.json at the three tolerances before the tops are scored.

Usage: python3 analysis/ams3d_apex_check.py [--clusters PATH]
  --clusters  the stored rerun: per plot, [centroid x, centroid y, top x, top y] of each
              cluster (default: ams_port/out/ams3d_apex.json under TREELEARN_DATA)
Reads   all_detections.json next to TREELEARN_ROOT, the inventory under TREELEARN_DATA
Writes  ams3d_apex_check.json next to TREELEARN_ROOT, without coordinates
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
from evaluation_core import SITES, BASE as DATA, results_path  # noqa: E402
from main_evaluation import DIST, count, metrics  # noqa: E402

CLUSTERS = os.path.join(DATA, "ams_port", "out", "ams3d_apex.json")
# A stored detection farther than this from every rerun centroid means the rerun is not
# the run that produced all_detections.json.
PAIRING_TOL = 0.05


def pooled(data, keys, met, dmax):
    """Pooled true positives, detections, recall, precision and F1 over the plots."""
    b = count(data, keys, met, dmax)
    tp, nd, nr = (sum(p[c] for p in b) for c in ("TP", "ND", "NR"))
    r, p, f = metrics(tp, nr, nd)
    return dict(TP=tp, ND=nd, NR=nr, recall=round(r, 3), precision=round(p, 3), f1=round(f, 3))


def to_tops(data, clusters, keys):
    """A copy of the detections with each AMS3D one moved to the top of its cluster.

    Returns that copy, the largest distance between a stored detection and the centroid it
    was paired with, and how far each detection moved.
    """
    tops = copy.deepcopy(data)
    worst, moved = 0.0, []
    for k in keys:
        d = data["detections"][k]["AMS3D"]
        c = np.array(clusters[k])
        x, y = np.array(d["x"]), np.array(d["y"])
        dist = np.hypot(x[:, None] - c[None, :, 0], y[:, None] - c[None, :, 1])
        j = dist.argmin(1)
        worst = max(worst, float(dist[np.arange(len(x)), j].max()) if len(x) else 0.0)
        tops["detections"][k]["AMS3D"] = {"x": c[j, 2].tolist(), "y": c[j, 3].tolist()}
        moved += np.hypot(c[j, 2] - x, c[j, 3] - y).tolist()
    return tops, worst, moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", default=CLUSTERS)
    args = ap.parse_args()
    if not os.path.exists(args.clusters):
        raise SystemExit(f"{args.clusters} is not here: the mean shift rerun is not "
                         "redistributed, pass --clusters or point TREELEARN_DATA at a copy "
                         "that has ams_port/out/ams3d_apex.json")
    clusters = json.load(open(args.clusters))["clusters"]
    data = json.load(open(os.path.join(ROOT, "all_detections.json")))
    keys = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    assert sorted(clusters) == sorted(keys)

    # The check: with centroids, the published AMS3D and SegmentAnyTree values come back.
    published = json.load(open(results_path("main_evaluation.json")))["distance"]
    centroid, sat = {}, {}
    for dm in DIST:
        centroid[dm] = pooled(data, keys, "AMS3D", dm)
        sat[dm] = pooled(data, keys, "SAT", dm)
        for m, got in (("AMS3D", centroid[dm]), ("SAT", sat[dm])):
            ref = published[m][str(dm)]
            assert all(got[c] == ref[c] for c in ("recall", "precision", "f1")), (m, dm)
    assert (sat[3.5]["recall"], centroid[3.5]["recall"]) == (0.676, 0.643)

    tops, worst, moved = to_tops(data, clusters, keys)
    assert worst < PAIRING_TOL, worst

    out = {"settings": dict(tolerances_m=list(DIST), region_buffer_m=1.5, matching="greedy",
                            plots=len(keys), clusters=sum(len(v) for v in clusters.values()),
                            note="AMS3D detection point: cluster centroid as published, or "
                                 "highest return of the same cluster"),
           "pairing_worst_m": round(worst, 4),
           "centroid_to_top_m": {"median": round(float(np.median(moved)), 2),
                                 "p90": round(float(np.percentile(moved, 90)), 2)}}
    for dm in DIST:
        row = {"centroid": centroid[dm], "top": pooled(tops, keys, "AMS3D", dm)}
        for name in ("centroid", "top"):
            row[name].pop("NR")
        rs = sat[dm]["TP"] / sat[dm]["NR"]
        row["SAT_minus_AMS3D_recall"] = {n: round(rs - row[n]["recall"], 3)
                                         for n in ("centroid", "top")}
        out[str(dm)] = row

    path = os.path.join(ROOT, "ams3d_apex_check.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"pairing: worst {worst:.4f} m; centroid to top: median "
          f"{out['centroid_to_top_m']['median']} m, p90 {out['centroid_to_top_m']['p90']} m")
    print(f"{'tolerance':>9} {'point':9} {'TP':>5} {'ND':>5} {'recall':>7} {'prec':>6} "
          f"{'F1':>6} {'SAT-AMS3D rec':>14}")
    for dm in DIST:
        row = out[str(dm)]
        for name in ("centroid", "top"):
            v = row[name]
            print(f"{dm:>9} {name:9} {v['TP']:>5} {v['ND']:>5} {v['recall']:>7.3f} "
                  f"{v['precision']:>6.3f} {v['f1']:>6.3f} "
                  f"{row['SAT_minus_AMS3D_recall'][name]:>14.3f}")
    print(f"written {path}")


if __name__ == "__main__":
    main()
