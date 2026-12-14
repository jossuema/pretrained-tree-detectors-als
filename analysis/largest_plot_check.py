"""Pooled detection without the largest plot.

Chamrousse plot Premol holds 372 of the 1437 inventoried trees, a quarter of the reference,
so pooled metrics weigh it heavily. This repeats the pooled recall, precision and F1 of
the five methods and the paired differences SegmentAnyTree minus each other method with
that plot left out, using the per-plot counts of extra_analyses.json and the same
resampling: plots resampled within each site, 2000 resamples, seed 0. The run on all 22
plots is kept as a check: it must reproduce the pooled values and the stratified
intervals of extra_analyses.json.

Usage: python3 analysis/largest_plot_check.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
from evaluation_core import results_path  # noqa: E402
from extra_analyses import NB, SEED, q  # noqa: E402
from main_evaluation import MET, metrics  # noqa: E402

LEFT_OUT = "cham/Premol"


def counts(per_plot, keys, m):
    """True positives, detections and reference trees of method m in each plot.

    Recall is stored to three decimals and no plot has 500 trees or more, so rounding
    recall times trees gives back the exact number of true positives.
    """
    return [dict(TP=round(per_plot[k][m]["recall"] * per_plot[k]["trees"]),
                 ND=per_plot[k][m]["detections"], NR=per_plot[k]["trees"]) for k in keys]


def pooled(rows, idx):
    return metrics(*(sum(rows[i][c] for i in idx) for c in ("TP", "NR", "ND")))


def stratified_resamples(sites, rng):
    groups = {}
    for i, s in enumerate(sites):
        groups.setdefault(s, []).append(i)
    for _ in range(NB):
        yield [g[j] for g in groups.values() for j in rng.integers(0, len(g), len(g))]


def run(per_plot, keys):
    sites = [per_plot[k]["site"] for k in keys]
    rows = {m: counts(per_plot, keys, m) for m in MET}
    out = {"plots": len(keys), "trees": sum(per_plot[k]["trees"] for k in keys),
           "pooled": {}, "sat_minus": {}}
    for m in MET:
        r, p, f = pooled(rows[m], range(len(keys)))
        out["pooled"][m] = dict(recall=round(r, 3), precision=round(p, 3), f1=round(f, 3))
    a = pooled(rows["SAT"], range(len(keys)))
    for m in MET[1:]:
        b = pooled(rows[m], range(len(keys)))
        dr, df = [], []
        for s in stratified_resamples(sites, np.random.default_rng(SEED)):
            x, y = pooled(rows["SAT"], s), pooled(rows[m], s)
            dr.append(x[0] - y[0])
            df.append(x[2] - y[2])
        out["sat_minus"][m] = dict(recall=round(a[0] - b[0], 3), f1=round(a[2] - b[2], 3),
                                   recall_ci=q(dr), f1_ci=q(df),
                                   recall_ci90=[round(float(np.percentile(dr, 5)), 3),
                                                round(float(np.percentile(dr, 95)), 3)],
                                   f1_ci90=[round(float(np.percentile(df, 5)), 3),
                                            round(float(np.percentile(df, 95)), 3)])
    return out


def main():
    extra = json.load(open(results_path("extra_analyses.json")))
    per_plot = extra["per_plot"]
    keys = list(per_plot)
    assert per_plot[LEFT_OUT]["trees"] == max(v["trees"] for v in per_plot.values())

    full = run(per_plot, keys)
    for m in MET:  # the check against extra_analyses.json
        ref = extra["pooled"]["Both sites"][m]
        assert all(full["pooled"][m][c] == ref[c] for c in ("recall", "precision", "f1")), m
    for m in MET[1:]:
        ref = extra["sat_minus"]["Both sites"][m]["stratified"]
        assert full["sat_minus"][m]["recall_ci"] == ref["recall_ci"], m
        assert full["sat_minus"][m]["f1_ci"] == ref["f1_ci"], m

    out = {"settings": dict(left_out=LEFT_OUT, bootstrap=NB, seed=SEED, stratified_by_site=True),
           "all_plots": full, "without_largest": run(per_plot, [k for k in keys if k != LEFT_OUT])}
    path = os.path.join(ROOT, "largest_plot_check.json")
    json.dump(out, open(path, "w"), indent=1)
    for tag in ("all_plots", "without_largest"):
        g = out[tag]
        print(f"{tag}: {g['plots']} plots, {g['trees']} trees")
        for m in MET:
            print(f"  {m:11} {g['pooled'][m]}")
        for m, v in g["sat_minus"].items():
            print(f"  SAT-{m:10} {v}")
    print(f"written {path}")


if __name__ == "__main__":
    main()
