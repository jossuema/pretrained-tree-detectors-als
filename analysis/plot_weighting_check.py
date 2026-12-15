"""Plot weighting and leave one plot out.

Pooled metrics weigh every tree the same, so the plots with many trees dominate them
(Chamrousse plot Premol holds a quarter of the 1437 reference trees). Two checks, both
computed from the per-plot rows of extra_analyses.json (true positives, detections and
reference trees of each method in each plot at 3.5 m), with no access to the data:

1. Plot-averaged metrics, in which every plot weighs the same: recall, precision and F1 of
   each method for each site and for both sites, the paired differences SegmentAnyTree
   minus each other method in plot-averaged recall and F1 with 95 % and 90 % intervals,
   and the number of plots in which SegmentAnyTree has a higher, equal or lower F1.
2. Leave one plot out: pooled recall, precision and F1 of the five methods without each
   of the 22 plots in turn, whether the order of the methods by recall or by F1 changes,
   and the paired pooled differences SegmentAnyTree minus each other method.

Intervals use the resampling of extra_analyses.py: plots resampled within each site,
2000 resamples, seed 0, the same resamples for every method. Before computing anything
new, the script checks that the same code gives back the pooled values, the stratified
intervals and the plot averages of extra_analyses.json, the plot-averaged F1 printed in
the appendix of the manuscript, and largest_plot_check.json for the removal of Premol.

The excess over chance is approximate here: extra_analyses.json stores the chance recall
of each plot to three decimals, so the expected number of chance matches of a plot is
only known to within 0.0005 times its trees. On all 22 plots this moves the published
pooled excess and its paired intervals by at most 0.001; fields that use it end in
"_approx".

Usage: python3 analysis/plot_weighting_check.py
"""
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
from evaluation_core import results_path  # noqa: E402
from extra_analyses import NB, SEED, q, resamples  # noqa: E402
from largest_plot_check import LEFT_OUT, counts, pooled, run  # noqa: E402
from main_evaluation import MET, metrics  # noqa: E402

BOTH = "Both sites"
SITE_NAMES = ("Chamrousse", "Pellizzano")
OTHERS = MET[1:]
METRICS = ("recall", "precision", "f1")
MARGIN = 0.05  # equivalence margin of the manuscript for the F1 difference

# Printed in the manuscript: plot-averaged F1 of Table A1, in the order of MET
PAPER_PLOT_AVERAGE_F1 = {"Chamrousse": (0.755, 0.729, 0.667, 0.611, 0.588),
                         "Pellizzano": (0.755, 0.736, 0.726, 0.648, 0.597),
                         BOTH: (0.755, 0.734, 0.707, 0.636, 0.594)}
# Printed in the manuscript: pooled recall and SegmentAnyTree minus AMS3D, both sites
PAPER_POOLED_RECALL = {"SAT": 0.676, "AMS3D": 0.643}
PAPER_SAT_MINUS_AMS3D = dict(recall=0.033, f1=0.023, recall_ci90=[0.001, 0.054],
                             f1_ci90=[0.004, 0.038], f1_margin90=0.039)


def close(a, b):
    """Within one unit of the third decimal, for the approximate excess."""
    return abs(a - b) <= 0.001 + 1e-9


def q90(v):
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]


def smallest_margin(v):
    """Smallest margin, rounded up to three decimals, holding the 90 % interval of v."""
    lo, hi = np.percentile(v, 5), np.percentile(v, 95)
    return math.ceil(round(max(abs(lo), abs(hi)) * 1000, 6)) / 1000


def chance_matches(per_plot, keys, m):
    """Approximate expected chance matches of method m in each plot (see the docstring)."""
    return [per_plot[k][m]["chance_recall"] * per_plot[k]["trees"] for k in keys]


def pooled_excess(rows, tc, idx):
    return (sum(rows[i]["TP"] - tc[i] for i in idx)) / sum(rows[i]["NR"] for i in idx)


def order(values):
    """Methods from best to worst."""
    return sorted(MET, key=lambda m: -values[m])


def pooled_order(per_plot, keys):
    """Order of the methods by unrounded pooled recall and F1 on a set of plots."""
    full = {m: pooled(counts(per_plot, keys, m), range(len(keys))) for m in MET}
    return {c: order({m: full[m][j] for m in MET}) for j, c in ((0, "recall"), (2, "f1"))}


def plot_level(rows, tc):
    """Recall, precision, F1 and approximate excess of each plot, one row per plot."""
    return np.array([(*metrics(r["TP"], r["NR"], r["ND"]), (r["TP"] - c) / r["NR"])
                     for r, c in zip(rows, tc)])


def exact_f1(r):
    return Fraction(2 * r["TP"], r["NR"] + r["ND"])


# ------------------------------------------------------------------ plot averages
def plot_average(per_plot, keys, site_of):
    """Plot-averaged metrics, paired differences and per-plot wins, by site and both."""
    rows = {m: counts(per_plot, keys, m) for m in MET}
    level = {m: plot_level(rows[m], chance_matches(per_plot, keys, m)) for m in MET}
    groups = [(s, [i for i, k in enumerate(keys) if site_of[k] == s]) for s in SITE_NAMES]
    groups.append((BOTH, list(range(len(keys)))))
    out = {"metrics": {}, "order": {}, "sat_minus": {}, "f1_by_plot": {}}
    for gname, idx in groups:
        sub = [keys[i] for i in idx]
        lv = {m: level[m][idx] for m in MET}
        boot = {m: [] for m in MET}
        for s in resamples(site_of, sub, True, np.random.default_rng(SEED)):
            for m in MET:
                boot[m].append(lv[m][s].mean(axis=0))
        boot = {m: np.array(v) for m, v in boot.items()}
        out["metrics"][gname] = {}
        for m in MET:
            mean = lv[m].mean(axis=0)
            v = {c: round(float(mean[j]), 3) for j, c in enumerate(METRICS)}
            v.update({c + "_ci": q(boot[m][:, j]) for j, c in enumerate(METRICS)})
            v["excess_approx"] = round(float(mean[3]), 3)
            out["metrics"][gname][m] = v
        means = {m: lv[m].mean(axis=0) for m in MET}
        out["order"][gname] = {c: order({m: means[m][j] for m in MET})
                               for j, c in ((0, "recall"), (2, "f1"))}
        out["sat_minus"][gname] = {}
        for m in OTHERS:
            d = boot["SAT"] - boot[m]
            pt = means["SAT"] - means[m]
            v = {}
            for j, c in ((0, "recall"), (1, "precision"), (2, "f1"), (3, "excess_approx")):
                v[c] = round(float(pt[j]), 3)
                v[c + "_ci"] = q(d[:, j])
                v[c + "_ci90"] = q90(d[:, j])
            v["f1_margin90"] = smallest_margin(d[:, 2])
            out["sat_minus"][gname][m] = v
        out["f1_by_plot"][gname] = {}
        for m in OTHERS:
            sign = {}
            for i in idx:
                a, b = exact_f1(rows["SAT"][i]), exact_f1(rows[m][i])
                sign[keys[i]] = "wins" if a > b else "ties" if a == b else "loses"
            out["f1_by_plot"][gname][m] = dict(
                sat_wins=sum(v == "wins" for v in sign.values()),
                sat_ties=sum(v == "ties" for v in sign.values()),
                sat_loses=sum(v == "loses" for v in sign.values()),
                tied_plots=[k for k, v in sign.items() if v == "ties"],
                lost_plots=[k for k, v in sign.items() if v == "loses"])
    return out


# ------------------------------------------------------------ leave one plot out
def pooled_block(per_plot, keys):
    """Pooled metrics and paired differences on a set of plots, with the order of methods.

    The pooled values and intervals are those of largest_plot_check.run(); the unrounded
    values give the order of the methods, and a second pass over the same resamples adds
    the smallest equivalence margin and the approximate excess of SAT minus each method.
    """
    out = run(per_plot, keys)
    site_of = {k: per_plot[k]["site"] for k in keys}
    rows = {m: counts(per_plot, keys, m) for m in MET}
    tc = {m: chance_matches(per_plot, keys, m) for m in MET}
    out["order"] = pooled_order(per_plot, keys)
    for m in OTHERS:
        df, dx = [], []
        for s in resamples(site_of, keys, True, np.random.default_rng(SEED)):
            df.append(pooled(rows["SAT"], s)[2] - pooled(rows[m], s)[2])
            dx.append(pooled_excess(rows["SAT"], tc["SAT"], s)
                      - pooled_excess(rows[m], tc[m], s))
        assert q(df) == out["sat_minus"][m]["f1_ci"], m  # same resamples as run()
        idx = range(len(keys))
        out["sat_minus"][m].update(
            f1_margin90=smallest_margin(df),
            excess_approx=round(pooled_excess(rows["SAT"], tc["SAT"], idx)
                                - pooled_excess(rows[m], tc[m], idx), 3),
            excess_approx_ci=q(dx), excess_approx_ci90=q90(dx))
    return out


def summarize(full, loo):
    """Range over the removals of every pooled value and paired difference."""
    plots = list(loo)

    def span(get):
        vals = [get(loo[k]) for k in plots]
        lo, hi = min(vals), max(vals)
        return dict(min=lo, max=hi, min_without=plots[vals.index(lo)],
                    max_without=plots[vals.index(hi)])

    out = {"pooled": {m: {c: span(lambda g, m=m, c=c: g["pooled"][m][c]) for c in METRICS}
                      for m in MET}}
    for c in ("recall", "f1"):
        changed = [k for k in plots if loo[k]["order"][c] != full["order"][c]]
        out[f"order_{c}_changed"] = dict(removals=len(changed), without=changed,
                                         orders={k: loo[k]["order"][c] for k in changed})
    out["sat_minus"] = {}
    for m in OTHERS:
        v = {}
        g = lambda r: r["sat_minus"][m]  # noqa: E731
        for c in ("recall", "f1", "excess_approx"):
            v[c] = span(lambda r, c=c: g(r)[c])
            v[c + "_ci_lower"] = span(lambda r, c=c: g(r)[c + "_ci"][0])
            v[c + "_ci_upper"] = span(lambda r, c=c: g(r)[c + "_ci"][1])
            ci90 = {k: g(loo[k])[c + "_ci90"] for k in plots}
            v[c + "_ci90_lower"] = span(lambda r, c=c: g(r)[c + "_ci90"][0])
            v[c + "_ci90_upper"] = span(lambda r, c=c: g(r)[c + "_ci90"][1])
            ci95 = {k: g(loo[k])[c + "_ci"] for k in plots}
            v[c + "_ci_excludes_zero"] = sum(lo > 0 or hi < 0 for lo, hi in ci95.values())
            v[c + "_ci90_excludes_zero"] = sum(lo > 0 or hi < 0 for lo, hi in ci90.values())
            v[c + "_ci_includes_zero_without"] = [k for k, (lo, hi) in ci95.items()
                                                  if lo <= 0 <= hi]
            v[c + "_ci90_includes_zero_without"] = [k for k, (lo, hi) in ci90.items()
                                                    if lo <= 0 <= hi]
        f90 = {k: loo[k]["sat_minus"][m]["f1_ci90"] for k in plots}
        v["f1_ci90_within_margin"] = sum(-MARGIN < lo and hi < MARGIN
                                         for lo, hi in f90.values())
        v["f1_margin90"] = span(lambda r: r["sat_minus"][m]["f1_margin90"])
        out["sat_minus"][m] = v
    return out


# --------------------------------------------------------------------------- main
def check(extra, per_plot, keys, site_of, avg, full):
    """The published numbers that the code must give back before anything new."""
    for k in keys:  # per-plot rows rebuilt from the counts
        for m in MET:
            r = counts(per_plot, [k], m)[0]
            got = [round(x, 3) for x in metrics(r["TP"], r["NR"], r["ND"])]
            assert got == [per_plot[k][m][c] for c in METRICS], (k, m)
    for gname in (*SITE_NAMES, BOTH):
        idx = [i for i, k in enumerate(keys) if gname == BOTH or site_of[k] == gname]
        for j, m in enumerate(MET):
            got = avg["metrics"][gname][m]
            assert got["f1"] == PAPER_PLOT_AVERAGE_F1[gname][j], (gname, m)
            for c in METRICS:
                assert avg["metrics"][gname][m][c] == extra["plot_average"][gname][m][c], \
                    (gname, m, c)
            got = pooled(counts(per_plot, [keys[i] for i in idx], m), range(len(idx)))
            ref = extra["pooled"][gname][m]
            assert [round(x, 3) for x in got] == [ref[c] for c in METRICS], (gname, m)
    for m in MET:
        assert full["pooled"][m] == {c: extra["pooled"][BOTH][m][c] for c in METRICS}, m
        tc = chance_matches(per_plot, keys, m)
        x = pooled_excess(counts(per_plot, keys, m), tc, range(len(keys)))
        assert close(x, extra["pooled"][BOTH][m]["excess"]), m
    for m in OTHERS:
        ref = extra["sat_minus"][BOTH][m]
        got = full["sat_minus"][m]
        assert [got["recall"], got["f1"]] == [ref["recall"], ref["f1"]], m
        assert got["recall_ci"] == ref["stratified"]["recall_ci"], m
        assert got["f1_ci"] == ref["stratified"]["f1_ci"], m
        assert close(got["excess_approx"], ref["excess"]), m
        assert all(close(a, b) for a, b in
                   zip(got["excess_approx_ci"], ref["stratified"]["excess_ci"])), m
    for m, v in PAPER_POOLED_RECALL.items():
        assert full["pooled"][m]["recall"] == v, m
    sa = full["sat_minus"]["AMS3D"]
    for c, v in PAPER_SAT_MINUS_AMS3D.items():
        assert sa[c] == v, (c, sa[c], v)


def main():
    extra = json.load(open(results_path("extra_analyses.json")))
    largest = json.load(open(results_path("largest_plot_check.json")))
    per_plot = extra["per_plot"]
    keys = list(per_plot)
    site_of = {k: per_plot[k]["site"] for k in keys}
    assert len(keys) == 22 and sum(per_plot[k]["trees"] for k in keys) == 1437
    assert [site_of[k] for k in keys].count("Chamrousse") == 7

    avg = plot_average(per_plot, keys, site_of)
    full = pooled_block(per_plot, keys)
    check(extra, per_plot, keys, site_of, avg, full)
    loo = {k: pooled_block(per_plot, [j for j in keys if j != k]) for k in keys}
    ref = largest["without_largest"]  # the removal of Premol, as already published
    assert loo[LEFT_OUT]["pooled"] == ref["pooled"]
    for m in OTHERS:
        got = loo[LEFT_OUT]["sat_minus"][m]
        assert all(got[c] == v for c, v in ref["sat_minus"][m].items()), m

    avg["pooled_order"] = {g: pooled_order(per_plot, [k for k in keys
                                                      if g == BOTH or site_of[k] == g])
                           for g in avg["order"]}
    avg["same_order_as_pooled"] = {g: {c: avg["order"][g][c] == avg["pooled_order"][g][c]
                                       for c in ("recall", "f1")} for g in avg["order"]}
    out = {"settings": dict(tolerance=3.5, bootstrap=NB, seed=SEED, stratified_by_site=True,
                            equivalence_margin=MARGIN, source="extra_analyses.json per_plot",
                            per_site_intervals="plots of that site resampled",
                            excess="approximate, chance recall stored to three decimals"),
           "plot_average": avg,
           "leave_one_plot_out": {"all_plots": full, "summary": summarize(full, loo),
                                  "without": loo}}
    path = os.path.join(ROOT, "plot_weighting_check.json")
    json.dump(out, open(path, "w"), indent=1)

    print("Plot-averaged recall / precision / F1")
    for g, gm in avg["metrics"].items():
        print(f"  {g}")
        for m, v in gm.items():
            print(f"    {m:11} {v['recall']:.3f} {v['precision']:.3f} {v['f1']:.3f}")
        o = avg["order"][g]
        print(f"    order by recall {o['recall']}, by F1 {o['f1']}")
    print("Plot-averaged SAT minus other (95 % and 90 % intervals)")
    for g, gm in avg["sat_minus"].items():
        for m, v in gm.items():
            print(f"  {g:11} {m:11} R {v['recall']:+.3f} {v['recall_ci']} {v['recall_ci90']}"
                  f"  F1 {v['f1']:+.3f} {v['f1_ci']} {v['f1_ci90']}")
    print("Plots where SAT has a higher / equal / lower F1")
    for g, gm in avg["f1_by_plot"].items():
        print(f"  {g:11} " + "  ".join(f"{m} {v['sat_wins']}/{v['sat_ties']}/{v['sat_loses']}"
                                       for m, v in gm.items()))
    s = out["leave_one_plot_out"]["summary"]
    print("Leave one plot out, ranges over the 22 removals")
    for m, v in s["pooled"].items():
        print(f"  {m:11} " + "  ".join(f"{c} {v[c]['min']:.3f}-{v[c]['max']:.3f}"
                                       for c in METRICS))
    for c in ("recall", "f1"):
        print(f"  order by {c} changes in {s[f'order_{c}_changed']['removals']} removals: "
              f"{s[f'order_{c}_changed']['without']}")
    for m, v in s["sat_minus"].items():
        print(f"  SAT-{m:10} R {v['recall']['min']:+.3f} to {v['recall']['max']:+.3f}, "
              f"95 % CI excludes 0 in {v['recall_ci_excludes_zero']}/22;  "
              f"F1 {v['f1']['min']:+.3f} to {v['f1']['max']:+.3f}, 95 % CI excludes 0 in "
              f"{v['f1_ci_excludes_zero']}/22, 90 % in {v['f1_ci90_excludes_zero']}/22, "
              f"90 % within +-{MARGIN} in {v['f1_ci90_within_margin']}/22")
    print(f"written {path}")


if __name__ == "__main__":
    main()
