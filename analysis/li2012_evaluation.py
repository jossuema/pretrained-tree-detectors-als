"""Li et al. (2012) with lidR's defaults, scored with the protocol of the study.

A sixth detector that no author of the study designed and that is not tuned on the
evaluated plots (li2012.py). Its detections are scored exactly like the other five:
stem hull + 1.5 m, greedy one-to-one matching at 3.5 m (main_evaluation.count), chance
floor of a uniform detector with as many detections (extra_analyses.chance_plot, 200
replicates per plot, with Li et al. drawn after the five methods from the same random
stream, as if it were a sixth entry of MET), pooled metrics and resampled intervals
(extra_analyses.pooled and resamples, 2000 resamples, seed 0, stratified by site for the
two sites together: 7 Chamrousse and 15 Pellizzano plots in every resample).

Before anything new, the same code path must reproduce extra_analyses.json for the five
methods: per-plot counts and chance floor, pooled values and intervals, and the paired
difference SegmentAnyTree minus AMS3D in F1 (0.023, 90 % interval 0.004 to 0.038, as in
largest_plot_check.json). The script stops otherwise.

Reported for Li et al.: pooled recall, precision, F1, chance and excess per site and for
both sites, recall by visibility stratum (main_evaluation.py strata) with its chance
floor, SegmentAnyTree minus Li et al. (and each other method minus Li et al.) with 95 %
and 90 % intervals, and its place among the six methods. The local maximum window is a circle of radius R/2,
as in lidR's code (li2012.py). If li2012_output_lm_radius/ exists (li2012.py --lm-radius),
the same pooled numbers are given for the reading of the documentation, R as the radius of
the window, as a check.

Needs the private data and li2012_output/ (detection coordinates, never published).
Usage: python3 analysis/li2012_evaluation.py
Output: li2012_evaluation.json (next to TREELEARN_ROOT; a copy is in results/)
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
from evaluation_core import SITES, region, results_path  # noqa: E402
from extra_analyses import D, NB, NSIM, SEED, chance_plot, pooled, q, resamples  # noqa: E402
from li2012 import DT1, DT2, HMIN, R, SPEED_UP, ZU, out_path, real_crop_check, self_test  # noqa: E402
from main_evaluation import MET, STRATA, count, metrics, ref_of  # noqa: E402

LI = "Li2012"
CHECK = "Li2012_lm_radius"
DEGENERATE = 0.2      # pooled recall under which the result is flagged as degenerate (no tuned variant is run here)


def q90(v):
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]


def load_li(data, keys, lm_diameter=True):
    seg = {}
    for k in keys:
        path = out_path(k, lm_diameter)
        if not os.path.exists(path):
            return None
        r = json.load(open(path))
        data["detections"][k][LI if lm_diameter else CHECK] = r["detections"]
        seg[k] = {c: r[c] for c in ("points", "points_above_hmin", "noise_points_above_hmin",
                                    "segments", "kept", "unsegmented", "cpu_seconds")}
    return seg


def plot_rows(data, keys, m, rng):
    """extra_analyses.py, part 1, for one method."""
    rows = []
    for k, b in zip(keys, count(data, keys, m, D)):
        ref = ref_of(k)
        ch = chance_plot(b["ND"], region(ref), ref, D, rng)
        st = {s: dict(n=int((ref["stratum"] == s).sum()),
                      TP=sum(1 for j in b["ok"] if ref["stratum"][j] == s),
                      TPc=ch[s]) for s in STRATA}
        rows.append(dict(TP=b["TP"], ND=b["ND"], NR=b["NR"], TPc=ch["TP"], strata=st))
    return rows


def pooled_with_ci(rw, sub, site_of, strat):
    """extra_analyses.py, part 2."""
    r, p, f, x = pooled(rw, range(len(rw)))
    boots = {"recall": [], "precision": [], "f1": [], "excess": []}
    for s in resamples(site_of, sub, strat, np.random.default_rng(SEED)):
        for c, val in zip(boots, pooled(rw, s)):
            boots[c].append(val)
    return dict(recall=round(r, 3), precision=round(p, 3), f1=round(f, 3), excess=round(x, 3),
                chance=round(r - x, 3), **{c + "_ci": q(v) for c, v in boots.items()},
                **{c + "_ci90": q90(v) for c, v in boots.items()}, stratified=strat)


def difference(a_rows, b_rows, sub, site_of, strat):
    """extra_analyses.py, part 4: a minus b on the same resamples."""
    ra, _, fa, xa = pooled(a_rows, range(len(sub)))
    rb, _, fb, xb = pooled(b_rows, range(len(sub)))
    d = {"recall": [], "f1": [], "excess": []}
    for s in resamples(site_of, sub, strat, np.random.default_rng(SEED)):
        a, b = pooled(a_rows, s), pooled(b_rows, s)
        d["recall"].append(a[0] - b[0]); d["f1"].append(a[2] - b[2]); d["excess"].append(a[3] - b[3])
    return dict(recall=round(ra - rb, 3), f1=round(fa - fb, 3), excess=round(xa - xb, 3),
                **{c + "_ci": q(v) for c, v in d.items()}, **{c + "_ci90": q90(v) for c, v in d.items()},
                stratified=strat)


def check(rows, keys, groups, site_of, extra):
    """The five methods through this code path must give extra_analyses.json back."""
    for m in MET:
        for i, k in enumerate(keys):
            w, pub = rows[m][i], extra["per_plot"][k][m]
            rr, pp, ff = metrics(w["TP"], w["NR"], w["ND"])
            got = dict(recall=round(rr, 3), precision=round(pp, 3), f1=round(ff, 3),
                       detections=w["ND"], chance_recall=round(w["TPc"] / w["NR"], 3))
            assert got == pub, (m, k, got, pub)
        for gname, idx in groups:
            sub = [keys[i] for i in idx]
            got = pooled_with_ci([rows[m][i] for i in idx], sub, site_of, gname == "Both sites")
            pub = extra["pooled"][gname][m]
            assert all(got[c] == pub[c] for c in pub), (m, gname, got, pub)
    both = dict(groups)["Both sites"]
    sat = [rows["SAT"][i] for i in both]
    for m in MET[1:]:
        got = difference(sat, [rows[m][i] for i in both], keys, site_of, True)
        pub = extra["sat_minus"]["Both sites"][m]
        assert all(got[c] == pub[c] for c in ("recall", "f1", "excess")), m
        assert all(got[c + "_ci"] == pub["stratified"][c + "_ci"] for c in ("recall", "f1", "excess")), m
    ams = difference(sat, [rows["AMS3D"][i] for i in both], keys, site_of, True)
    g = extra["pooled"]["Both sites"]
    assert (g["SAT"]["recall"], g["AMS3D"]["recall"]) == (0.676, 0.643)
    assert ams["f1"] == 0.023 and ams["f1_ci90"] == [0.004, 0.038], ams
    return dict(per_plot_counts_and_chance=True, pooled_values_and_intervals=True,
                sat_minus_intervals=True, sat_recall=g["SAT"]["recall"],
                ams3d_recall=g["AMS3D"]["recall"], sat_minus_ams3d_f1=ams["f1"],
                sat_minus_ams3d_f1_ci90=ams["f1_ci90"])


def ranking(pool, methods, li=LI):
    out = {}
    for c in ("f1", "recall", "precision", "excess"):
        order = sorted(methods, key=lambda m: -pool[m][c])
        out["by_" + c] = [f"{m} {pool[m][c]:.3f}" for m in order]
        out[li + "_place_by_" + c] = order.index(li) + 1
    return out


def main():
    data = json.load(open(os.path.join(ROOT, "all_detections.json")))
    extra = json.load(open(results_path("extra_analyses.json")))
    keys = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    site_of = {f"{s}/{p}": n for s, n, ps in SITES for p in ps}
    seg = load_li(data, keys)
    assert seg is not None, "run analysis/li2012.py first"
    seg_check = load_li(data, keys, lm_diameter=False)
    methods = MET + (LI,)

    rng = np.random.default_rng(SEED)        # one stream, the five methods first, as extra_analyses.py
    rows = {}
    for m in methods + ((CHECK,) if seg_check else ()):
        rows[m] = plot_rows(data, keys, m, rng)
        print(f"chance done for {m}", flush=True)

    groups = [(n, [i for i, k in enumerate(keys) if site_of[k] == n]) for _, n, _ in SITES]
    groups.append(("Both sites", list(range(len(keys)))))
    out = {"settings": dict(
        algorithm="Li et al. (2012) region growing as in lidR li2012(), ported to Python (li2012.py)",
        parameters=dict(dt1=DT1, dt2=DT2, R=R, Zu=ZU, hmin=HMIN, speed_up=SPEED_UP,
                        local_maximum_window="circle of radius R/2, as in lidR's code"),
        input="the height-normalised clouds the networks received, every point",
        instance_rule="segments of 10 points or more, detection at the highest point",
        tolerance=D, bootstrap=NB, chance_replicates=NSIM, seed=SEED,
        chance_stream="drawn after the five methods of extra_analyses.py, same generator",
        stratified_by_site="for Both sites")}
    out["checks"] = check(rows, keys, groups, site_of, extra)
    print("check passed: the five methods reproduce extra_analyses.json", flush=True)

    tot = {c: sum(v[c] for v in seg.values()) for c in ("points", "segments", "kept", "unsegmented")}
    out["segmentation"] = dict(per_plot=seg, total=dict(
        **tot, cpu_seconds=round(sum(v["cpu_seconds"] for v in seg.values()), 1),
        noise_points_above_hmin=sum(v["noise_points_above_hmin"] for v in seg.values())))

    out["per_plot"] = {}
    for i, k in enumerate(keys):
        w = rows[LI][i]
        rr, pp, ff = metrics(w["TP"], w["NR"], w["ND"])
        out["per_plot"][k] = dict(site=site_of[k], trees=w["NR"], detections=w["ND"],
                                  recall=round(rr, 3), precision=round(pp, 3), f1=round(ff, 3),
                                  chance_recall=round(w["TPc"] / w["NR"], 3))

    out["pooled"], out["ranking"], out["sat_minus_li"], out["minus_li"], out["strata"] = {}, {}, {}, {}, {}
    for gname, idx in groups:
        sub = [keys[i] for i in idx]
        strat = gname == "Both sites"
        pool = {m: pooled_with_ci([rows[m][i] for i in idx], sub, site_of, strat) for m in methods}
        out["pooled"][gname] = {LI: pool[LI],
                                "five_methods": {m: {c: pool[m][c] for c in
                                                     ("recall", "precision", "f1", "excess", "chance")}
                                                 for m in MET}}
        out["ranking"][gname] = ranking(pool, methods)
        li_rows = [rows[LI][i] for i in idx]
        out["minus_li"][gname] = {}
        for m in MET:
            res = {"unstratified": difference([rows[m][i] for i in idx], li_rows, sub, site_of, False)}
            if strat:
                res["stratified"] = difference([rows[m][i] for i in idx], li_rows, sub, site_of, True)
            out["minus_li"][gname][m] = res
        out["sat_minus_li"][gname] = out["minus_li"][gname]["SAT"]
        out["strata"][gname] = {}
        for s in STRATA:
            n = sum(rows[LI][i]["strata"][s]["n"] for i in idx)
            e = {"n": n}
            for m in methods:
                tp = sum(rows[m][i]["strata"][s]["TP"] for i in idx)
                tc = sum(rows[m][i]["strata"][s]["TPc"] for i in idx)
                e[m] = dict(recall=round(tp / n, 3), chance=round(tc / n, 3), excess=round((tp - tc) / n, 3))
            out["strata"][gname][s] = e

    both = out["pooled"]["Both sites"][LI]
    out["degenerate"] = dict(threshold_recall=DEGENERATE, pooled_recall=both["recall"],
                             degenerate=both["recall"] < DEGENERATE,
                             variant_tuned_on_other_site="not run" if both["recall"] >= DEGENERATE
                             else "needed")

    if seg_check:
        out["check_lm_window_as_radius"] = {"note": (
            "lidR's documentation calls R a search radius, but its code halves it "
            "(filter_local_maxima, hws = ws/2). This check reads R as the radius of the "
            "local maximum window (2 m). Same scoring.")}
        for gname, idx in groups:
            sub = [keys[i] for i in idx]
            strat = gname == "Both sites"
            c_rows = [rows[CHECK][i] for i in idx]
            pc = pooled_with_ci(c_rows, sub, site_of, strat)
            five = out["pooled"][gname]["five_methods"]
            out["check_lm_window_as_radius"][gname] = dict(
                pooled={k: v for k, v in pc.items() if not k.endswith("_ci90")},
                sat_minus=difference([rows["SAT"][i] for i in idx], c_rows, sub, site_of, strat),
                ws_minus=difference([rows["WS"][i] for i in idx], c_rows, sub, site_of, strat),
                detections=sum(r["ND"] for r in c_rows),
                ranking=ranking({**five, CHECK: pc}, MET + (CHECK,), CHECK))

    print("synthetic and real-crop tests of li2012.py...", flush=True)
    out["tests"] = dict(
        synthetic=self_test(verbose=False), real_crops=real_crop_check(verbose=False),
        description=("Synthetic scenes: three cone-shaped crowns 7 to 8 m apart, and two crowns "
                     "whose edges touch, sampled at 30 points/m2 with 5 cm noise over flat ground, "
                     "on a 1 cm grid. Each crown must end whole in its own segment (share and purity "
                     ">= 0.95) and its detection within 0.5 m of the top. The fast li2012() must also "
                     "give the same labels as li2012_reference(), a point by point port of the loop, "
                     "on a random canopy of 12 overlapping cones on a 5 cm grid (many exact ties), "
                     "with the defaults, speed_up = 3 m, R read as a radius and R = 0, and on "
                     "squares cut from four real plots."))

    path = os.path.join(ROOT, "li2012_evaluation.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)

    for gname, _ in groups:
        v = out["pooled"][gname][LI]
        d = out["sat_minus_li"][gname]["stratified" if gname == "Both sites" else "unstratified"]
        print(f"{gname:11} Li2012 R {v['recall']:.3f} {v['recall_ci']}  P {v['precision']:.3f}  "
              f"F1 {v['f1']:.3f} {v['f1_ci']}  chance {v['chance']:.3f}  excess {v['excess']:.3f} "
              f"{v['excess_ci']}")
        print(f"{'':11} SAT-Li  R {d['recall']:+.3f} {d['recall_ci']} {d['recall_ci90']}  "
              f"F1 {d['f1']:+.3f} {d['f1_ci']} {d['f1_ci90']}  X {d['excess']:+.3f} {d['excess_ci']}")
        print(f"{'':11} ranking by F1: {out['ranking'][gname]['by_f1']}")
        print(f"{'':11} ranking by excess: {out['ranking'][gname]['by_excess']}")
    for s, e in out["strata"]["Both sites"].items():
        print(f"  {s:12} n {e['n']:4}  " + "  ".join(f"{m} {e[m]['recall']:.3f}" for m in methods)
              + f"  | Li chance {e[LI]['chance']:.3f} excess {e[LI]['excess']:+.3f}")
    if seg_check:
        for gname, _ in groups:
            c = out["check_lm_window_as_radius"][gname]
            print(f"  R as radius, {gname}: {c['pooled']['recall']:.3f}/{c['pooled']['precision']:.3f}/"
                  f"{c['pooled']['f1']:.3f}, SAT minus F1 {c['sat_minus']['f1']:+.3f} {c['sat_minus']['f1_ci']}, "
                  f"WS minus F1 {c['ws_minus']['f1']:+.3f} {c['ws_minus']['f1_ci']}, "
                  f"place by F1 {c['ranking'][CHECK + '_place_by_f1']}")
    print(f"written {path}")


if __name__ == "__main__":
    main()
