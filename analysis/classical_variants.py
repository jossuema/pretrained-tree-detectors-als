"""How the comparison changes with the way the classical methods choose their configuration.

1. The full grids are rescored with the protocol of this study (stem hull + 1.5 m, greedy
   one-to-one matching at 3.5 m): the 25 AMS3D configurations of each plot (from the saved
   outputs of the AMS3D port, not redistributed) and the 16 watershed configurations
   (watershed_sweep.py). The configuration each method used must reproduce
   main_evaluation.json; the script stops otherwise.
2. Per method: the range of F1 within each plot, how often the configuration used is also
   the best by this study's F1, and the best single configuration applied to all 22 plots
   (for AMS3D, the same position in its 5 x 5 grid, because its bandwidths come from the
   crown model of each plot).
3. Three ways of choosing on each plot: own (AMS3D: the configuration chosen by the protocol
   of its authors; watershed: the one watershed_sweep.py chose, the best of its grid by this
   study's F1 with ties kept in sweep order), oracle (the best of
   the grid by this study's F1) and validated (the grid position with the best pooled F1 on
   the 21 other plots of both sites, or on the other plots of the same site). For each,
   recall and F1 per site and pooled, and SegmentAnyTree minus the method on the same plot
   resamples (2000, seed 0, percentile 2.5 and 97.5; pooled resamples are stratified by
   site, 7 Chamrousse and 15 Pellizzano plots each, as in extra_analyses.py). Ties in F1
   go to the later position of the grid (review_checks.py uses the same rule); one plot,
   Chamrousse 3, has such a tie in the same-site validation, and the other choice would
   give F1 0.722 instead of 0.721 pooled.
4. Inventory threshold: Chamrousse records trees from 7.5 cm of diameter and Pellizzano from
   0.5 cm. Recall is recomputed counting only trees of 7.5 cm or more, with the same
   matching (thin trees stay in the reference when matching; only who is counted changes).

Needs the private data (inventories, point clouds, AMS3D outputs), like review_checks.py.
Usage: python3 analysis/classical_variants.py
Output: classical_variants.json (next to TREELEARN_ROOT; a copy is in results/)
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
import evaluation_core as ec  # noqa: E402
from evaluation_core import results_path  # noqa: E402
from main_evaluation import MET, count, greedy_pairs, metrics  # noqa: E402
from watershed_sweep import HMIN, MINDIST  # noqa: E402

D = 3.5
NB = 2000
EPS = 1e-9            # equal F1 values come from integer ratios and differ by one ulp at most
DATA_ROOT = ec.ROOT
SITES = {name: [f"{s}/{p}" for p in plots] for s, name, plots in ec.SITES}
SITES["Both"] = SITES["Chamrousse"] + SITES["Pellizzano"]
KEYS = SITES["Both"]


def load(name):
    return json.load(open(results_path(name)))


def score(ref, reg, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    inside = reg.contains_points(np.c_[x, y]) if len(x) else np.zeros(0, bool)
    return len(greedy_pairs(x[inside], y[inside], ref["x"], ref["y"], D)), int(inside.sum()), len(ref["x"])


def pool(rows):
    tp, nd, nr = (sum(r[c] for r in rows) for c in ("TP", "ND", "NR"))
    r, p, f = metrics(tp, nr, nd)
    return dict(TP=tp, ND=nd, NR=nr, recall=r, precision=p, f1=f)


def rnd(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def rescore_grids():
    G = load("ams3d_grid.json")["per_plot"]
    W = load("watershed_sweep.json")
    used_ws = {f"{s}/{p}": (float(W[n]["configs"][p]["hmin"]), float(W[n]["configs"][p]["mindist"]))
               for s, n, plots in ec.SITES for p in plots}
    used_ams = {}
    for s, f in (("cham", "e1_best_per_plot_cham.csv"), ("pell", "e1_best_per_plot_pel.csv")):
        for r in csv.DictReader(open(os.path.join(ec.AMS, f))):
            m1, m2 = (int(v) for v in r["cfg"].split("_m1_")[1].split("_m2_"))
            used_ams[f"{s}/{r['plot']}"] = (m1, m2)
    res = {"AMS3D": {}, "WS": {}}
    for k in KEYS:
        s, p = k.split("/")
        ref = ec.reference(s, p)
        reg = ec.region(ref, ec.BUF)
        grid = [tuple(c) for c in G[k]["grid"]]
        assert len(grid) == 25 and (G[k]["m1"], G[k]["m2"]) == used_ams[k]
        rows = []
        for m1, m2 in grid:
            f = os.path.join(ec.AMS, f"e1_dets_{p}_AMS3DE_las_{p}_m1_{m1}_m2_{m2}.csv")
            xy = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(open(f))]
            tp, nd, nr = score(ref, reg, [a for a, _ in xy], [b for _, b in xy])
            rows.append(dict(m1=m1, m2=m2, TP=tp, ND=nd, NR=nr, f1=metrics(tp, nr, nd)[2]))
        res["AMS3D"][k] = dict(configs=rows, used=used_ams[k])
        rows = []
        for h in HMIN:
            for md in MINDIST:
                d = ec.det_watershed(ref, hmin=h, mindist=md)
                tp, nd, nr = score(ref, reg, d["x"], d["y"])
                rows.append(dict(hmin=h, mindist=md, TP=tp, ND=nd, NR=nr, f1=metrics(tp, nr, nd)[2]))
        res["WS"][k] = dict(configs=rows, used=used_ws[k])
        print(f"  {k:12} done", flush=True)
    return res


def used_row(met, e):
    key = (lambda c: (c["m1"], c["m2"])) if met == "AMS3D" else (lambda c: (c["hmin"], c["mindist"]))
    return next(c for c in e["configs"] if key(c) == tuple(e["used"]))


def check(res):
    B = load("main_evaluation.json")
    for met in ("AMS3D", "WS"):
        for n, ks in SITES.items():
            a = pool([used_row(met, res[met][k]) for k in ks])
            o = B["main"][n][met]
            assert (a["TP"], a["ND"], a["NR"]) == (o["TP"], o["ND"], o["NR"]), (met, n)
    print("check passed: the configurations used reproduce main_evaluation.json")


def grid_summary(met, R):
    ranges, same = [], 0
    for e in R.values():
        f = np.array([c["f1"] for c in e["configs"]])
        ranges.append(f.max() - f.min())
        same += abs(used_row(met, e)["f1"] - f.max()) < EPS
    fixed = {}
    if met == "WS":
        for i in range(len(HMIN) * len(MINDIST)):
            c = R[KEYS[0]]["configs"][i]
            fixed[f"hmin={c['hmin']} mindist={c['mindist']}"] = pool([R[k]["configs"][i] for k in KEYS])
    else:
        for i in range(5):
            for j in range(5):
                rows = []
                for k in KEYS:
                    cs = R[k]["configs"]
                    m1s, m2s = sorted({c["m1"] for c in cs}), sorted({c["m2"] for c in cs})
                    rows.append(next(c for c in cs if c["m1"] == m1s[i] and c["m2"] == m2s[j]))
                fixed[f"grid position m1 {i + 1}/5, m2 {j + 1}/5"] = pool(rows)
    best = max(fixed, key=lambda n: fixed[n]["f1"])
    r = np.array(ranges)
    return dict(f1_range_within_plot=dict(median=round(float(np.median(r)), 3), min=round(float(r.min()), 3),
                                          max=round(float(r.max()), 3)),
                used_is_best_by_this_f1=same, plots=len(R),
                best_fixed_configuration=dict(name=best, **rnd(fixed[best])))


def variants(met, R):
    own, oracle, valid = {}, {}, {}
    for k in KEYS:
        cs = R[k]["configs"]
        own[k] = used_row(met, R[k])
        oracle[k] = cs[max(range(len(cs)), key=lambda i: (cs[i]["f1"], i))]     # ties: later grid position
    n = len(R[KEYS[0]]["configs"])
    same = {}
    for k in KEYS:
        for name, pool_ in (("both", [o for o in KEYS if o != k]),
                            ("same", [o for o in KEYS if o != k and o[:4] == k[:4]])):
            best = max(range(n), key=lambda i: (metrics(*(sum(R[o]["configs"][i][c] for o in pool_)
                                                            for c in ("TP", "NR", "ND")))[2], i))
            (valid if name == "both" else same)[k] = R[k]["configs"][best]
    return {"own": own, "oracle": oracle, "validated": valid, "validated_same_site": same}


def difference(a, b, ks, seed=0):
    """a minus b on the same resamples; with both sites, each resample keeps 7 Chamrousse
    and 15 Pellizzano plots (as extra_analyses.py); with one site it is plain resampling."""
    rng = np.random.default_rng(seed)
    groups = [[k for k in ks if k.startswith(s)] for s in ("cham", "pell")]
    groups = [g for g in groups if g]
    vr, vf = [], []
    for _ in range(NB):
        kk = [g[j] for g in groups for j in rng.integers(0, len(g), len(g))]
        ra, _, fa = metrics(*(sum(a[k][c] for k in kk) for c in ("TP", "NR", "ND")))
        rb, _, fb = metrics(*(sum(b[k][c] for k in kk) for c in ("TP", "NR", "ND")))
        vr.append(ra - rb); vf.append(fa - fb)
    A, Bb = pool([a[k] for k in ks]), pool([b[k] for k in ks])
    q = lambda v, lo=2.5, hi=97.5: [round(float(np.percentile(v, lo)), 4), round(float(np.percentile(v, hi)), 4)]
    return dict(recall=round(A["recall"] - Bb["recall"], 3), recall_ci=q(vr),
                f1=round(A["f1"] - Bb["f1"], 3), f1_ci=q(vf), recall_ci90=q(vr, 5, 95), f1_ci90=q(vf, 5, 95))


def dbh_threshold(data, minimum=7.5):
    paths = {"cham": os.path.join(ec.BASE, "IRSTEA_dataset/inventory_csv/Chamrousse.csv"),
             "pell": os.path.join(ec.BASE, "trento_dataset/csv/Pellizzano.csv")}
    rows = {s: list(csv.DictReader(open(r))) for s, r in paths.items()}
    per = {m: {} for m in MET}
    for k in KEYS:
        s, p = k.split("/")
        ref = ec.reference(s, p)
        reg = ec.region(ref, ec.BUF)
        dbh = []
        for r in rows[s]:                       # the same filter as reference()
            if r["plotid"] != p:
                continue
            try:
                float(r["x"]); float(r["y"]); float(r["height"]); float(r["area"])
            except ValueError:
                continue
            dbh.append(float(r["DBH"]) if r.get("DBH") not in (None, "") else np.nan)
        thick = np.array(dbh) >= minimum
        assert len(thick) == len(ref["x"]), k
        for m in MET:
            d = data["detections"][k][m]
            x, y = np.asarray(d["x"], float), np.asarray(d["y"], float)
            inside = reg.contains_points(np.c_[x, y]) if len(x) else np.zeros(0, bool)
            hit = np.zeros(len(ref["x"]), bool)
            for _, j in greedy_pairs(x[inside], y[inside], ref["x"], ref["y"], D):
                hit[j] = True
            per[m][k] = dict(TP=int(hit.sum()), NR=len(hit), TPt=int(hit[thick].sum()), NRt=int(thick.sum()))
    out = {}
    for n, ks in SITES.items():
        out[n] = {m: dict(recall=round(sum(per[m][k]["TP"] for k in ks) / sum(per[m][k]["NR"] for k in ks), 3),
                          NR=sum(per[m][k]["NR"] for k in ks),
                          recall_thick=round(sum(per[m][k]["TPt"] for k in ks) / sum(per[m][k]["NRt"] for k in ks), 3),
                          NR_thick=sum(per[m][k]["NRt"] for k in ks)) for m in MET}
    return out


def main():
    data = json.load(open(os.path.join(DATA_ROOT, "all_detections.json")))
    print("rescoring the classical grids (a few minutes)...")
    res = rescore_grids()
    check(res)
    sat = {k: b for k, b in zip(KEYS, count(data, KEYS, "SAT", D))}
    out = {"settings": dict(tolerance=D, bootstrap=NB, seed=0, stratified_by_site=True)}
    for met in ("AMS3D", "WS"):
        out[met] = {"grid": grid_summary(met, res[met])}
        for name, tab in variants(met, res[met]).items():
            out[met][name] = {n: dict(**rnd(pool([tab[k] for k in ks])), sat_minus=difference(sat, tab, ks))
                              for n, ks in SITES.items()}
    out["dbh_7_5"] = dbh_threshold(data)
    path = os.path.join(DATA_ROOT, "classical_variants.json")
    json.dump(out, open(path, "w"), indent=1, default=lambda v: v.item())   # numpy scalars
    for met in ("AMS3D", "WS"):
        g = out[met]["grid"]
        print(f"\n{met}: F1 range within plot {g['f1_range_within_plot']}; used = best in "
              f"{g['used_is_best_by_this_f1']} of {g['plots']}; best fixed {g['best_fixed_configuration']['name']} "
              f"F1 {g['best_fixed_configuration']['f1']:.3f}")
        for v in ("own", "oracle", "validated", "validated_same_site"):
            for n in SITES:
                a = out[met][v][n]; d = a["sat_minus"]
                print(f"  {v:9} {n:10} recall {a['recall']:.3f} F1 {a['f1']:.3f} | SAT minus: recall "
                      f"{d['recall']:+.3f} {d['recall_ci']}  F1 {d['f1']:+.3f} {d['f1_ci']}")
    for n, v in out["dbh_7_5"].items():
        print(f"  DBH >= 7.5 cm {n:10} " + "  ".join(f"{m} {v[m]['recall']:.3f}->{v[m]['recall_thick']:.3f}" for m in MET)
              + f"   (trees {v['SAT']['NR']} -> {v['SAT']['NR_thick']})")
    print("written", path)


if __name__ == "__main__":
    main()
