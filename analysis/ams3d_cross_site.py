"""AMS3D with its bandwidths taken from the inventory of the other site.

Every AMS3D result of the study uses field data of the evaluated plot: its 5 x 5 grid of
bandwidths (m1 = crown radius / height, m2 = crown depth / height) is centred on ratios
fitted to the inventory of that plot, and one of the 25 configurations is then chosen on
that plot. Here each plot gets a single configuration whose ratios come from the inventory
of the OTHER site, so no field data of the evaluated plot sets the bandwidths, and no field
data of its site sets m1 (whether m2 in Chamrousse is free of Chamrousse data is not known):
  Chamrousse plots: m1 = slope through the origin of crown radius on height over the 543
                    Pellizzano trees pooled; m2 = 0.823, the centre of the m2 grid that the
                    15 Pellizzano plots share (that inventory has no crown depth, and where
                    that grid came from is not in the original scripts);
  Pellizzano plots: m1 and m2 = the same slopes (crown radius and crown depth on height)
                    over the 894 Chamrousse trees pooled.
The mean shift was run with the AMS3D port (ams_port/run_cross_site.py, not redistributed,
like the rest of the AMS3D code), with the same cloud, post-processing and clipping to the
inventoried crowns as the study; its detections are read from ams_port/out/cross_site/
under TREELEARN_DATA.

1. The rule behind the original grids is checked on the inventories: the slope through the
   origin and the bounds of its 95 % and 99.9 % t intervals (n - 1 degrees of freedom)
   rebuild the grids of ams3d_grid.json exactly in 11 of the 22 plots, and their centre
   within 0.006 in all plots but Pellizzano p10 (8 trees). The cross-site values are
   recomputed with the same rule and must equal those in the names of the detection files.
2. The study's own AMS3D detections, read the same way from ams_port/out, must give the
   AMS3D counts of all_detections.json (recall 0.643); with SegmentAnyTree they must
   reproduce the pooled values, chance floor and SAT-minus-AMS3D intervals of
   extra_analyses.json (the chance floor replays its random stream: SAT, then AMS3D).
3. The cross-site variant is scored with the protocol of the study (stem hull + 1.5 m,
   greedy one-to-one matching at 3.5 m): recall, precision, F1, chance floor (a uniform
   detector with as many detections, 200 replicates, its own generator with seed 0) and
   excess, pooled per site and over both sites, with plot resampling (2000, seed 0,
   stratified by site for both sites); paired differences SegmentAnyTree minus this variant
   and own AMS3D minus this variant, with 95 % and 90 % intervals; and the AMS3D variants of
   classical_variants.json next to it.

Needs the private data (inventories, point clouds, AMS3D outputs), like classical_variants.py.
Usage: python3 analysis/ams3d_cross_site.py
Output: ams3d_cross_site.json (next to TREELEARN_ROOT; a copy is in results/)
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
import evaluation_core as ec  # noqa: E402
from evaluation_core import SITES, region, results_path  # noqa: E402
from extra_analyses import D, NB, NSIM, SEED, chance_plot, pooled, q, resamples  # noqa: E402
from main_evaluation import count, metrics, ref_of  # noqa: E402

ROOT = ec.ROOT
CROSS = os.path.join(ec.AMS, "cross_site")
PELL_M2_CENTRE = 0.823
INVENTORY = {"cham": os.path.join(ec.BASE, "IRSTEA_dataset/inventory_csv/Chamrousse.csv"),
             "pell": os.path.join(ec.BASE, "trento_dataset/csv/Pellizzano.csv")}
EXACT = ("cham/2", "cham/3", "cham/3b", "cham/4", "pell/p4", "pell/p5", "pell/p6", "pell/p9",
         "pell/p11", "pell/p12", "pell/p14")
OWN, CROSS_M = "AMS3D", "AMS3D_cross"
NAME = {"SAT": "SegmentAnyTree", OWN: "AMS3D own (grid of the plot, chosen on the plot)",
        CROSS_M: "AMS3D cross-site (one configuration from the other site)"}


# ----------------------------------------------------------------- 1. bandwidths
def allometry(site, plot=None):
    """Height, crown radius and crown depth (Chamrousse only) of the inventoried trees."""
    h, r, d = [], [], []
    for row in csv.DictReader(open(INVENTORY[site])):
        if plot is not None and row["plotid"] != plot:
            continue
        try:
            hh, rr = float(row["height"]), float(row["radius"])
            dd = float(row["depth"]) if site == "cham" else np.nan
        except (KeyError, ValueError):
            continue
        if hh > 0 and np.isfinite(rr) and (site == "pell" or np.isfinite(dd)):
            h.append(hh); r.append(rr); d.append(dd)
    return np.array(h), np.array(r), np.array(d)


def ratio_grid(h, y):
    """Slope of y = b h through the origin and the five grid values in thousandths: the slope
    and the bounds of its 95 % and 99.9 % t intervals."""
    b = float(h @ y / (h @ h))
    res = y - b * h
    n = len(h)
    se = float(np.sqrt(res @ res / (n - 1) / (h @ h)))
    t1, t2 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.9995, n - 1)
    return b, [int(round(1000 * v)) for v in (b - t2 * se, b - t1 * se, b, b + t1 * se, b + t2 * se)]


def check_grids(keys):
    """Rebuild each plot's published grid from its inventory."""
    G = json.load(open(results_path("ams3d_grid.json")))["per_plot"]
    out = {}
    for k in keys:
        s, p = k.split("/")
        h, r, d = allometry(s, p)
        m1s = sorted({c[0] for c in G[k]["grid"]})
        m2s = sorted({c[1] for c in G[k]["grid"]})
        diff = {"m1": max(abs(a - b) for a, b in zip(ratio_grid(h, r)[1], m1s))}
        centre = {"m1": abs(ratio_grid(h, r)[1][2] - m1s[2])}
        if s == "cham":
            diff["m2"] = max(abs(a - b) for a, b in zip(ratio_grid(h, d)[1], m2s))
            centre["m2"] = abs(ratio_grid(h, d)[1][2] - m2s[2])
        else:
            assert m2s == [771, 793, 823, 853, 876], (k, m2s)    # the shared Pellizzano grid
        out[k] = dict(trees=len(h), grid_m1=m1s, grid_m2=m2s, max_diff=max(diff.values()),
                      centre_diff=max(centre.values()))
    exact = [k for k in keys if out[k]["max_diff"] == 0]
    assert tuple(exact) == EXACT, exact
    assert out["cham/Premol"]["max_diff"] <= 1
    assert all(v["centre_diff"] <= 6 for k, v in out.items() if k != "pell/p10")
    return out, exact


def cross_parameters():
    hc, rc, dc = allometry("cham")
    hp, rp, _ = allometry("pell")
    return {"cham": dict(m1=round(ratio_grid(hp, rp)[0], 3), m2=PELL_M2_CENTRE,
                         m1_source=f"Pellizzano inventory, {len(hp)} trees of 15 plots pooled",
                         m2_source="centre of the m2 grid shared by the 15 Pellizzano plots"),
            "pell": dict(m1=round(ratio_grid(hc, rc)[0], 3), m2=round(ratio_grid(hc, dc)[0], 3),
                         m1_source=f"Chamrousse inventory, {len(hc)} trees of 7 plots pooled",
                         m2_source=f"Chamrousse inventory, {len(hc)} trees of 7 plots pooled")}


# ----------------------------------------------------------------- 2. detections
def read_xy(path):
    x, y = [], []
    for r in csv.DictReader(open(path)):
        x.append(float(r["x"])); y.append(float(r["y"]))
    return dict(x=x, y=y)


def cross_detections(keys, prm):
    out, used = {}, {}
    for k in keys:
        s, p = k.split("/")
        f = glob.glob(os.path.join(CROSS, f"e1_dets_{p}_AMS3DE_las_{p}_m1_*_m2_*.csv"))
        assert len(f) == 1, (k, f)
        m1, m2 = (int(v) for v in re.search(r"_m1_(\d+)_m2_(\d+)\.csv$", f[0]).groups())
        assert (m1, m2) == (round(1000 * prm[s]["m1"]), round(1000 * prm[s]["m2"])), (k, m1, m2)
        out[k], used[k] = read_xy(f[0]), (m1, m2)
    return out, used


def own_detections(keys):
    """The configuration the study used on each plot, from the same kind of file."""
    cfg = {}
    for s, f in (("cham", "e1_best_per_plot_cham.csv"), ("pell", "e1_best_per_plot_pel.csv")):
        for r in csv.DictReader(open(os.path.join(ec.AMS, f))):
            cfg[f"{s}/{r['plot']}"] = r["cfg"]
    out, used = {}, {}
    for k in keys:
        p = k.split("/")[1]
        out[k] = read_xy(os.path.join(ec.AMS, f"e1_dets_{p}_{cfg[k]}.csv"))
        used[k] = tuple(int(v) for v in re.search(r"_m1_(\d+)_m2_(\d+)$", cfg[k]).groups())
    return out, used


def plot_rows(data, keys, methods, rng):
    """TP, ND, NR and expected chance matches per plot, in the order of extra_analyses.py."""
    rows = {}
    for m in methods:
        rows[m] = []
        for k, b in zip(keys, count(data, keys, m, D)):
            ref = ref_of(k)
            ch = chance_plot(b["ND"], region(ref), ref, D, rng)
            rows[m].append(dict(TP=b["TP"], ND=b["ND"], NR=b["NR"], TPc=ch["TP"]))
    return rows


# ----------------------------------------------------------------- 3. aggregation
def q90(v):
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]


def pooled_summary(rows, m, idx, sub, site_of, strat):
    """As section 2 of extra_analyses.py."""
    rw = [rows[m][i] for i in idx]
    r, p, f, x = pooled(rw, range(len(rw)))
    boots = {"recall": [], "precision": [], "f1": [], "excess": []}
    for s in resamples(site_of, sub, strat, np.random.default_rng(SEED)):
        for c, val in zip(boots, pooled(rw, s)):
            boots[c].append(val)
    return dict(recall=round(r, 3), precision=round(p, 3), f1=round(f, 3), excess=round(x, 3),
                chance=round(r - x, 3), **{c + "_ci": q(v) for c, v in boots.items()},
                stratified=strat)


def paired(rows, a, b, idx, sub, site_of, strat):
    """a minus b on the same plot resamples, as section 4 of extra_analyses.py, with 90 % too."""
    A, B = [rows[a][i] for i in idx], [rows[b][i] for i in idx]
    ra, _, fa, xa = pooled(A, range(len(idx)))
    rb, _, fb, xb = pooled(B, range(len(idx)))
    d = {"recall": [], "f1": [], "excess": []}
    for s in resamples(site_of, sub, strat, np.random.default_rng(SEED)):
        u, v = pooled(A, s), pooled(B, s)
        d["recall"].append(u[0] - v[0]); d["f1"].append(u[2] - v[2]); d["excess"].append(u[3] - v[3])
    out = dict(recall=round(ra - rb, 3), f1=round(fa - fb, 3), excess=round(xa - xb, 3), stratified=strat)
    for c, v in d.items():
        out[c + "_ci"] = q(v)
        out[c + "_ci90"] = q90(v)
    return out


def published_variants():
    cv = json.load(open(results_path("classical_variants.json")))["AMS3D"]
    out = {}
    for v in ("own", "oracle", "validated", "validated_same_site"):
        out[v] = {}
        for n, g in (("Chamrousse", "Chamrousse"), ("Pellizzano", "Pellizzano"), ("Both", "Both sites")):
            e = cv[v][n]
            d = e["sat_minus"]
            out[v][g] = dict(recall=round(e["recall"], 3), precision=round(e["precision"], 3),
                             f1=round(e["f1"], 3), TP=e["TP"], ND=e["ND"], NR=e["NR"],
                             sat_minus=dict(recall=d["recall"], recall_ci=d["recall_ci"],
                                            recall_ci90=d["recall_ci90"], f1=d["f1"],
                                            f1_ci=d["f1_ci"], f1_ci90=d["f1_ci90"]))
    return out


def main():
    keys = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    site_of = {f"{s}/{p}": n for s, n, ps in SITES for p in ps}
    groups = [(n, [i for i, k in enumerate(keys) if site_of[k] == n]) for _, n, _ in SITES]
    groups.append(("Both sites", list(range(len(keys)))))

    # 1. the rule of the grids, and the cross-site values
    grids, exact = check_grids(keys)
    prm = cross_parameters()
    assert (prm["cham"]["m1"], prm["pell"]["m1"], prm["pell"]["m2"]) == (0.101, 0.151, 0.757), prm
    print(f"grid rule rebuilds {len(exact)} of 22 published grids exactly; cross-site "
          f"(m1, m2): Chamrousse ({prm['cham']['m1']}, {prm['cham']['m2']}), "
          f"Pellizzano ({prm['pell']['m1']}, {prm['pell']['m2']})", flush=True)

    # 2. detections, and the check of the study's own AMS3D read from the same kind of file
    data = json.load(open(os.path.join(ROOT, "all_detections.json")))
    cross, cross_used = cross_detections(keys, prm)
    own, own_used = own_detections(keys)
    for k in keys:
        data["detections"][k][CROSS_M] = cross[k]
        data["detections"][k]["AMS3D_files"] = own[k]
    a = count(data, keys, OWN, D)
    b = count(data, keys, "AMS3D_files", D)
    assert all((u["TP"], u["ND"], u["NR"]) == (v["TP"], v["ND"], v["NR"]) for u, v in zip(a, b))
    tp, nd, nr = (sum(u[c] for u in b) for c in ("TP", "ND", "NR"))
    main_ev = json.load(open(results_path("main_evaluation.json")))["main"]["Both"]["AMS3D"]
    assert (tp, nd, nr) == (main_ev["TP"], main_ev["ND"], main_ev["NR"]) == (924, 1110, 1437)
    assert round(tp / nr, 3) == 0.643
    print("check passed: the stored own AMS3D detections give recall 0.643 (924 of 1437)", flush=True)

    print("chance floor (a minute or two)...", flush=True)
    rows = plot_rows(data, keys, ("SAT", OWN), np.random.default_rng(SEED))   # the stream of extra_analyses
    rows.update(plot_rows(data, keys, (CROSS_M,), np.random.default_rng(SEED)))

    extra = json.load(open(results_path("extra_analyses.json")))
    out = {"settings": dict(tolerance=D, bootstrap=NB, chance_replicates=NSIM, seed=SEED,
                            region="stem hull + 1.5 m", matching="greedy one to one, horizontal distance",
                            stratified_by_site="both sites only; within one site, plain plot resampling",
                            chance_generator="SAT and own AMS3D replay extra_analyses.py; the "
                                             "cross-site variant has its own generator, seed 0"),
           "parameters": {n: prm[s] for s, n, _ in SITES},
           "grid_rule": dict(rule="slope of a least-squares line through the origin (crown radius, "
                                  "or crown depth, on height) and the bounds of its 95 % and 99.9 % "
                                  "t intervals, n - 1 degrees of freedom, in thousandths",
                             rebuilt_exactly=exact,
                             centre_within_0_006=sum(v["centre_diff"] <= 6 for v in grids.values()),
                             not_rebuilt_note="the other plots differ by 1 to 8 thousandths (p10, "
                                              "8 trees, by up to 46): the inventory the grids were "
                                              "built from seems to differ slightly from the one on disk",
                             pellizzano_m2="the 15 Pellizzano plots share the m2 grid 0.771 to 0.876, "
                                           "centre 0.823; the Pellizzano inventory has no crown depth "
                                           "and the rule does not rebuild that grid from the "
                                           "Chamrousse inventory (pooled slope 0.757); its centre is "
                                           "close to the median depth/height ratio of the Chamrousse "
                                           "trees, 0.822, so it may come from Chamrousse, but this "
                                           "is not established"),
           "pooled": {}, "differences": {}}

    # the published numbers, through this code path
    for n, idx in groups:
        sub = [keys[i] for i in idx]
        strat = n == "Both sites"
        out["pooled"][n] = {m: pooled_summary(rows, m, idx, sub, site_of, strat) for m in ("SAT", OWN, CROSS_M)}
        for m in ("SAT", OWN):
            ref = extra["pooled"][n][m]
            assert all(out["pooled"][n][m][c] == ref[c] for c in ref), (n, m)
        out["differences"][n] = {
            "SAT minus AMS3D own": paired(rows, "SAT", OWN, idx, sub, site_of, strat),
            "SAT minus AMS3D cross-site": paired(rows, "SAT", CROSS_M, idx, sub, site_of, strat),
            "AMS3D own minus AMS3D cross-site": paired(rows, OWN, CROSS_M, idx, sub, site_of, strat)}
        ref = extra["sat_minus"][n]["AMS3D"]
        mine = out["differences"][n]["SAT minus AMS3D own"]
        assert all(mine[c] == ref[c] for c in ("recall", "f1", "excess")), n
        tagged = ref["stratified" if strat else "unstratified"]
        assert all(mine[c] == tagged[c] for c in tagged), n
    both = out["differences"]["Both sites"]["SAT minus AMS3D own"]
    assert out["pooled"]["Both sites"]["SAT"]["recall"] == 0.676
    assert out["pooled"]["Both sites"][OWN]["recall"] == 0.643
    assert both["f1"] == 0.023 and both["f1_ci90"] == [0.004, 0.038], both
    cv = json.load(open(results_path("classical_variants.json")))["AMS3D"]["own"]["Both"]
    assert both["f1_ci90"] == [round(v, 3) for v in cv["sat_minus"]["f1_ci90"]]
    out["checks"] = dict(own_ams3d_recall=0.643, sat_recall=0.676, sat_minus_own_f1=0.023,
                         sat_minus_own_f1_ci90=[0.004, 0.038],
                         note="pooled values, chance floor and intervals of SAT and own AMS3D equal "
                              "extra_analyses.json; the own detections read from ams_port/out equal "
                              "all_detections.json plot by plot")
    print("check passed: pooled SAT 0.676, AMS3D 0.643, SAT minus AMS3D F1 0.023, "
          "90 % [0.004, 0.038], as published", flush=True)

    out["published_ams3d_variants"] = published_variants()
    own_cv = out["published_ams3d_variants"]["own"]["Both sites"]
    assert (own_cv["TP"], own_cv["ND"]) == (924, 1110)

    out["per_plot"] = {}
    for i, k in enumerate(keys):
        g = grids[k]
        row = dict(site=site_of[k], trees=rows[OWN][i]["NR"],
                   own_grid_m1=[g["grid_m1"][0], g["grid_m1"][-1]], own_grid_m2=[g["grid_m2"][0], g["grid_m2"][-1]],
                   own_used=list(own_used[k]), cross_used=list(cross_used[k]),
                   cross_m1_inside_own_grid=g["grid_m1"][0] <= cross_used[k][0] <= g["grid_m1"][-1],
                   cross_m2_inside_own_grid=g["grid_m2"][0] <= cross_used[k][1] <= g["grid_m2"][-1])
        for m, tag in ((OWN, "own"), (CROSS_M, "cross_site")):
            r = rows[m][i]
            rr, pp, ff = metrics(r["TP"], r["NR"], r["ND"])
            row[tag] = dict(detections=r["ND"], TP=r["TP"], recall=round(rr, 3), precision=round(pp, 3),
                            f1=round(ff, 3), chance_recall=round(r["TPc"] / r["NR"], 3))
        out["per_plot"][k] = row

    path = os.path.join(ROOT, "ams3d_cross_site.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)

    for n in ("Chamrousse", "Pellizzano", "Both sites"):
        print(f"\n{n}")
        for m in ("SAT", OWN, CROSS_M):
            v = out["pooled"][n][m]
            print(f"  {m:12} R {v['recall']:.3f} {v['recall_ci']}  P {v['precision']:.3f}  "
                  f"F1 {v['f1']:.3f} {v['f1_ci']}  chance {v['chance']:.3f}  excess {v['excess']:.3f} {v['excess_ci']}")
        for t, d in out["differences"][n].items():
            print(f"  {t:33} R {d['recall']:+.3f} {d['recall_ci']}  F1 {d['f1']:+.3f} {d['f1_ci']} "
                  f"90% {d['f1_ci90']}  excess {d['excess']:+.3f} {d['excess_ci']}")
    print("\npublished AMS3D variants, both sites (classical_variants.json):")
    for v, e in out["published_ams3d_variants"].items():
        b = e["Both sites"]
        print(f"  {v:20} R {b['recall']:.3f} F1 {b['f1']:.3f}  SAT minus F1 {b['sat_minus']['f1']:+.3f} "
              f"{b['sat_minus']['f1_ci']} 90% {b['sat_minus']['f1_ci90']}")
    c = out["pooled"]["Both sites"][CROSS_M]
    d = out["differences"]["Both sites"]["SAT minus AMS3D cross-site"]
    print(f"  {'cross_site':20} R {c['recall']:.3f} F1 {c['f1']:.3f}  SAT minus F1 {d['f1']:+.3f} "
          f"{d['f1_ci']} 90% {d['f1_ci90']}")
    print("written", path)


if __name__ == "__main__":
    main()
