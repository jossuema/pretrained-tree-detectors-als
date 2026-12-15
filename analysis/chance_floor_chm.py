"""Chance floor conditioned on the canopy height model.

The chance floor of extra_analyses.py gives a random detector as many detections as a
method kept in the scored region and throws them uniformly over that region. Part of a
region is gap or low vegetation, where a detector that only follows the canopy would
never put a tree, so the uniform floor may understate what such a detector reaches
without separating trees (review observation 6). Here the same number of detections is
thrown under three nulls and matched in the same way (greedy, one to one, 3.5 m):

  uniform       uniform in the scored region. This is the floor of extra_analyses.py,
                drawn with the same seed, in the same order and with the same random
                numbers, so it must reproduce the published floor.
  chm>=2m       uniform over the part of the region where the canopy height model is at
                least 2 m.
  chm-weighted  density proportional to the canopy height, zero where it is below 2 m.

The canopy height model is the one the watershed baseline segments
(evaluation_core.det_watershed): highest return of the normalized cloud of each plot in
0.5 m cells, Gaussian smoothing of one cell, and the 2 m of its default minimum height.
det_watershed builds it inline, so it is rebuilt here with the same lines, and checked:
every watershed apex in all_detections.json must sit on a cell centre of this grid and
carry that cell's height.

Each null is drawn from its own generator with seed 0, methods in the outer loop and
plots in the inner one, as in extra_analyses.py. The CHM nulls thin the uniform draw: a
point is kept with probability w / max(w), which gives a density proportional to w
inside the region.

Reported per null, method and site (both sites pooled too): pooled chance recall, its
Monte Carlo standard error, excess over chance (recall minus chance recall) with a 95 %
interval from resampling plots (stratified by site for the two sites together, as
extra_analyses.py), the share of the recall that chance explains, and the paired
difference SegmentAnyTree minus each other method in excess on the same resamples. Also
the order of the methods by excess, the floor by crown stratum, the canopy cover of
each region and the share of stems and of detections that fall on canopy. No
coordinates are written.

Usage: python3 analysis/chance_floor_chm.py
Output: chance_floor_chm.json (next to TREELEARN_ROOT; a copy is in results/)
"""
import json
import os
import sys

import laspy
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
from evaluation_core import SITES, region, results_path  # noqa: E402
from extra_analyses import D, NB, NSIM, SEED, pooled, q, resamples  # noqa: E402
from main_evaluation import MET, STRATA, count, greedy_pairs, metrics, ref_of  # noqa: E402

CELL, SIGMA, HMIN = 0.5, 1.0, 2.0     # det_watershed defaults: cell, smoothing, minimum height
NULLS = ("uniform", "chm>=2m", "chm-weighted")


# ----------------------------------------------------------------- canopy height model
def canopy_model(ref, cell=CELL, sigma=SIGMA):
    """The CHM of evaluation_core.det_watershed: same grid origin, cells and smoothing."""
    L = laspy.read(ref["las"])
    px, py, pz = np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)
    m = pz >= 0
    px, py, pz = px[m], py[m], pz[m]
    x0, y0 = px.min(), py.min()
    nx = int((px.max() - x0) / cell) + 1
    ny = int((py.max() - y0) / cell) + 1
    chm = np.zeros((ny, nx), np.float32)
    j = np.clip(((px - x0) / cell).astype(int), 0, nx - 1)
    i = np.clip(((py - y0) / cell).astype(int), 0, ny - 1)
    np.maximum.at(chm, (i, j), pz)
    chm = gaussian_filter(chm, sigma)
    return dict(chm=chm, x0=x0, y0=y0, cell=cell)


def height_at(cm, x, y):
    """CHM height of the cell holding each point; zero outside the raster."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    j = np.floor((x - cm["x0"]) / cm["cell"]).astype(int)
    i = np.floor((y - cm["y0"]) / cm["cell"]).astype(int)
    ny, nx = cm["chm"].shape
    ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx)
    h = np.zeros(len(x))
    h[ok] = cm["chm"][i[ok], j[ok]]
    return h


def weight(null, h):
    """Relative density of a null at canopy height h."""
    if null == "chm>=2m":
        return (h >= HMIN).astype(float)
    return np.where(h >= HMIN, h, 0.0)


def check_against_watershed(cm, ws):
    """Every watershed apex sits on a cell centre and carries that cell's height.

    Apex coordinates and heights are stored to 0.01 m, hence the tolerances.
    """
    x, y, h = (np.asarray(ws[c], float) for c in ("x", "y", "h"))
    if not len(x):
        return 0
    for v, o in ((x, cm["x0"]), (y, cm["y0"])):
        f = (v - o) / cm["cell"] - 0.5
        assert np.all(np.abs(f - np.round(f)) <= 0.011), "apex off the cell centres"
    assert np.all(np.abs(height_at(cm, x, y) - h) <= 0.006), "apex height differs from the CHM"
    return len(x)


# ----------------------------------------------------------------- random detectors
def throw(nd, reg, rng, null, cm, wmax):
    """nd detections inside the region under a null.

    The uniform draw is that of extra_analyses.chance_plot, random number for random
    number. The CHM nulls thin it, keeping a point with probability w / wmax.
    """
    v = reg.vertices
    x0, x1, y0, y1 = v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max()
    got, n = [], 0
    while n < nd:
        c = np.c_[rng.uniform(x0, x1, nd * 3), rng.uniform(y0, y1, nd * 3)]
        c = c[reg.contains_points(c)]
        if null != "uniform":
            w = weight(null, height_at(cm, c[:, 0], c[:, 1]))
            c = c[rng.uniform(0.0, wmax, len(c)) < w]
        got.append(c)
        n += len(c)
    return np.concatenate(got)[:nd]


def chance_per_stem(nd, reg, ref, rng, null, cm, wmax):
    """How many replicates matched each stem, and true positives of every replicate."""
    p = np.zeros(len(ref["x"]))
    tp = np.zeros(NSIM)
    if not nd:
        return p, tp
    for r in range(NSIM):
        c = throw(nd, reg, rng, null, cm, wmax)
        pr = greedy_pairs(c[:, 0], c[:, 1], ref["x"], ref["y"], D)
        tp[r] = len(pr)
        for _, j in pr:
            p[j] += 1
    return p, tp


def region_cover(reg, cm, n=200000, seed=1):
    """Share of the region area whose CHM is at least HMIN, by Monte Carlo."""
    rng = np.random.default_rng(seed)
    v = reg.vertices
    c = np.c_[rng.uniform(v[:, 0].min(), v[:, 0].max(), n),
              rng.uniform(v[:, 1].min(), v[:, 1].max(), n)]
    c = c[reg.contains_points(c)]
    h = height_at(cm, c[:, 0], c[:, 1])
    return float((h >= HMIN).mean()), float(h.mean())


def ci90(v):
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]


# ----------------------------------------------------------------- main
def main():
    data = json.load(open(os.path.join(ROOT, "all_detections.json")))
    extra = json.load(open(results_path("extra_analyses.json")))
    keys = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    site_of = {f"{s}/{p}": n for s, n, ps in SITES for p in ps}
    groups = [(n, [i for i, k in enumerate(keys) if site_of[k] == n]) for _, n, _ in SITES]
    groups.append(("Both sites", list(range(len(keys)))))

    refs = {k: ref_of(k) for k in keys}
    regs = {k: region(refs[k]) for k in keys}
    cms = {k: canopy_model(refs[k]) for k in keys}
    napex = sum(check_against_watershed(cms[k], data["detections"][k]["WS"]) for k in keys)
    print(f"CHM rebuilt: {napex} watershed apexes on cell centres with the cell's height")

    # observed counts: the same per-plot numbers as extra_analyses.json
    base = {m: count(data, keys, m, D) for m in MET}
    for m in MET:
        for k, b in zip(keys, base[m]):
            pub = extra["per_plot"][k][m]
            assert round(b["TP"] / b["NR"], 3) == pub["recall"] and b["ND"] == pub["detections"], (k, m)

    # the published headline numbers, through the same code path
    plain = {m: [dict(TP=b["TP"], ND=b["ND"], NR=b["NR"], TPc=0.0) for b in base[m]] for m in MET}
    allidx = range(len(keys))
    assert round(pooled(plain["SAT"], allidx)[0], 3) == 0.676
    assert round(pooled(plain["AMS3D"], allidx)[0], 3) == 0.643
    df1 = round(pooled(plain["SAT"], allidx)[2] - pooled(plain["AMS3D"], allidx)[2], 3)
    d = [pooled(plain["SAT"], s)[2] - pooled(plain["AMS3D"], s)[2]
         for s in resamples(site_of, keys, True, np.random.default_rng(SEED))]
    assert df1 == 0.023 and ci90(d) == [0.004, 0.038], (df1, ci90(d))
    print("published values reproduced: recall SAT 0.676, AMS3D 0.643; "
          "SAT-AMS3D F1 0.023, 90 % interval [0.004, 0.038]")

    # chance under the three nulls
    rows, strata_c, mc_var = {}, {}, {}
    for null in NULLS:
        rng = np.random.default_rng(SEED)        # same seed and order as extra_analyses.py
        rows[null], strata_c[null], mc_var[null] = {}, {}, {}
        for m in MET:
            rows[null][m], strata_c[null][m], mc_var[null][m] = [], [], []
            for k, b in zip(keys, base[m]):
                ref, cm = refs[k], cms[k]
                wmax = 1.0 if null == "uniform" else float(weight(null, cm["chm"].max()))
                p, tp = chance_per_stem(b["ND"], regs[k], ref, rng, null, cm, wmax)
                rows[null][m].append(dict(TP=b["TP"], ND=b["ND"], NR=b["NR"], TPc=float(tp.mean())))
                strata_c[null][m].append({s: float(p[ref["stratum"] == s].sum()) / NSIM
                                          for s in STRATA})
                mc_var[null][m].append(float(tp.var(ddof=1) / NSIM) if b["ND"] else 0.0)
        print(f"chance done for {null}", flush=True)

    # the uniform null must give back the published floor
    for m in MET:
        for i, k in enumerate(keys):
            r = rows["uniform"][m][i]
            assert round(r["TPc"] / r["NR"], 3) == extra["per_plot"][k][m]["chance_recall"], (k, m)
    for gname, idx in groups:
        nr = sum(rows["uniform"]["SAT"][i]["NR"] for i in idx)
        for m in MET:
            rw = [rows["uniform"][m][i] for i in idx]
            r, _, _, x = pooled(rw, range(len(rw)))
            se = np.sqrt(sum(mc_var["uniform"][m][i] for i in idx)) / nr
            pub = extra["pooled"][gname][m]
            assert abs((r - x) - pub["chance"]) <= 3 * se + 5e-4, (gname, m)  # Monte Carlo error
            assert round(x, 3) == pub["excess"], (gname, m)                   # and in fact exactly
            xb = [pooled(rw, s)[3] for s in resamples(site_of, [keys[i] for i in idx],
                                                      gname == "Both sites", np.random.default_rng(SEED))]
            assert q(xb) == pub["excess_ci"], (gname, m)
    print("uniform null reproduces the chance floor of extra_analyses.json")

    out = {"settings": dict(tolerance=D, chance_replicates=NSIM, bootstrap=NB, seed=SEED,
                            chm=dict(cell_m=CELL, smoothing_sigma_cells=SIGMA, min_height_m=HMIN,
                                     source="evaluation_core.det_watershed"),
                            nulls={"uniform": "uniform in the scored region (extra_analyses.py)",
                                   "chm>=2m": "uniform over the region where the CHM is >= 2 m",
                                   "chm-weighted": "density proportional to CHM height, zero below 2 m"},
                            intervals="95 % percentile; Both sites stratified by site"),
           "checks": dict(watershed_apexes_on_chm=napex, uniform_reproduces_extra_analyses=True,
                          published=dict(recall_SAT=0.676, recall_AMS3D=0.643,
                                         sat_minus_ams3d_f1=0.023, f1_ci90=[0.004, 0.038]))}

    # where the stems, the canopy and the detections are
    cover = {k: region_cover(regs[k], cms[k]) for k in keys}
    on_canopy = {k: height_at(cms[k], refs[k]["x"], refs[k]["y"]) >= HMIN for k in keys}
    out["canopy"] = {}
    for gname, idx in groups:
        sub = [keys[i] for i in idx]
        area = np.array([data["density"][k]["area"] for k in sub])
        g = dict(region_cover=round(float(np.average([cover[k][0] for k in sub], weights=area)), 3),
                 region_mean_chm_m=round(float(np.average([cover[k][1] for k in sub], weights=area)), 2),
                 stems_on_canopy=round(float(np.mean(np.concatenate([on_canopy[k] for k in sub]))), 3),
                 detections_on_canopy={})
        for m in MET:
            hh = []
            for k in sub:
                dd = data["detections"][k][m]
                x, y = np.array(dd["x"]), np.array(dd["y"])
                inside = regs[k].contains_points(np.c_[x, y]) if len(x) else np.zeros(0, bool)
                hh.append(height_at(cms[k], x[inside], y[inside]))
            hh = np.concatenate(hh)
            g["detections_on_canopy"][m] = round(float((hh >= HMIN).mean()), 3)
        out["canopy"][gname] = g

    # per plot
    out["per_plot"] = {}
    for i, k in enumerate(keys):
        row = dict(site=site_of[k], trees=len(refs[k]["x"]), region_cover=round(cover[k][0], 3),
                   stems_on_canopy=round(float(on_canopy[k].mean()), 3))
        for m in MET:
            b = rows["uniform"][m][i]
            row[m] = dict(detections=b["ND"], recall=round(b["TP"] / b["NR"], 3),
                          chance_recall={n: round(rows[n][m][i]["TPc"] / b["NR"], 3) for n in NULLS})
        out["per_plot"][k] = row

    # pooled chance and excess, with intervals
    out["pooled"], raw = {}, {}
    for null in NULLS:
        out["pooled"][null], raw[null] = {}, {}
        for gname, idx in groups:
            raw[null][gname] = {}
            sub = [keys[i] for i in idx]
            nr = sum(rows[null]["SAT"][i]["NR"] for i in idx)
            out["pooled"][null][gname] = {}
            for m in MET:
                rw = [rows[null][m][i] for i in idx]
                r, _, _, x = pooled(rw, range(len(rw)))
                xb, cb = [], []
                for s in resamples(site_of, sub, gname == "Both sites", np.random.default_rng(SEED)):
                    a = pooled(rw, s)
                    xb.append(a[3]); cb.append(a[0] - a[3])
                se = np.sqrt(sum(mc_var[null][m][i] for i in idx)) / nr
                raw[null][gname][m] = dict(recall=r, chance=r - x, excess=x)
                out["pooled"][null][gname][m] = dict(
                    recall=round(r, 3), chance=round(r - x, 3), chance_mc_se=round(float(se), 4),
                    chance_ci=q(cb), excess=round(x, 3), excess_ci=q(xb),
                    chance_share_of_recall=round((r - x) / r, 3) if r else None)
            order = sorted(MET, key=lambda m: -raw[null][gname][m]["excess"])
            out["pooled"][null][gname]["_order_by_excess"] = order

    # against the uniform floor: how much more chance explains, and whether the order moves
    out["versus_uniform"] = {}
    for null in NULLS[1:]:
        out["versus_uniform"][null] = {}
        for gname, _ in groups:
            u, c = raw["uniform"][gname], raw[null][gname]
            g = {m: dict(chance_uniform=round(u[m]["chance"], 3), chance=round(c[m]["chance"], 3),
                         chance_ratio=round(c[m]["chance"] / u[m]["chance"], 3),
                         share_uniform=round(u[m]["chance"] / u[m]["recall"], 3),
                         share=round(c[m]["chance"] / c[m]["recall"], 3),
                         excess_uniform=round(u[m]["excess"], 3), excess=round(c[m]["excess"], 3),
                         excess_change=round(c[m]["excess"] - u[m]["excess"], 3),
                         excess_kept=round(c[m]["excess"] / u[m]["excess"], 3))
                 for m in MET}
            ou = out["pooled"]["uniform"][gname]["_order_by_excess"]
            oc = out["pooled"][null][gname]["_order_by_excess"]
            g["order_uniform"], g["order"], g["order_changes"] = ou, oc, ou != oc
            out["versus_uniform"][null][gname] = g

    # SegmentAnyTree minus each other method, in excess, on the same resamples
    out["sat_minus_excess"] = {}
    for null in NULLS:
        out["sat_minus_excess"][null] = {}
        for gname, idx in groups:
            sub = [keys[i] for i in idx]
            strat = gname == "Both sites"
            a_rows = [rows[null]["SAT"][i] for i in idx]
            out["sat_minus_excess"][null][gname] = {}
            for m in MET[1:]:
                b_rows = [rows[null][m][i] for i in idx]
                diff = pooled(a_rows, range(len(idx)))[3] - pooled(b_rows, range(len(idx)))[3]
                dd = [pooled(a_rows, s)[3] - pooled(b_rows, s)[3]
                      for s in resamples(site_of, sub, strat, np.random.default_rng(SEED))]
                out["sat_minus_excess"][null][gname][m] = dict(
                    excess=round(diff, 3), ci=q(dd), ci90=ci90(dd), stratified=strat)
    for gname, _ in groups:   # the uniform differences are the published ones
        tag = "stratified" if gname == "Both sites" else "unstratified"
        for m in MET[1:]:
            pub = extra["sat_minus"][gname][m]
            mine = out["sat_minus_excess"]["uniform"][gname][m]
            assert mine["excess"] == pub["excess"] and mine["ci"] == pub[tag]["excess_ci"], (gname, m)

    # by crown stratum
    out["strata"] = {}
    for null in NULLS:
        out["strata"][null] = {}
        for gname, idx in groups:
            out["strata"][null][gname] = {}
            for s in STRATA:
                n = sum(int((refs[keys[i]]["stratum"] == s).sum()) for i in idx)
                g = {"n": n}
                for m in MET:
                    tp = sum(sum(1 for j in base[m][i]["ok"] if refs[keys[i]]["stratum"][j] == s)
                             for i in idx)
                    tc = sum(strata_c[null][m][i][s] for i in idx)
                    g[m] = dict(recall=round(tp / n, 3), chance=round(tc / n, 3),
                                excess=round((tp - tc) / n, 3))
                    if null == "uniform":
                        assert g[m] == extra["strata"][gname][s][m], (gname, s, m)
                out["strata"][null][gname][s] = g

    path = os.path.join(ROOT, "chance_floor_chm.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)

    # report
    for gname, _ in groups:
        print(f"\n{gname}: recall | chance and excess [95% CI] under uniform, chm>=2m, chm-weighted")
        for m in MET:
            u = out["pooled"]["uniform"][gname][m]
            line = f"  {m:11} R {u['recall']:.3f} |"
            for null in NULLS:
                v = out["pooled"][null][gname][m]
                line += f" {v['chance']:.3f} {v['excess']:+.3f} {v['excess_ci']} |"
            print(line)
        for null in NULLS:
            print(f"  order by excess, {null:12}: " + " > ".join(out["pooled"][null][gname]["_order_by_excess"]))
        for null in NULLS:
            print(f"  SAT minus, {null:12}: " + "  ".join(
                f"{m} {v['excess']:+.3f} {v['ci']}" for m, v in out["sat_minus_excess"][null][gname].items()))
    c = out["canopy"]["Both sites"]
    print(f"\ncanopy >= 2 m covers {c['region_cover']:.3f} of the regions; stems on canopy "
          f"{c['stems_on_canopy']:.3f}; detections on canopy {c['detections_on_canopy']}")
    print("written", path)


if __name__ == "__main__":
    main()
