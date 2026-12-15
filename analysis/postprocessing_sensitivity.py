"""Sensitivity of SegmentAnyTree and ForestFormer3D to the post-processing done here.

Both networks label every point with an instance. This study turns each instance with at
least MIN_PTS = 10 points into one detection placed at its highest point (det_sat in
modal/evaluation_core.py, detections in analysis/evaluate_ff3d.py). Here the same saved
outputs are scored again with other choices of that step:

  minimum points per instance   1, 10 (study), 25, 50, 100; and 200, 500 beyond the grid
  detection point               highest point (study), plan centroid of the instance,
                                plan centroid of its highest 10 % of points

The networks' own clustering is not rerun (that needs a GPU); only what this study does
with their saved outputs changes. AMS3D stays at the study's detections. Everything else
is the study's protocol: scored region = hull of the inventory + 1.5 m, greedy one to one
matching within 3.5 m (main_evaluation.count), pooled metrics, chance floor of 200 uniform
replicates per plot and 2000 resamples of plots stratified by site, seed 0
(extra_analyses.py). For each setting it reports the pooled numbers of each network and the
paired differences SAT - AMS3D, FF3D - AMS3D and SAT - FF3D (both networks under the same
setting), with 95 % and 90 % intervals.

Before anything new, the study setting must reproduce: the detections of all_detections.json,
the pooled values, intervals and per-plot counts of extra_analyses.json, the chance floor
draw by draw, and the 90 % interval of SAT - AMS3D in F1 of largest_plot_check.json. The
October apex versus centroid check (full_analysis.json, written by evaluation_core.py with
the older protocol that weighs crown overlap) is recomputed and set beside the current one.

The per-instance summaries carry coordinates, so they are cached under
TREELEARN_ROOT/postprocessing_sensitivity/ and never written to the repository.

Usage: python3 analysis/postprocessing_sensitivity.py
"""
import glob
import json
import os
import sys
import zipfile

import laspy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
from evaluation_core import (MIN_PTS, SAT_OUT, SITES, det_sat, evaluate_plot,  # noqa: E402
                             metrics, region, results_path)
from evaluate_ff3d import ZIPS, input_las, read_ply  # noqa: E402
from evaluate_ff3d import detections as det_ff3d  # noqa: E402
from extra_analyses import D, NB, NSIM, SEED, chance_plot, pooled, q, resamples  # noqa: E402
from main_evaluation import count, ref_of  # noqa: E402

GRID = (1, 10, 25, 50, 100)          # minimum points per instance asked for
BEYOND = (200, 500)                  # stress values beyond the grid
POSITIONS = ("apex", "centroid", "top10_centroid")
STUDY = (MIN_PTS, "apex")
TOP_SHARE = 10                       # highest 1/TOP_SHARE of the points, i.e. 10 %
EQ_MARGIN = 0.05                     # exploratory equivalence margin of the manuscript
NETS = ("SAT", "FF3D")
CACHE = os.path.join(ROOT, "postprocessing_sensitivity")
COLS = ("npts", "apex_x", "apex_y", "centroid_x", "centroid_y",
        "top10_centroid_x", "top10_centroid_y", "h")


# ----------------------------------------------------------------- instances
def sat_points(site, p):
    """Points and instance labels of the SegmentAnyTree output, as det_sat reads them."""
    L = laspy.read(os.path.join(SAT_OUT, f"{site}_{p}_out.laz"))
    inst = np.asarray(L.PredInstance).astype(np.int64)
    return np.asarray(L.x), np.asarray(L.y), np.asarray(L.z), inst, inst > 0


def ff3d_points(site, p):
    """Points and instance labels of ForestFormer3D, back in the original coordinates.

    The same reading and translation as evaluate_ff3d.detections; the check in main()
    asserts that both give the same detections.
    """
    z = sorted(glob.glob(os.path.join(ZIPS, f"{site}_{p}__results_*.zip")))[-1]
    with zipfile.ZipFile(z) as f:
        name = [i for i in f.namelist() if i.endswith(".ply")][0]
        arr = read_ply(f.read(name))
    x, y, zz = arr["x"].astype(float), arr["y"].astype(float), arr["z"].astype(float)
    L = laspy.read(input_las(site, p))
    lx, ly, lz = np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)
    x = x + (lx.min() - x.min())
    y = y + (ly.min() - y.min())
    zz = zz + (lz.min() - zz.min())
    inst = arr["instance_pred"].astype(np.int64)
    return x, y, zz, inst, inst >= 0


def summarize(x, y, z, inst, valid):
    """One row per instance: size, highest point, plan centroid, centroid of the top 10 %.

    Instances are taken in increasing label order and the highest point is the first
    maximum, as in det_sat, so the study setting gives back its detections exactly.
    """
    ids = np.unique(inst[valid])
    out = np.zeros((len(ids), len(COLS)))
    for r, i in enumerate(ids):
        m = inst == i
        xi, yi, zi = x[m], y[m], z[m]
        k = np.argmax(zi)
        n = len(zi)
        top = np.argsort(zi, kind="stable")[-max(1, -(-n // TOP_SHARE)):]
        out[r] = (n, xi[k], yi[k], xi.mean(), yi.mean(), xi[top].mean(), yi[top].mean(),
                  zi.max())
    return out


def instances(net, site, p):
    """Cached per-instance table of one network on one plot (holds coordinates)."""
    path = os.path.join(CACHE, f"instances_{net}_{site}_{p}.npy")
    if os.path.exists(path):
        return np.load(path)
    reader = sat_points if net == "SAT" else ff3d_points
    tab = summarize(*reader(site, p))
    os.makedirs(CACHE, exist_ok=True)
    np.save(path, tab)
    return tab


def detections(tab, min_pts, pos):
    keep = tab[:, 0] >= min_pts
    return dict(x=tab[keep, COLS.index(f"{pos}_x")], y=tab[keep, COLS.index(f"{pos}_y")],
                h=tab[keep, COLS.index("h")])


# ----------------------------------------------------------------- scoring
def q90(v):
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]


def per_plot_rows(dets, keys, chance_rng=None, tpc=None):
    """TP, ND, NR per plot with the study's region and greedy matching, plus the floor.

    The floor is either given (tpc) or drawn here with chance_plot and chance_rng.
    """
    data = {"detections": {k: {"X": dets[k]} for k in keys}}
    base = count(data, keys, "X", D)
    rows = []
    for i, (k, b) in enumerate(zip(keys, base)):
        if tpc is None:
            ref = ref_of(k)
            c = chance_plot(b["ND"], region(ref), ref, D, chance_rng)["TP"]
        else:
            c = tpc[i]
        rows.append(dict(TP=b["TP"], ND=b["ND"], NR=b["NR"], TPc=c))
    return rows


def summary(rows, draws):
    """Pooled recall, precision, F1, chance and excess, with 95 % and 90 % intervals."""
    r, p, f, x = pooled(rows, range(len(rows)))
    tp, nd, nr = (sum(w[c] for w in rows) for c in ("TP", "ND", "NR"))
    boots = {"recall": [], "precision": [], "f1": [], "excess": []}
    for s in draws:
        for c, val in zip(boots, pooled(rows, s)):
            boots[c].append(val)
    return dict(TP=tp, ND=nd, NR=nr, recall=round(r, 3), precision=round(p, 3),
                f1=round(f, 3), chance=round(r - x, 3), excess=round(x, 3),
                **{c + "_ci": q(v) for c, v in boots.items()},
                **{c + "_ci90": q90(v) for c, v in boots.items()})


def paired(a_rows, b_rows, draws):
    """A minus B on the same resamples of plots."""
    a, b = pooled(a_rows, range(len(a_rows))), pooled(b_rows, range(len(b_rows)))
    names = ("recall", "precision", "f1", "excess")
    d = {c: [] for c in names}
    for s in draws:
        x, y = pooled(a_rows, s), pooled(b_rows, s)
        for j, c in enumerate(names):
            d[c].append(x[j] - y[j])
    return dict(**{c: round(a[j] - b[j], 3) for j, c in enumerate(names)},
                **{c + "_ci": q(v) for c, v in d.items()},
                **{c + "_ci90": q90(v) for c, v in d.items()})


def main():
    keys = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    site_of = {f"{s}/{p}": n for s, n, ps in SITES for p in ps}
    groups = [(n, [i for i, k in enumerate(keys) if site_of[k] == n]) for _, n, _ in SITES]
    groups.append(("Both sites", list(range(len(keys)))))
    # The resamples extra_analyses.py draws: a fresh generator seeded 0 for every
    # quantity, stratified by site for the two sites together, plain within one site.
    draws = {}
    for g, idx in groups:
        sub = [keys[i] for i in idx]
        draws[g] = list(resamples(site_of, sub, g == "Both sites",
                                  np.random.default_rng(SEED)))

    extra = json.load(open(results_path("extra_analyses.json")))
    alld = json.load(open(os.path.join(ROOT, "all_detections.json")))

    # ---------- per-instance tables, and the study setting against the study's code
    tabs = {net: {} for net in NETS}
    for k in keys:
        site, p = k.split("/")
        for net in NETS:
            tabs[net][k] = instances(net, site, p)
        for pos, ref_pos in (("apex", "apex"), ("centroid", "centroid")):
            mine = detections(tabs["SAT"][k], MIN_PTS, pos)
            theirs = det_sat(site, p, ref_pos)
            assert np.array_equal(mine["h"], theirs["h"]), (k, pos)
            assert np.allclose(mine["x"], theirs["x"], rtol=0, atol=1e-9), (k, pos)
            assert np.allclose(mine["y"], theirs["y"], rtol=0, atol=1e-9), (k, pos)
        mine = detections(tabs["FF3D"][k], MIN_PTS, "apex")
        theirs, _ = det_ff3d(f"{site}_{p}")
        for c in ("x", "y", "h"):
            assert np.array_equal(mine[c], theirs[c]), (k, c)
        # and against the file every published number comes from (SAT rounded to 1 cm)
        for net, tol in (("SAT", 0.006), ("FF3D", 1e-6)):
            mine = detections(tabs[net][k], *STUDY)
            pub = alld["detections"][k][net]
            assert len(mine["x"]) == len(pub["x"]), (k, net)
            assert np.allclose(np.sort(mine["x"]), np.sort(pub["x"]), rtol=0, atol=tol), (k, net)
            assert np.allclose(np.sort(mine["y"]), np.sort(pub["y"]), rtol=0, atol=tol), (k, net)
    print("study setting gives back det_sat, evaluate_ff3d and all_detections.json")

    # ---------- the study setting reproduces extra_analyses.json, chance included
    ams = {k: alld["detections"][k]["AMS3D"] for k in keys}
    rng = np.random.default_rng(SEED)      # same order of draws as extra_analyses.py
    study_rows = {
        "SAT": per_plot_rows({k: detections(tabs["SAT"][k], *STUDY) for k in keys}, keys, rng),
        "AMS3D": per_plot_rows(ams, keys, rng),
        "FF3D": per_plot_rows({k: detections(tabs["FF3D"][k], *STUDY) for k in keys}, keys, rng),
    }
    for m, rows in study_rows.items():
        for k, w in zip(keys, rows):
            pub = extra["per_plot"][k][m]
            assert w["ND"] == pub["detections"], (m, k)
            assert round(w["TP"] / w["NR"], 3) == pub["recall"], (m, k)
            assert round(w["TPc"] / w["NR"], 3) == pub["chance_recall"], (m, k)
        for g, idx in groups:
            got = summary([rows[i] for i in idx], draws[g])
            pub = extra["pooled"][g][m]
            for c in ("recall", "precision", "f1", "excess", "chance", "recall_ci",
                      "precision_ci", "f1_ci", "excess_ci"):
                assert got[c] == pub[c], (m, g, c, got[c], pub[c])
    sat_all = summary(study_rows["SAT"], draws["Both sites"])
    assert sat_all["recall"] == 0.676
    for m in ("AMS3D", "FF3D"):
        got = paired(study_rows["SAT"], study_rows[m], draws["Both sites"])
        pub = extra["sat_minus"]["Both sites"][m]
        for c in ("recall", "f1", "excess"):
            assert got[c] == pub[c], (m, c)
            assert got[c + "_ci"] == pub["stratified"][c + "_ci"], (m, c)
    sat_ams = paired(study_rows["SAT"], study_rows["AMS3D"], draws["Both sites"])
    assert sat_ams["f1"] == 0.023 and sat_ams["f1_ci90"] == [0.004, 0.038]
    lp = json.load(open(results_path("largest_plot_check.json")))["all_plots"]["sat_minus"]
    for m in ("AMS3D", "FF3D"):
        got = paired(study_rows["SAT"], study_rows[m], draws["Both sites"])
        assert got["f1_ci90"] == lp[m]["f1_ci90"] and got["recall_ci90"] == lp[m]["recall_ci90"]
    ff = extra["pooled"]["Both sites"]["FF3D"]
    print(f"reproduced: SAT recall {sat_all['recall']}, FF3D {ff['recall']}/{ff['precision']}/"
          f"{ff['f1']}, SAT-AMS3D F1 {sat_ams['f1']} (90 % {sat_ams['f1_ci90']}), "
          f"chance SAT {sat_all['chance']}")

    # ---------- every setting
    settings = [(n, pos) for n in GRID + BEYOND for pos in POSITIONS]
    rows = {net: {} for net in NETS}
    fresh_study = {}
    for net in NETS:
        for n, pos in settings:
            dets = {k: detections(tabs[net][k], n, pos) for k in keys}
            # A fresh generator seeded 0 per setting for the floor. The study setting keeps
            # the published floor, drawn above in the order of extra_analyses.py.
            r = per_plot_rows(dets, keys, np.random.default_rng(SEED))
            if (n, pos) == STUDY:
                fresh_study[net] = r
                r = study_rows[net]
            rows[net][(n, pos)] = r
        print(f"scored {net} in {len(settings)} settings")

    def tag(n, pos):
        return f"{pos}/min{n}"

    out = {"settings": dict(
        tolerance_m=D, region_buffer_m=1.5, bootstrap=NB, seed=SEED, chance_replicates=NSIM,
        stratified_by_site=True, min_points_grid=list(GRID), min_points_beyond_grid=list(BEYOND),
        positions=list(POSITIONS), study=tag(*STUDY), top_share=1 / TOP_SHARE,
        note=("Keys are position/min<points>. AMS3D is fixed at the study's detections. "
              "SAT - FF3D compares both networks under the same setting. The chance floor of "
              "the study setting is the published one; the other settings draw it with a "
              "fresh generator seeded 0. Intervals: 'Both sites' resamples plots within each "
              "site; one site alone resamples its plots plainly, as extra_analyses.py does."))}

    # instances available before the region is applied, all plots
    out["instances_kept"] = {
        net: {str(n): int(sum((tabs[net][k][:, 0] >= n).sum() for k in keys))
              for n in GRID + BEYOND} for net in NETS}
    out["smallest_instance"] = {net: int(min(tabs[net][k][:, 0].min() for k in keys))
                                for net in NETS}

    out["checks"] = dict(
        reproduced_detections="det_sat, evaluate_ff3d.detections and all_detections.json",
        reproduced_pooled={m: {c: extra["pooled"]["Both sites"][m][c]
                               for c in ("recall", "precision", "f1", "chance", "excess")}
                           for m in study_rows},
        reproduced_sat_minus_ams3d=dict(f1=sat_ams["f1"], f1_ci=sat_ams["f1_ci"],
                                        f1_ci90=sat_ams["f1_ci90"],
                                        excess=sat_ams["excess"],
                                        excess_ci=sat_ams["excess_ci"]),
        chance_with_fresh_generator={
            net: summary(fresh_study[net], draws["Both sites"])["chance"] for net in NETS},
        chance_note=("The floor of the study setting drawn again with a fresh generator, "
                     "as the other settings are; the gap to the published floor is the "
                     "Monte Carlo error of a 200-replicate floor."))

    # ---------- pooled numbers of each network in each setting
    out["pooled"] = {net: {} for net in NETS}
    for net in NETS:
        for n, pos in settings:
            r = rows[net][(n, pos)]
            res = {g: summary([r[i] for i in idx], draws[g]) for g, idx in groups}
            res["per_plot"] = {k: dict(TP=w["TP"], ND=w["ND"]) for k, w in zip(keys, r)}
            out["pooled"][net][tag(n, pos)] = res

    # ---------- paired differences
    ams_rows = study_rows["AMS3D"]
    out["differences"] = {"SAT_minus_AMS3D": {}, "FF3D_minus_AMS3D": {}, "SAT_minus_FF3D": {}}
    for n, pos in settings:
        t = tag(n, pos)
        for name, a, b in (("SAT_minus_AMS3D", rows["SAT"][(n, pos)], ams_rows),
                           ("FF3D_minus_AMS3D", rows["FF3D"][(n, pos)], ams_rows),
                           ("SAT_minus_FF3D", rows["SAT"][(n, pos)], rows["FF3D"][(n, pos)])):
            out["differences"][name][t] = {
                g: paired([a[i] for i in idx], [b[i] for i in idx], draws[g])
                for g, idx in groups}

    # ---------- ranges over the requested grid (15 settings per network)
    grid = [tag(n, pos) for n in GRID for pos in POSITIONS]
    rng_of = lambda vals: [round(min(vals), 3), round(max(vals), 3)]  # noqa: E731
    out["summary_over_grid"] = {"settings": len(grid), "networks": {}, "differences": {}}
    for net in NETS:
        g = {t: out["pooled"][net][t]["Both sites"] for t in grid}
        out["summary_over_grid"]["networks"][net] = {
            c: dict(range=rng_of([v[c] for v in g.values()]),
                    lowest=min(g, key=lambda t: g[t][c]),
                    highest=max(g, key=lambda t: g[t][c]),
                    study=out["pooled"][net][tag(*STUDY)]["Both sites"][c])
            for c in ("recall", "precision", "f1", "excess")}
    for name, by in out["differences"].items():
        g = {t: by[t]["Both sites"] for t in grid}
        s = {}
        for c in ("recall", "f1", "excess"):
            s[c] = dict(range=rng_of([v[c] for v in g.values()]),
                        positive=sum(v[c] > 0 for v in g.values()),
                        ci95_above_zero=sum(v[c + "_ci"][0] > 0 for v in g.values()),
                        ci95_below_zero=sum(v[c + "_ci"][1] < 0 for v in g.values()),
                        ci90_above_zero=sum(v[c + "_ci90"][0] > 0 for v in g.values()),
                        ci90_below_zero=sum(v[c + "_ci90"][1] < 0 for v in g.values()))
        # the exploratory equivalence check of the manuscript: 90 % interval within +-0.05
        widest = [max(abs(v["f1_ci90"][0]), abs(v["f1_ci90"][1])) for v in g.values()]
        s["f1"].update(ci90_within_margin=sum(w <= EQ_MARGIN for w in widest),
                       margin=EQ_MARGIN, widest_ci90_bound=round(max(widest), 3))
        out["summary_over_grid"]["differences"][name] = s

    # ---------- the October apex versus centroid check, old and current protocol
    oct_path = results_path("full_analysis.json")
    if os.path.exists(oct_path):
        october = json.load(open(oct_path))["sensitivity"]
        old = {}
        for site, name, plots in SITES:
            for pos in ("apex", "centroid"):
                pp = [evaluate_plot(ref_of(f"{site}/{p}"), det_sat(site, p, pos), D, True)
                      for p in plots]
                TP, NR, ND = (sum(e[c] for e in pp) for c in ("TP", "NR", "ND"))
                r, pr, f = metrics(TP, NR, ND)
                old.setdefault(name, {})[pos] = dict(TP=TP, ND=ND, recall=round(r, 3),
                                                     precision=round(pr, 3), f1=round(f, 3))
        cur = {name: {pos: {c: out["pooled"]["SAT"][tag(MIN_PTS, pos)][name][c]
                            for c in ("TP", "ND", "recall", "precision", "f1")}
                      for pos in ("apex", "centroid")} for _, name, _ in SITES}
        out["october_check"] = dict(
            protocol_then=("evaluation_core.evaluate_plot with crown overlap: greedy on "
                           "(d/3.5)(1 - JI), same region and 3.5 m admission"),
            published_october=october, recomputed_old_protocol=old,
            reproduced=old == october, current_protocol=cur)

    with open(os.path.join(ROOT, "postprocessing_sensitivity.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("saved to postprocessing_sensitivity.json\n")

    # ---------- printout
    for net in NETS:
        print(f"{net}: pooled recall / precision / F1 / excess, both sites")
        print(f"{'min pts':>8} " + " ".join(f"{p:>27}" for p in POSITIONS))
        for n in GRID + BEYOND:
            cells = []
            for pos in POSITIONS:
                v = out["pooled"][net][tag(n, pos)]["Both sites"]
                cells.append(f"{v['recall']:.3f}/{v['precision']:.3f}/{v['f1']:.3f}/"
                             f"{v['excess']:.3f}")
            print(f"{n:>8} " + " ".join(f"{c:>27}" for c in cells))
        print()
    for name, by in out["differences"].items():
        print(f"{name}: F1 difference [95 % interval], both sites")
        for n in GRID + BEYOND:
            cells = []
            for pos in POSITIONS:
                v = by[tag(n, pos)]["Both sites"]
                cells.append(f"{v['f1']:+.3f} [{v['f1_ci'][0]:+.3f},{v['f1_ci'][1]:+.3f}]")
            print(f"{n:>8} " + " ".join(f"{c:>27}" for c in cells))
        print()
    if "october_check" in out:
        oc = out["october_check"]
        print(f"October check reproduced with the old protocol: {oc['reproduced']}")
        for name in oc["current_protocol"]:
            for pos in ("apex", "centroid"):
                a, b = oc["published_october"][name][pos], oc["current_protocol"][name][pos]
                print(f"  {name:11} {pos:9} old {a['recall']:.3f}/{a['precision']:.3f}/"
                      f"{a['f1']:.3f}  current {b['recall']:.3f}/{b['precision']:.3f}/"
                      f"{b['f1']:.3f}")


if __name__ == "__main__":
    main()
