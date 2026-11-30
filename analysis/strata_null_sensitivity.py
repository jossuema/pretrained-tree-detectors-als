"""Two robustness checks of the stratum and chance results (review of the manuscript).

1. Stratum thresholds. Trees are assigned to strata by the ALS returns in their crown
   cylinder: >= 300 dominant, < 50 suppressed, between them intermediate, with the
   cylinder starting at 0.4 times the tree height. Here the two thresholds and the crown
   base change, and recall, chance floor and excess are recomputed for every stratum.
2. A chance floor that is not uniform. The default random detector throws its detections
   uniformly inside the scored region. Here they are thrown around the stems instead: a
   stem is drawn at random and the detection is placed at a Gaussian offset of sigma
   metres from it (kept only if inside the region). Smaller sigma follows the stem
   pattern more closely and gives a stricter floor.

The chance floor is computed tree by tree (the probability that each stem is matched by
the random detector, over NSIM replicates), so any stratification can reuse it.
Intervals: 95 % percentile, resampling plots stratified by site (as extra_analyses.py).

Usage: python3 analysis/strata_null_sensitivity.py
Output: strata_null_sensitivity.json (next to TREELEARN_ROOT; a copy is in results/)
"""
import json
import os
import sys

import laspy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
from evaluation_core import SITES, region  # noqa: E402
from main_evaluation import MET, count, greedy_pairs, ref_of  # noqa: E402

D = 3.5
NSIM = 200
NB = 2000
SEED = 0
NULLS = {"uniform": None, "stems, sigma 5 m": 5.0, "stems, sigma 2.5 m": 2.5}
THRESHOLDS = [(50, 300), (30, 200), (70, 400), (30, 300), (70, 300), (50, 200), (50, 400)]
CROWN_BASE = (0.3, 0.4, 0.5)
STRATA = ("dominant", "intermediate", "suppressed")


def returns_in_crown(ref, base_frac):
    L = laspy.read(ref["las"])
    px, py, pz = np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)
    m = pz >= 1.5
    px, py, pz = px[m], py[m], pz[m]
    rad = np.sqrt(np.maximum(ref["area"], 0.1) / np.pi)
    out = {}
    for b in base_frac:
        base = b * ref["h"]
        n = np.zeros(len(ref["x"]), int)
        for i in range(len(ref["x"])):
            d2 = (px - ref["x"][i]) ** 2 + (py - ref["y"][i]) ** 2
            n[i] = int(np.count_nonzero((d2 <= rad[i] ** 2) & (pz >= base[i]) &
                                        (pz <= ref["h"][i] + 2.0)))
        out[b] = n
    return out


def throw(nd, reg, ref, sigma, rng):
    got = []
    if sigma is None:
        v = reg.vertices
        x0, x1, y0, y1 = v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max()
        while len(got) < nd:
            c = np.c_[rng.uniform(x0, x1, nd * 3), rng.uniform(y0, y1, nd * 3)]
            got.extend(c[reg.contains_points(c)].tolist())
    else:
        st = np.c_[ref["x"], ref["y"]]
        while len(got) < nd:
            c = st[rng.integers(0, len(st), nd * 3)] + rng.normal(0, sigma, (nd * 3, 2))
            got.extend(c[reg.contains_points(c)].tolist())
    return np.array(got[:nd])


def chance_per_stem(nd, reg, ref, sigma, rng):
    p = np.zeros(len(ref["x"]))
    if not nd:
        return p
    for _ in range(NSIM):
        c = throw(nd, reg, ref, sigma, rng)
        for _, j in greedy_pairs(c[:, 0], c[:, 1], ref["x"], ref["y"], D):
            p[j] += 1
    return p / NSIM


def label(n, sup, dom):
    return np.where(n >= dom, "dominant", np.where(n < sup, "suppressed", "intermediate"))


def main():
    data = json.load(open(os.path.join(ROOT, "all_detections.json")))
    keys = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    site_of = np.array([0 if k.startswith("cham") else 1 for k in keys])
    rng = np.random.default_rng(SEED)

    refs = {k: ref_of(k) for k in keys}
    nret = {k: returns_in_crown(refs[k], CROWN_BASE) for k in keys}
    print("returns counted", flush=True)
    hit, chance, nd = {}, {}, {}
    for m in MET:
        base = count(data, keys, m, D)
        hit[m] = {k: np.isin(np.arange(len(refs[k]["x"])), list(b["ok"])) for k, b in zip(keys, base)}
        nd[m] = {k: b["ND"] for k, b in zip(keys, base)}
        chance[m] = {}
        for name, sigma in NULLS.items():
            chance[m][name] = {k: chance_per_stem(nd[m][k], region(refs[k]), refs[k], sigma, rng)
                               for k in keys}
        print(f"chance done for {m}", flush=True)

    # resampling weights: how often each plot enters each resample, stratified by site
    W = np.zeros((NB, len(keys)))
    groups = [np.where(site_of == s)[0] for s in (0, 1)]
    for b in range(NB):
        for g in groups:
            np.add.at(W[b], g[rng.integers(0, len(g), len(g))], 1)

    def summary(mask_of, m, null):
        n = np.array([mask_of[k].sum() for k in keys], float)
        tp = np.array([hit[m][k][mask_of[k]].sum() for k in keys], float)
        pc = np.array([chance[m][null][k][mask_of[k]].sum() for k in keys])
        ex = (tp.sum() - pc.sum()) / n.sum()
        den = W @ n
        ok = den > 0                       # a resample can leave a small stratum empty
        exb = (W[ok] @ (tp - pc)) / den[ok]
        return dict(n=int(n.sum()), recall=round(tp.sum() / n.sum(), 3),
                    chance=round(pc.sum() / n.sum(), 3), excess=round(float(ex), 3),
                    excess_ci=[round(float(np.percentile(exb, 2.5)), 3),
                               round(float(np.percentile(exb, 97.5)), 3)],
                    resamples_used=int(ok.sum()))

    out = {"settings": dict(tolerance=D, chance_replicates=NSIM, bootstrap=NB, seed=SEED,
                            nulls={k: v for k, v in NULLS.items()}),
           "strata": [], "nulls": {}}
    combos = [(s, d, 0.4) for s, d in THRESHOLDS] + [(50, 300, b) for b in CROWN_BASE if b != 0.4]
    for sup, dom, b in combos:
        lab = {k: label(nret[k][b], sup, dom) for k in keys}
        row = dict(suppressed_below=sup, dominant_from=dom, crown_base=b)
        for s in STRATA:
            mask = {k: lab[k] == s for k in keys}
            row[s] = {m: summary(mask, m, "uniform") for m in MET}
            row[s]["n"] = row[s]["SAT"]["n"]
        out["strata"].append(row)
    lab = {k: label(nret[k][0.4], 50, 300) for k in keys}
    for null in NULLS:
        allm = {k: np.ones(len(refs[k]["x"]), bool) for k in keys}
        sup = {k: lab[k] == "suppressed" for k in keys}
        out["nulls"][null] = {"all": {m: summary(allm, m, null) for m in MET},
                              "suppressed": {m: summary(sup, m, null) for m in MET}}
    path = os.path.join(ROOT, "strata_null_sensitivity.json")
    json.dump(out, open(path, "w"), indent=1)

    print("\nSUPPRESSED STRATUM, excess over uniform chance [95% CI]")
    for row in out["strata"]:
        s = row["suppressed"]
        print(f"<{row['suppressed_below']:>3} / >={row['dominant_from']:>3} / base {row['crown_base']}"
              f"  n={s['n']:>4}  " + "  ".join(f"{m} {s[m]['excess']:+.3f} {s[m]['excess_ci']}" for m in MET))
    print("\nALL TREES, excess by null model")
    for null, v in out["nulls"].items():
        a = v["all"]; order = sorted(MET, key=lambda m: -a[m]["excess"])
        print(f"{null:20} " + "  ".join(f"{m} {a[m]['excess']:+.3f} {a[m]['excess_ci']}" for m in MET)
              + "   order: " + " > ".join(order))
        s = v["suppressed"]
        print(f"{'  suppressed':20} " + "  ".join(f"{m} {s[m]['excess']:+.3f} {s[m]['excess_ci']}" for m in MET))
    print("written", path)


if __name__ == "__main__":
    main()
