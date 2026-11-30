"""Matching with tree height as well as horizontal position.

Same protocol as main_evaluation.count + greedy_pairs (region = hull of the stems + 1.5 m,
detections outside discarded, greedy one to one by increasing horizontal distance, ties in
input order), but a pair is only a candidate if the horizontal distance is within d AND a
height criterion holds.

Rules
  none        horizontal only (must reproduce the manuscript)
  a           |h_det - h_ref| <= 3 m
  b           |h_det - h_ref| <= 0.3 * h_ref
  c_eysn      Eysn et al. 2015, Table 4, height part: |dh| < 3 m if h_det <= 15 m,
              |dh| < 4 m if h_det > 15 m (horizontal kept at d)
  c_eysn_full Eysn et al. 2015, Table 4, whole rule: horizontal < 3 / 4 / 5 m for
              h_det <= 10 / <= 15 / > 15 m, and the height part above
  kaartinen   Kaartinen et al. 2012: within 3 m and |dh| < 5 m
  wang3d      Wang et al. 2016 (sphere part only): 3D distance sqrt(D^2 + dh^2) <= 2.5 m

Chance floor: as extra_analyses.chance_plot (uniform in the region, 200 replicates per plot,
the position stream is default_rng(0) consumed in the same order as extra_analyses.py), and
each random detection carries a height drawn with replacement from the heights of the
detections that the method kept in that plot (a separate stream, default_rng([0, 1])).
All rules are scored on the same random sets (common random numbers).

Usage: python3 analysis/height_matching.py
Output: height_matching.json (next to TREELEARN_ROOT; a copy is in results/)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
from evaluation_core import SITES, region  # noqa: E402
from main_evaluation import MET, STRATA, count as count_pub, greedy_pairs as greedy_pub  # noqa: E402
from main_evaluation import metrics, optimal_pairs as optimal_pub, ref_of  # noqa: E402

ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
NB = 2000
NSIM = int(os.environ.get("NSIM", 200))
SEED = 0


# ----------------------------------------------------------------- rules
def eysn_dh(hd):
    return np.where(hd <= 15.0, 3.0, 4.0)


def eysn_d(hd):
    return np.where(hd <= 10.0, 3.0, np.where(hd <= 15.0, 4.0, 5.0))


def rule_mask(name, d, D, hd, hr):
    """Candidate pairs (nd x nr) under each rule."""
    dh = np.abs(hd[:, None] - hr[None, :])
    if name == "none":
        return D <= d
    if name == "a":
        return (D <= d) & (dh <= 3.0)
    if name == "b":
        return (D <= d) & (dh <= 0.3 * hr[None, :])
    if name == "c_eysn":
        return (D <= d) & (dh < eysn_dh(hd)[:, None])
    if name == "c_eysn_full":
        return (D < eysn_d(hd)[:, None]) & (dh < eysn_dh(hd)[:, None])
    if name == "kaartinen":
        return (D <= 3.0) & (dh < 5.0)
    if name == "wang3d":
        return np.hypot(D, dh) <= 2.5
    raise ValueError(name)


# (rule, d) combinations scored everywhere. d is ignored by the rules that fix their own.
COMBOS = [("none", 2.5), ("none", 3.5), ("none", 5.0),
          ("a", 2.5), ("a", 3.5), ("a", 5.0),
          ("b", 3.5), ("c_eysn", 3.5), ("c_eysn_full", None),
          ("kaartinen", None), ("wang3d", None)]


def tag(rule, d):
    return f"{rule}@{d}" if d is not None else rule


# ----------------------------------------------------------------- matching
def greedy(D, ok):
    """Greedy one to one by increasing horizontal distance over the candidate pairs.

    Same as main_evaluation.greedy_pairs when ok = (D <= dmax): np.argwhere gives the
    candidates in row-major order and the stable sort keeps that order for ties.
    """
    cand = np.argwhere(ok)
    if not len(cand):
        return []
    order = np.argsort(D[cand[:, 0], cand[:, 1]], kind="stable")
    ud, ur, out = set(), set(), []
    for i, j in cand[order].tolist():
        if i in ud or j in ur:
            continue
        ud.add(i); ur.add(j); out.append((i, j))
    return out


def greedy_cost(C, ok):
    """Same greedy, but sorted by another cost (alternative order)."""
    cand = np.argwhere(ok)
    if not len(cand):
        return []
    order = np.argsort(C[cand[:, 0], cand[:, 1]], kind="stable")
    ud, ur, out = set(), set(), []
    for i, j in cand[order].tolist():
        if i in ud or j in ur:
            continue
        ud.add(i); ur.add(j); out.append((i, j))
    return out


def optimal(D, ok):
    """Maximum number of pairs among the candidates, then minimum total distance."""
    from scipy.optimize import linear_sum_assignment
    if not ok.any():
        return []
    C = np.where(ok, D, 1e6)
    fi, co = linear_sum_assignment(C)
    return [(int(i), int(j)) for i, j in zip(fi, co) if ok[i, j]]


def pairs_for(dx, dy, dh, ref, rule, d):
    if not len(dx) or not len(ref["x"]):
        return []
    D = np.hypot(dx[:, None] - ref["x"][None, :], dy[:, None] - ref["y"][None, :])
    return greedy(D, rule_mask(rule, d, D, dh, ref["h"]))


# ----------------------------------------------------------------- aggregation
def pooled(rows, idx):
    tp, nd, nr, tc = (sum(rows[i][c] for i in idx) for c in ("TP", "ND", "NR", "TPc"))
    r, p, f = metrics(tp, nr, nd)
    return r, p, f, (tp - tc) / nr if nr else 0.0


def resamples(site_of, keys, stratified, rng):
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(site_of[k], []).append(i)
    for _ in range(NB):
        if stratified:
            yield [g[j] for g in groups.values() for j in rng.integers(0, len(g), len(g))]
        else:
            yield list(rng.integers(0, len(keys), len(keys)))


def q(v, lo=2.5, hi=97.5):
    return [round(float(np.percentile(v, lo)), 3), round(float(np.percentile(v, hi)), 3)]


def r3(x):
    return round(float(x), 3)


# ----------------------------------------------------------------- main
def main():
    t0 = time.time()
    data = json.load(open(os.path.join(ROOT, "all_detections.json")))
    keys = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    site_of = {f"{s}/{p}": n for s, n, ps in SITES for p in ps}
    refs = {k: ref_of(k) for k in keys}
    print(f"references loaded in {time.time() - t0:.0f} s", flush=True)

    # detections kept inside the region, exactly as main_evaluation.count
    kept = {}
    for m in MET:
        for k in keys:
            d = data["detections"][k][m]
            x, y, h = np.array(d["x"], float), np.array(d["y"], float), np.array(d["h"], float)
            inside = region(refs[k], 1.5).contains_points(np.c_[x, y]) if len(x) \
                else np.zeros(0, bool)
            kept[(m, k)] = (x[inside], y[inside], h[inside])

    out = {"settings": dict(rules=[tag(*c) for c in COMBOS], bootstrap=NB,
                            chance_replicates=NSIM, seed=SEED,
                            height_stream="default_rng([0, 1]), heights drawn with "
                                          "replacement from the kept detections of the "
                                          "method in the plot")}

    # ---------- 0. sanity: no height criterion == published code
    print("\n0. SANITY CHECK (no height criterion vs main_evaluation)")
    sanity = {}
    for m in MET:
        for d in (2.5, 3.5, 5.0):
            pub = count_pub(data, keys, m, d)
            mine_tp = 0
            same = True
            for k, p in zip(keys, pub):
                x, y, h = kept[(m, k)]
                pr = pairs_for(x, y, h, refs[k], "none", d)
                pr_pub = greedy_pub(x, y, refs[k]["x"], refs[k]["y"], d)
                same &= (pr == pr_pub) and len(x) == p["ND"]
                mine_tp += len(pr)
            sanity[f"{m}@{d}"] = dict(TP_mine=mine_tp, TP_pub=sum(p["TP"] for p in pub),
                                      identical_pairs=bool(same))
        print(f"  {m:11} " + "  ".join(
            f"{d}: {sanity[f'{m}@{d}']['TP_mine']} vs {sanity[f'{m}@{d}']['TP_pub']}"
            f" {'ok' if sanity[f'{m}@{d}']['identical_pairs'] else 'DIFF'}"
            for d in (2.5, 3.5, 5.0)), flush=True)
    out["sanity_pairs"] = sanity

    # ---------- 1. observed matches under every rule
    obs = {}   # (m, combo) -> list per key of dict(TP, ND, NR, ok, pairs)
    for m in MET:
        for rule, d in COMBOS:
            lst = []
            for k in keys:
                x, y, h = kept[(m, k)]
                pr = pairs_for(x, y, h, refs[k], rule, d)
                lst.append(dict(TP=len(pr), ND=len(x), NR=len(refs[k]["x"]),
                                ok={j for _, j in pr}, pairs=pr))
            obs[(m, tag(rule, d))] = lst

    # ---------- 2. height check on the pairs accepted at 3.5 m without height
    print("\n2. HEIGHT CHECK: h_det - h_ref over the pairs accepted at 3.5 m, no height rule")
    hc = {}
    for gname, gkeys in (("Chamrousse", [k for k in keys if k.startswith("cham")]),
                         ("Pellizzano", [k for k in keys if k.startswith("pell")]),
                         ("Both sites", keys)):
        hc[gname] = {}
        for m in MET:
            dh, hr_all, hd_all, strat = [], [], [], []
            for k in gkeys:
                i = keys.index(k)
                x, y, h = kept[(m, k)]
                hd_all.extend(h.tolist())
                for a, b in obs[(m, "none@3.5")][i]["pairs"]:
                    dh.append(h[a] - refs[k]["h"][b]); hr_all.append(refs[k]["h"][b])
                    strat.append(refs[k]["stratum"][b])
            dh, hr_all, hd_all, strat = map(np.array, (dh, hr_all, hd_all, strat))
            row = dict(pairs=int(len(dh)), median=r3(np.median(dh)),
                       p25=r3(np.percentile(dh, 25)), p75=r3(np.percentile(dh, 75)),
                       p5=r3(np.percentile(dh, 5)), p95=r3(np.percentile(dh, 95)),
                       mad=r3(np.median(np.abs(dh - np.median(dh)))),
                       frac_abs_le3=r3(np.mean(np.abs(dh) <= 3)),
                       frac_det_taller_gt3=r3(np.mean(dh > 3)),
                       frac_det_lower_gt3=r3(np.mean(dh < -3)),
                       frac_rel_le30=r3(np.mean(np.abs(dh) <= 0.3 * hr_all)),
                       h_det_kept=dict(min=r3(hd_all.min()), p5=r3(np.percentile(hd_all, 5)),
                                       median=r3(np.median(hd_all)), max=r3(hd_all.max())),
                       by_stratum={s: dict(pairs=int((strat == s).sum()),
                                           median=r3(np.median(dh[strat == s])) if (strat == s).any() else None,
                                           frac_abs_le3=r3(np.mean(np.abs(dh[strat == s]) <= 3)) if (strat == s).any() else None)
                                   for s in STRATA})
            hc[gname][m] = row
        href = np.concatenate([refs[k]["h"] for k in gkeys])
        hc[gname]["reference_h"] = dict(min=r3(href.min()), median=r3(np.median(href)),
                                        max=r3(href.max()), n=int(len(href)))
    for gname in hc:
        print(f"  {gname}: field h median {hc[gname]['reference_h']['median']} "
              f"(min {hc[gname]['reference_h']['min']}, max {hc[gname]['reference_h']['max']})")
        for m in MET:
            v = hc[gname][m]
            print(f"    {m:11} n {v['pairs']:>4}  median {v['median']:+.2f}  IQR [{v['p25']:+.2f}, "
                  f"{v['p75']:+.2f}]  5-95 [{v['p5']:+.2f}, {v['p95']:+.2f}]  |dh|<=3 {v['frac_abs_le3']:.3f}"
                  f" (>+3 {v['frac_det_taller_gt3']:.3f}, <-3 {v['frac_det_lower_gt3']:.3f})"
                  f"  <=30% {v['frac_rel_le30']:.3f}  h_det kept median {v['h_det_kept']['median']}"
                  f" min {v['h_det_kept']['min']}")
    out["height_check"] = hc

    # ---------- 3. chance floor under every rule, same random sets for all rules
    print("\n3. CHANCE FLOOR", flush=True)
    rng = np.random.default_rng(SEED)            # positions: same stream as extra_analyses
    rng_h = np.random.default_rng([SEED, 1])     # heights of the random detections
    chance = {}                                   # (m, combo) -> per key dict(TP, strata)
    for m in MET:
        tm = time.time()
        for c in COMBOS:
            chance[(m, tag(*c))] = []
        for i, k in enumerate(keys):
            ref = refs[k]
            nd = obs[(m, "none@3.5")][i]["ND"]
            acc = {tag(*c): {"TP": 0.0, **{s: 0.0 for s in STRATA}} for c in COMBOS}
            if nd:
                reg = region(ref)
                v = reg.vertices
                x0, x1, y0, y1 = v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max()
                hpool = kept[(m, k)][2]
                for _ in range(NSIM):
                    got = []
                    while len(got) < nd:
                        cc = np.c_[rng.uniform(x0, x1, nd * 3), rng.uniform(y0, y1, nd * 3)]
                        got.extend(cc[reg.contains_points(cc)].tolist())
                    cc = np.array(got[:nd])
                    hh = hpool[rng_h.integers(0, len(hpool), nd)]
                    D = np.hypot(cc[:, 0][:, None] - ref["x"][None, :],
                                 cc[:, 1][:, None] - ref["y"][None, :])
                    for rule, d in COMBOS:
                        pr = greedy(D, rule_mask(rule, d, D, hh, ref["h"]))
                        a = acc[tag(rule, d)]
                        a["TP"] += len(pr)
                        for _, j in pr:
                            a[ref["stratum"][j]] += 1
            for t, a in acc.items():
                chance[(m, t)].append({kk: vv / NSIM for kk, vv in a.items()})
        print(f"  chance done for {m} in {time.time() - tm:.0f} s", flush=True)

    # ---------- 4. rows per method and rule, pooled metrics with intervals
    groups = [(n, [i for i, k in enumerate(keys) if site_of[k] == n]) for _, n, _ in SITES]
    groups.append(("Both sites", list(range(len(keys)))))
    rows = {}
    for m in MET:
        for c in COMBOS:
            t = tag(*c)
            rw = []
            for i, k in enumerate(keys):
                o, ch = obs[(m, t)][i], chance[(m, t)][i]
                ref = refs[k]
                st = {s: dict(n=int((ref["stratum"] == s).sum()),
                              TP=sum(1 for j in o["ok"] if ref["stratum"][j] == s),
                              TPc=ch[s]) for s in STRATA}
                rw.append(dict(TP=o["TP"], ND=o["ND"], NR=o["NR"], TPc=ch["TP"], strata=st))
            rows[(m, t)] = rw

    res = {}
    for c in COMBOS:
        t = tag(*c)
        res[t] = {"pooled": {}, "sat_minus": {}, "ranking": {}, "strata": {}}
        for gname, idx in groups:
            sub = [keys[i] for i in idx]
            strat = gname == "Both sites"
            res[t]["pooled"][gname] = {}
            for m in MET:
                rw = [rows[(m, t)][i] for i in idx]
                r, p, f, x = pooled(rw, range(len(rw)))
                boots = {"recall": [], "precision": [], "f1": [], "excess": []}
                rr = np.random.default_rng(SEED)
                for s in resamples(site_of, sub, strat, rr):
                    for cc, val in zip(boots, pooled(rw, s)):
                        boots[cc].append(val)
                res[t]["pooled"][gname][m] = dict(
                    TP=sum(w["TP"] for w in rw), ND=sum(w["ND"] for w in rw),
                    NR=sum(w["NR"] for w in rw),
                    recall=r3(r), precision=r3(p), f1=r3(f), excess=r3(x), chance=r3(r - x),
                    **{cc + "_ci": q(v) for cc, v in boots.items()})
            pg = res[t]["pooled"][gname]
            res[t]["ranking"][gname] = {
                crit: [m for m in sorted(MET, key=lambda mm: -pg[mm][crit])]
                for crit in ("recall", "f1", "excess")}
            res[t]["sat_minus"][gname] = {}
            for m in MET:
                if m == "SAT":
                    continue
                a_rows = [rows[("SAT", t)][i] for i in idx]
                b_rows = [rows[(m, t)][i] for i in idx]
                ra, _, fa, xa = pooled(a_rows, range(len(idx)))
                rb, _, fb, xb = pooled(b_rows, range(len(idx)))
                rr = np.random.default_rng(SEED)
                dd = {"recall": [], "f1": [], "excess": []}
                for s in resamples(site_of, sub, strat, rr):
                    A, B = pooled(a_rows, s), pooled(b_rows, s)
                    dd["recall"].append(A[0] - B[0]); dd["f1"].append(A[2] - B[2])
                    dd["excess"].append(A[3] - B[3])
                res[t]["sat_minus"][gname][m] = dict(
                    recall=r3(ra - rb), f1=r3(fa - fb), excess=r3(xa - xb),
                    stratified=strat,
                    **{cc + "_ci95": q(v) for cc, v in dd.items()},
                    f1_ci90=q(dd["f1"], 5, 95))
        # strata, both sites, excess with stratified plot resampling
        W = np.zeros((NB, len(keys)))
        sidx = [np.array([i for i, k in enumerate(keys) if site_of[k] == n]) for _, n, _ in SITES]
        rw_ = np.random.default_rng(SEED)
        for b in range(NB):
            for g in sidx:
                np.add.at(W[b], g[rw_.integers(0, len(g), len(g))], 1)
        for s in STRATA:
            n = np.array([rows[("SAT", t)][i]["strata"][s]["n"] for i in range(len(keys))], float)
            res[t]["strata"][s] = {"n": int(n.sum())}
            for m in MET:
                tp = np.array([rows[(m, t)][i]["strata"][s]["TP"] for i in range(len(keys))], float)
                tc = np.array([rows[(m, t)][i]["strata"][s]["TPc"] for i in range(len(keys))], float)
                # einsum instead of @: numpy 2.2 with Accelerate raises spurious
                # floating point warnings in matmul on macOS (values are correct)
                den = np.einsum("bk,k->b", W, n)
                ok = den > 0
                exb = np.einsum("bk,k->b", W[ok], tp - tc) / den[ok]
                res[t]["strata"][s][m] = dict(TP=int(tp.sum()), recall=r3(tp.sum() / n.sum()),
                                              chance=r3(tc.sum() / n.sum()),
                                              excess=r3((tp.sum() - tc.sum()) / n.sum()),
                                              excess_ci=q(exb))
    out["results"] = res

    # ---------- 5. alternative orders for rule a at 3.5 m (no chance floor)
    alt = {}
    for order in ("combined_cost", "optimal"):
        alt[order] = {}
        per = {}
        for m in MET:
            lst = []
            for k in keys:
                x, y, h = kept[(m, k)]
                ref = refs[k]
                if not len(x):
                    lst.append(dict(TP=0, ND=0, NR=len(ref["x"]), TPc=0.0)); continue
                D = np.hypot(x[:, None] - ref["x"][None, :], y[:, None] - ref["y"][None, :])
                ok = rule_mask("a", 3.5, D, h, ref["h"])
                if order == "combined_cost":
                    dh = np.abs(h[:, None] - ref["h"][None, :])
                    pr = greedy_cost((D / 3.5) ** 2 + (dh / 3.0) ** 2, ok)
                else:
                    pr = optimal(D, ok)
                lst.append(dict(TP=len(pr), ND=len(x), NR=len(ref["x"]), TPc=0.0))
            per[m] = lst
            r, p, f, _ = pooled(lst, range(len(lst)))
            alt[order][m] = dict(TP=sum(w["TP"] for w in lst), recall=r3(r), precision=r3(p), f1=r3(f))
        ra, _, fa, _ = pooled(per["SAT"], range(len(keys)))
        rb, _, fb, _ = pooled(per["AMS3D"], range(len(keys)))
        rr = np.random.default_rng(SEED)
        dr, df = [], []
        for s in resamples(site_of, keys, True, rr):
            A, B = pooled(per["SAT"], s), pooled(per["AMS3D"], s)
            dr.append(A[0] - B[0]); df.append(A[2] - B[2])
        alt[order]["SAT_minus_AMS3D"] = dict(recall=r3(ra - rb), f1=r3(fa - fb),
                                             recall_ci95=q(dr), f1_ci95=q(df))
    # optimal assignment without height, to reproduce the manuscript's 0.701 etc.
    alt["optimal_no_height_check"] = {
        m: sum(len(optimal_pub(kept[(m, k)][0], kept[(m, k)][1], refs[k]["x"], refs[k]["y"], 3.5))
               for k in keys) for m in MET}
    out["alternative_orders_rule_a_3.5"] = alt

    path = os.path.join(ROOT, "height_matching.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)

    # ---------- print summary
    print("\n4. POOLED, BOTH SITES  (TP  R  P  F1 | chance  excess [95% CI])")
    for c in COMBOS:
        t = tag(*c)
        print(f"  {t}")
        for m in MET:
            v = res[t]["pooled"]["Both sites"][m]
            print(f"    {m:11} {v['TP']:>4}  {v['recall']:.3f}  {v['precision']:.3f}  {v['f1']:.3f} | "
                  f"{v['chance']:.3f}  {v['excess']:+.3f} {v['excess_ci']}")
        sm = res[t]["sat_minus"]["Both sites"]["AMS3D"]
        print(f"    SAT-AMS3D  R {sm['recall']:+.3f} {sm['recall_ci95']}  F1 {sm['f1']:+.3f} "
              f"{sm['f1_ci95']} (90% {sm['f1_ci90']})  X {sm['excess']:+.3f} {sm['excess_ci95']}")
        rk = res[t]["ranking"]["Both sites"]
        print(f"    rank R: {' > '.join(rk['recall'])} | F1: {' > '.join(rk['f1'])} | "
              f"X: {' > '.join(rk['excess'])}")
        for gname in ("Chamrousse", "Pellizzano"):
            pg = res[t]["pooled"][gname]
            print(f"    {gname:10} " + "  ".join(
                f"{m} {pg[m]['recall']:.3f}/{pg[m]['f1']:.3f}/{pg[m]['excess']:+.3f}" for m in MET))
        st = res[t]["strata"]["suppressed"]
        print("    suppressed excess: " + "  ".join(
            f"{m} {st[m]['excess']:+.3f} {st[m]['excess_ci']}" for m in MET))
    print("\n5. ALTERNATIVE ORDERS, rule a at 3.5 m")
    for order in ("combined_cost", "optimal"):
        print(f"  {order}: " + "  ".join(f"{m} {alt[order][m]['TP']} {alt[order][m]['recall']:.3f}/"
                                         f"{alt[order][m]['f1']:.3f}" for m in MET)
              + f"  SAT-AMS3D {alt[order]['SAT_minus_AMS3D']}")
    print(f"  optimal, no height (check): {alt['optimal_no_height_check']}")
    print(f"\nsaved to {path}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
