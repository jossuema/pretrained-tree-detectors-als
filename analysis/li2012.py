"""Li et al. (2012) point cloud region growing, as a sixth detector with no tuning at all.

Li, W., Guo, Q., Jakubowski, M. K., Kelly, M. (2012). A new method for segmenting
individual trees from the lidar point cloud. Photogrammetric Engineering & Remote Sensing
78(1): 75-84.

Written from the published algorithm as the R package lidR implements it in li2012(), with
lidR's default parameters: dt1 = 1.5 m, dt2 = 2 m, R = 2 m, Zu = 15 m, hmin = 2 m,
speed_up = 10 m. No parameter is chosen on the evaluated plots, so the method is
independent of the reference and of every author of the study. R is not available here,
so the algorithm is ported, not called, and its output was not compared with lidR's. The
local maximum step follows lidR's code (src/LAS.cpp at commit f40d4688 of r-lidar/lidR, head of master and
version 4.3.4, read on 14 Dec 2026): segment_trees() passes R to filter_local_maxima() as the window size, and that
function halves it (hws = ws/2) and searches a circle of radius hws. So with R = 2 a point
is compared with the points within 1 m, although the documentation calls R a "search
radius". The port works as follows:

  * The points are sorted by height, highest first (ties keep the file order).
  * Each point is flagged once as a local maximum if no point within R/2 (2D) comes
    before it in that order, as in lidR's code. Reading R as the radius of the window, as
    the documentation words it, is kept as a check (--lm-radius).
  * Iteration: the highest point left is the top of a new tree and goes to P; the other
    points left within speed_up (2D) of it are visited by decreasing height, and each one,
    u, is compared with the points already visited: dmin1 is its 2D distance to P, dmin2
    to N (a dummy point 100 m away in x and y keeps N from being empty), and dt is dt2 if
    u is higher than Zu and dt1 otherwise.
        u a local maximum:  N if dmin1 > dt or dmin1 > dmin2, P otherwise
        u not a maximum:    P if dmin1 <= dmin2, N otherwise
    P becomes a tree; N and the points beyond speed_up stay for the next iteration.
  * The loop stops when the highest point left is lower than hmin. Points lower than hmin
    are not removed beforehand: they join a tree when its region grows over them, as in
    lidR, and the rest stay unsegmented.

Since every point visited goes to P or N, dmin1 <= dmin2 holds exactly when the nearest
point visited before u (or one of them, if several lie at the same distance) is in P. So
P is the set of points reachable from the top through "nearest earlier point" links, cut
at the local maxima that lie farther than dt from that point. li2012() computes those links
with a k-d tree and the reachable set with a graph search, which gives the same result
as visiting the points one by one (li2012_reference(), a direct port kept for the tests)
at a fraction of the cost. Coordinates are passed as integers of the LAS grid (1 cm), so
equal distances are exactly equal and ties follow lidR's rule (dmin1 <= dmin2 goes to P).

Each segment is then treated like a network instance (evaluation_core.det_sat): segments
of fewer than MIN_PTS points are dropped and the detection is the highest point.

The input is the height-normalised cloud that the networks received, the one on which the
study measures density (gather_detections.py): IRSTEA_dataset/las/full_las/ for
Chamrousse and trento_dataset/las/ for Pellizzano, every point, ground included.

Output: one JSON per plot in TREELEARN_ROOT/li2012_output/ (li2012_output_lm_radius/ for
the check; private: it holds detection
coordinates and never goes into results/).

Usage:
    python3 analysis/li2012.py --test                   # synthetic crowns, direct port, real crops
    python3 analysis/li2012.py --plots cham/1b          # one plot, timed
    python3 analysis/li2012.py --workers 8              # every plot not done yet
    python3 analysis/li2012.py --workers 8 --lm-radius   # check: R as window radius
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
from evaluation_core import BASE as DATA, MIN_PTS, SITES, hull_area  # noqa: E402

# lidR defaults of li2012()
DT1, DT2, R, ZU, HMIN, SPEED_UP = 1.5, 2.0, 2.0, 15.0, 2.0, 10.0
DUMMY = 100.0         # lidR's dummy point in N, this many metres away in x and in y
OUT = os.path.join(ROOT, "li2012_output")


# ----------------------------------------------------------------- the algorithm
def sort_order(z):
    """Highest first; points of equal height keep their file order."""
    return np.lexsort((np.arange(len(z)), -np.asarray(z)))


def local_maxima(pts, radius):
    """pts sorted in processing order. True where no point within radius (2D, inclusive)
    comes earlier. Only the first point of each grid cell of side radius/sqrt(2) can
    qualify, because any two points of a cell are closer than radius."""
    n = len(pts)
    lm = np.zeros(n, bool)
    if n == 0:
        return lm
    cell = radius / np.sqrt(2.0)
    ij = np.floor((pts - pts.min(0)) / cell).astype(np.int64)
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    _, first = np.unique(key, return_index=True)        # first occurrence = earliest rank
    tree = cKDTree(pts)
    for s in range(0, len(first), 4000):
        cand = first[s:s + 4000]
        balls = tree.query_ball_point(pts[cand], radius)
        lens = np.fromiter((len(b) for b in balls), np.int64, len(balls))
        flat = np.fromiter((j for b in balls for j in b), np.int64, int(lens.sum()))
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        lm[cand] = np.minimum.reduceat(flat, starts) == cand
    return lm


def nearest_earlier(pts, k0=8):
    """For every point i > 0: the distance to the nearest point j < i, and every such j at
    exactly that distance. Returns dmin and the (parent, child) links."""
    m = len(pts)
    dmin = np.full(m, np.inf)
    par, chi = [], []
    if m < 2:
        return dmin, np.zeros(0, np.int64), np.zeros(0, np.int64)
    tree = cKDTree(pts)
    todo = np.arange(1, m)
    k = k0
    while len(todo):
        kk = min(k, m)
        if kk < m and kk > 512:            # a few points with no earlier neighbour nearby
            for i in todo:
                d = np.hypot(*(pts[:i] - pts[i]).T)
                dmin[i] = d.min()
                js = np.flatnonzero(d == dmin[i])
                par.append(js); chi.append(np.full(len(js), i))
            break
        d, j = tree.query(pts[todo], k=kk)
        d, j = d.reshape(len(todo), kk), j.reshape(len(todo), kk)
        earlier = j < todo[:, None]
        has = earlier.any(1)
        first = earlier.argmax(1)
        rows = np.arange(len(todo))
        dfirst = np.where(has, d[rows, first], np.inf)
        # every point at distance dfirst is among those returned if a farther one was too
        done = has if kk == m else has & (d[:, -1] > dfirst)
        r = np.flatnonzero(done)
        tie = earlier[r] & (d[r] == dfirst[r, None])
        a, b = np.nonzero(tie)
        par.append(j[r][a, b]); chi.append(todo[r][a])
        dmin[todo[r]] = dfirst[r]
        todo = todo[~done]
        k *= 8
    return dmin, np.concatenate(par).astype(np.int64), np.concatenate(chi).astype(np.int64)


def grow(pts, lm, dt):
    """Points of the local set (processing order, top first) that end in P."""
    m = len(pts)
    inP = np.zeros(m, bool)
    inP[0] = True
    if m == 1:
        return inP
    dmin, par, chi = nearest_earlier(pts)
    keep = ~lm | (dmin <= dt)
    s = keep[chi]
    G = csr_matrix((np.ones(int(s.sum()), np.int8), (par[s], chi[s])), shape=(m, m))
    inP[breadth_first_order(G, 0, directed=True, return_predecessors=False)] = True
    return inP


def li2012(x, y, z, dt1=DT1, dt2=DT2, R=R, Zu=ZU, hmin=HMIN, speed_up=SPEED_UP, unit=1.0,
           lm_diameter=True):
    """Tree label of every point (0 = not segmented), in the input order.

    x and y are in units of `unit` metres (pass the integer LAS grid and its scale for
    exact ties); z and the parameters are in metres."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    n = len(z)
    order = sort_order(z)
    pts = np.c_[x[order], y[order]]
    zs = z[order]
    rad = (R / 2.0 if lm_diameter else R) / unit
    lm = local_maxima(pts, rad) if R > 0 else np.ones(n, bool)
    dt = np.where(zs > Zu, dt2, dt1) / unit
    tree = cKDTree(pts)
    alive = np.ones(n, bool)
    lab = np.zeros(n, np.int64)
    top, k = 0, 0
    while True:
        while top < n and not alive[top]:
            top += 1
        if top >= n or zs[top] < hmin:
            break
        idx = np.asarray(tree.query_ball_point(pts[top], speed_up / unit), np.int64)
        idx = np.sort(idx[alive[idx]])
        mem = idx[grow(pts[idx], lm[idx], dt[idx])]
        k += 1
        lab[mem] = k
        alive[mem] = False
    out = np.zeros(n, np.int64)
    out[order] = lab
    return out


def li2012_reference(x, y, z, dt1=DT1, dt2=DT2, R=R, Zu=ZU, hmin=HMIN, speed_up=SPEED_UP,
                     unit=1.0, lm_diameter=True):
    """Direct port of the point by point loop, O(n^2) per tree. Only for the tests."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    n = len(z)
    order = sort_order(z)
    X, Y, Z = x[order], y[order], z[order]
    rad2 = ((R / 2.0 if lm_diameter else R) / unit) ** 2
    lm = np.array([R <= 0 or not np.any((X[:i] - X[i]) ** 2 + (Y[:i] - Y[i]) ** 2 <= rad2)
                   for i in range(n)])
    su2 = (speed_up / unit) ** 2
    lab = np.zeros(n, np.int64)
    U = list(range(n))
    k = 0
    PX, PY, NX, NY = (np.empty(n + 1) for _ in range(4))     # the P and N groups
    while U:
        t = U[0]
        if Z[t] < hmin:
            break
        P = [t]
        PX[0], PY[0], nP = X[t], Y[t], 1
        NX[0], NY[0], nN = X[t] + DUMMY / unit, Y[t] + DUMMY / unit, 1
        keepN = []
        for u in U[1:]:
            if (X[u] - X[t]) ** 2 + (Y[u] - Y[t]) ** 2 > su2:
                keepN.append(u)
                continue
            d1 = np.min((PX[:nP] - X[u]) ** 2 + (PY[:nP] - Y[u]) ** 2)
            d2 = np.min((NX[:nN] - X[u]) ** 2 + (NY[:nN] - Y[u]) ** 2)
            dt2_ = ((dt2 if Z[u] > Zu else dt1) / unit) ** 2
            to_n = (d1 > dt2_ or d1 > d2) if lm[u] else d1 > d2
            if to_n:
                NX[nN], NY[nN] = X[u], Y[u]
                nN += 1
                keepN.append(u)
            else:
                PX[nP], PY[nP] = X[u], Y[u]
                nP += 1
                P.append(u)
        k += 1
        lab[P] = k
        U = keepN
    out = np.zeros(n, np.int64)
    out[order] = lab
    return out


def detections(x, y, z, lab):
    """Like evaluation_core.det_sat: segments of MIN_PTS points or more, apex = highest
    point (the first in file order among equal heights), height and hull area."""
    seg = lab > 0
    idx = np.flatnonzero(seg)
    o = idx[np.lexsort((idx, -z[idx], lab[idx]))]       # by segment, highest first
    labs, start, size = np.unique(lab[o], return_index=True, return_counts=True)
    X, Y, H, A = [], [], [], []
    for s, c in zip(start, size):
        if c < MIN_PTS:
            continue
        mem = o[s:s + c]
        X.append(float(x[mem[0]])); Y.append(float(y[mem[0]])); H.append(float(z[mem[0]]))
        A.append(hull_area(np.c_[x[mem], y[mem]]))
    return dict(x=X, y=Y, h=H, area=A), dict(segments=int(len(labs)),
                                              kept=len(X), unsegmented=int((~seg).sum()))


# ----------------------------------------------------------------- tests
def cone_scene(trees, density=30.0, ground=True, seed=0, extent=None):
    """Points on the surface of cone-shaped crowns (x0, y0, top height, crown radius,
    crown depth) and on flat ground, on a 1 cm grid. Returns x, y (cm), z (m), tree id."""
    rng = np.random.default_rng(seed)
    X, Y, Z, T = [], [], [], []
    for t, (x0, y0, ht, rc, depth) in enumerate(trees, 1):
        nk = int(density * np.pi * rc ** 2)
        r = rc * np.sqrt(rng.uniform(0, 1, nk))
        a = rng.uniform(0, 2 * np.pi, nk)
        X.append(x0 + r * np.cos(a)); Y.append(y0 + r * np.sin(a))
        Z.append(ht - depth * r / rc + rng.normal(0, 0.05, nk)); T.append(np.full(nk, t))
    if ground:
        lo, hi = extent if extent else (-6.0, 16.0)
        ng = int(density * 0.2 * (hi - lo) ** 2)
        X.append(rng.uniform(lo, hi, ng)); Y.append(rng.uniform(lo, hi, ng))
        Z.append(np.abs(rng.normal(0, 0.05, ng))); T.append(np.zeros(ng, int))
    x, y, z, t = (np.concatenate(v) for v in (X, Y, Z, T))
    return np.round(x * 100), np.round(y * 100), np.round(z, 2), t


def separation(lab, t):
    """For each crown: the segment holding most of its points and the share it holds,
    and the share of that segment's crown points that belong to the crown (purity)."""
    rows = []
    for k in np.unique(t[t > 0]):
        s = lab[t == k]
        best = np.bincount(s[s > 0]).argmax() if np.any(s > 0) else 0
        crown_pts = (lab == best) & (t > 0)
        rows.append(dict(tree=int(k), segment=int(best), share=float(np.mean(s == best)),
                         purity=float(np.mean(t[crown_pts] == k)) if best else 0.0))
    return rows


def self_test(verbose=True):
    """Synthetic crowns, and the fast version against the direct port."""
    scenes = {
        # three separated cones: 7 to 8 m between tops, 1.5 m or more between crown edges
        "three separated cones": [(0, 0, 18, 2.5, 8), (7.5, 0, 14, 2.0, 6), (3.5, 7, 22, 3.0, 10)],
        # two crowns whose edges touch (tops 5 m apart, radii 2.5 m), unequal heights
        "two touching cones": [(0, 0, 20, 2.5, 9), (5, 0, 16, 2.5, 7)],
    }
    out = {}
    for name, trees in scenes.items():
        x, y, z, t = cone_scene(trees)
        lab = li2012(x, y, z, unit=0.01)
        ref = li2012_reference(x, y, z, unit=0.01)
        d, info = detections(x / 100, y / 100, z, lab)
        sep = separation(lab, t)
        tops = [(tr[0], tr[1]) for tr in trees]
        err = [float(min(np.hypot(dx - a, dy - b) for dx, dy in zip(d["x"], d["y"])))
               for a, b in tops]
        out[name] = dict(points=len(z), crowns=len(trees), detections=info["kept"],
                         identical_to_reference=bool(np.array_equal(lab, ref)),
                         crowns_in_distinct_segments=len({r["segment"] for r in sep}) == len(trees),
                         min_share=round(min(r["share"] for r in sep), 3),
                         min_purity=round(min(r["purity"] for r in sep), 3),
                         max_apex_error_m=round(max(err), 3))
        if verbose:
            print(f"  {name}: {out[name]}")
        assert out[name]["identical_to_reference"], name
        assert out[name]["detections"] == len(trees), name
        assert out[name]["crowns_in_distinct_segments"], name
        assert out[name]["min_share"] >= 0.95 and out[name]["min_purity"] >= 0.95, name
        assert out[name]["max_apex_error_m"] <= 0.5, name
    # fast against direct port on a dense random canopy with many ties (5 cm grid), with
    # a short speed_up so that the radius matters, and with R read as a radius
    rng = np.random.default_rng(1)
    trees = [(rng.uniform(0, 12), rng.uniform(0, 12), rng.uniform(5, 25), rng.uniform(1, 3),
              rng.uniform(2, 8)) for _ in range(12)]
    x, y, z, _ = cone_scene(trees, density=25, seed=2, extent=(-2, 14))
    x, y = np.round(x / 5) * 5, np.round(y / 5) * 5
    for kw in (dict(), dict(speed_up=3.0), dict(lm_diameter=False), dict(R=0.0)):
        a = li2012(x, y, z, unit=0.01, **kw)
        b = li2012_reference(x, y, z, unit=0.01, **kw)
        same = bool(np.array_equal(a, b))
        out[f"random canopy {kw or 'defaults'}"] = dict(points=len(z), segments=int(a.max()),
                                                       identical_to_reference=same)
        if verbose:
            print(f"  random canopy {kw or 'defaults'}: {len(z)} points, {a.max()} segments, "
                  f"identical to the direct port: {same}")
        assert same, kw
    return out


def real_crop_check(verbose=True):
    """Fast version against the direct port on squares cut from four real plots (12 m in
    Chamrousse, 8 m in Pellizzano, where the cloud is denser), at the centre of each tile.
    Needs the private data; returns only counts."""
    import laspy
    out = {}
    for key, side in (("cham/1", 12.0), ("cham/4", 12.0), ("pell/p4", 8.0), ("pell/p7", 8.0)):
        L = laspy.read(model_cloud(*key.split("/")))
        X, Y = np.asarray(L.X, np.int64), np.asarray(L.Y, np.int64)
        x, y, z = np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)
        m = (np.abs(x - np.median(x)) <= side / 2) & (np.abs(y - np.median(y)) <= side / 2)
        xx, yy = (X[m] - X[m].min()).astype(float), (Y[m] - Y[m].min()).astype(float)
        for kw in (dict(), dict(speed_up=4.0), dict(lm_diameter=False)):
            a = li2012(xx, yy, z[m], unit=float(L.header.scales[0]), **kw)
            b = li2012_reference(xx, yy, z[m], unit=float(L.header.scales[0]), **kw)
            name = f"{key} {side:.0f} m square {kw or 'defaults'}"
            out[name] = dict(points=int(m.sum()), segments=int(a.max()),
                             identical_to_reference=bool(np.array_equal(a, b)))
            if verbose:
                print(f"  {name}: {out[name]}")
            assert out[name]["identical_to_reference"], name
    return out


# ----------------------------------------------------------------- plots
def model_cloud(site, plot):
    """The cloud each network received (as gather_detections.py)."""
    if site == "cham":
        return os.path.join(DATA, "IRSTEA_dataset", "las", "full_las", f"las{plot}.las")
    return os.path.join(DATA, "trento_dataset", "las", f"{plot}.las")


def out_path(key, lm_diameter=True):
    s, p = key.split("/")
    return os.path.join(OUT + ("" if lm_diameter else "_lm_radius"), f"{s}_{p}.json")


def segment_plot(key, lm_diameter=True):
    import laspy
    site, plot = key.split("/")
    L = laspy.read(model_cloud(site, plot))
    sx, sy = L.header.scales[:2]
    assert sx == sy
    X, Y = np.asarray(L.X, np.int64), np.asarray(L.Y, np.int64)
    x, y, z = np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)
    t0 = time.process_time()
    lab = li2012((X - X.min()).astype(float), (Y - Y.min()).astype(float), z, unit=float(sx),
                 lm_diameter=lm_diameter)
    cpu = time.process_time() - t0
    det, info = detections(x, y, z, lab)
    cls = np.asarray(L.classification)
    res = dict(plot=key, cloud=os.path.relpath(model_cloud(site, plot), DATA), points=len(z),
               points_above_hmin=int((z >= HMIN).sum()),
               noise_points_above_hmin=int(((cls == 7) & (z >= HMIN)).sum()),
               cpu_seconds=round(cpu, 1), **info,
               parameters=dict(dt1=DT1, dt2=DT2, R=R, Zu=ZU, hmin=HMIN, speed_up=SPEED_UP,
                               min_pts=MIN_PTS, lm_window="diameter" if lm_diameter else "radius"),
               detections=det)
    path = out_path(key, lm_diameter)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    return key, cpu, info


def _run(a):
    return segment_plot(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--plots", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lm-radius", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.test:
        self_test()
        print("synthetic tests passed")
        real_crop_check()
        print("real crops: identical to the direct port")
        return
    keys = a.plots.split(",") if a.plots else [f"{s}/{p}" for s, _, ps in SITES for p in ps]
    todo = [k for k in keys if a.force or not os.path.exists(out_path(k, not a.lm_radius))]
    import laspy
    todo.sort(key=lambda k: -laspy.open(model_cloud(*k.split("/"))).header.point_count)
    print(f"{len(todo)} plots to segment ({len(keys) - len(todo)} already done)", flush=True)
    jobs = [(k, not a.lm_radius) for k in todo]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(min(a.workers, len(jobs) or 1)) as pool:
            for k, cpu, info in pool.imap_unordered(_run, jobs):
                print(f"  {k:12} {cpu:7.1f} s CPU  {info}", flush=True)
    else:
        for j in jobs:
            k, cpu, info = _run(j)
            print(f"  {k:12} {cpu:7.1f} s CPU  {info}", flush=True)


if __name__ == "__main__":
    main()
