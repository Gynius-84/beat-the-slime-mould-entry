#!/usr/bin/env python3
"""entry.py — railway from population alone.

Recipe: (1) greedy 2-edge-connected t-spanner on the 50 peaks built from shortest
paths over the peak set, then repair of dangling bridges with the cheapest chord
(nearest node on the other side, KD-tree), (2) greedy submodular growth on the
Delaunay triangulation of peaks + populated cells: repeatedly add the edge with
the most uncovered people per km until the coverage target is met.

Deterministic: no RNG, no time-based stopping. ~10-20 s per city.
"""
import sys, json, math
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
import networkx as nx

DETOUR_T = 2.5        # greedy spanner stretch target for the peak core
PN_TARGET = 0.78      # share of people that must live within 1 km of track
RAD = 1.0             # km, the people_near radius of the scorer


# ---------- candidate graph ----------
def tri_edges(V):
    tri = Delaunay(V, qhull_options="QJ")
    s = tri.simplices
    E = np.unique(np.sort(np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]]), 1), axis=0)
    return E


def cov_matrix(V, E, X, rad=RAD):
    L = np.hypot(*(V[E[:, 0]] - V[E[:, 1]]).T)
    mids = (V[E[:, 0]] + V[E[:, 1]]) / 2
    kd = cKDTree(X)
    cand = kd.query_ball_point(mids, r=L / 2 + rad + 0.05)
    rows, cols = [], []
    for ei, cl in enumerate(cand):
        if not cl:
            continue
        cl = np.asarray(cl)
        a, b = V[E[ei, 0]], V[E[ei, 1]]
        v = b - a; vv = v @ v + 1e-12
        t = np.clip(((X[cl] - a) @ v) / vv, 0, 1)
        d = np.hypot(*(X[cl] - (a + t[:, None] * v)).T)
        ok = d <= rad
        if ok.any():
            rows.extend([ei] * int(ok.sum())); cols.extend(cl[ok].tolist())
    from scipy.sparse import csr_matrix
    C = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(E), len(X)))
    C.sum_duplicates(); C.data[:] = 1.0
    return C, L


# ---------- peak core: greedy 2-edge-connected spanner ----------
def peak_spanner(P, t):
    n = len(P); D0 = cdist(P, P)
    pairs = sorted(((D0[i, j], i, j) for i in range(n) for j in range(i + 1, n)))
    D = np.full((n, n), 1e18); np.fill_diagonal(D, 0)
    E = []
    for d, i, j in pairs:
        if D[i, j] > t * d + 1e-9:
            E.append((i, j))
            Dn = np.minimum(D[:, i][:, None] + d + D[j][None, :], D[:, j][:, None] + d + D[i][None, :])
            D = np.minimum(D, Dn)
    return E


def bad_bridges(V, edges, m):
    G = nx.Graph(); G.add_nodes_from(range(m)); G.add_edges_from(edges)
    br = list(nx.bridges(G))
    H = G.copy(); H.remove_edges_from(br)
    comps = list(nx.connected_components(H))
    cid = {}
    for i, cc in enumerate(comps):
        for u in cc: cid[u] = i
    held = np.zeros(len(comps), int)
    for p in range(m): held[cid[p]] += 1
    T = nx.Graph(); T.add_nodes_from(range(len(comps)))
    for u, v in br: T.add_edge(cid[u], cid[v])
    out = []
    for u, v in br:
        cu, cv = cid[u], cid[v]
        T2 = T.copy(); T2.remove_edge(cu, cv)
        A = nx.node_connected_component(T2, cu)
        ha = int(sum(held[i] for i in A))
        if 0 < ha < m:
            out.append((u, v, A, ha))
    return out, comps


def repair(V, edges, m):
    edges = set(tuple(sorted(e)) for e in edges)
    for _ in range(400):
        bad, comps = bad_bridges(V, list(edges), m)
        if not bad:
            break
        bad.sort(key=lambda z: (-z[3], z[0], z[1]))
        u, v, A, ha = bad[0]
        S = set()
        for i in A: S |= comps[i]
        inside = np.fromiter(iter(S), int)
        mask = np.zeros(len(V), bool); mask[inside] = True
        used = set()
        for a, b in edges: used.add(a); used.add(b)
        mu = np.zeros(len(V), bool); mu[list(used)] = True
        outside = np.where(mu & ~mask)[0]
        if len(outside) == 0:
            break
        kd = cKDTree(V[outside])
        kq = min(len(outside), 40)
        d, idx = kd.query(V[inside], k=kq)
        if kq == 1:
            d = d[:, None]; idx = idx[:, None]
        cand = []
        for oi in range(len(inside)):
            for kk in range(kq):
                a = int(inside[oi]); b = int(outside[idx[oi, kk]])
                if (min(a, b), max(a, b)) in edges:
                    continue
                cand.append((float(d[oi, kk]), a, b))
        cand.sort()
        pick = (cand[0][1], cand[0][2]) if cand else None
        if pick is None:
            break
        edges.add((min(pick), max(pick)))
    return sorted(edges)


# ---------- greedy coverage growth ----------
def grow(V, E, L, C, X, w, m, base, target_pn):
    nV, nX = len(V), len(w)
    tot = float(w.sum())
    inT = np.zeros(nV, bool); inT[:m] = True
    tree = np.zeros(len(E), bool)
    covered = np.zeros(nX, bool)
    for (i, j) in base:
        a, b = V[i], V[j]; v = b - a; vv = v @ v + 1e-12
        t = np.clip(((X - a) @ v) / vv, 0, 1)
        d = np.hypot(*(X - (a + t[:, None] * v)).T)
        covered |= (d <= RAD)
    covw = float(w[covered].sum())
    gain = (C @ w.astype(float)) - (C @ (w * covered))
    Ccsc = C.tocsc()
    while covw < target_pn * tot:
        active = ~tree & (inT[E[:, 0]] ^ inT[E[:, 1]])
        if not active.any():
            break
        score = np.where(active, gain / np.where(L > 0, L, 1.0), -1.0)
        e = int(np.argmax(score))
        if score[e] <= 0:
            break
        tree[e] = True
        inT[E[e, 0]] = True; inT[E[e, 1]] = True
        newc = C[e].indices[~covered[C[e].indices]]
        if len(newc):
            covered[newc] = True
            covw += float(w[newc].sum())
            for cell in newc:
                rows = Ccsc.indices[Ccsc.indptr[cell]:Ccsc.indptr[cell + 1]]
                gain[rows] -= w[cell]
    return [tuple(map(int, E[e])) for e in np.where(tree)[0]]


def main():
    city = json.load(open(sys.argv[1]))
    out_path = sys.argv[2]
    P = np.asarray(city["peaks"], float)
    X = np.asarray(city["people"], float)[:, :2]
    w = np.asarray(city["people"], float)[:, 2]
    m = len(P)
    V = np.vstack([P, X])
    E = tri_edges(V)
    C, L = cov_matrix(V, E, X)
    base = peak_spanner(P, DETOUR_T)
    base = repair(V, [(int(a), int(b)) for a, b in base], m)
    added = grow(V, E, L, C, X, w, m, base, PN_TARGET)
    links = sorted(set((min(a, b), max(a, b)) for a, b in list(base) + list(added)))
    net = {"nodes": [[float(x), float(y)] for x, y in V],
           "links": [[int(a), int(b)] for a, b in links],
           "peaks": list(range(m))}
    json.dump(net, open(out_path, "w"))


if __name__ == "__main__":
    main()
