# -*- coding: utf-8 -*-
"""entry.py -- beat the slime mould.

Reads where people live (people cells + peaks) and designs a light railway:
  1. detour backbone: greedy addition of straight links between peaks, each the best
     cut in mean travel detour per km, until mean detour <= D_TARGET;
  2. cycle closing: add the cheapest links that remove bridges stranding peaks, until
     the cut-off share <= C_TARGET;
  3. coverage spurs: lazy-greedy spurs from the network to dense cells, best people
     gained per km first, until people_near >= P_TARGET;
  4. prune: drop any link whose removal still passes all three tests.
Everything is deterministic (no randomness, no time-dependent choices).
Usage: python entry.py city.json network.json
"""
import sys, json, math, heapq

import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

D_TARGET = 1.35      # mean detour over peaks (straight-line network km / euclid)
C_TARGET = 0.02      # cut-off share
P_TARGET = 0.76      # share of people within 1 km of track
RCOV = 1.0           # people_near radius (km), same as the scorer
SAMPLE = 20.0        # sample points per km of track (scorer uses 0.05 km spacing)
R_ATTACH = 8.0       # longest spur tried (km)
PCT = 45             # dense-cell percentile used as spur candidates


# ---------------------------------------------------------------- geometry helpers
def edge_len(nodes, E):
    return float(sum(math.dist(nodes[a], nodes[b]) for a, b in E))


def compact(nodes, E, m):
    """Keep only the connected component holding all m peaks."""
    n = len(nodes)
    adj = [[] for _ in range(n)]
    for a, b in E:
        adj[a].append(b); adj[b].append(a)
    seen = [False] * n
    st = [0]; seen[0] = True
    while st:
        u = st.pop()
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True; st.append(v)
    if not all(seen[i] for i in range(m)):
        return None
    keep = [j for j in range(n) if seen[j]]
    remap = {j: k for k, j in enumerate(keep)}
    nodes2 = [nodes[j] for j in keep]
    E2 = [(remap[a], remap[b]) for a, b in E if seen[a] and seen[b]]
    return nodes2, E2


def cut_share(nodes, E, at):
    n = len(nodes)
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(E)
    length = edge_len(nodes, E)
    if length <= 0:
        return 1.0
    br = list(nx.bridges(G))
    H = G.copy(); H.remove_edges_from(br)
    part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
    T = nx.Graph(); T.add_nodes_from(set(part.values()))
    held = {i: 0 for i in T}
    for a in at:
        held[part[a]] += 1
    km = {(min(a, b), max(a, b)): math.dist(nodes[a], nodes[b]) for a, b in E}
    for u, v in br:
        T.add_edge(part[u], part[v], km=km[(min(u, v), max(u, v))])
    low = 0.0
    for c in nx.connected_components(T):
        root = next(iter(c)); below = {}
        total = sum(held[i] for i in c)
        order = list(nx.dfs_postorder_nodes(T, root))
        par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
        for u in order:
            below[u] = below.get(u, 0) + held[u]
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < total:
                    low += T[u][par[u]]["km"]
    return low / length


def sample_pts(nodes, E, per_km=SAMPLE):
    pts = []
    for a, b in E:
        p, q = nodes[a], nodes[b]
        d = math.dist(p, q)
        k = max(2, int(d * per_km) + 1)
        t = np.linspace(0, 1, k)[:, None]
        pts.append(p + (q - p) * t)
    return np.vstack(pts) if pts else np.zeros((0, 2))


def covered_mask(nodes, E, cells, per_km=SAMPLE, r=RCOV):
    if not E:
        return np.zeros(len(cells), bool)
    return cKDTree(sample_pts(nodes, E, per_km)).query(cells[:, :2])[0] <= r


def metrics(nodes, E, cells, W, m, Euc):
    n = len(nodes)
    L = np.array([math.dist(nodes[a], nodes[b]) for a, b in E]) if E else np.zeros(0)
    a = np.array(E, int).reshape(-1, 2)
    A = coo_matrix((np.r_[L, L], (np.r_[a[:, 0], a[:, 1]], np.r_[a[:, 1], a[:, 0]])),
                   shape=(n, n)).tocsr()
    D = dijkstra(A, directed=False)
    sub = D[:m, :m]
    conn = bool(np.isfinite(sub).all())
    if conn:
        iu = np.triu_indices(m, 1)
        det = float((sub / Euc)[iu].mean())
    else:
        det = float("inf")
    pn = float(W[covered_mask(nodes, E, cells)].sum() / W.sum())
    cs = cut_share(nodes, E, list(range(m))) if conn else 1.0
    return {"len": float(L.sum()), "detour": det, "pn": pn, "cut": cs, "connected": conn}


def feasible(mm, Dmax, Cmax, Pmin):
    return mm["connected"] and mm["detour"] <= Dmax and mm["cut"] <= Cmax and mm["pn"] >= Pmin


# ---------------------------------------------------------------- 1. detour backbone
def build_backbone(P, D_target):
    """Greedy: start from the peak MST; add the link (any pair) that cuts mean detour
    the most per km, until mean detour <= D_target."""
    n = len(P)
    Euc = cdist(P, P)
    Euc_safe = np.where(Euc > 0, Euc, 1e9)
    M = minimum_spanning_tree(np.where(Euc > 0, Euc, 0.0)).tocoo()
    E = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
    Eset = set((min(a, b), max(a, b)) for a, b in E)
    W = [Euc[a, b] for a, b in E]

    def apsp():
        A = coo_matrix((np.r_[W, W],
                        (np.r_[[e[0] for e in E], [e[1] for e in E]],
                         np.r_[[e[1] for e in E], [e[0] for e in E]])), shape=(n, n)).tocsr()
        return dijkstra(A, directed=False)

    D = apsp()
    iu = np.triu_indices(n, 1)
    denom = Euc_safe[iu]
    md = float((D[iu] / denom).mean())
    while md > D_target:
        best = (-1.0, None, None, None)
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in Eset:
                    continue
                w = Euc[i, j]
                if w <= 0:
                    continue
                cand = np.minimum(D, D[:, i:i + 1] + w + D[j:j + 1, :])
                cand = np.minimum(cand, D[:, j:j + 1] + w + D[i:i + 1, :])
                nmd = float((cand[iu] / denom).mean())
                sc = (md - nmd) / w
                if sc > best[0]:
                    best = (sc, (i, j), cand, nmd)
        if best[1] is None:
            break
        _, (i, j), cand, nmd = best
        E.append((i, j)); Eset.add((i, j)); W.append(Euc[i, j])
        D = np.minimum(D, cand); md = nmd
    return E


# ---------------------------------------------------------------- 2. close cycles
def close_cycles(nodes, E, m, Cmax):
    """Add links (any node pair) that remove the most stranding bridge km per km until cut <= Cmax."""
    nodes = [np.array(p, float) for p in nodes]
    E = list(E)
    while True:
        cs = cut_share(nodes, E, list(range(m)))
        if cs <= Cmax:
            return nodes, E
        n = len(nodes)
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(E)
        br = list(nx.bridges(G))
        H = G.copy(); H.remove_edges_from(br)
        comp = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
        T = nx.Graph(); T.add_nodes_from(set(comp.values()))
        held = {i: 0 for i in T}
        for a in range(m):
            held[comp[a]] += 1
        km = {(min(a, b), max(a, b)): math.dist(nodes[a], nodes[b]) for a, b in E}
        for u, v in br:
            T.add_edge(comp[u], comp[v], eid=(min(u, v), max(u, v)))
        ess = {}
        for c in nx.connected_components(T):
            root = next(iter(c)); below = {}
            order = list(nx.dfs_postorder_nodes(T, root))
            par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
            tc = sum(held[i] for i in c)
            for u in order:
                below[u] = below.get(u, 0) + held[u]
                if u in par:
                    below[par[u]] = below.get(par[u], 0) + below[u]
                    eid = T[u][par[u]]["eid"]
                    ess[eid] = km[eid] if 0 < below[u] < tc else 0.0
        Eset = set((min(a, b), max(a, b)) for a, b in E)
        best = (-1.0, None)
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in Eset or comp[i] == comp[j]:
                    continue
                try:
                    path = nx.shortest_path(T, comp[i], comp[j])
                except nx.NetworkXNoPath:
                    continue
                gain = 0.0
                for u, v in zip(path, path[1:]):
                    gain += max(0.0, ess.get(T[u][v]["eid"], 0.0))
                if gain <= 0:
                    continue
                d = math.dist(nodes[i], nodes[j])
                if d < 1e-9:
                    continue
                sc = gain / d
                if sc > best[0]:
                    best = (sc, (i, j))
        if best[1] is None:
            return nodes, E
        E.append(best[1])
        c = compact(nodes, E, m)
        if c is None:
            E.pop()
            return nodes, E
        nodes, E = c


# ---------------------------------------------------------------- 3. coverage spurs
def ball_of_segment(a, b, cells_tree, per_km, r=RCOV):
    d = math.dist(a, b)
    mm = max(2, int(d * per_km) + 1)
    t = np.linspace(0, 1, mm)[:, None]
    pts = a + (b - a) * t
    sel = set()
    for lst in cells_tree.query_ball_point(pts, r):
        sel.update(lst)
    return np.fromiter(sel, int) if sel else np.zeros(0, int)


def coverage_grow(nodes, E, cells, W, target):
    """Lazy-greedy spurs: from any network node to a dense cell, best (new people)/km first."""
    nodes = [np.array(p, float) for p in nodes]
    E = list(E)
    tot = float(W.sum())
    cov = covered_mask(nodes, E, cells)
    celltree = cKDTree(cells[:, :2])
    cand = np.where(W > np.percentile(W, PCT))[0]
    heap = []
    netarr = np.array(nodes)
    dd, ii = cKDTree(netarr).query(cells[cand, :2])
    for ci, u, d in zip(cand, ii, dd):
        if 0.05 < d <= R_ATTACH:
            sel = ball_of_segment(nodes[int(u)], cells[int(ci), :2], celltree, 6.0)
            g = float(W[sel[~cov[sel]]].sum()) if len(sel) else 0.0
            heapq.heappush(heap, (-(g + 1e-9) / float(d), int(u), int(ci), float(d)))
    while float(W[cov].sum()) / tot < target:
        if not heap:
            break
        sc, u, ci, d = heapq.heappop(heap)
        a = nodes[u]; b = cells[ci, :2]
        sel = ball_of_segment(a, b, celltree, 6.0)
        g = float(W[sel[~cov[sel]]].sum()) if len(sel) else 0.0
        ns = -(g + 1e-9) / d
        if heap and ns > heap[0][0] + 1e-12:
            heapq.heappush(heap, (ns, u, ci, d))
            continue
        if g <= 0:
            break
        nodes.append(np.array(b, float))
        E.append((u, len(nodes) - 1))
        cov[ball_of_segment(a, b, celltree, SAMPLE)] = True
        newu = len(nodes) - 1
        dd2, _ = cKDTree(b[None, :]).query(cells[cand, :2])
        for cj, dj in zip(cand, dd2):
            if 0.05 < dj <= R_ATTACH:
                sel2 = ball_of_segment(b, cells[cj, :2], celltree, 6.0)
                g2 = float(W[sel2[~cov[sel2]]].sum()) if len(sel2) else 0.0
                heapq.heappush(heap, (-(g2 + 1e-9) / float(dj), newu, int(cj), float(dj)))
    return nodes, E


# ---------------------------------------------------------------- 4. prune / polish
def prune(nodes, E, cells, W, m, Euc, Dmax, Cmax, Pmin):
    nodes = [np.array(p, float) for p in nodes]
    changed = True
    while changed:
        changed = False
        order = sorted(range(len(E)), key=lambda k: -math.dist(nodes[E[k][0]], nodes[E[k][1]]))
        for i in order:
            if i >= len(E):
                continue
            Ed = E[:i] + E[i + 1:]
            c = compact(nodes, Ed, m)
            if c is None:
                continue
            n2, E2 = c
            mm = metrics(n2, E2, cells, W, m, Euc)
            if feasible(mm, Dmax, Cmax, Pmin):
                nodes, E = n2, E2
                changed = True
    return nodes, E


def polish(nodes, E, cells, W, m, Euc, Dmax, Cmax, Pmin):
    """Shortcut degree-2 non-peak nodes; re-attach leaves to a nearer network node."""
    changed = True
    while changed:
        changed = False
        n = len(nodes)
        adj = {i: set() for i in range(n)}
        for a, b in E:
            adj[a].add(b); adj[b].add(a)
        for v in range(m, n):
            if len(adj[v]) == 2:
                a, b = tuple(adj[v])
                if b in adj[a]:
                    continue
                Ed = [e for e in E if v not in e] + [(min(a, b), max(a, b))]
                c = compact(nodes, Ed, m)
                if c is None:
                    continue
                n2, E2 = c
                if edge_len(n2, E2) < edge_len(nodes, E) - 1e-6:
                    if feasible(metrics(n2, E2, cells, W, m, Euc), Dmax, Cmax, Pmin):
                        nodes, E = n2, E2
                        changed = True
                        break
        if changed:
            continue
        n = len(nodes)
        adj = {i: set() for i in range(n)}
        for a, b in E:
            adj[a].add(b); adj[b].add(a)
        netarr = np.array(nodes)
        for v in range(m, n):
            if len(adj[v]) != 1:
                continue
            u = next(iter(adj[v]))
            dd, ii = cKDTree(netarr).query(netarr[v], k=min(8, n))
            for cand in np.atleast_1d(ii):
                cand = int(cand)
                if cand == v or cand == u or cand in adj[v]:
                    continue
                if math.dist(nodes[cand], nodes[v]) >= math.dist(nodes[u], nodes[v]) - 1e-9:
                    continue
                Ed = [e for e in E if v not in e] + [(min(cand, v), max(cand, v))]
                c = compact(nodes, Ed, m)
                if c is None:
                    continue
                n2, E2 = c
                if feasible(metrics(n2, E2, cells, W, m, Euc), Dmax, Cmax, Pmin):
                    nodes, E = n2, E2
                    changed = True
                    break
            if changed:
                break
    return nodes, E


def solve(P, cells):
    W = cells[:, 2]
    Euc = cdist(P, P)
    m = len(P)
    E = build_backbone(P, D_TARGET)
    nodes = [np.array(p, float) for p in P]
    nodes, E = close_cycles(nodes, E, m, C_TARGET)
    nodes, E = coverage_grow(nodes, E, cells, W, P_TARGET)
    nodes, E = prune(nodes, E, cells, W, m, Euc, D_TARGET, C_TARGET, P_TARGET)
    nodes, E = polish(nodes, E, cells, W, m, Euc, D_TARGET, C_TARGET, P_TARGET)
    nodes, E = prune(nodes, E, cells, W, m, Euc, D_TARGET, C_TARGET, P_TARGET)
    return nodes, E


def main():
    src, dst = sys.argv[1], sys.argv[2]
    city = json.load(open(src))
    P = np.array([p[:2] for p in city["peaks"]], float)
    cells = np.array(city["people"], float)
    nodes, E = solve(P, cells)
    out = {"nodes": [[float(p[0]), float(p[1])] for p in nodes],
           "links": [[int(a), int(b)] for a, b in E],
           "peaks": list(range(len(P)))}
    with open(dst, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
