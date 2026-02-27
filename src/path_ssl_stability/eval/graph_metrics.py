# src/path_ssl_stability/eval/graph_metrics.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Dict, List

import numpy as np


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization (float32)."""
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def cluster_top_m_by_centroid(
    *,
    X: np.ndarray,
    labels: Sequence[int],
    top_m: int,
) -> Dict[int, List[int]]:
    """Pick top-M representative nodes per cluster by centroid proximity.

    We use cosine similarity in the L2-normalized embedding space.
    Representative samples are those with largest dot(x_i, centroid).
    """
    if top_m <= 0:
        raise ValueError(f"top_m must be >= 1, got {top_m}")

    lab = np.asarray(list(labels), dtype=np.int64)
    if lab.ndim != 1:
        raise ValueError(f"labels must be 1D, got {lab.shape}")
    n = int(lab.shape[0])
    if n == 0:
        return {}

    Xn = _l2_normalize_rows(np.asarray(X))
    if Xn.ndim != 2 or Xn.shape[0] != n:
        raise ValueError(f"X must be (N,D) aligned with labels, got {Xn.shape} vs N={n}")

    out: Dict[int, List[int]] = {}
    for c in np.unique(lab).tolist():
        cc = int(c)
        idx = np.where(lab == cc)[0]
        if idx.size == 0:
            out[cc] = []
            continue
        if idx.size <= top_m:
            out[cc] = [int(i) for i in np.sort(idx).tolist()]
            continue
        centroid = Xn[idx].mean(axis=0, keepdims=False)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
        sims = Xn[idx] @ centroid  # (|C|,)
        # sort by (-sim, node_id)
        order = np.lexsort((idx, -sims))
        chosen = idx[order][:top_m]
        out[cc] = [int(i) for i in chosen.tolist()]
    return out


def cluster_medoid_approx(
    *,
    X: np.ndarray,
    labels: Sequence[int],
    candidates_L: int = 50,
) -> Dict[int, int]:
    """Approximate medoid per cluster using a restricted candidate set.

    For each cluster, we select up to L candidates closest to the centroid
    (cosine similarity in normalized space), then choose the candidate that
    minimizes the sum of cosine distances to the other candidates.
    """
    if candidates_L <= 0:
        raise ValueError(f"candidates_L must be >= 1, got {candidates_L}")

    lab = np.asarray(list(labels), dtype=np.int64)
    if lab.ndim != 1:
        raise ValueError(f"labels must be 1D, got {lab.shape}")
    n = int(lab.shape[0])
    if n == 0:
        return {}

    Xn = _l2_normalize_rows(np.asarray(X))
    if Xn.ndim != 2 or Xn.shape[0] != n:
        raise ValueError(f"X must be (N,D) aligned with labels, got {Xn.shape} vs N={n}")

    out: Dict[int, int] = {}
    for c in np.unique(lab).tolist():
        cc = int(c)
        idx = np.where(lab == cc)[0]
        if idx.size == 0:
            continue
        if idx.size == 1:
            out[cc] = int(idx[0])
            continue

        centroid = Xn[idx].mean(axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
        sims = Xn[idx] @ centroid
        # candidate selection: top-L by similarity (tie: node id)
        L = int(min(idx.size, candidates_L))
        order = np.lexsort((idx, -sims))
        cand = idx[order][:L]
        Xc = Xn[cand]  # (L,D)
        # cosine distance = 1 - dot
        G = Xc @ Xc.T  # (L,L)
        dist_sum = (1.0 - G).sum(axis=1)
        # choose min dist_sum (tie: node id)
        best_order = np.lexsort((cand, dist_sum))
        out[cc] = int(cand[best_order[0]])
    return out


def node_jaccard_topk(knn_a: np.ndarray, knn_b: np.ndarray) -> np.ndarray:
    """Per-node Jaccard similarity between top-k neighbor *sets*.

    Parameters
    ----------
    knn_a, knn_b:
        Arrays of shape (N, k) with neighbor indices.

    Returns
    -------
    j : np.ndarray
        Shape (N,), float32.
    """
    if knn_a.shape != knn_b.shape:
        raise ValueError(f"Shape mismatch: {knn_a.shape} vs {knn_b.shape}")
    if knn_a.ndim != 2:
        raise ValueError(f"knn must be 2D, got {knn_a.shape}")

    N = knn_a.shape[0]
    out = np.zeros((N,), dtype=np.float32)
    for i in range(N):
        a = set(np.asarray(knn_a[i]).tolist())
        b = set(np.asarray(knn_b[i]).tolist())
        out[i] = float(len(a & b)) / float(len(a | b)) if (a or b) else 1.0
    return out


def knn_edges(
    knn: np.ndarray,
    *,
    mode: str = "directed",
) -> np.ndarray:
    """Convert kNN matrix (N,k) to an edge list.

    Parameters
    ----------
    mode:
        - "directed": keep directed edges (i -> j)
        - "undirected": treat as undirected by normalizing (min(i,j), max(i,j))
        - "mutual": keep undirected edges that are mutual neighbors

    Returns
    -------
    edges : np.ndarray
        Shape (M,2) int64.
    """
    if knn.ndim != 2:
        raise ValueError(f"knn must be 2D, got {knn.shape}")

    mode = str(mode).lower()
    N, k = knn.shape

    src = np.repeat(np.arange(N, dtype=np.int64), k)
    dst = knn.reshape(-1).astype(np.int64, copy=False)

    if mode == "directed":
        return np.stack([src, dst], axis=1)

    # undirected normalize
    a = np.minimum(src, dst)
    b = np.maximum(src, dst)
    edges = np.stack([a, b], axis=1)

    if mode == "undirected":
        # unique undirected edges
        edges = np.unique(edges, axis=0)
        return edges

    if mode == "mutual":
        # Mutual: keep (u,v) only if u in N(v) AND v in N(u)
        # Build a boolean membership for fast lookup
        # For modest N (evaluation subsets), this is ok.
        neigh_sets = [set(knn[i].tolist()) for i in range(N)]
        keep = []
        for u, v in edges:
            if u == v:
                continue
            if (v in neigh_sets[u]) and (u in neigh_sets[v]):
                keep.append((u, v))
        if not keep:
            return np.zeros((0, 2), dtype=np.int64)
        return np.unique(np.asarray(keep, dtype=np.int64), axis=0)

    raise ValueError(f"Unknown mode: {mode}")


def edge_overlap_ratio(edges_a: np.ndarray, edges_b: np.ndarray) -> float:
    """|E_a ∩ E_b| / |E_a| with edges represented as (M,2) int arrays."""
    if edges_a.ndim != 2 or edges_a.shape[1] != 2:
        raise ValueError(f"edges_a must be (M,2), got {edges_a.shape}")
    if edges_b.ndim != 2 or edges_b.shape[1] != 2:
        raise ValueError(f"edges_b must be (M,2), got {edges_b.shape}")
    if len(edges_a) == 0:
        return float("nan")

    # Use view as structured array for set-like ops
    a = edges_a.astype(np.int64, copy=False)
    b = edges_b.astype(np.int64, copy=False)

    av = a.view([("u", np.int64), ("v", np.int64)])
    bv = b.view([("u", np.int64), ("v", np.int64)])

    inter = np.intersect1d(av, bv)
    return float(len(inter) / len(a))


def cluster_top_m_by_intra_degree(
    *,
    edges_undirected: np.ndarray,
    labels: Sequence[int],
    top_m: int,
) -> dict[int, list[int]]:
    """Pick top-M representative nodes per cluster based on intra-cluster degree.

    This is intentionally simple, deterministic, and dependency-free.

    Parameters
    ----------
    edges_undirected:
        Undirected edge list of shape (M,2) with node ids in [0, N).
        Duplicate edges are allowed; they will be treated as a multiset when
        computing degrees. Self-loops are allowed but have no effect.
    labels:
        1D cluster labels of length N.
    top_m:
        Number of prototypes to pick per cluster (must be >= 1).

    Returns
    -------
    protos : dict
        Mapping cluster_id -> list[node_id] with length <= top_m.
        When a cluster has fewer than top_m nodes, all nodes are returned.
    """

    if top_m <= 0:
        raise ValueError(f"top_m must be >= 1, got {top_m}")

    lab = np.asarray(list(labels), dtype=np.int64)
    if lab.ndim != 1:
        raise ValueError(f"labels must be 1D, got {lab.shape}")
    n = int(lab.shape[0])

    if edges_undirected.ndim != 2 or edges_undirected.shape[1] != 2:
        raise ValueError(f"edges_undirected must be (M,2), got {edges_undirected.shape}")
    if n == 0:
        return {}

    edges = edges_undirected.astype(np.int64, copy=False)
    if edges.size == 0:
        out: dict[int, list[int]] = {}
        for c in np.unique(lab).tolist():
            idx = np.where(lab == int(c))[0]
            idx = np.sort(idx)[:top_m]
            out[int(c)] = [int(i) for i in idx.tolist()]
        return out

    u = edges[:, 0]
    v = edges[:, 1]
    # ignore self-loops for degree
    m = u != v
    u = u[m]
    v = v[m]

    same = lab[u] == lab[v]
    u2 = u[same]
    v2 = v[same]

    deg = np.zeros((n,), dtype=np.int64)
    if u2.size:
        deg += np.bincount(u2, minlength=n)
        deg += np.bincount(v2, minlength=n)

    out: dict[int, list[int]] = {}
    for c in np.unique(lab).tolist():
        cc = int(c)
        idx = np.where(lab == cc)[0]
        # sort by (-degree, node_id)
        idx = idx[np.lexsort((idx, -deg[idx]))]
        idx = idx[:top_m]
        out[cc] = [int(i) for i in idx.tolist()]
    return out


def gallery_set_from_prototypes(protos: dict[int, list[int]]) -> set[int]:
    """Union of per-cluster prototype lists ("prototype gallery")."""
    return set(int(i) for xs in protos.values() for i in xs)


def jaccard_index(a: set[int], b: set[int]) -> float:
    """Jaccard index between two sets.

    Returns 1.0 when both sets are empty.
    """
    if not a and not b:
        return 1.0
    inter = len(a.intersection(b))
    uni = len(a.union(b))
    return float(inter) / float(uni) if uni > 0 else 1.0


def normalized_mutual_information(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Compute NMI between two labelings (no sklearn dependency)."""
    a = np.asarray(labels_a, dtype=np.int64)
    b = np.asarray(labels_b, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError(f"label shape mismatch: {a.shape} vs {b.shape}")
    n = a.size
    if n == 0:
        return float("nan")

    # Relabel to 0..K-1
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    Ka = int(a_inv.max()) + 1
    Kb = int(b_inv.max()) + 1

    # contingency
    cont = np.zeros((Ka, Kb), dtype=np.float64)
    for i in range(n):
        cont[a_inv[i], b_inv[i]] += 1.0

    pa = cont.sum(axis=1) / n
    pb = cont.sum(axis=0) / n
    pij = cont / n

    # mutual information
    mi = 0.0
    for i in range(Ka):
        for j in range(Kb):
            if pij[i, j] <= 0:
                continue
            mi += pij[i, j] * np.log(pij[i, j] / (pa[i] * pb[j] + 1e-15) + 1e-15)

    # entropies
    Ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0] + 1e-15))
    Hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0] + 1e-15))

    denom = (Ha + Hb)
    if denom <= 0:
        return 1.0
    # Numerical stability: MI/entropy computations can yield tiny negatives due
    # to floating-point error. NMI is theoretically within [0, 1].
    nmi = float(2.0 * mi / denom)
    if not np.isfinite(nmi):
        return float("nan")
    # Clamp within [0, 1] with a small tolerance.
    if nmi < 0.0 and nmi > -1e-12:
        nmi = 0.0
    if nmi > 1.0 and nmi < 1.0 + 1e-12:
        nmi = 1.0
    return float(min(1.0, max(0.0, nmi)))


def partition_flip_rate(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Permutation-invariant cluster flip rate between two partitions.

    We define flip rate as 1 - best_match_accuracy, where best_match_accuracy is
    the maximum fraction of samples whose cluster labels can be made identical
    after an optimal one-to-one relabeling (Hungarian assignment) between
    clusters in partition A and B.

    This makes the metric invariant to arbitrary cluster ID permutations.
    """
    a = np.asarray(labels_a, dtype=np.int64)
    b = np.asarray(labels_b, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError(f"label shape mismatch: {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return float("nan")

    # Relabel to 0..K-1
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    Ka = int(a_inv.max()) + 1
    Kb = int(b_inv.max()) + 1
    K = int(max(Ka, Kb))

    # contingency matrix (Ka x Kb), then pad to (K x K)
    cont = np.zeros((K, K), dtype=np.int64)
    for i in range(n):
        cont[int(a_inv[i]), int(b_inv[i])] += 1

    # Maximize matches -> minimize cost
    # cost = max(cont) - cont (non-negative)
    maxv = int(cont.max()) if cont.size else 0
    cost = (maxv - cont).astype(np.int64, copy=False)

    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
    except Exception as e:
        raise ImportError(
            "partition_flip_rate requires scipy (scipy.optimize.linear_sum_assignment). "
            "Please install scipy."
        ) from e

    r, c = linear_sum_assignment(cost)
    matched = int(cont[r, c].sum())
    acc = matched / float(n)
    return float(1.0 - acc)



@dataclass(frozen=True)
class LeidenResult:
    labels: np.ndarray  # (N,) int
    n_communities: int




def assert_leiden_available() -> None:
    """Raise a clear error if Leiden optional dependencies are missing.

    Use this in **real** runs where Leiden is required.
    """
    try:
        import igraph as ig  # noqa: F401  # type: ignore
        import leidenalg  # noqa: F401  # type: ignore
    except Exception as e:
        raise ImportError(
            "Leiden clustering requires optional dependencies `python-igraph` and `leidenalg`. "
            "Install with: `pip install -e .[graph]` (or otherwise ensure these packages are available)."
        ) from e


def try_leiden_partition(
    *,
    edges_undirected: np.ndarray,
    n_nodes: int,
    seed: int = 0,
    resolution: float = 1.0,
) -> Optional[LeidenResult]:
    """Run Leiden community detection if optional deps are available.

    This function is deliberately optional: if `igraph` / `leidenalg` is not
    installed, it returns None.

    We keep this lightweight and deterministic (seed).
    """
    try:
        import igraph as ig  # type: ignore
        import leidenalg  # type: ignore
    except Exception:
        return None

    if edges_undirected.ndim != 2 or edges_undirected.shape[1] != 2:
        raise ValueError(f"edges_undirected must be (M,2), got {edges_undirected.shape}")

    g = ig.Graph(n=n_nodes, edges=[(int(u), int(v)) for u, v in edges_undirected.tolist()], directed=False)
    # Ensure no multi-edges loops issues
    g.simplify(multiple=True, loops=True)

    # Use a common partition type
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        seed=int(seed),
        resolution_parameter=float(resolution),
    )

    labels = np.asarray(part.membership, dtype=np.int64)
    return LeidenResult(labels=labels, n_communities=int(len(set(labels.tolist()))))
