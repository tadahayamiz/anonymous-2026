from __future__ import annotations

from typing import List, Tuple

import numpy as np


def hungarian_reorder_max_diag(counts: np.ndarray) -> Tuple[List[int], List[int]]:
    """Return row/col permutations that maximize diagonal mass.

    Uses scipy if available; otherwise falls back to a greedy heuristic.
    Intended for visualization only.
    """
    K = int(counts.shape[0])
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        r, c = linear_sum_assignment(-counts)
        return [int(x) for x in r.tolist()], [int(x) for x in c.tolist()]
    except Exception:
        remaining_r = set(range(K))
        remaining_c = set(range(K))
        r_order: List[int] = []
        c_order: List[int] = []
        flat = [(int(i), int(j), int(counts[i, j])) for i in range(K) for j in range(K)]
        flat.sort(key=lambda x: x[2], reverse=True)
        for i, j, _v in flat:
            if i in remaining_r and j in remaining_c:
                r_order.append(i)
                c_order.append(j)
                remaining_r.remove(i)
                remaining_c.remove(j)
                if not remaining_r:
                    break
        for i in sorted(remaining_r):
            r_order.append(i)
        for j in sorted(remaining_c):
            c_order.append(j)
        return r_order, c_order
