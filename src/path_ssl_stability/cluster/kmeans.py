from __future__ import annotations

from typing import Tuple

import numpy as np


def kmeans_fit_predict(
    X: np.ndarray,
    *,
    K: int,
    init: str | np.ndarray,
    random_state: int,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit k-means and return (labels, centers).

    Thin wrapper around scikit-learn's KMeans to share identical behavior
    across experiments.
    """
    try:
        from sklearn.cluster import KMeans  # type: ignore
    except Exception as e:
        raise ImportError(
            "scikit-learn is required for kmeans_fit_predict. "
            "Install scikit-learn or run in an environment that provides it."
        ) from e

    km = KMeans(
        n_clusters=int(K),
        init=init,
        n_init=1,
        random_state=int(random_state),
        max_iter=int(max_iter),
        tol=float(tol),
        algorithm="lloyd",
    )
    labels = km.fit_predict(X)
    centers = np.asarray(km.cluster_centers_, dtype=np.float32)
    return labels.astype(np.int64, copy=False), centers
