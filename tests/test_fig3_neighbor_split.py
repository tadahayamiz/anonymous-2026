from __future__ import annotations


def test_split_ranked_neighbor_lists_preserves_order_and_partition() -> None:
    # Import locally to avoid pulling heavy plotting deps at import time.
    from experiments.exp92_plot_fig3.main import _split_ranked_neighbor_lists

    a = [5, 2, 9, 1, 7]
    b = [2, 8, 1, 3]

    common, a_only, b_only = _split_ranked_neighbor_lists(a, b)

    assert common == [2, 1]
    assert a_only == [5, 9, 7]
    assert b_only == [8, 3]

    # Ensure disjointness and full coverage
    assert set(common).isdisjoint(a_only)
    assert set(common).isdisjoint(b_only)
    assert set(a_only).isdisjoint(b_only)
    assert set(common + a_only) == set(a)
    assert set(common + b_only) == set(b)
