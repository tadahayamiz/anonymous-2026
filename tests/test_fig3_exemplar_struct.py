from experiments.exp92_plot_fig3.main import _split_ranked_neighbor_lists, _struct_pass


def test_struct_pass_basic() -> None:
    # common=1, a_only=1, b_only=1 should pass
    assert (
        _struct_pass(
            common_n=1,
            a_only_n=1,
            b_only_n=1,
            jaccard=0.2,
            min_common=1,
            min_a_only=1,
            min_b_only=1,
            max_jaccard=0.6,
        )
        is True
    )


def test_struct_pass_requires_common_and_both_only() -> None:
    assert (
        _struct_pass(
            common_n=0,
            a_only_n=3,
            b_only_n=3,
            jaccard=0.1,
            min_common=1,
            min_a_only=1,
            min_b_only=1,
            max_jaccard=0.6,
        )
        is False
    )
    assert (
        _struct_pass(
            common_n=2,
            a_only_n=0,
            b_only_n=3,
            jaccard=0.1,
            min_common=1,
            min_a_only=1,
            min_b_only=1,
            max_jaccard=0.6,
        )
        is False
    )
    assert (
        _struct_pass(
            common_n=2,
            a_only_n=3,
            b_only_n=0,
            jaccard=0.1,
            min_common=1,
            min_a_only=1,
            min_b_only=1,
            max_jaccard=0.6,
        )
        is False
    )


def test_struct_pass_jaccard_threshold() -> None:
    assert (
        _struct_pass(
            common_n=2,
            a_only_n=2,
            b_only_n=2,
            jaccard=0.8,
            min_common=1,
            min_a_only=1,
            min_b_only=1,
            max_jaccard=0.6,
        )
        is False
    )


def test_split_ranked_neighbor_lists_preserves_order() -> None:
    a = [5, 4, 3, 2]
    b = [6, 5, 2, 1]
    common, a_only, b_only = _split_ranked_neighbor_lists(a, b)
    assert common == [5, 2]
    assert a_only == [4, 3]
    assert b_only == [6, 1]
