from experiments.exp40_exemplars.main import _pick_pair_by_constraints


def test_pick_pair_by_constraints_prefers_high_flip_and_small_lp_delta():
    pairs = [("a", "b"), ("b", "c"), ("c", "d")]
    graph = {
        ("a", "b"): {"leiden_flip_rate": 0.10},
        ("b", "c"): {"leiden_flip_rate": 0.30},
        ("c", "d"): {"leiden_flip_rate": 0.20},
    }
    lp = {
        ("a", "b"): {"delta_ridge_acc": "0.01"},
        ("b", "c"): {"delta_ridge_acc": "0.50"},
        ("c", "d"): {"delta_ridge_acc": "0.02"},
    }
    picked = _pick_pair_by_constraints(
        available_pairs=pairs,
        graph=graph,
        lp=lp,
        min_flip=0.0,
        max_lp_delta=0.05,
    )
    assert picked == ("c", "d")


def test_pick_pair_by_constraints_returns_none_when_no_candidate():
    pairs = [("a", "b")]
    graph = {("a", "b"): {"leiden_flip_rate": 0.01}}
    lp = {("a", "b"): {"delta_ridge_acc": "1.0"}}
    picked = _pick_pair_by_constraints(
        available_pairs=pairs,
        graph=graph,
        lp=lp,
        min_flip=0.5,
        max_lp_delta=0.01,
    )
    assert picked is None
