from experiments.exp92_plot_fig3.main import _pair_key


def test_pair_key_accepts_dict_ckpt_keys():
    assert _pair_key({"ckpt_a": "a", "ckpt_b": "b"}) == ("a", "b")


def test_pair_key_accepts_dict_ab_keys():
    assert _pair_key({"a": "x", "b": "y"}) == ("x", "y")


def test_pair_key_accepts_tuple_pair():
    assert _pair_key(("p", "q")) == ("p", "q")


def test_pair_key_accepts_two_args():
    assert _pair_key("u", "v") == ("u", "v")
