from experiments.exp92_plot_fig3.main import _as_bool


def test_as_bool_parses_strings():
    assert _as_bool("false") is False
    assert _as_bool("0") is False
    assert _as_bool("true") is True
    assert _as_bool("1") is True


def test_as_bool_parses_numbers_and_bools():
    assert _as_bool(0) is False
    assert _as_bool(1) is True
    assert _as_bool(False) is False
    assert _as_bool(True) is True
