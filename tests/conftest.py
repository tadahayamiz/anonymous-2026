"""Pytest config.

This repository uses a src/ layout but does not require an editable install for
simple smoke tests. Add src/ to sys.path so tests can import `path_ssl_stability`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


# repo_root/tests/conftest.py -> repo_root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT_STR = str(_REPO_ROOT)
if _REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, _REPO_ROOT_STR)
_SRC = _REPO_ROOT / "src"
if _SRC.exists():
    _SRC_STR = str(_SRC)
    if _SRC_STR not in sys.path:
        sys.path.insert(0, _SRC_STR)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add optional flags for real-data experiment smoke tests.

    Real-data tests are *skipped* unless the user provides the corresponding
    command-line options. This keeps CI / local quick checks lightweight.
    """

    group = parser.getgroup("real-data")
    group.addoption(
        "--real-artifacts-root",
        action="store",
        default=None,
        help="Path to artifacts root used by real-data runs (e.g., artifacts/).",
    )
    group.addoption(
        "--real-exp92-pcam-h5-dir",
        action="store",
        default=None,
        help="Directory containing PCam .h5 files for exp92_plot_fig3.",
    )
    group.addoption(
        "--real-exp92-eval-id",
        action="store",
        default=None,
        help="eval_id to plot for exp92_plot_fig3 (must exist under artifacts/eval/{eval_id}).",
    )
    group.addoption(
        "--real-exp20-config",
        action="store",
        default=None,
        help="YAML config path for exp20_retrieval_eval real-data smoke test.",
    )

    group.addoption(
        "--real-exp31-config",
        action="store",
        default=None,
        help="YAML config path for exp31_rep_stage_embeddings real-data smoke test.",
    )

    group.addoption(
        "--real-exp10-config",
        action="store",
        default=None,
        help="YAML config path for exp10_center_pretrain real-data smoke test.",
    )
    group.addoption(
        "--real-exp11-config",
        action="store",
        default=None,
        help="YAML config path for exp11_simsiam_pretrain real-data smoke test.",
    )


@pytest.fixture
def real_artifacts_root(pytestconfig: pytest.Config) -> str | None:
    return pytestconfig.getoption("--real-artifacts-root")


@pytest.fixture
def real_exp92_params(pytestconfig: pytest.Config) -> dict | None:
    pcam_h5_dir = pytestconfig.getoption("--real-exp92-pcam-h5-dir")
    eval_id = pytestconfig.getoption("--real-exp92-eval-id")
    if not pcam_h5_dir or not eval_id:
        return None
    return {"pcam_h5_dir": pcam_h5_dir, "eval_id": eval_id}


@pytest.fixture
def real_exp20_config(pytestconfig: pytest.Config) -> str | None:
    return pytestconfig.getoption("--real-exp20-config")


@pytest.fixture
def real_exp31_config(pytestconfig: pytest.Config) -> str | None:
    return pytestconfig.getoption("--real-exp31-config")


@pytest.fixture
def real_exp10_config(pytestconfig: pytest.Config) -> str | None:
    return pytestconfig.getoption("--real-exp10-config")


@pytest.fixture
def real_exp11_config(pytestconfig: pytest.Config) -> str | None:
    return pytestconfig.getoption("--real-exp11-config")



