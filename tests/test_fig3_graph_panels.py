from __future__ import annotations

from pathlib import Path


def test_plot_graph_panels_writes_files(tmp_path: Path) -> None:
    # Import locally so the test stays lightweight.
    from experiments.exp92_plot_fig3.main import _plot_graph_panels

    rows = [
        {"edge_overlap": 0.5, "node_jaccard_mean": 0.6, "leiden_nmi": None},
        {"edge_overlap": 0.7, "node_jaccard_mean": 0.8, "leiden_nmi": 0.9},
    ]

    out = _plot_graph_panels(
        rows=rows,
        out_dir=tmp_path,
        title_prefix="test",
        plot_flip=True,
        plot_nmi=True,
        paper_filenames=True,
        figsize=(4.0, 3.0),
        export_formats=["svg"],
        raster_dpi=72,
        boxplot_showfliers=False,
    )
    assert "flip" in out and "nmi" in out
    assert Path(out["flip"]).exists()
    assert Path(out["nmi"]).exists()
