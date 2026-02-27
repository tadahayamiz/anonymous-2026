import json
from pathlib import Path


def _write_json(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def test_exp90_aligns_on_intersection_with_plateau_relative_index(tmp_path: Path):
    """exp90 should not error when seeds have different absolute ckpt steps.

    We create two fake exp20 run_dirs with different selected steps but the same
    plateau-relative integer offsets for consecutive pairs.
    """

    # --- fake pretrain runs (exp10) ---
    pre0 = tmp_path / "pretrain_seed0"
    pre1 = tmp_path / "pretrain_seed1"
    (pre0 / "ckpts").mkdir(parents=True)
    (pre1 / "ckpts").mkdir(parents=True)
    _write_json(pre0 / "plateau.json", {"plateau_step": 260})  # nearest selected: 300
    _write_json(pre1 / "plateau.json", {"plateau_step": 160})  # nearest selected: 200

    # --- fake exp20 run_dirs ---
    run0 = tmp_path / "exp20_seed0"
    run1 = tmp_path / "exp20_seed1"

    sel0 = [100, 200, 300, 400]
    sel1 = [0, 100, 200, 300]

    ckpt_list0 = {
        "pretrain_run_name": "seed0",
        "ckpt_dir": str((pre0 / "ckpts").resolve()),
        "selected": [
            {"name": f"step_{s:06d}.pt", "step": s, "path": str((pre0 / "ckpts" / f"step_{s:06d}.pt").resolve())}
            for s in sel0
        ],
        "policy": {"max_ckpts": 4, "start_from_step": 0},
    }
    ckpt_list1 = {
        "pretrain_run_name": "seed1",
        "ckpt_dir": str((pre1 / "ckpts").resolve()),
        "selected": [
            {"name": f"step_{s:06d}.pt", "step": s, "path": str((pre1 / "ckpts" / f"step_{s:06d}.pt").resolve())}
            for s in sel1
        ],
        "policy": {"max_ckpts": 4, "start_from_step": 0},
    }
    _write_json(run0 / "ckpt_list.json", ckpt_list0)
    _write_json(run1 / "ckpt_list.json", ckpt_list1)

    # consecutive pairs: (a,b) with b being the later ckpt
    def metrics_from_selected(sel_steps):
        pairs = []
        for a, b in zip(sel_steps[:-1], sel_steps[1:]):
            pairs.append(
                {
                    "a": f"step_{a:06d}.pt",
                    "b": f"step_{b:06d}.pt",
                    "by_k": {"10": {"jaccard": 0.5, "spearman": 0.7}},
                }
            )
        return {"pairs": pairs, "layer": "stage4", "split": "val", "pair_mode": "consecutive"}

    _write_json(run0 / "retrieval_metrics.json", metrics_from_selected(sel0))
    _write_json(run1 / "retrieval_metrics.json", metrics_from_selected(sel1))
    (run0 / "DONE").write_text("ok\n", encoding="utf-8")
    (run1 / "DONE").write_text("ok\n", encoding="utf-8")

    # --- run exp90 ---
    from experiments.exp90_plot_fig1.main import run

    out_root = tmp_path / "results"
    cfg = {
        "output_root": str(out_root),
        "exp_name": "exp90_plot_fig1",
        "run_name": "toy",
        "append_timestamp": False,
        "input_run_dirs": [str(run0), str(run1)],
        "plot": {"ks": [10], "metric": "both", "show_seeds": True, "x_axis": "plateau_rel_index"},
    }
    run(cfg)

    # outputs exist
    figs = out_root / "exp90_plot_fig1" / "toy" / "figs"
    assert (figs / "fig1_jaccard_k10.svg").exists() or (figs / "fig1_jaccard_k10.png").exists()
    assert (figs / "fig1_spearman_k10.svg").exists() or (figs / "fig1_spearman_k10.png").exists()

    # summary includes x_axis
    summary = json.loads((out_root / "exp90_plot_fig1" / "toy" / "summary.json").read_text(encoding="utf-8"))
    assert summary["x_axis"] == "plateau_rel_index"
