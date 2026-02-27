from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

from path_ssl_stability.artifacts import ArtifactStore
from path_ssl_stability.eval import ensure_eval
from path_ssl_stability.index import ensure_knn_index
from path_ssl_stability.ids import stable_hash_id


def _write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def test_exp40_exemplars_smoke(tmp_path: Path) -> None:
    """Smoke-test exemplar selection end-to-end on toy artifacts.

    This intentionally does NOT require any real dataset or GPU.
    It validates that the exp-layer logic can read eval/index artifacts and
    write exemplars under artifacts/eval/{eval_id}/exemplars.json.
    """

    artifacts_root = tmp_path / "artifacts"
    store = ArtifactStore(root_dir=str(artifacts_root))

    # Create two toy feature matrices for two 'ckpts'
    n, d, k = 32, 8, 5
    rng = np.random.default_rng(0)
    Xa = rng.normal(size=(n, d)).astype(np.float32)
    Xb = rng.normal(size=(n, d)).astype(np.float32)

    # Create kNN indices under artifacts/index/{index_id}/knn.npy
    feat_id_a = "feat_smoke_a"
    feat_id_b = "feat_smoke_b"

    ref_a = ensure_knn_index(artifact_store=store, feat_id=feat_id_a, X=Xa, k=k)
    ref_b = ensure_knn_index(artifact_store=store, feat_id=feat_id_b, X=Xb, k=k)

    ckpt_a, ckpt_b = "ckptA", "ckptB"

    # Minimal metrics payload expected by exp03c/exp40
    metrics = {
        "k": [k],
        "index": {
            "index_ids": {
                ckpt_a: {str(k): ref_a.index_id},
                ckpt_b: {str(k): ref_b.index_id},
            }
        },
        "pairs": [
            {
                "a": ckpt_a,
                "b": ckpt_b,
                "by_k": {str(k): {"jaccard": 0.25, "spearman": 0.0}},
            }
        ],
    }

    # Create eval artifact directory; we will overwrite manifest a bit to include fields used in exemplars context
    eval_cfg = {"k": [k], "pair_mode": "ckpt"}
    query_set_id = "toy:split:train"

    ref_eval = ensure_eval(
        artifact_store=store,
        index_ids=metrics["index"]["index_ids"],
        query_set_id=query_set_id,
        eval_cfg=eval_cfg,
        metrics=metrics,
        cache_policy="refresh",
        manifest_extra={
            "dataset_id": "toy",
            "split_id": "split",
            "indices_hash": stable_hash_id({"n": n}, prefix="idx"),
            "pretrain_id": "toy_pretrain",
        },
    )

    # Ensure exp03c expects manifest.json with above fields (ensure_eval writes, but we double-check presence)
    assert ref_eval.manifest_path.exists()
    assert ref_eval.metrics_path.exists()

    # Run exemplar selection experiment (exp40 is a wrapper of exp03c)
    from experiments.exp40_exemplars.main import run as run_exemplars

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp40_exemplars",
        "run_name": "smoke",
        "append_timestamp": False,
        "artifacts_root": str(artifacts_root),
        "eval_id": ref_eval.eval_id,
        "exemplars": {"k": k, "n": 3, "cache_policy": "refresh"},
        "write_done_file": True,
    }

    run_exemplars(cfg)

    # Validate exemplars were written under artifacts/eval/{eval_id}/exemplars.json
    xp = store.eval_dir(ref_eval.eval_id) / "exemplars.json"
    assert xp.exists(), f"exemplars.json not found: {xp}"
    ex = json.loads(xp.read_text(encoding="utf-8"))
    assert ex["eval_id"] == ref_eval.eval_id
    assert ex["k"] == k
    assert len(ex["query_indices"]) == 3


def test_exp90_plot_fig1_toy_smoke(tmp_path: Path) -> None:
    """Plot-only Fig1 smoke test using fully synthetic inputs.

    This validates that exp90 can read the minimal run_dir artifacts
    (retrieval_metrics.json + ckpt_list.json) and produce figure files.
    """

    from experiments.exp90_plot_fig1.main import run as run_plot

    # Create three fake groups (drift + two calibrations), each with two 'seed' runs.
    in_root = tmp_path / "inputs"
    drift_a = in_root / "drift_seed0"
    drift_b = in_root / "drift_seed1"
    fp_a = in_root / "fp_seed0"
    fp_b = in_root / "fp_seed1"
    ap_a = in_root / "approx_seed0"
    ap_b = in_root / "approx_seed1"
    for d in (drift_a, drift_b, fp_a, fp_b, ap_a, ap_b):
        d.mkdir(parents=True, exist_ok=True)

    ckpt_list = {
        "selected": [
            {"name": "ckpt_000", "step": 0},
            {"name": "ckpt_001", "step": 100},
            {"name": "ckpt_002", "step": 200},
        ]
    }

    # pairs: a->b refers to b-name step placement
    metrics_drift = {
        "layer": "stage4",
        "split": "train",
        "pair_mode": "drift",
        "pairs": [
            {
                "a": "ckpt_000",
                "b": "ckpt_001",
                "by_k": {
                    "10": {"jaccard": 0.10, "spearman": 0.90},
                    "20": {"jaccard": 0.20, "spearman": 0.80},
                },
            },
            {
                "a": "ckpt_001",
                "b": "ckpt_002",
                "by_k": {
                    "10": {"jaccard": 0.15, "spearman": 0.85},
                    "20": {"jaccard": 0.25, "spearman": 0.75},
                },
            },
        ],
    }

    # Calibration curves close to 1.0
    metrics_fp = {
        "layer": "stage4",
        "split": "train",
        "pair_mode": "calib_fp16_fp32",
        "pairs": [
            {
                "a": "ckpt_000",
                "b": "ckpt_001",
                "by_k": {
                    "10": {"jaccard": 0.98, "spearman": 0.99},
                    "20": {"jaccard": 0.99, "spearman": 0.98},
                },
            },
            {
                "a": "ckpt_001",
                "b": "ckpt_002",
                "by_k": {
                    "10": {"jaccard": 0.985, "spearman": 0.985},
                    "20": {"jaccard": 0.995, "spearman": 0.975},
                },
            },
        ],
    }

    metrics_approx = {
        "layer": "stage4",
        "split": "train",
        "pair_mode": "calib_approx",
        "pairs": [
            {
                "a": "ckpt_000",
                "b": "ckpt_001",
                "by_k": {
                    "10": {"jaccard": 0.93, "spearman": 0.95},
                    "20": {"jaccard": 0.94, "spearman": 0.94},
                },
            },
            {
                "a": "ckpt_001",
                "b": "ckpt_002",
                "by_k": {
                    "10": {"jaccard": 0.92, "spearman": 0.93},
                    "20": {"jaccard": 0.935, "spearman": 0.92},
                },
            },
        ],
    }

    for d, m in (
        (drift_a, metrics_drift),
        (drift_b, metrics_drift),
        (fp_a, metrics_fp),
        (fp_b, metrics_fp),
        (ap_a, metrics_approx),
        (ap_b, metrics_approx),
    ):
        _write_json(d / "ckpt_list.json", ckpt_list)
        _write_json(d / "retrieval_metrics.json", m)

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp90_plot_fig1",
        "run_name": "toy",
        "append_timestamp": False,
        "plot": {
            "mode": "ecdf",
            "ks": [10, 20],
            "metric": "both",
            "with_grid": False,
            "groups": [
                {"label": "drift", "input_run_dirs": [str(drift_a), str(drift_b)], "show_seeds": False, "show_band": True},
                {"label": "fp16-vs-fp32", "input_run_dirs": [str(fp_a), str(fp_b)], "show_seeds": False, "show_band": False},
                {"label": "approx-search", "input_run_dirs": [str(ap_a), str(ap_b)], "show_seeds": False, "show_band": False},
            ],
        },
        "write_done_file": True,
    }

    run_plot(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"] / "figs"
    # Vector-first export: SVG is the default. PNG may also be enabled.
    assert (out_dir / "fig1_jaccard_k10.svg").exists() or (out_dir / "fig1_jaccard_k10.png").exists()
    assert (out_dir / "fig1_spearman_k20.svg").exists() or (out_dir / "fig1_spearman_k20.png").exists()


def test_exp21_calib_fp_toy_smoke(tmp_path: Path) -> None:
    """Calibration (fp16 vs fp32) smoke test in toy-mode.

    Ensures exp21 writes retrieval_metrics.json + ckpt_list.json in a format
    that exp90 can consume later.
    """

    from experiments.exp21_calib_fp.main import run as run_calib

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp21_calib_fp",
        "run_name": "toy",
        "append_timestamp": False,
        "toy": True,
        "toy_cfg": {"n_ckpts": 6, "n": 32, "d": 8},
        "ks": [10, 20],
        "write_done_file": True,
    }

    run_calib(cfg)

    run_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    assert (run_dir / "ckpt_list.json").exists()
    assert (run_dir / "retrieval_metrics.json").exists()

    j = json.loads((run_dir / "retrieval_metrics.json").read_text(encoding="utf-8"))
    assert j.get("pair_mode") == "calib_fp16_fp32"
    assert len(j.get("pairs", [])) == 6
    assert "20" in j["pairs"][0]["by_k"]


def test_exp22_calib_approx_toy_smoke(tmp_path: Path) -> None:
    """Calibration (approximate search) smoke test in toy-mode.

    Ensures exp22 writes retrieval_metrics.json + ckpt_list.json in a format
    that exp90 can consume later.
    """

    from experiments.exp22_calib_approx.main import run as run_calib

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp22_calib_approx",
        "run_name": "toy",
        "append_timestamp": False,
        "toy": True,
        "toy_cfg": {"n_ckpts": 6, "n": 32, "d": 8, "noise_std": 0.05},
        "ks": [10, 20],
        "write_done_file": True,
    }

    run_calib(cfg)

    run_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    assert (run_dir / "ckpt_list.json").exists()
    assert (run_dir / "retrieval_metrics.json").exists()

    j = json.loads((run_dir / "retrieval_metrics.json").read_text(encoding="utf-8"))
    assert j.get("pair_mode") == "calib_approx"
    assert len(j.get("pairs", [])) == 6
    assert "20" in j["pairs"][0]["by_k"]


def test_exp91_plot_fig2_toy_smoke(tmp_path: Path) -> None:
    """Plot-only Fig2 smoke test using fully synthetic analysis artifacts."""

    from experiments.exp91_plot_fig2.main import run as run_plot
    from path_ssl_stability.artifacts import ArtifactStore
    from path_ssl_stability.ids import stable_hash_id

    artifacts_root = tmp_path / "artifacts"
    store = ArtifactStore(root_dir=str(artifacts_root))

    analysis_id = stable_hash_id({"toy": True}, prefix="ana")
    ana_dir = store.analysis_dir(analysis_id)
    ana_dir.mkdir(parents=True, exist_ok=True)

    # Create toy ED / CKA CSVs
    ed_csv = ana_dir / "ed.csv"
    ed_csv.write_text(
        "step,stage,ed_pr,split\n"
        "0,stage3,5.0,train\n"
        "100,stage3,5.2,train\n"
        "0,stage4,6.0,train\n"
        "100,stage4,6.1,train\n",
        encoding="utf-8",
    )

    cka_csv = ana_dir / "cka.csv"
    cka_csv.write_text(
        "step_a,step_b,stage,cka,split\n"
        "0,100,stage3,0.90,train\n"
        "0,100,stage4,0.80,train\n",
        encoding="utf-8",
    )

    manifest = {
        "analysis_id": analysis_id,
        "runs": [
            {"run": "toy_run", "ed_csv": str(ed_csv), "cka_csv": str(cka_csv)},
        ],
    }
    (ana_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp91_plot_fig2",
        "run_name": "toy",
        "append_timestamp": False,
        "artifacts_root": str(artifacts_root),
        "plot": {"analysis_id": analysis_id, "emphasize": ["stage4"]},
        "write_done_file": True,
    }
    run_plot(cfg)


def test_exp31_rep_metrics_from_exp30_summary_toy_smoke(tmp_path: Path) -> None:
    """Compute Fig2 tables from synthetic *artifact* features via exp30 summary.json.

    This validates that exp31 can derive `analysis.runs` from `analysis.upstream_exp30`
    without any helper scripts.
    """

    from experiments.exp31_rep_stage_embeddings.main import run as run_metrics
    from path_ssl_stability.artifacts import ArtifactStore
    from path_ssl_stability.features import ArtifactFeatureStore, FeatureBatch
    from path_ssl_stability.ids import stable_hash_id

    artifacts_root = tmp_path / "artifacts"
    store = ArtifactStore(root_dir=str(artifacts_root))
    feat_store = ArtifactFeatureStore(store)

    # --- synthetic features (2 ckpts x 2 layers) ---
    import torch

    layers = ["stage3", "stage4"]
    ckpts = [("step_0.pt", 0), ("step_100.pt", 100)]
    X0 = torch.randn(8, 4)
    X1 = X0 + 0.1
    y = torch.randint(0, 2, (8,))

    extracted = []
    for ckpt_name, step in ckpts:
        for layer in layers:
            feat_id = stable_hash_id(
                {"toy": True, "ckpt": ckpt_name, "step": step, "layer": layer},
                prefix="feat",
            )
            X = X0 if step == 0 else X1
            feat_store.set(feat_id, "val", FeatureBatch(X=X.half(), y=y))
            extracted.append({"feat_id": feat_id, "ckpt": ckpt_name, "step": step, "layer": layer})

    # --- write exp30-like summary.json under results ---
    exp30_run_dir = tmp_path / "results" / "exp30_rep_compute" / "extract_embeddings"
    exp30_run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_id": "toy_dataset",
        "split_id": "split_toy",
        "indices_hash": "idx_toy",
        "pretrain_id": "exp10_center_pretrain/toy_run",
        "pretrain_run_name": "toy_run",
        "ckpt_dir": "(toy)",
        "n_ckpts": 2,
        "layers": layers,
        "dtype": "fp16",
        "splits": ["val"],
        "extracted": extracted,
    }
    (exp30_run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp31_rep_stage_embeddings",
        "run_name": "toy",
        "append_timestamp": False,
        "artifacts_root": str(artifacts_root),
        "analysis": {
            "split": "val",
            "layers": layers,
            "upstream_exp30": {"run_dir": str(exp30_run_dir)},
        },
        "write_done_file": True,
    }

    # deterministic analysis_id (matches exp31's spec construction)
    analysis_spec = {
        "kind": "fig2_rep_tables",
        "split": "val",
        "layers": layers,
        "runs": [
            {
                "name": "toy_run",
                "ckpts": [
                    {
                        "ckpt": "step_0.pt",
                        "step": 0,
                        "feat_ids": {
                            "stage3": extracted[0]["feat_id"],
                            "stage4": extracted[1]["feat_id"],
                        },
                    },
                    {
                        "ckpt": "step_100.pt",
                        "step": 100,
                        "feat_ids": {
                            "stage3": extracted[2]["feat_id"],
                            "stage4": extracted[3]["feat_id"],
                        },
                    },
                ],
            }
        ],
        "upstream_exp30": {
            "run_dir": str(exp30_run_dir),
            "summary_path": str(exp30_run_dir / "summary.json"),
            "summary_sha1": hashlib.sha1((exp30_run_dir / "summary.json").read_bytes()).hexdigest(),
        },
    }
    analysis_id = stable_hash_id(analysis_spec, prefix="ana")

    run_metrics(cfg)
    ana_dir = store.analysis_dir(analysis_id)
    assert (ana_dir / "manifest.json").exists()
    tdir = ana_dir / "tables"
    assert any(p.name.startswith("ed_pr.") and p.suffix == ".csv" for p in tdir.glob("*.csv"))
    assert any(p.name.startswith("cka_consecutive.") and p.suffix == ".csv" for p in tdir.glob("*.csv"))


def test_exp92_plot_fig3_toy_smoke(tmp_path: Path) -> None:
    """Plot-only Fig3 smoke test using synthetic exemplars + tiny HDF5 image store."""

    from experiments.exp92_plot_fig3.main import run as run_plot
    from path_ssl_stability.artifacts import ArtifactStore

    artifacts_root = tmp_path / "artifacts"
    store = ArtifactStore(root_dir=str(artifacts_root))

    # --- toy H5 with 6 RGB images ---
    pcam_h5_dir = tmp_path / "pcam_h5"
    pcam_h5_dir.mkdir(parents=True, exist_ok=True)
    h5_path = pcam_h5_dir / "pcam_toy.h5"
    import h5py
    import numpy as np

    imgs = (np.random.rand(6, 96, 96, 3) * 255).astype(np.uint8)
    with h5py.File(str(h5_path), "w") as h5:
        h5.create_dataset("images", data=imgs, compression="gzip")

    # --- split indices (cache idx -> dataset idx) ---
    split_id = "spl_toy"
    split_dir = artifacts_root / "splits" / split_id
    split_dir.mkdir(parents=True, exist_ok=True)
    import torch
    torch.save({"train": torch.arange(6)}, str(split_dir / "indices.pt"))

    # --- exemplars.json ---
    eval_id = "eva_toy"
    eval_dir = store.eval_dir(eval_id)
    eval_dir.mkdir(parents=True, exist_ok=True)

    exemplars = {
        "context": {
            "split_id": split_id,
            "query_set_id": "pcam:dummy:train",
        },
        "pair": {"a": "A", "b": "B"},
        "k": 3,
        "query_indices": [0],
        "neighbors": {
            "A": [[1, 2, 3]],
            "B": [[3, 4, 5]],
        },
        "per_query_jaccard": [0.0],
    }
    import json
    (eval_dir / "exemplars.json").write_text(json.dumps(exemplars, indent=2), encoding="utf-8")

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp92_plot_fig3",
        "run_name": "toy",
        "append_timestamp": False,
        "artifacts_root": str(artifacts_root),
        "eval_id": eval_id,
        "paths": {"pcam_h5_dir": str(pcam_h5_dir), "images_key": "images"},
        "write_done_file": True,
    }
    run_plot(cfg)
    out_dir = tmp_path / "results" / "exp92_plot_fig3" / "toy" / "fig3"
    # Vector-first export: SVG is the default. PNG may also be enabled.
    assert any(out_dir.glob("*.svg")) or any(out_dir.glob("*.png")), "expected at least one figure"
