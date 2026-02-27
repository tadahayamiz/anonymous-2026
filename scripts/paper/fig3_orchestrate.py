#!/usr/bin/env python
"""Fig3 paper orchestration (Phase 2).

Design:
- Keep existing experiments/ code untouched.
- Orchestrate exp20->33->32->40->92 via scripts/run.py subprocess.
- Expect environment variables to define roots/paths (same as recipes).

This lives under scripts/ to keep merge friction low while Fig3 is still evolving.
Later we can migrate to src/path_ssl_stability/paper/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


def _log(msg: str) -> None:
    print(msg, flush=True)


def _need_env(*names: str) -> None:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"[ERROR] missing required env: {', '.join(missing)}")


def _read_eval_id(summary_path: Path) -> str:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    eid = d.get("eval_id")
    if not isinstance(eid, str) or not eid:
        raise SystemExit(f"[ERROR] invalid eval_id in {summary_path}")
    return eid


def _read_analysis_id(pointer_path: Path) -> str:
    d = json.loads(pointer_path.read_text(encoding="utf-8"))
    aid = d.get("analysis_id")
    if not isinstance(aid, str) or not aid.startswith("ana_"):
        raise SystemExit(f"[ERROR] invalid analysis_id in {pointer_path}: {aid}")
    return aid


def _rm_tree(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)


def _run(cmd: List[str]) -> None:
    _log("[CMD] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def _purge_vm_features(artifacts_root: Path) -> None:
    _rm_tree(artifacts_root / "features")


def _maybe_run_exp20(
    repo_root: Path,
    outroot: Path,
    artifacts_root: Path,
    common_ovr: List[str],
    run20: str,
    split: str,
    force: bool,
) -> str:
    run20_dir = outroot / "exp20_retrieval_eval" / run20
    summary_path = run20_dir / "summary.json"

    if force:
        _log(f"[INFO] FORCE=1: purge exp20 run_dir: {run20_dir}")
        _rm_tree(run20_dir)
        if summary_path.exists():
            try:
                eid = _read_eval_id(summary_path)
                _log(f"[INFO] FORCE=1: purge canonical eval: {artifacts_root / 'eval' / eid}")
                _rm_tree(artifacts_root / "eval" / eid)
            except Exception:
                pass

    if not summary_path.exists():
        _purge_vm_features(artifacts_root)
        _log(f"[RUN] exp20_retrieval_eval {run20}")
        _run(
            [
                sys.executable,
                str(repo_root / "scripts" / "run.py"),
                "--exp",
                "exp20_retrieval_eval",
                "--config",
                "experiments/exp20_retrieval_eval/config.yaml",
                "--override",
                f"run_name={run20}",
                *common_ovr,
                "--override",
                f"split={split}",
            ]
        )
        if not summary_path.exists():
            raise SystemExit(f"[ERROR] exp20 did not produce summary.json: {summary_path}")

    eid = _read_eval_id(summary_path)
    metrics_path = artifacts_root / "eval" / eid / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(f"[ERROR] missing canonical metrics.json: {metrics_path}")
    return eid


def _run_exp(
    repo_root: Path,
    artifacts_root: Path,
    common_ovr: List[str],
    exp: str,
    config: str,
    run_name: str,
    extra_ovr: List[str],
    purge_features: bool = True,
) -> None:
    if purge_features:
        _purge_vm_features(artifacts_root)
    _log(f"[RUN] {exp} {run_name}")
    _run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run.py"),
            "--exp",
            exp,
            "--config",
            config,
            "--override",
            f"run_name={run_name}",
            *common_ovr,
            *extra_ovr,
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "0")))
    ap.add_argument("--split", type=str, default=os.environ.get("SPLIT_OVERRIDE", "val"))
    ap.add_argument("--k", type=int, default=int(os.environ.get("K_OVERRIDE", "20")))
    ap.add_argument("--force", action="store_true", default=os.environ.get("FORCE", "0") == "1")
    ap.add_argument("--clean", action="store_true", default=os.environ.get("CLEAN", "1") == "1")
    ap.add_argument("--prefix", type=str, default=os.environ.get("RUN_PREFIX", "fig3"))
    ap.add_argument("--top_m", type=int, default=int(os.environ.get("TOP_M", "3")))
    ap.add_argument("--plot_prototype_gallery", action="store_true", default=True)
    args = ap.parse_args()

    _need_env(
        "VM_WORK_ROOT",
        "OUTPUT_SUBPATH",
        "PRETRAIN_PARENT_SUBPATH",
        "PRETRAIN_RUN_TEMPLATE",
        "PCAM_DATA_ROOT",
    )

    repo_root = Path(__file__).resolve().parents[1]  # scripts/.. -> repo

    vm_work_root = Path(os.environ["VM_WORK_ROOT"])
    outroot = vm_work_root / os.environ["OUTPUT_SUBPATH"]
    artifacts_root = outroot / "artifacts"

    pretrain_parent_subpath = os.environ["PRETRAIN_PARENT_SUBPATH"].rstrip("/")
    # pretrain root is one level above exp10_ssl_pretrain
    pretrain_root = vm_work_root / Path(pretrain_parent_subpath).parent

    run_template = os.environ["PRETRAIN_RUN_TEMPLATE"]
    run_name = run_template.replace("{seed}", str(args.seed))

    # Common overrides (mirror bash recipes)
    common_ovr = [
        "--override",
        f"output_root={outroot}",
        "--override",
        f"artifacts_root={artifacts_root}",
        "--override",
        "dataset.kind=pcam_h5",
        "--override",
        f"dataset.data_root={os.environ['PCAM_DATA_ROOT']}",
        "--override",
        "append_timestamp=false",
        "--override",
        f"pretrain.root={pretrain_root}",
        "--override",
        "pretrain.exp_name=exp10_ssl_pretrain",
        "--override",
        f"pretrain.run_name={run_name}",
        "--override",
        f"seed={args.seed}",
        "--override",
        "device=cuda",
    ]

    outroot.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    run20 = f"{args.prefix}_exp20_eval_seed{args.seed}_{args.split}_k{args.k}"
    run33 = f"{args.prefix}_exp33_graph_seed{args.seed}_{args.split}_k{args.k}"
    run32 = f"{args.prefix}_exp32_lp_seed{args.seed}_{args.split}_k{args.k}"
    run40 = f"{args.prefix}_exp40_exemplars_seed{args.seed}_{args.split}_k{args.k}"
    run92 = f"{args.prefix}_exp92_plot_seed{args.seed}_{args.split}_k{args.k}"

    if args.clean:
        _log("[INFO] CLEAN=1: purge fig3 run dirs under OUTROOT (keeps canonical artifacts)")
        _rm_tree(outroot / "exp20_retrieval_eval" / run20)
        _rm_tree(outroot / "exp33_graph_metrics" / run33)
        _rm_tree(outroot / "exp32_lp_metrics" / run32)
        _rm_tree(outroot / "exp40_exemplars" / run40)
        _rm_tree(outroot / "exp92_plot_fig3" / run92)

    eid = _maybe_run_exp20(
        repo_root=repo_root,
        outroot=outroot,
        artifacts_root=artifacts_root,
        common_ovr=common_ovr,
        run20=run20,
        split=args.split,
        force=args.force,
    )

    # exp33 graph (real mode)
    _run_exp(
        repo_root,
        artifacts_root,
        common_ovr,
        exp="exp33_graph_metrics",
        config="experiments/exp33_graph_metrics/config.yaml",
        run_name=run33,
        extra_ovr=[
            "--override",
            f"eval_id={eid}",
            "--override",
            "run_mode=real",
        ],
    )
    graph_ptr = outroot / "exp33_graph_metrics" / run33 / "analysis_pointer.json"
    graph_aid = _read_analysis_id(graph_ptr)

    # exp32 lp (optional)
    _run_exp(
        repo_root,
        artifacts_root,
        common_ovr,
        exp="exp32_lp_metrics",
        config="experiments/exp32_lp_metrics/config.yaml",
        run_name=run32,
        extra_ovr=[
            "--override",
            f"eval_id={eid}",
            "--override",
            f"split={args.split}",
        ],
    )
    lp_ptr = outroot / "exp32_lp_metrics" / run32 / "analysis_pointer.json"
    lp_aid = _read_analysis_id(lp_ptr)

    # exp40 exemplars (prototype gallery)
    _run_exp(
        repo_root,
        artifacts_root,
        common_ovr,
        exp="exp40_exemplars",
        config="experiments/exp40_exemplars/config.yaml",
        run_name=run40,
        extra_ovr=[
            "--override",
            f"eval_id={eid}",
            "--override",
            f"split={args.split}",
            "--override",
            f"graph_analysis_id={graph_aid}",
            "--override",
            f"lp_analysis_id={lp_aid}",
            "--override",
            "exemplars.mode=cluster_prototypes",
            "--override",
            f"exemplars.cluster_prototypes.top_m={args.top_m}",
            "--override",
            "exemplars.include_unstable_queries=true",
            "--override",
            "exemplars.cache_policy=refresh",
        ],
    )

    # exp92 plot
    _run_exp(
        repo_root,
        artifacts_root,
        common_ovr,
        exp="exp92_plot_fig3",
        config="experiments/exp92_plot_fig3/config.yaml",
        run_name=run92,
        extra_ovr=[
            "--override",
            f"eval_id={eid}",
            "--override",
            f"split={args.split}",
            "--override",
            f"graph_analysis_id={graph_aid}",
            "--override",
            f"lp_analysis_id={lp_aid}",
            "--override",
            f"paths.pcam_h5_dir={os.environ['PCAM_DATA_ROOT']}",
            "--override",
            f"plot_prototype_gallery={str(args.plot_prototype_gallery).lower()}",
        ],
        purge_features=False,
    )

    # emit a small manifest (per-seed)
    run92_dir = outroot / "exp92_plot_fig3" / run92
    manifest_path = run92_dir / "runs_manifest.json"
    payload = {
        "git_hash": subprocess.getoutput("git rev-parse --short HEAD").strip() or "unknown",
        "seed": args.seed,
        "split": args.split,
        "k": args.k,
        "resolved": {
            "eval_id": eid,
            "graph_analysis_id": graph_aid,
            "lp_analysis_id": lp_aid,
        },
        "run_names": {
            "exp20": run20,
            "exp33": run33,
            "exp32": run32,
            "exp40": run40,
            "exp92": run92,
        },
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _log(f"[OK] wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
