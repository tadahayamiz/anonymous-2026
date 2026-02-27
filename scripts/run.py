# scripts/run.py
from __future__ import annotations

import argparse
import copy
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise ValueError(f"YAML must be a dict: {path}")
    return obj


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge dicts (update overrides base)."""
    out = copy.deepcopy(base)
    for k, v in update.items():
        if (
            k in out
            and isinstance(out[k], dict)
            and isinstance(v, dict)
        ):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_override(s: str) -> tuple[str, Any]:
    """
    key=value
    value is parsed by yaml.safe_load to support numbers/bools/lists/dicts.
    """
    if "=" not in s:
        raise ValueError(f"override must be key=value, got: {s}")
    key, val = s.split("=", 1)
    key = key.strip()
    val = yaml.safe_load(val)
    return key, val


def parse_override_file(s: str) -> tuple[str, Any]:
    """Parse key=path and load the file contents as YAML/JSON.

    This is a robust alternative to passing complex nested structures via
    --override key=<inline-yaml>, which is brittle under shell quoting.
    """
    if "=" not in s:
        raise ValueError(f"override_file must be key=path, got: {s}")
    key, path = s.split("=", 1)
    key = key.strip()
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"override_file not found: {p}")
    txt = p.read_text(encoding="utf-8")
    val = yaml.safe_load(txt)
    return key, val


def set_by_dotted_key(d: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def apply_overrides(cfg: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    for s in overrides:
        k, v = parse_override(s)
        set_by_dotted_key(out, k, v)
    return out


def apply_overrides_file(cfg: Dict[str, Any], overrides_file: List[str]) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    for s in overrides_file:
        k, v = parse_override_file(s)
        set_by_dotted_key(out, k, v)
    return out


def load_sweep(path: str) -> List[Dict[str, Any]]:
    """
    Sweep YAML format (recommended):
      variants:
        - name: small
          regime: {name: small, n_samples: 20000}
        - name: large
          regime: {name: large, n_samples: 200000}

    Also accepts a plain list of dicts.
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)

    if obj is None:
        return []

    if isinstance(obj, dict) and "variants" in obj:
        variants = obj["variants"]
        if not isinstance(variants, list):
            raise ValueError("sweep.variants must be a list")
        return [v for v in variants if isinstance(v, dict)]

    if isinstance(obj, list):
        return [v for v in obj if isinstance(v, dict)]

    raise ValueError(f"Unsupported sweep format: {path}")


def load_experiment_main(exp_name: str):
    exp_main_path = Path("experiments") / exp_name / "main.py"
    if not exp_main_path.exists():
        raise FileNotFoundError(f"Experiment main not found: {exp_main_path}")

    spec = importlib.util.spec_from_file_location(f"{exp_name}_main", str(exp_main_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module: {exp_main_path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    if not hasattr(mod, "run"):
        raise AttributeError(f"{exp_main_path} must define run(cfg: dict) -> Any")
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=str, required=True, help="experiments/<exp>/main.py")
    ap.add_argument("--config", type=str, default=None, help="base config yaml")
    ap.add_argument("--sweep", type=str, default=None, help="sweep yaml (variants)")
    ap.add_argument("--override", type=str, action="append", default=[], help="key=value (dotted keys ok)")
    ap.add_argument(
        "--override_file",
        type=str,
        action="append",
        default=[],
        help="key=/path/to/yaml_or_json (dotted keys ok; robust for complex dict/list)",
    )
    ap.add_argument("--dry_run", action="store_true", help="print resolved configs only")
    ap.add_argument(
        "--append_timestamp",
        action="store_true",
        help="(optional) keep timestamped run dirs (default: fixed run_name).",
    )
    args = ap.parse_args()
    # Ensure repo root execution early (paths for --config/--sweep may be relative)
    os.chdir(Path(__file__).resolve().parent.parent)

    # Hard deprecations (no alias / no fallback).
    if args.exp == "exp12_ssl_pretrain":
        raise SystemExit(
            "exp12_ssl_pretrain is deprecated and must not be used. "
            "Use exp10_ssl_pretrain instead."
        )

    base_cfg: Dict[str, Any] = {}
    if args.config is not None:
        base_cfg = load_yaml(args.config)

    sweep_variants: List[Dict[str, Any]] = []
    if args.sweep is not None:
        sweep_variants = load_sweep(args.sweep)

    # Build config list
    cfgs: List[Dict[str, Any]] = []

    def _infer_run_name(c: Dict[str, Any]) -> str:
        regime = (c.get("regime") or {}).get("name", None)
        init_mode = (c.get("model_init") or {}).get("mode", None)
        seed = c.get("seed", None)
        parts = []
        if isinstance(regime, str) and regime:
            parts.append(regime)
        # include init mode to avoid overwriting scratch/pretrained runs
        if isinstance(init_mode, str) and init_mode.strip():
            parts.append(init_mode.strip().lower())
        if seed is not None:
            parts.append(f"seed{seed}")
        return "_".join(parts) if parts else "run"

    if sweep_variants:
        for v in sweep_variants:
            cfg = deep_merge(base_cfg, v)
            cfg = apply_overrides(cfg, args.override)
            cfg = apply_overrides_file(cfg, args.override_file)
            cfgs.append(cfg)
    else:
        cfg = apply_overrides(base_cfg, args.override)
        cfg = apply_overrides_file(cfg, args.override_file)
        cfgs.append(cfg)

    # ---- attach run_name AFTER cfgs are built ----
    for c in cfgs:
        # 1) prefer explicitly provided run_name (config/override)
        existing = c.get("run_name", None)
        if isinstance(existing, str) and existing.strip():
            run_name = existing.strip()
        else:
            # 2) next: variant.name (sweep)
            vname = c.get("name", None)
            if isinstance(vname, str) and vname.strip():
                run_name = vname.strip()
            else:
                # 3) fallback: infer from regime/seed (else "run")
                run_name = _infer_run_name(c)

        c["run_name"] = run_name
        c["append_timestamp"] = bool(args.append_timestamp)

        # ---- normalize artifact/cache roots (ARTIFACTS_ROOT as the chain center) ----
        # Many experiments use ArtifactStore via maybe_store_from_cfg(cfg), which looks for
        # cfg["artifacts_root"] (preferred) or cfg["cache_root"].
        # To avoid silent drift to a local ./artifacts directory, we inject env ARTIFACTS_ROOT
        # (or fall back to <output_root>/artifacts) when artifacts are enabled.
        use_artifacts = bool(c.get("use_artifacts", True))
        if use_artifacts:
            # 1) prefer explicit cfg values
            art_root = c.get("artifacts_root")
            cache_root = c.get("cache_root")

            def _is_valid_path(v: Any) -> bool:
                return isinstance(v, str) and v.strip() != ""

            def _is_placeholder_path(v: Any) -> bool:
                """Treat common placeholders as *not explicit*.

                Many experiment yamls set:
                  artifacts_root: artifacts
                as a placeholder. If the user provides ARTIFACTS_ROOT via env,
                we should prefer the env path to keep the artifact chain centralized.
                """
                if not isinstance(v, str):
                    return True
                vv = v.strip()
                return vv in {"", "artifacts", "./artifacts"}

            # If artifacts_root is missing OR is a placeholder, prefer env ARTIFACTS_ROOT.
            if _is_placeholder_path(art_root):
                env_art = os.environ.get("ARTIFACTS_ROOT", "").strip()
                if env_art:
                    art_root = env_art

            if _is_placeholder_path(art_root):
                out_root = c.get("output_root")
                if _is_valid_path(out_root):
                    art_root = str(Path(out_root) / "artifacts")
                else:
                    # final fallback: repo-local ./artifacts (explicit)
                    art_root = "artifacts"

            # cache_root: same placeholder logic
            if _is_placeholder_path(cache_root):
                # keep cache under the same root unless explicitly overridden
                cache_root = art_root

            c["artifacts_root"] = art_root
            c["cache_root"] = cache_root

            # Create dirs early to surface permission/path issues before long runs.
            try:
                Path(str(art_root)).mkdir(parents=True, exist_ok=True)
                Path(str(cache_root)).mkdir(parents=True, exist_ok=True)
            except Exception:
                # Directory creation might fail on read-only environments; experiments will
                # raise a clearer error when writing.
                pass

    if args.dry_run:
        for i, c in enumerate(cfgs):
            print(f"--- resolved config #{i} ---")
            print(yaml.safe_dump(c, sort_keys=False))
        return

    mod = load_experiment_main(args.exp)

    for i, cfg in enumerate(cfgs):
        print(f"[RUN] exp={args.exp} job={i+1}/{len(cfgs)}")
        mod.run(cfg)


if __name__ == "__main__":
    main()
