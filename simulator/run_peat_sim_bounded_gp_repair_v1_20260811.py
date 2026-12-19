#!/usr/bin/env python3
"""
PeatSim bounded GP repair / reselection after the Ridge-boundary addendum failure.

Purpose
-------
Repair only the residual-GP candidates whose linear residual baselines were shown
by the completed bounded addendum to change materially when the Ridge alpha search
boundary was extended. The candidate family is frozen:

    direct__matern
    direct__additive_seasonal
    linear_residual__matern
    linear_residual__additive_seasonal

No new kernel, feature set, model family, action model, reward or control experiment
is introduced here.

What this script does
---------------------
1. Verifies the completed observational closure and bounded addendum.
2. Rebuilds the exact audited history frame using the existing forensic core.
3. For every target whose Ridge baseline changed materially:
   - fits the addendum-selected corrected linear baseline per temporal fold;
   - retrains ONLY the two residual-GP screen candidates (512 inducing, seed 0);
   - reuses the baseline-independent direct-GP screen caches;
   - reselects GP mean by median validation NRMSE and GP probability by median
     validation NLL across the same 3 temporal folds;
   - ensures three finalist seeds for whichever repaired candidates are selected.
4. Leaves unaffected targets exactly on the previously selected GP caches.
5. Runs a minimal chronology-clean fold-2 recursive sanity check:
   - validation chain: Dec-2021 start -> 2022 targets;
   - evaluation chain: Dec-2022 start -> 2023 targets;
   - horizons 1, 3, 6, 12 months;
   - variance scale fitted ONLY on the validation chain, then applied to 2023.
6. Publishes exactly three review files plus retained caches needed by the next stage.

This is intentionally a bounded repair, not a new model search and not the final
GP-native control experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    import gpytorch
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("gpytorch is required for the bounded GP repair") from exc


SCRIPT_VERSION = "2026-08-11-peat-sim-bounded-gp-repair-v1"
DEFAULT_OUTPUT_NAME = "observational-world-model-gp-repair-v1"
DEFAULT_CLOSURE_NAME = "observational-world-model-closure-v1"
DEFAULT_ADDENDUM_NAME = "observational-world-model-closure-addendum-v1"
DEFAULT_STRESS_NAME = "observational-stress-tests-v1"

CANDIDATES = (
    "direct__matern",
    "direct__additive_seasonal",
    "linear_residual__matern",
    "linear_residual__additive_seasonal",
)
HORIZONS = (1, 3, 6, 12)
ORIGINAL_RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
EXPECTED_EXTENDED_ALPHAS = (
    0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 1316.07,
    3000.0, 10000.0, 30000.0,
)
TEMPORAL_FOLDS = (
    {"fold": 0, "train_end": "2019-12-01", "validation_year": 2020, "evaluation_year": 2021},
    {"fold": 1, "train_end": "2020-12-01", "validation_year": 2021, "evaluation_year": 2022},
    {"fold": 2, "train_end": "2021-12-01", "validation_year": 2022, "evaluation_year": 2023},
)


class RepairError(RuntimeError):
    pass


@dataclass(frozen=True)
class Paths:
    root: Path
    closure_output: Path
    closure_cache: Path
    addendum_output: Path
    output: Path
    work: Path
    new_cache: Path
    staging_cache: Path
    sanity_cache: Path
    scratch: Path

    @classmethod
    def make(cls, root: Path, closure_name: str, addendum_name: str, output_name: str) -> "Paths":
        wm = root / "data" / "processed" / "world-models"
        closure_output = wm / closure_name
        addendum_output = wm / addendum_name
        output = wm / output_name
        work = output.with_name(output.name + ".work")
        return cls(
            root=root,
            closure_output=closure_output,
            closure_cache=closure_output.with_name(closure_output.name + ".work") / "cache",
            addendum_output=addendum_output,
            output=output,
            work=work,
            new_cache=work / "_cache" / "repaired_gp",
            staging_cache=work / "_cache" / "staging_temporal",
            sanity_cache=work / "_cache" / "recursive_sanity",
            scratch=work / "_scratch",
        )


def parse_args() -> argparse.Namespace:
    root = Path(os.environ.get("PEAT_SIM_ROOT", "."))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=root)
    p.add_argument(
        "--closure-script", type=Path,
        default=root / "final_observational_world_model_closure_v1_fixed_v3_rollout_finite_resume.py",
    )
    p.add_argument(
        "--core-script", type=Path,
        default=root / "run_forensic_world_model_respecification_fixed_v4_plot_duplicate_labels_resume.py",
    )
    p.add_argument(
        "--addendum-script", type=Path,
        default=root / "observational_world_model_bounded_addendum_and_freeze_v1.py",
    )
    p.add_argument("--closure-output-name", default=DEFAULT_CLOSURE_NAME)
    p.add_argument("--addendum-output-name", default=DEFAULT_ADDENDUM_NAME)
    p.add_argument("--stress-name", default=DEFAULT_STRESS_NAME)
    p.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--gp-max-epochs", type=int, default=30)
    p.add_argument("--gp-min-epochs", type=int, default=10)
    p.add_argument("--gp-patience", type=int, default=6)
    p.add_argument("--gp-batch-size", type=int, default=1024)
    p.add_argument("--prediction-batch-size", type=int, default=4096)
    p.add_argument("--progress-every", type=int, default=5)
    p.add_argument("--rollout-particles", type=int, default=16)
    p.add_argument("--minimum-rollout-cells", type=int, default=500)
    p.add_argument("--variance-scale-min", type=float, default=0.05)
    p.add_argument("--variance-scale-max", type=float, default=100.0)
    p.add_argument("--minimum-coverage95", type=float, default=0.75)
    p.add_argument("--maximum-macro-nrmse", type=float, default=1.0)
    p.add_argument("--maximum-target-nrmse", type=float, default=1.50)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be >= 1")
    if args.gp_max_epochs < 30:
        p.error("--gp-max-epochs must be >= 30")
    if args.gp_min_epochs < 1 or args.gp_min_epochs > args.gp_max_epochs:
        p.error("invalid GP epoch bounds")
    if args.gp_patience < 1:
        p.error("--gp-patience must be >= 1")
    if args.gp_batch_size < 128 or args.prediction_batch_size < 128:
        p.error("GP/prediction batch sizes must be >= 128")
    if args.rollout_particles < 4 or args.rollout_particles % 2:
        p.error("--rollout-particles must be an even integer >= 4")
    if args.minimum_rollout_cells < 100:
        p.error("--minimum-rollout-cells must be >= 100")
    if args.variance_scale_min <= 0 or args.variance_scale_max <= args.variance_scale_min:
        p.error("invalid variance scale bounds")
    return args


def progress(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_module(path: Path, name: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RepairError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RepairError("CUDA requested but unavailable")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(threads)))
    try:
        torch.set_num_interop_threads(max(1, min(int(threads), 2)))
    except RuntimeError:
        pass


def prepare_work(paths: Paths, overwrite: bool) -> None:
    if overwrite:
        if paths.output.exists():
            shutil.rmtree(paths.output)
        if paths.work.exists():
            shutil.rmtree(paths.work)
    if paths.output.exists():
        report = paths.output / "01_gp_repair_report.json"
        if report.is_file():
            print(f"Repair already complete: {paths.output}")
            print("Use --overwrite only if you intentionally want to recompute it.")
            raise SystemExit(0)
        raise RepairError(f"Output exists but is incomplete/unrecognised: {paths.output}")
    paths.work.mkdir(parents=True, exist_ok=True)
    paths.new_cache.mkdir(parents=True, exist_ok=True)
    paths.staging_cache.mkdir(parents=True, exist_ok=True)
    paths.sanity_cache.mkdir(parents=True, exist_ok=True)
    paths.scratch.mkdir(parents=True, exist_ok=True)


def verify_sources(paths: Paths, closure_script: Path, core_script: Path, addendum_script: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    for p in (closure_script, core_script, addendum_script):
        if not p.is_file():
            raise FileNotFoundError(p)
    closure_report_path = paths.closure_output / "closure_report.json"
    addendum_report_path = paths.addendum_output / "addendum_report.json"
    for p in (closure_report_path, addendum_report_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    if not paths.closure_cache.is_dir():
        raise RepairError(f"Missing closure cache: {paths.closure_cache}")
    closure_report = json.loads(closure_report_path.read_text(encoding="utf-8"))
    addendum_report = json.loads(addendum_report_path.read_text(encoding="utf-8"))
    if closure_report.get("status") != "PASS":
        raise RepairError(f"Closure is not PASS: {closure_report.get('status')}")
    if addendum_report.get("status") != "PASS":
        raise RepairError(f"Addendum is not PASS: {addendum_report.get('status')}")
    expected_hash = addendum_report.get("protocol", {}).get("source_closure_report_sha256")
    actual_hash = sha256(closure_report_path)
    if expected_hash != actual_hash:
        raise RepairError(
            "The addendum was not run against the currently published closure report: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    return closure_report, addendum_report


def selected_map(report: dict[str, Any], role: str, states: list[str]) -> dict[str, str]:
    table = report.get("selected_models", {})
    out: dict[str, str] = {}
    for target in states:
        key = f"{role}::{target}"
        if key not in table:
            raise RepairError(f"Missing selected model in closure report: {key}")
        out[target] = str(table[key])
    return out


def candidate_seed(fold: int, target_index: int, seed_index: int) -> int:
    return 20260728 + 31_337 * seed_index + 100_000 * fold + 10_000 * target_index


def fit_baseline_bundle(
    *,
    closure: Any,
    arrays: dict[str, np.ndarray],
    target_index: int,
    target: str,
    fold: int,
    original_linear: dict[str, str],
    ridge_summary: dict[str, Any],
    affected: set[str],
) -> Any:
    if target in affected:
        info = ridge_summary["targets"][target]
        name = str(info["extended_best_candidate"])
        alpha_map = info.get("extended_fold_alphas", {})
        if name.startswith("ridge_"):
            if str(fold) not in alpha_map:
                raise RepairError(f"Missing extended fold alpha for target={target} fold={fold}")
            alphas = [float(alpha_map[str(fold)])]
        else:
            alphas = list(EXPECTED_EXTENDED_ALPHAS)
    else:
        name = original_linear[target]
        alphas = list(ORIGINAL_RIDGE_ALPHAS)
    return closure.fit_linear_by_name(
        name,
        arrays["Xb_train"], arrays["Xh_train"], arrays["y_train"],
        arrays["Xb_validation"], arrays["Xh_validation"], arrays["y_validation"],
        target_index, alphas,
    )


def baseline_predictions(bundle: Any, arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bundle.feature_set == "base13":
        return (
            bundle.predict(arrays["Xb_train"]),
            bundle.predict(arrays["Xb_validation"]),
            bundle.predict(arrays["Xb_evaluation"]),
        )
    return (
        bundle.predict(arrays["Xh_train"]),
        bundle.predict(arrays["Xh_validation"]),
        bundle.predict(arrays["Xh_evaluation"]),
    )


def gp_train_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        no_resume=False,
        threads=args.threads,
        gp_batch_size=args.gp_batch_size,
        gp_max_epochs=args.gp_max_epochs,
        gp_min_epochs=args.gp_min_epochs,
        gp_patience=args.gp_patience,
        prediction_batch_size=args.prediction_batch_size,
        progress_every=args.progress_every,
    )


def load_gp_payload(closure: Any, path: Path) -> dict[str, Any]:
    payload = closure.load_torch_cache(path)
    if payload is None:
        raise RepairError(f"Missing/corrupt GP cache: {path}")
    if payload.get("kind") != "svgp":
        raise RepairError(f"Unexpected GP cache kind at {path}: {payload.get('kind')}")
    return payload


def train_or_reuse_candidate(
    *,
    closure: Any,
    paths: Paths,
    arrays: dict[str, np.ndarray],
    baseline: tuple[np.ndarray, np.ndarray, np.ndarray],
    candidate: str,
    target: str,
    target_index: int,
    fold: int,
    seed_index: int,
    calendar_indices: tuple[int, int],
    device: torch.device,
    train_args: SimpleNamespace,
    force_repair_residual: bool,
) -> tuple[dict[str, Any], Path, str]:
    formulation, kernel = candidate.split("__", 1)
    seed = candidate_seed(fold, target_index, seed_index)
    filename = closure.gp_cache_name("temporal", fold, target, candidate, 512, seed)
    original = paths.closure_cache / filename
    repaired = paths.new_cache / filename

    # Direct GP is baseline-independent, so an existing exact cache is reusable.
    if formulation == "direct" and original.is_file():
        return load_gp_payload(closure, original), original, "reused_original_direct"

    # Unaffected residual finalists are intentionally preserved exactly.
    if formulation == "linear_residual" and not force_repair_residual and original.is_file():
        return load_gp_payload(closure, original), original, "reused_original_unaffected_residual"

    bt, bv, be = baseline
    preds, summary = closure.train_gp(
        repaired,
        arrays["Xh_train"], arrays["Xh_validation"], arrays["Xh_evaluation"],
        arrays["y_train"][:, target_index], arrays["y_validation"][:, target_index], arrays["y_evaluation"][:, target_index],
        bt, bv, be,
        formulation, kernel, target, seed, 512, calendar_indices,
        device, train_args, fold, "temporal",
    )
    payload = load_gp_payload(closure, repaired)
    # Defensive identity checks: do not accept a resumed cache from another candidate.
    if str(payload.get("formulation")) != formulation or str(payload.get("kernel")) != kernel:
        raise RepairError(f"Repaired cache identity mismatch: {repaired}")
    return payload, repaired, "trained_repair_cache"


def link_original_cache(paths: Paths) -> None:
    progress("Creating lightweight staging view of the immutable original temporal cache")
    for src in paths.closure_cache.glob("*.pt"):
        dst = paths.staging_cache / src.name
        if dst.exists() or dst.is_symlink():
            continue
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)


def overlay_cache(source: Path, destination_dir: Path) -> Path:
    destination = destination_dir / source.name
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def metric_nrmse(actual: np.ndarray, pred: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((pred - actual) ** 2, axis=0)) / scales


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float).reshape(-1)
    y = np.asarray(y, float).reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < 3:
        return float("nan")
    xf = x[finite]
    yf = y[finite]
    if np.ptp(xf) == 0.0 or np.ptp(yf) == 0.0:
        return float("nan")
    # Rank correlation without taking a scipy dependency here.
    xr = pd.Series(xf).rank(method="average").to_numpy(float)
    yr = pd.Series(yf).rank(method="average").to_numpy(float)
    return float(np.corrcoef(xr, yr)[0, 1])


def gaussian_nll(y: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(var, float), 1e-12)
    return 0.5 * (np.log(2.0 * np.pi * v) + (np.asarray(y, float) - np.asarray(mean, float)) ** 2 / v)


def build_sanity_rows(
    *,
    results: dict[tuple[str, int], dict[str, Any]],
    calibration: dict[int, np.ndarray],
    states: list[str],
    scales: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    deterministic = (
        ("persistence", "persistence"),
        ("linear", "corrected_linear"),
        ("mlp_selected", "mlp_selected"),
        ("gp_mean", "gp_mean_repaired"),
        ("gp_prob_mean", "gp_prob_mean_repaired"),
    )
    for split in ("validation", "evaluation"):
        for horizon in HORIZONS:
            result = results[(split, horizon)]
            actual = np.asarray(result["actual"], float)
            cells = int(len(result["cell_indices"]))
            for key, label in deterministic:
                pred = np.asarray(result[key], float)
                vals = metric_nrmse(actual, pred, scales)
                for j, target in enumerate(states):
                    rows.append({
                        "split": split, "horizon_months": horizon, "model": label,
                        "target": target, "metric": "nrmse", "value": float(vals[j]), "cells": cells,
                    })
                rows.append({
                    "split": split, "horizon_months": horizon, "model": label,
                    "target": "__macro__", "metric": "nrmse", "value": float(np.mean(vals)), "cells": cells,
                })

            mean = np.asarray(result["gp_prob_mean"], float)
            raw_var = np.maximum(np.asarray(result["gp_prob_var"], float), 1e-12)
            calibrated_var = raw_var * calibration[horizon][None, :]
            for model_label, variance in (
                ("gp_prob_uncalibrated", raw_var),
                ("gp_prob_calibrated", calibrated_var),
            ):
                std = np.sqrt(variance)
                abs_error = np.abs(actual - mean)
                nll = gaussian_nll(actual, mean, variance)
                coverage95 = abs_error <= 1.959963984540054 * std
                for j, target in enumerate(states):
                    rows.extend([
                        {
                            "split": split, "horizon_months": horizon, "model": model_label,
                            "target": target, "metric": "gaussian_nll", "value": float(nll[:, j].mean()), "cells": cells,
                        },
                        {
                            "split": split, "horizon_months": horizon, "model": model_label,
                            "target": target, "metric": "coverage_95", "value": float(coverage95[:, j].mean()), "cells": cells,
                        },
                        {
                            "split": split, "horizon_months": horizon, "model": model_label,
                            "target": target, "metric": "uncertainty_error_spearman",
                            "value": safe_spearman(std[:, j], abs_error[:, j]), "cells": cells,
                        },
                    ])
                rows.extend([
                    {
                        "split": split, "horizon_months": horizon, "model": model_label,
                        "target": "__macro__", "metric": "gaussian_nll", "value": float(nll.mean()), "cells": cells,
                    },
                    {
                        "split": split, "horizon_months": horizon, "model": model_label,
                        "target": "__macro__", "metric": "coverage_95",
                        "value": float(np.mean(coverage95.mean(axis=0))), "cells": cells,
                    },
                ])
    return pd.DataFrame(rows)


def value_from_sanity(
    sanity: pd.DataFrame, *, split: str, horizon: int, model: str, target: str, metric: str,
) -> float:
    q = sanity.loc[
        sanity["split"].eq(split)
        & sanity["horizon_months"].eq(horizon)
        & sanity["model"].eq(model)
        & sanity["target"].eq(target)
        & sanity["metric"].eq(metric),
        "value",
    ]
    if len(q) != 1:
        raise RepairError(
            f"Expected one sanity metric split={split} h={horizon} model={model} target={target} metric={metric}; got {len(q)}"
        )
    return float(q.iloc[0])


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    root = args.project_root.expanduser().resolve()
    closure_script = args.closure_script.expanduser().resolve()
    core_script = args.core_script.expanduser().resolve()
    addendum_script = args.addendum_script.expanduser().resolve()
    paths = Paths.make(root, args.closure_output_name, args.addendum_output_name, args.output_name)
    prepare_work(paths, args.overwrite)
    closure_report, addendum_report = verify_sources(paths, closure_script, core_script, addendum_script)

    configure(20260811, args.threads)
    device = resolve_device(args.device)
    progress(f"Runtime: {SCRIPT_VERSION} | device={device} | threads={args.threads}")

    closure = load_module(closure_script, "peat_sim_gp_repair_closure")
    core = load_module(core_script, "peat_sim_gp_repair_core")
    addendum = load_module(addendum_script, "peat_sim_gp_repair_addendum")
    closure.__CORE__ = core

    # Rebuild the same audited feature frame as the closure/addendum, while keeping
    # any regenerated audit side-products inside this repair workspace.
    core_paths = core.Paths.make(root, args.closure_output_name, args.stress_name)
    scratch_core = paths.scratch / "core_audit"
    scratch_core.mkdir(parents=True, exist_ok=True)
    core_paths = core_paths.__class__(**{
        **core_paths.__dict__,
        "work": scratch_core,
        "output": paths.scratch,
    })
    audit = closure.Audit()
    progress("[1/6] Rebuilding audited history frame")
    frame, schema, dataset_report, base, full, states, forcing = core.build_history_frame(
        core_paths, audit, SimpleNamespace(min_cell_retention=0.90)
    )
    if list(states) != ["ndvi", "ndwi", "vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]:
        raise RepairError(f"Unexpected state ordering: {states}")
    if "target_month_sin" not in full or "target_month_cos" not in full:
        raise RepairError("History feature set is missing target-month calendar features")
    calendar_indices = (full.index("target_month_sin"), full.index("target_month_cos"))

    original_linear = selected_map(closure_report, "linear", states)
    original_mlp = selected_map(closure_report, "mlp", states)
    original_gp_mean = selected_map(closure_report, "gp_mean", states)
    original_gp_prob = selected_map(closure_report, "gp_prob", states)

    ridge_summary = addendum_report.get("ridge_boundary_summary", {})
    target_summary = ridge_summary.get("targets", {})
    if set(target_summary) != set(states):
        raise RepairError("Addendum Ridge summary does not cover exactly the six state targets")
    affected = {target for target in states if bool(target_summary[target].get("materially_better"))}
    if not affected:
        raise RepairError("Addendum reports no material Ridge change; bounded GP repair should not be run")

    # The addendum's failure specifically concerned residual GPs on materially
    # changed baselines. We additionally repair VV_ASC residual candidates even if
    # its old winner was direct, because the improved residual baseline must be
    # allowed to compete fairly against the direct candidate.
    progress(f"Affected targets requiring residual-GP reselection: {sorted(affected)}")

    train_args = gp_train_args(args)
    arrays_by_fold: dict[int, dict[str, np.ndarray]] = {}
    baseline_by_fold: dict[int, dict[str, Any]] = {}
    baseline_pred_by_fold: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    progress("[2/6] Fitting exact corrected residual baselines")
    for fold_def in TEMPORAL_FOLDS:
        fold = int(fold_def["fold"])
        idx = closure.temporal_indices(frame, fold_def)
        arrays = closure.feature_arrays(frame, idx, base, full, states)
        arrays_by_fold[fold] = arrays
        baseline_by_fold[fold] = {}
        baseline_pred_by_fold[fold] = {}
        for j, target in enumerate(states):
            bundle = fit_baseline_bundle(
                closure=closure, arrays=arrays, target_index=j, target=target, fold=fold,
                original_linear=original_linear, ridge_summary=ridge_summary, affected=affected,
            )
            baseline_by_fold[fold][target] = bundle
            baseline_pred_by_fold[fold][target] = baseline_predictions(bundle, arrays)

    progress("[3/6] Bounded GP screen repair and reselection")
    candidate_rows: list[dict[str, Any]] = []
    selected_gp_mean = dict(original_gp_mean)
    selected_gp_prob = dict(original_gp_prob)

    # Only affected targets are re-opened. Each gets exactly the same four frozen
    # candidates and the same one-seed-per-fold screening unit as the original closure.
    for j, target in enumerate(states):
        if target not in affected:
            continue
        for fold_def in TEMPORAL_FOLDS:
            fold = int(fold_def["fold"])
            arrays = arrays_by_fold[fold]
            baseline = baseline_pred_by_fold[fold][target]
            for candidate in CANDIDATES:
                payload, cache_path, source = train_or_reuse_candidate(
                    closure=closure, paths=paths, arrays=arrays, baseline=baseline,
                    candidate=candidate, target=target, target_index=j, fold=fold, seed_index=0,
                    calendar_indices=calendar_indices, device=device, train_args=train_args,
                    force_repair_residual=candidate.startswith("linear_residual__"),
                )
                summary = payload["summary"]
                candidate_rows.append({
                    "target": target,
                    "fold": fold,
                    "candidate": candidate,
                    "screen_seed_index": 0,
                    "screen_seed": candidate_seed(fold, j, 0),
                    "cache_source": source,
                    "cache_path": str(cache_path),
                    "validation_nrmse": float(summary["validation_nrmse"]),
                    "validation_nll": float(summary["validation_nll"]),
                    "evaluation_nrmse": float(summary.get("evaluation_nrmse", np.nan)),
                    "evaluation_nll": float(summary.get("evaluation_nll", np.nan)),
                    "selected_mean": False,
                    "selected_prob": False,
                })

        temp = pd.DataFrame([r for r in candidate_rows if r["target"] == target])
        agg = temp.groupby("candidate", as_index=False).agg(
            median_validation_nrmse=("validation_nrmse", "median"),
            median_validation_nll=("validation_nll", "median"),
        )
        mean_winner = str(agg.sort_values(["median_validation_nrmse", "candidate"]).iloc[0]["candidate"])
        prob_winner = str(agg.sort_values(["median_validation_nll", "candidate"]).iloc[0]["candidate"])
        selected_gp_mean[target] = mean_winner
        selected_gp_prob[target] = prob_winner
        progress(f"[RESELECT] {target}: mean={mean_winner} | prob={prob_winner}")

    for row in candidate_rows:
        row["selected_mean"] = row["candidate"] == selected_gp_mean[row["target"]]
        row["selected_prob"] = row["candidate"] == selected_gp_prob[row["target"]]

    # Ensure three seeds for every newly selected affected-target finalist. Direct
    # candidates continue to reuse old exact caches where available; repaired
    # residual candidates always come from the corrected-baseline repair cache.
    finalist_sources: dict[str, dict[str, list[str]]] = {"gp_mean": {}, "gp_prob": {}}
    new_selected_cache_paths: set[Path] = set()
    for j, target in enumerate(states):
        role_candidates = {selected_gp_mean[target], selected_gp_prob[target]}
        for candidate in sorted(role_candidates):
            for fold_def in TEMPORAL_FOLDS:
                fold = int(fold_def["fold"])
                arrays = arrays_by_fold[fold]
                baseline = baseline_pred_by_fold[fold][target]
                for seed_index in range(3):
                    payload, cache_path, source = train_or_reuse_candidate(
                        closure=closure, paths=paths, arrays=arrays, baseline=baseline,
                        candidate=candidate, target=target, target_index=j, fold=fold, seed_index=seed_index,
                        calendar_indices=calendar_indices, device=device, train_args=train_args,
                        force_repair_residual=(target in affected and candidate.startswith("linear_residual__")),
                    )
                    if source == "trained_repair_cache":
                        new_selected_cache_paths.add(cache_path)
        finalist_sources["gp_mean"][target] = [
            str((paths.new_cache if (target in affected and selected_gp_mean[target].startswith("linear_residual__")) else paths.closure_cache)
                / closure.gp_cache_name("temporal", 2, target, selected_gp_mean[target], 512, candidate_seed(2, j, s)))
            for s in range(3)
        ]
        finalist_sources["gp_prob"][target] = [
            str((paths.new_cache if (target in affected and selected_gp_prob[target].startswith("linear_residual__")) else paths.closure_cache)
                / closure.gp_cache_name("temporal", 2, target, selected_gp_prob[target], 512, candidate_seed(2, j, s)))
            for s in range(3)
        ]

    candidate_df = pd.DataFrame(candidate_rows).sort_values(["target", "fold", "candidate"]).reset_index(drop=True)
    candidate_path = paths.work / "02_gp_candidate_selection.csv"
    atomic_csv(candidate_path, candidate_df)

    progress("[4/6] Building exact staged cache for repaired finalists")
    link_original_cache(paths)
    # Overlay every newly generated cache that can be selected by the repaired maps.
    for src in sorted(new_selected_cache_paths):
        overlay_cache(src, paths.staging_cache)
    # Also overlay repaired seed-0 screen caches for selected residual finalists; the
    # set above contains them, but this assertion guards against accidental omission.
    for j, target in enumerate(states):
        for candidate in {selected_gp_mean[target], selected_gp_prob[target]}:
            for s in range(3):
                name = closure.gp_cache_name("temporal", 2, target, candidate, 512, candidate_seed(2, j, s))
                staged = paths.staging_cache / name
                if not staged.is_file():
                    raise RepairError(f"Missing staged fold-2 finalist cache: {staged}")

    progress("[5/6] Fold-2 validation-only calibration and 2023 recursive sanity")
    cube = addendum.build_source_cube(core_paths, frame, base, states, forcing)
    # Fold 2 is the planning/final temporal model: train <= 2021, validate 2022,
    # evaluate 2023. Portable baselines must exactly match the repaired residual GP.
    fold2_portable = {
        target: addendum.portable_linear_from_bundle(baseline_by_fold[2][target])
        for target in states
    }
    arrays2 = arrays_by_fold[2]
    scales = arrays2["y_train"].std(axis=0)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise RepairError("Invalid target scales in fold 2")

    signature_payload = {
        "script_version": SCRIPT_VERSION,
        "selected_gp_mean": selected_gp_mean,
        "selected_gp_prob": selected_gp_prob,
        "affected": sorted(affected),
        "fold2_baselines": {
            target: {
                "name": str(baseline_by_fold[2][target].name),
                "feature_set": str(baseline_by_fold[2][target].feature_set),
                "alpha": None if baseline_by_fold[2][target].alpha is None else float(baseline_by_fold[2][target].alpha),
            }
            for target in states
        },
        "particles": args.rollout_particles,
    }
    cache_signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode("utf-8")).hexdigest()
    results: dict[tuple[str, int], dict[str, Any]] = {}
    starts = {
        "validation": pd.Timestamp("2021-12-01"),
        "evaluation": pd.Timestamp("2022-12-01"),
    }
    for split, start in starts.items():
        inference = addendum.InferenceCache(closure, device, args.prediction_batch_size)
        for horizon in HORIZONS:
            progress(f"[SANITY] split={split} start={start.date()} horizon={horizon}")
            results[(split, horizon)] = addendum.run_rollout_scenario(
                closure=closure,
                cube=cube,
                fold=2,
                split=f"repair_{split}",
                start=start,
                horizon=horizon,
                base=base,
                full=full,
                states=states,
                forcing=forcing,
                selected_linear_bundles=fold2_portable,
                selected_mlp=original_mlp,
                selected_gp_mean=selected_gp_mean,
                selected_gp_prob=selected_gp_prob,
                closure_cache=paths.staging_cache,
                addendum_cache=paths.sanity_cache,
                particles=args.rollout_particles,
                device=device,
                prediction_batch_size=args.prediction_batch_size,
                no_resume=False,
                minimum_cells=args.minimum_rollout_cells,
                cache_signature=cache_signature,
                inference=inference,
            )

    calibration: dict[int, np.ndarray] = {}
    calibration_records: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        val = results[("validation", horizon)]
        y = np.asarray(val["actual"], float)
        mean = np.asarray(val["gp_prob_mean"], float)
        var = np.maximum(np.asarray(val["gp_prob_var"], float), 1e-12)
        raw = np.mean((y - mean) ** 2 / var, axis=0)
        applied = np.clip(raw, args.variance_scale_min, args.variance_scale_max)
        calibration[horizon] = applied
        for j, target in enumerate(states):
            calibration_records.append({
                "split": "validation",
                "horizon_months": horizon,
                "model": "gp_prob_calibration",
                "target": target,
                "metric": "variance_scale",
                "value": float(applied[j]),
                "raw_value": float(raw[j]),
                "cells": int(len(val["cell_indices"])),
            })

    sanity = build_sanity_rows(results=results, calibration=calibration, states=states, scales=scales)
    calibration_df = pd.DataFrame(calibration_records)
    # Keep the calibration scales in the same review CSV so only three files need upload.
    for col in sanity.columns:
        if col not in calibration_df.columns:
            calibration_df[col] = np.nan
    for col in calibration_df.columns:
        if col not in sanity.columns:
            sanity[col] = np.nan
    sanity = pd.concat([sanity, calibration_df[sanity.columns]], ignore_index=True)
    sanity_path = paths.work / "03_gp_recursive_sanity.csv"
    atomic_csv(sanity_path, sanity)

    progress("[6/6] Decision gates and report")
    horizon_details: dict[str, Any] = {}
    approved: list[int] = []
    for horizon in HORIZONS:
        macro = value_from_sanity(
            sanity, split="evaluation", horizon=horizon,
            model="gp_mean_repaired", target="__macro__", metric="nrmse",
        )
        target_vals = [
            value_from_sanity(
                sanity, split="evaluation", horizon=horizon,
                model="gp_mean_repaired", target=target, metric="nrmse",
            )
            for target in states
        ]
        coverage = value_from_sanity(
            sanity, split="evaluation", horizon=horizon,
            model="gp_prob_calibrated", target="__macro__", metric="coverage_95",
        )
        is_approved = bool(
            np.isfinite(macro)
            and macro < args.maximum_macro_nrmse
            and max(target_vals) <= args.maximum_target_nrmse
            and np.isfinite(coverage)
            and coverage >= args.minimum_coverage95
        )
        if is_approved:
            approved.append(horizon)
        horizon_details[str(horizon)] = {
            "approved": is_approved,
            "gp_macro_nrmse": macro,
            "worst_target_nrmse": float(max(target_vals)),
            "calibrated_macro_coverage95": coverage,
        }

    selection_changes = {
        target: {
            "old_mean": original_gp_mean[target],
            "new_mean": selected_gp_mean[target],
            "old_prob": original_gp_prob[target],
            "new_prob": selected_gp_prob[target],
            "mean_candidate_changed": original_gp_mean[target] != selected_gp_mean[target],
            "prob_candidate_changed": original_gp_prob[target] != selected_gp_prob[target],
        }
        for target in states
    }
    repaired_residual_in_final = sorted([
        target for target in affected
        if selected_gp_mean[target].startswith("linear_residual__")
        or selected_gp_prob[target].startswith("linear_residual__")
    ])
    any_candidate_name_changed = any(
        item["mean_candidate_changed"] or item["prob_candidate_changed"]
        for item in selection_changes.values()
    )
    all_horizons_approved = set(approved) == set(HORIZONS)

    if all_horizons_approved:
        if repaired_residual_in_final:
            next_step = "TARGETED_BUFFERED_SPATIAL_CONFIRMATION_THEN_GP_NATIVE_CONTROL_VALIDATION"
        else:
            next_step = "GP_NATIVE_CONTROL_VALIDATION; OLD_DIRECT_GP_SPATIAL_EVIDENCE_REMAINS_MODEL_EXACT"
        status = "PASS_BOUNDED_GP_REPAIR"
    else:
        next_step = "REVIEW_REPAIRED_GP_FAILURES_BEFORE_ANY_CONTROL_RERUN"
        status = "REVIEW_REQUIRED"

    report = {
        "status": status,
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "project_root": str(root),
        "protocol": {
            "purpose": "bounded residual-GP repair after material Ridge-boundary change",
            "candidate_set": list(CANDIDATES),
            "screening": "same three temporal folds, one seed per candidate/fold, 512 inducing points",
            "finalist_robustness": "three seeds for selected mean/prob candidates",
            "gp_epochs": {
                "max": args.gp_max_epochs,
                "min": args.gp_min_epochs,
                "patience": args.gp_patience,
            },
            "selection": {
                "mean": "minimum median validation NRMSE across temporal folds",
                "probability": "minimum median validation Gaussian NLL across temporal folds",
            },
            "sanity": {
                "fold": 2,
                "train_end": "2021-12-01",
                "validation_chain_start": "2021-12-01",
                "evaluation_chain_start": "2022-12-01",
                "horizons_months": list(HORIZONS),
                "particles": args.rollout_particles,
                "variance_calibration": "horizon-specific multiplicative scale fitted only on the 2022 validation chain and applied unchanged to 2023",
                "note": "minimal decision sanity/calibration, not a replacement for the addendum's full all-month rolling-origin audit",
            },
            "prohibited": [
                "new kernel search",
                "new GP formulation search beyond the frozen four candidates",
                "new feature search",
                "2024-2025 fitting/selection/calibration",
                "action/reward/intervention retuning",
                "control-policy conclusions from this script alone",
            ],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "gpytorch": gpytorch.__version__,
            "device": str(device),
            "threads": args.threads,
        },
        "source_evidence": {
            "closure_report": str(paths.closure_output / "closure_report.json"),
            "closure_report_sha256": sha256(paths.closure_output / "closure_report.json"),
            "addendum_report": str(paths.addendum_output / "addendum_report.json"),
            "addendum_report_sha256": sha256(paths.addendum_output / "addendum_report.json"),
            "closure_script": {"path": str(closure_script), "sha256": sha256(closure_script)},
            "core_script": {"path": str(core_script), "sha256": sha256(core_script)},
            "addendum_script": {"path": str(addendum_script), "sha256": sha256(addendum_script)},
        },
        "affected_targets": sorted(affected),
        "corrected_residual_baselines": {
            target: {
                "original_candidate": original_linear[target],
                "corrected_candidate": str(target_summary[target]["extended_best_candidate"]) if target in affected else original_linear[target],
                "corrected_fold_alphas": target_summary[target].get("extended_fold_alphas", {}) if target in affected else None,
                "relative_improvement": float(target_summary[target].get("relative_improvement", 0.0)),
                "materially_better": bool(target_summary[target].get("materially_better", False)),
            }
            for target in states
        },
        "selected_models": {
            "linear_original": original_linear,
            "mlp_unchanged": original_mlp,
            "gp_mean_old": original_gp_mean,
            "gp_prob_old": original_gp_prob,
            "gp_mean_repaired": selected_gp_mean,
            "gp_prob_repaired": selected_gp_prob,
        },
        "selection_changes": selection_changes,
        "any_candidate_name_changed": any_candidate_name_changed,
        "repaired_residual_targets_in_final_model": repaired_residual_in_final,
        "decision_gates": {
            "approved_horizons": approved,
            "all_horizons_approved": all_horizons_approved,
            "horizon_details": horizon_details,
            "minimum_coverage95": args.minimum_coverage95,
            "maximum_macro_nrmse": args.maximum_macro_nrmse,
            "maximum_target_nrmse": args.maximum_target_nrmse,
        },
        "next_step": next_step,
        "review_files": [
            "01_gp_repair_report.json",
            "02_gp_candidate_selection.csv",
            "03_gp_recursive_sanity.csv",
        ],
        "retained_runtime_assets": {
            "repaired_gp_cache": "_cache/repaired_gp",
            "staged_temporal_cache": "_cache/staging_temporal",
            "recursive_sanity_cache": "_cache/recursive_sanity",
            "note": "Keep these locally; they are not needed for review upload but prevent retraining at the next stage.",
        },
    }

    report_path = paths.work / "01_gp_repair_report.json"
    atomic_json(report_path, report)

    # Scratch audit side-products are not scientific outputs and are not needed by
    # the next stage. Remove them before atomic publication to save space.
    if paths.scratch.exists():
        shutil.rmtree(paths.scratch)

    if paths.output.exists():
        raise RepairError(f"Refusing to replace existing output without --overwrite: {paths.output}")
    paths.work.replace(paths.output)

    print("\n" + "=" * 100)
    print("BOUNDED GP REPAIR COMPLETE")
    print(f"Status: {status}")
    print(f"Published: {paths.output}")
    print(f"Repaired GP mean: {selected_gp_mean}")
    print(f"Repaired GP prob: {selected_gp_prob}")
    print(f"Approved horizons: {approved}")
    print(f"Next step: {next_step}")
    print("Upload ONLY these three files for review:")
    for name in report["review_files"]:
        print(f"  - {name}")
    print("Do NOT upload _cache unless specifically requested.")
    print("=" * 100)


if __name__ == "__main__":
    main()
