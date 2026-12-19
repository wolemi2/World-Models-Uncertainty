#!/usr/bin/env python3
"""Final preregistered closure of the PeatSim observational world-model stage.

This script is deliberately narrower than the preceding forensic re-specification.
It reuses the already-audited history-frame builder from the completed forensic
script, then closes the remaining questions before any action/intervention model
is introduced:

1. Attribute complete-history missingness by variable, month, year and spatial
   fold, with sampled source-value checks for every lag.
2. Compare base-13 OLS/Ridge and history OLS/Ridge.
3. Isolate the original MLP failure with a fixed factorial ablation:
      shared vs independent targets,
      base-13 vs history features,
      one vs two hidden layers,
   always using target-standardised loss and three seeds.
4. Compare direct and validation-best-linear-residual sparse GPs using Matérn
   and additive seasonal/state kernels, Cholesky variational covariance, separate
   mean/NLL checkpoints, three finalist seeds and 30 epochs by default.
5. Confirm finalists in four frozen blocked-spatial folds using both row-weighted
   and equal-cell metrics.
6. Recursively evaluate the temporally locked finalists for 1/3/6/12 months,
   using recorded future rainfall/temperature and recursively generated states.

No 2024--2025 row is used for fitting, selection, calibration or reported
closure evaluation. No action variable is created and no causal restoration
claim is made. Expensive fits are cached atomically and reruns resume completed
units. The published output directory contains exactly five analysis files.

Dependency
----------
The completed forensic script must remain in the project root. This script
locates it automatically (or accepts --core-script) and reuses only its audited
schema/history construction utilities and common metric helpers. This prevents
an unreviewed second implementation of the model-ready data joins.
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from scipy.special import ndtr
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

try:
    import gpytorch
except ImportError:
    gpytorch = None  # type: ignore[assignment]

SCRIPT_VERSION = "2026-07-28-peat-sim-final-observational-closure-v1.2-rollout-finiteness-fix"
DEFAULT_OUTPUT_NAME = "observational-world-model-closure-v1"
EXPECTED_CELLS = 2_422
FORENSIC_CUTOFF = pd.Timestamp("2023-12-01")
TEMPORAL_FOLDS = (
    {"fold": 0, "train_end": "2019-12-01", "validation_year": 2020, "evaluation_year": 2021},
    {"fold": 1, "train_end": "2020-12-01", "validation_year": 2021, "evaluation_year": 2022},
    {"fold": 2, "train_end": "2021-12-01", "validation_year": 2022, "evaluation_year": 2023},
)
SPATIAL_TRAIN_END = pd.Timestamp("2021-12-01")
SPATIAL_VALIDATION_YEAR = 2022
SPATIAL_EVALUATION_YEAR = 2023
ROLLOUT_START = pd.Timestamp("2022-12-01")
ROLLOUT_HORIZONS = (1, 3, 6, 12)
LAGS = (1, 3, 6, 12)
RADAR_NAMES = ("vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear")
LINEAR_CANDIDATES = ("ols_base13", "ridge_base13", "ols_history", "ridge_history")
MLP_VARIANTS = (
    "shared_base13_1h",
    "independent_base13_1h",
    "independent_history_1h",
    "independent_history_2h",
)
GP_SCREEN_CANDIDATES = (
    ("direct", "matern"),
    ("direct", "additive_seasonal"),
    ("linear_residual", "matern"),
    ("linear_residual", "additive_seasonal"),
)
TARGET_LABELS = {
    "ndvi": "NDVI",
    "ndwi": "NDWI",
    "vv_asc_linear": "VV ASC",
    "vh_asc_linear": "VH ASC",
    "vv_desc_linear": "VV DESC",
    "vh_desc_linear": "VH DESC",
    "__macro__": "Macro",
}


class ContractError(RuntimeError):
    pass


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.warnings: list[str] = []

    def hard(self, condition: bool, name: str, detail: str = "") -> None:
        passed = bool(condition)
        self.checks.append({"name": name, "passed": passed, "severity": "hard", "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        if not passed:
            raise ContractError(f"{name}: {detail}")

    def warn(self, condition: bool, message: str) -> None:
        if condition:
            return
        self.warnings.append(message)
        print(f"[WARN] {message}", flush=True)


def progress(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    torch.save(payload, temp)
    os.replace(temp, path)


def load_torch_cache(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        progress(f"[CACHE-CORRUPT] {path.name}: {type(exc).__name__}: {exc}; deleting")
        path.unlink(missing_ok=True)
        return None


def atomic_joblib(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    joblib.dump(payload, temp)
    os.replace(temp, path)


def configure(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(threads, 2)))
    except RuntimeError:
        pass


def resolve_device(name: str, audit: Audit) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        audit.hard(torch.cuda.is_available(), "CUDA was explicitly requested and is available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the final PeatSim observational world-model closure.")
    p.add_argument("--project-root", type=Path, default=Path(os.environ.get("PEAT_SIM_ROOT", ".")))
    p.add_argument("--core-script", type=Path, default=None)
    p.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    p.add_argument("--stress-name", default="observational-stress-tests-v1")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--mlp-seeds", type=int, default=3)
    p.add_argument("--mlp-max-epochs", type=int, default=120)
    p.add_argument("--mlp-min-epochs", type=int, default=15)
    p.add_argument("--mlp-patience", type=int, default=15)
    p.add_argument("--mlp-batch-size", type=int, default=2048)
    p.add_argument("--gp-screen-inducing", type=int, default=512)
    p.add_argument("--gp-sensitivity-inducing", type=int, default=1024)
    p.add_argument("--gp-max-epochs", type=int, default=30)
    p.add_argument("--gp-min-epochs", type=int, default=10)
    p.add_argument("--gp-patience", type=int, default=6)
    p.add_argument("--gp-batch-size", type=int, default=1024)
    p.add_argument("--prediction-batch-size", type=int, default=4096)
    p.add_argument("--ridge-alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    p.add_argument("--bootstrap-replicates", type=int, default=1000)
    p.add_argument("--rollout-particles", type=int, default=16)
    p.add_argument("--progress-every", type=int, default=5)
    p.add_argument("--min-cell-retention", type=float, default=0.90)
    p.add_argument("--overwrite-output", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    if args.mlp_seeds < 3:
        p.error("--mlp-seeds must be at least 3")
    if args.gp_max_epochs < 30:
        p.error("--gp-max-epochs must be at least 30 for this closure")
    if args.bootstrap_replicates < 200:
        p.error("--bootstrap-replicates must be at least 200")
    if args.rollout_particles < 4 or args.rollout_particles % 2:
        p.error("--rollout-particles must be an even integer >= 4")
    if args.threads < 1:
        p.error("--threads must be >= 1")
    return args


def locate_core_script(root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise ContractError(f"Core forensic script not found: {path}")
        return path
    preferred = [
        root / "run_forensic_world_model_respecification_fixed_v4_plot_duplicate_labels_resume.py",
        root / "run_forensic_world_model_respecification_fixed_v3_progress_resume.py",
        root / "run_forensic_world_model_respecification_fixed_v3.py",
        root / "run_forensic_world_model_respecification_fixed_v2.py",
    ]
    for path in preferred:
        if path.is_file():
            return path.resolve()
    candidates = sorted(
        [p for p in root.glob("run_forensic_world_model_respecification_fixed_v*.py") if p.name != Path(__file__).name],
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    if not candidates:
        raise ContractError(
            "Could not locate the completed forensic script in the project root. "
            "Pass it explicitly with --core-script."
        )
    return candidates[0].resolve()


def load_core(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("peat_sim_forensic_core", path)
    if spec is None or spec.loader is None:
        raise ContractError(f"Could not import core script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    required = ("Paths", "build_history_frame", "temporal_indices", "inducing_points")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ContractError(f"Core script lacks required audited utilities: {missing}")
    return module


@dataclass(frozen=True)
class ClosurePaths:
    root: Path
    output: Path
    work: Path
    cache: Path

    @classmethod
    def make(cls, root: Path, output_name: str) -> "ClosurePaths":
        wm = root / "data" / "processed" / "world-models"
        output = wm / output_name
        work = output.with_name(output.name + ".work")
        return cls(root=root, output=output, work=work, cache=work / "cache")


def preregistration(args: argparse.Namespace, core_path: Path) -> dict[str, Any]:
    return {
        "script_version": SCRIPT_VERSION,
        "created_before_model_execution": True,
        "closure_script_sha256": sha256(Path(__file__).resolve()),
        "implementation_fix": {
            "type": "resume-compatible bug fix",
            "description": "Correct nested temporal linear-bundle lookup; require a genuinely finite recursive-rollout cohort; fail with named feature/cell diagnostics instead of passing NaNs to estimators; report undefined constant-uncertainty Spearman values as NaN without warnings.",
            "scientific_protocol_changed": False,
        },
        "core_forensic_script": {"path": str(core_path), "sha256": sha256(core_path)},
        "cutoff": str(FORENSIC_CUTOFF.date()),
        "2024_2025_use": "forbidden for fitting, selection, calibration and reported closure evaluation",
        "temporal_folds": list(TEMPORAL_FOLDS),
        "spatial_protocol": {
            "train": "2018-2021 non-held cells",
            "validation": "2022 non-held cells",
            "evaluation": "2023 held cells",
            "folds": 4,
            "selection_by_spatial_evaluation": False,
        },
        "linear": {
            "candidates": list(LINEAR_CANDIDATES),
            "ridge_alphas": args.ridge_alphas,
            "selection": "target-wise median validation NRMSE across temporal folds",
        },
        "mlp_ablation": {
            "variants": list(MLP_VARIANTS),
            "target_standardisation": True,
            "seeds": args.mlp_seeds,
            "one_hidden": [128],
            "two_hidden": [128, 128],
            "selection": "target-wise median validation NRMSE across temporal folds",
        },
        "gp": {
            "screen_candidates": [f"{a}__{b}" for a, b in GP_SCREEN_CANDIDATES],
            "primary_inducing": args.gp_screen_inducing,
            "sensitivity_inducing": args.gp_sensitivity_inducing,
            "variational_distribution": "CholeskyVariationalDistribution",
            "screen_seed_count": 1,
            "finalist_seed_count": 3,
            "epochs": args.gp_max_epochs,
            "separate_checkpoints": ["validation NRMSE", "validation Gaussian NLL"],
            "residual_baseline": "globally temporally selected linear candidate for that target",
        },
        "spatial_metrics": ["row-weighted", "equal-cell", "whole-cell bootstrap"],
        "rollout": {
            "training": "through 2021",
            "validation": "2022",
            "start": str(ROLLOUT_START.date()),
            "horizons_months": list(ROLLOUT_HORIZONS),
            "recorded_future_forcing": True,
            "recursive_dynamic_state": True,
            "gp_particles": args.rollout_particles,
        },
        "prohibited": [
            "fabricated actions",
            "intervention-effect estimation",
            "selection on 2023 spatial evaluation",
            "test-driven use of 2024-2025",
            "claiming causal restoration effects",
        ],
    }


def prepare_work(paths: ClosurePaths, prereg: dict[str, Any], args: argparse.Namespace, audit: Audit) -> None:
    if paths.output.exists() and not args.overwrite_output:
        raise ContractError(f"Published output already exists: {paths.output}; use --overwrite-output only for an intentional replacement")
    paths.work.mkdir(parents=True, exist_ok=True)
    paths.cache.mkdir(parents=True, exist_ok=True)
    prereg_path = paths.work / "_PREREGISTRATION.json"
    if prereg_path.exists() and not args.no_resume:
        existing = json.loads(prereg_path.read_text(encoding="utf-8"))

        # A prior v1 run can safely resume after this implementation-only fix.
        # Ignore only implementation provenance when checking compatibility; every
        # scientific choice, fold, seed count, feature set and hyperparameter must
        # still match exactly.
        def scientific_contract(value: dict[str, Any]) -> dict[str, Any]:
            compatible = dict(value)
            compatible.pop("closure_script_sha256", None)
            compatible.pop("implementation_fix", None)
            version = str(compatible.get("script_version", ""))
            if version in {
                "2026-07-28-peat-sim-final-observational-closure-v1",
                "2026-07-28-peat-sim-final-observational-closure-v1.1-bugfix",
                "2026-07-28-peat-sim-final-observational-closure-v1.2-rollout-finiteness-fix",
            }:
                compatible["script_version"] = "2026-07-28-peat-sim-final-observational-closure-v1-compatible-protocol"
            return compatible

        audit.hard(
            scientific_contract(existing) == scientific_contract(prereg),
            "Resume preregistration scientifically matches the original closure protocol",
        )
        audit.hard(
            existing.get("script_version") in {
                "2026-07-28-peat-sim-final-observational-closure-v1",
                "2026-07-28-peat-sim-final-observational-closure-v1.1-bugfix",
                "2026-07-28-peat-sim-final-observational-closure-v1.2-rollout-finiteness-fix",
            },
            "Resume source is an explicitly compatible closure implementation",
            str(existing.get("script_version")),
        )
        # Replace only the provenance record after compatibility is established so
        # the final report identifies the code that actually completed the run.
        atomic_text(prereg_path, json.dumps(prereg, indent=2))
    else:
        atomic_text(prereg_path, json.dumps(prereg, indent=2))


def long_metric_records(
    y: np.ndarray,
    pred: np.ndarray,
    states: list[str],
    scales: np.ndarray,
    *,
    phase: str,
    fold: int,
    split: str,
    model: str,
    weighting: str = "row",
    cell_ids: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if weighting == "row":
        rmse = np.sqrt(np.mean((pred - y) ** 2, axis=0))
        mae = np.mean(np.abs(pred - y), axis=0)
        bias = np.mean(pred - y, axis=0)
        nrmse = rmse / scales
    elif weighting == "equal_cell":
        if cell_ids is None:
            raise ContractError("equal_cell metrics require cell_ids")
        unique_cells = pd.unique(cell_ids.astype(str))
        cell_rmse = np.empty((len(unique_cells), y.shape[1]), dtype=float)
        cell_mae = np.empty_like(cell_rmse)
        cell_bias = np.empty_like(cell_rmse)
        for i, cell in enumerate(unique_cells):
            ids = np.flatnonzero(cell_ids.astype(str) == cell)
            error = pred[ids] - y[ids]
            cell_rmse[i] = np.sqrt(np.mean(error**2, axis=0))
            cell_mae[i] = np.mean(np.abs(error), axis=0)
            cell_bias[i] = np.mean(error, axis=0)
        rmse = cell_rmse.mean(axis=0)
        mae = cell_mae.mean(axis=0)
        bias = cell_bias.mean(axis=0)
        nrmse = (cell_rmse / scales).mean(axis=0)
    else:
        raise ContractError(weighting)
    for j, target in enumerate(states):
        for metric, value in (("rmse", rmse[j]), ("mae", mae[j]), ("bias", bias[j]), ("nrmse", nrmse[j])):
            rows.append({
                "phase": phase, "fold": fold, "split": split, "weighting": weighting,
                "model": model, "target": target, "metric": metric, "value": float(value),
                "ci_low": np.nan, "ci_high": np.nan, "rows": len(y),
                "cells": int(len(pd.unique(cell_ids))) if cell_ids is not None else np.nan,
            })
    macro = {
        "rmse": float(np.mean(rmse)), "mae": float(np.mean(mae)),
        "bias": float(np.mean(bias)), "nrmse": float(np.mean(nrmse)),
    }
    for metric, value in macro.items():
        rows.append({
            "phase": phase, "fold": fold, "split": split, "weighting": weighting,
            "model": model, "target": "__macro__", "metric": metric, "value": value,
            "ci_low": np.nan, "ci_high": np.nan, "rows": len(y),
            "cells": int(len(pd.unique(cell_ids))) if cell_ids is not None else np.nan,
        })
    return rows


def gaussian_nll(y: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    var = np.maximum(variance, 1e-12)
    return 0.5 * (np.log(2.0 * np.pi * var) + (y - mean) ** 2 / var)


def gaussian_crps(y: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.maximum(variance, 1e-12))
    z = (y - mean) / std
    return std * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi) - 1.0 / np.sqrt(np.pi))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Return Spearman correlation, or NaN when either input is constant/invalid.

    Constant predictive uncertainty is legitimate for homoscedastic Gaussian
    baselines, but rank correlation is mathematically undefined in that case.
    Detect it explicitly instead of emitting scipy ConstantInputWarning messages.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < 2:
        return float("nan")
    xf = x[finite]; yf = y[finite]
    if np.ptp(xf) == 0.0 or np.ptp(yf) == 0.0:
        return float("nan")
    value = spearmanr(xf, yf).statistic
    return float(value) if np.isfinite(value) else float("nan")


def probabilistic_metric_records(
    y: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    states: list[str],
    scales: np.ndarray,
    *,
    phase: str,
    fold: int,
    split: str,
    model: str,
) -> list[dict[str, Any]]:
    nll = gaussian_nll(y, mean, variance)
    crps = gaussian_crps(y, mean, variance)
    std = np.sqrt(np.maximum(variance, 1e-12))
    abs_error = np.abs(y - mean)
    rows: list[dict[str, Any]] = []
    coverage_z = {"coverage_50": 0.67448975, "coverage_80": 1.28155157, "coverage_95": 1.95996398}
    for j, target in enumerate(states):
        values = {
            "gaussian_nll": float(nll[:, j].mean()),
            "crps": float(crps[:, j].mean()),
            "normalised_crps": float(crps[:, j].mean() / scales[j]),
            "mean_predictive_std": float(std[:, j].mean()),
            "uncertainty_error_spearman": safe_spearman(std[:, j], abs_error[:, j]),
        }
        for name, z in coverage_z.items():
            values[name] = float((abs_error[:, j] <= z * std[:, j]).mean())
        for metric, value in values.items():
            rows.append({
                "phase": phase, "fold": fold, "split": split, "weighting": "row",
                "model": model, "target": target, "metric": metric, "value": value,
                "ci_low": np.nan, "ci_high": np.nan, "rows": len(y), "cells": np.nan,
            })
    target_spearman = [safe_spearman(std[:, j], abs_error[:, j]) for j in range(len(states))]
    finite_spearman = [value for value in target_spearman if np.isfinite(value)]
    macro_values = {
        "gaussian_nll": float(nll.mean()),
        "crps": float(crps.mean()),
        "normalised_crps": float(np.mean(crps.mean(axis=0) / scales)),
        "mean_predictive_std": float(np.mean(std.mean(axis=0) / scales)),
        "uncertainty_error_spearman": float(np.mean(finite_spearman)) if finite_spearman else float("nan"),
    }
    for name, z in coverage_z.items():
        macro_values[name] = float(np.mean([(abs_error[:, j] <= z * std[:, j]).mean() for j in range(len(states))]))
    for metric, value in macro_values.items():
        rows.append({
            "phase": phase, "fold": fold, "split": split, "weighting": "row",
            "model": model, "target": "__macro__", "metric": metric, "value": value,
            "ci_low": np.nan, "ci_high": np.nan, "rows": len(y), "cells": np.nan,
        })
    return rows


@dataclass
class LinearBundle:
    name: str
    feature_set: str
    scaler: StandardScaler
    estimator: Any
    alpha: float | None

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(self.scaler.transform(X)), dtype=float).reshape(-1)


def fit_linear_fold(
    Xb_train: np.ndarray, Xb_val: np.ndarray, Xb_eval: np.ndarray,
    Xh_train: np.ndarray, Xh_val: np.ndarray, Xh_eval: np.ndarray,
    y_train: np.ndarray, y_val: np.ndarray, y_eval: np.ndarray,
    states: list[str], alphas: list[float], fold: int,
) -> tuple[dict[str, list[LinearBundle]], dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    bundles: dict[str, list[LinearBundle]] = {name: [] for name in LINEAR_CANDIDATES}
    val_pred = {name: np.empty_like(y_val) for name in LINEAR_CANDIDATES}
    eval_pred = {name: np.empty_like(y_eval) for name in LINEAR_CANDIDATES}
    runs: list[dict[str, Any]] = []
    for j, target in enumerate(states):
        for feature_set, Xtr, Xv, Xe in (("base13", Xb_train, Xb_val, Xb_eval), ("history", Xh_train, Xh_val, Xh_eval)):
            scaler = StandardScaler().fit(Xtr)
            Xtr_s = scaler.transform(Xtr); Xv_s = scaler.transform(Xv); Xe_s = scaler.transform(Xe)
            ols = LinearRegression().fit(Xtr_s, y_train[:, j])
            name = f"ols_{feature_set}"
            bundle = LinearBundle(name, feature_set, scaler, ols, None)
            bundles[name].append(bundle)
            val_pred[name][:, j] = ols.predict(Xv_s)
            eval_pred[name][:, j] = ols.predict(Xe_s)
            runs.append({
                "phase": "temporal", "fold": fold, "family": "linear", "target": target,
                "candidate": name, "seed": np.nan, "feature_set": feature_set, "formulation": "direct",
                "kernel": "", "inducing_points": np.nan, "selection_checkpoint": "closed_form",
                "best_epoch": np.nan, "stopped_epoch": np.nan, "validation_nrmse": float(np.sqrt(np.mean((val_pred[name][:, j] - y_val[:, j])**2)) / np.std(y_train[:, j])),
                "validation_nll": np.nan, "evaluation_nrmse": float(np.sqrt(np.mean((eval_pred[name][:, j] - y_eval[:, j])**2)) / np.std(y_train[:, j])),
                "alpha": np.nan, "selected_global": False,
            })
            ridge_rows = []
            for alpha in alphas:
                ridge = Ridge(alpha=alpha).fit(Xtr_s, y_train[:, j])
                pred = ridge.predict(Xv_s)
                score = float(np.sqrt(np.mean((pred - y_val[:, j])**2)) / np.std(y_train[:, j]))
                ridge_rows.append((score, alpha, ridge, pred))
            score, alpha, ridge, pred = min(ridge_rows, key=lambda x: (x[0], x[1]))
            name = f"ridge_{feature_set}"
            bundle = LinearBundle(name, feature_set, scaler, ridge, float(alpha))
            bundles[name].append(bundle)
            val_pred[name][:, j] = pred
            eval_pred[name][:, j] = ridge.predict(Xe_s)
            runs.append({
                "phase": "temporal", "fold": fold, "family": "linear", "target": target,
                "candidate": name, "seed": np.nan, "feature_set": feature_set, "formulation": "direct",
                "kernel": "", "inducing_points": np.nan, "selection_checkpoint": "closed_form",
                "best_epoch": np.nan, "stopped_epoch": np.nan, "validation_nrmse": score,
                "validation_nll": np.nan, "evaluation_nrmse": float(np.sqrt(np.mean((eval_pred[name][:, j] - y_eval[:, j])**2)) / np.std(y_train[:, j])),
                "alpha": float(alpha), "selected_global": False,
            })
    return bundles, val_pred, eval_pred, runs


class SharedMLP(torch.nn.Module):
    def __init__(self, input_dim: int, hidden: tuple[int, ...], output_dim: int, dropout: float) -> None:
        super().__init__()
        layers: list[torch.nn.Module] = []
        previous = input_dim
        for width in hidden:
            layers.extend([torch.nn.Linear(previous, width), torch.nn.ReLU()])
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
            previous = width
        layers.append(torch.nn.Linear(previous, output_dim))
        self.net = torch.nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScalarMLP(torch.nn.Module):
    def __init__(self, input_dim: int, hidden: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[torch.nn.Module] = []
        previous = input_dim
        for width in hidden:
            layers.extend([torch.nn.Linear(previous, width), torch.nn.ReLU()])
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
            previous = width
        layers.append(torch.nn.Linear(previous, 1))
        self.net = torch.nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def mlp_variant_spec(variant: str) -> dict[str, Any]:
    if variant == "shared_base13_1h":
        return {"shared": True, "feature_set": "base13", "hidden": (128,), "dropout": 0.0, "weight_decay": 1e-5}
    if variant == "independent_base13_1h":
        return {"shared": False, "feature_set": "base13", "hidden": (128,), "dropout": 0.0, "weight_decay": 1e-5}
    if variant == "independent_history_1h":
        return {"shared": False, "feature_set": "history", "hidden": (128,), "dropout": 0.0, "weight_decay": 1e-5}
    if variant == "independent_history_2h":
        return {"shared": False, "feature_set": "history", "hidden": (128, 128), "dropout": 0.05, "weight_decay": 1e-4}
    raise ContractError(variant)


def train_shared_mlp(
    cache: Path, X_train: np.ndarray, X_val: np.ndarray, X_eval: np.ndarray,
    y_train: np.ndarray, y_val: np.ndarray, y_eval: np.ndarray,
    variant: str, seed: int, device: torch.device, args: argparse.Namespace, fold: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not args.no_resume:
        cached = load_torch_cache(cache)
        if cached is not None:
            progress(f"[RESUME][MLP-SHARED] fold={fold} variant={variant} seed={seed}")
            return cached["validation_prediction"], cached["evaluation_prediction"], cached["summary"]
    started = time.perf_counter(); configure(seed, args.threads)
    spec = mlp_variant_spec(variant)
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train).astype(np.float32); Xv = scaler.transform(X_val).astype(np.float32); Xe = scaler.transform(X_eval).astype(np.float32)
    y_mean = y_train.mean(axis=0); y_std = y_train.std(axis=0)
    ytr = ((y_train - y_mean) / y_std).astype(np.float32)
    model = SharedMLP(Xtr.shape[1], spec["hidden"], y_train.shape[1], spec["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=spec["weight_decay"])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=args.mlp_batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    Xv_t = torch.from_numpy(Xv).to(device)
    best = math.inf; best_epoch = -1; stale = 0; best_state = None
    progress(f"[START][MLP-SHARED] fold={fold} variant={variant} seed={seed} train={len(Xtr):,}")
    for epoch in range(1, args.mlp_max_epochs + 1):
        model.train(); total = 0.0; seen = 0
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            total += float(loss.item()) * len(xb); seen += len(xb)
        model.eval()
        with torch.no_grad():
            val = model(Xv_t).cpu().numpy().astype(float) * y_std + y_mean
        score = float(np.mean(np.sqrt(np.mean((val - y_val)**2, axis=0)) / y_train.std(axis=0)))
        if epoch == 1 or epoch % args.progress_every == 0:
            progress(f"[HEARTBEAT][MLP-SHARED] fold={fold} variant={variant} seed={seed} epoch={epoch}/{args.mlp_max_epochs} train_mse={total/seen:.6f} val_macro_nrmse={score:.6f} best={best:.6f} stale={stale} elapsed={time.perf_counter()-started:.1f}s")
        if score < best - 1e-5:
            best = score; best_epoch = epoch; stale = 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= args.mlp_min_epochs and stale >= args.mlp_patience:
            break
    if best_state is None:
        raise ContractError("Shared MLP produced no checkpoint")
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        val = model(torch.from_numpy(Xv).to(device)).cpu().numpy().astype(float) * y_std + y_mean
        eva = model(torch.from_numpy(Xe).to(device)).cpu().numpy().astype(float) * y_std + y_mean
    summary = {
        "phase": "temporal", "fold": fold, "family": "mlp", "target": "__shared__", "candidate": variant,
        "seed": seed, "feature_set": spec["feature_set"], "formulation": "direct", "kernel": "",
        "inducing_points": np.nan, "selection_checkpoint": "validation_nrmse", "best_epoch": best_epoch,
        "stopped_epoch": epoch, "validation_nrmse": best, "validation_nll": np.nan,
        "evaluation_nrmse": float(np.mean(np.sqrt(np.mean((eva-y_eval)**2, axis=0))/y_train.std(axis=0))),
        "alpha": np.nan, "selected_global": False,
    }
    atomic_torch_save(cache, {
        "kind": "shared_mlp", "variant": variant, "input_dim": Xtr.shape[1], "output_dim": y_train.shape[1],
        "x_mean": scaler.mean_, "x_scale": scaler.scale_, "y_mean": y_mean, "y_std": y_std,
        "state_dict": best_state, "validation_prediction": val, "evaluation_prediction": eva, "summary": summary,
    })
    progress(f"[DONE][MLP-SHARED] fold={fold} variant={variant} seed={seed} best_epoch={best_epoch} stopped_epoch={epoch} elapsed={time.perf_counter()-started:.1f}s")
    return val, eva, summary


def train_scalar_mlp(
    cache: Path, X_train: np.ndarray, X_val: np.ndarray, X_eval: np.ndarray,
    y_train: np.ndarray, y_val: np.ndarray, y_eval: np.ndarray,
    variant: str, target: str, seed: int, device: torch.device, args: argparse.Namespace, fold: int, phase: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not args.no_resume:
        cached = load_torch_cache(cache)
        if cached is not None:
            progress(f"[RESUME][MLP] phase={phase} fold={fold} target={target} variant={variant} seed={seed}")
            return cached["validation_prediction"], cached["evaluation_prediction"], cached["summary"]
    started = time.perf_counter(); configure(seed, args.threads)
    spec = mlp_variant_spec(variant)
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train).astype(np.float32); Xv = scaler.transform(X_val).astype(np.float32); Xe = scaler.transform(X_eval).astype(np.float32)
    y_mean = float(y_train.mean()); y_std = float(y_train.std()); ytr = ((y_train-y_mean)/y_std).astype(np.float32)
    model = ScalarMLP(Xtr.shape[1], spec["hidden"], spec["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=spec["weight_decay"])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=args.mlp_batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    Xv_t = torch.from_numpy(Xv).to(device)
    best = math.inf; best_epoch = -1; stale = 0; best_state = None
    progress(f"[START][MLP] phase={phase} fold={fold} target={target} variant={variant} seed={seed} train={len(Xtr):,}")
    for epoch in range(1, args.mlp_max_epochs + 1):
        model.train(); total = 0.0; seen = 0
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True); pred = model(xb); loss = torch.nn.functional.mse_loss(pred, yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            total += float(loss.item()) * len(xb); seen += len(xb)
        model.eval()
        with torch.no_grad():
            val = model(Xv_t).cpu().numpy().astype(float) * y_std + y_mean
        score = float(np.sqrt(np.mean((val-y_val)**2))/y_train.std())
        if epoch == 1 or epoch % args.progress_every == 0:
            progress(f"[HEARTBEAT][MLP] phase={phase} fold={fold} target={target} variant={variant} seed={seed} epoch={epoch}/{args.mlp_max_epochs} train_mse={total/seen:.6f} val_nrmse={score:.6f} best={best:.6f} stale={stale} elapsed={time.perf_counter()-started:.1f}s")
        if score < best - 1e-5:
            best = score; best_epoch = epoch; stale = 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= args.mlp_min_epochs and stale >= args.mlp_patience:
            break
    if best_state is None:
        raise ContractError("Scalar MLP produced no checkpoint")
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        val = model(torch.from_numpy(Xv).to(device)).cpu().numpy().astype(float)*y_std+y_mean
        eva = model(torch.from_numpy(Xe).to(device)).cpu().numpy().astype(float)*y_std+y_mean
    summary = {
        "phase": phase, "fold": fold, "family": "mlp", "target": target, "candidate": variant,
        "seed": seed, "feature_set": spec["feature_set"], "formulation": "direct", "kernel": "",
        "inducing_points": np.nan, "selection_checkpoint": "validation_nrmse", "best_epoch": best_epoch,
        "stopped_epoch": epoch, "validation_nrmse": best, "validation_nll": np.nan,
        "evaluation_nrmse": float(np.sqrt(np.mean((eva-y_eval)**2))/y_train.std()),
        "alpha": np.nan, "selected_global": False,
    }
    atomic_torch_save(cache, {
        "kind": "scalar_mlp", "variant": variant, "input_dim": Xtr.shape[1],
        "x_mean": scaler.mean_, "x_scale": scaler.scale_, "y_mean": y_mean, "y_std": y_std,
        "state_dict": best_state, "validation_prediction": val, "evaluation_prediction": eva, "summary": summary,
    })
    progress(f"[DONE][MLP] phase={phase} fold={fold} target={target} variant={variant} seed={seed} best_epoch={best_epoch} stopped_epoch={epoch} elapsed={time.perf_counter()-started:.1f}s")
    return val, eva, summary


if gpytorch is not None:
    class ClosureSVGP(gpytorch.models.ApproximateGP):
        def __init__(self, inducing: torch.Tensor, input_dim: int, kernel_name: str, calendar_indices: tuple[int, int]) -> None:
            q = gpytorch.variational.CholeskyVariationalDistribution(inducing.size(0))
            strategy = gpytorch.variational.VariationalStrategy(self, inducing, q, learn_inducing_locations=True)
            super().__init__(strategy)
            self.mean_module = gpytorch.means.ConstantMean()
            if kernel_name == "matern":
                kernel = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=input_dim)
            elif kernel_name == "additive_seasonal":
                non_calendar = [i for i in range(input_dim) if i not in calendar_indices]
                state_kernel = gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=len(non_calendar), active_dims=torch.tensor(non_calendar, dtype=torch.long))
                )
                seasonal_kernel = gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.RBFKernel(ard_num_dims=2, active_dims=torch.tensor(calendar_indices, dtype=torch.long))
                )
                self.covar_module = state_kernel + seasonal_kernel
                return
            else:
                raise ContractError(kernel_name)
            self.covar_module = gpytorch.kernels.ScaleKernel(kernel)

        def forward(self, x: torch.Tensor) -> Any:
            return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))
else:
    class ClosureSVGP:  # pragma: no cover
        pass


def gp_predict(model: Any, likelihood: Any, X: np.ndarray, batch_size: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval(); likelihood.eval(); means=[]; variances=[]
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        for start in range(0, len(X), batch_size):
            tensor = torch.from_numpy(X[start:start+batch_size].astype(np.float32)).to(device)
            dist = likelihood(model(tensor))
            means.append(dist.mean.cpu().numpy().astype(float)); variances.append(dist.variance.clamp_min(1e-10).cpu().numpy().astype(float))
    return np.concatenate(means), np.concatenate(variances)


def train_gp(
    cache: Path, X_train: np.ndarray, X_val: np.ndarray, X_eval: np.ndarray,
    y_train: np.ndarray, y_val: np.ndarray, y_eval: np.ndarray,
    baseline_train: np.ndarray, baseline_val: np.ndarray, baseline_eval: np.ndarray,
    formulation: str, kernel_name: str, target: str, seed: int, inducing_count: int,
    calendar_indices: tuple[int, int], device: torch.device, args: argparse.Namespace,
    fold: int, phase: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not args.no_resume:
        cached = load_torch_cache(cache)
        if cached is not None:
            progress(f"[RESUME][GP] phase={phase} fold={fold} target={target} candidate={formulation}__{kernel_name} m={inducing_count} seed={seed}")
            return cached["predictions"], cached["summary"]
    started=time.perf_counter(); configure(seed,args.threads)
    scaler=StandardScaler().fit(X_train)
    Xtr=scaler.transform(X_train).astype(np.float32); Xv=scaler.transform(X_val).astype(np.float32); Xe=scaler.transform(X_eval).astype(np.float32)
    if formulation == "direct":
        raw_train=y_train; base_train=np.zeros_like(y_train); base_val=np.zeros_like(y_val); base_eval=np.zeros_like(y_eval)
    elif formulation == "linear_residual":
        raw_train=y_train-baseline_train; base_train=baseline_train; base_val=baseline_val; base_eval=baseline_eval
    else:
        raise ContractError(formulation)
    target_mean=float(raw_train.mean()); target_std=float(raw_train.std()); ytr=((raw_train-target_mean)/target_std).astype(np.float32)
    centers = __CORE__.inducing_points(Xtr, min(inducing_count,len(Xtr)), seed)
    model=ClosureSVGP(torch.from_numpy(centers).to(device),Xtr.shape[1],kernel_name,calendar_indices).to(device)
    likelihood=gpytorch.likelihoods.GaussianLikelihood().to(device)
    optimizer=torch.optim.Adam([{"params":model.parameters()},{"params":likelihood.parameters()}],lr=0.01)
    mll=gpytorch.mlls.VariationalELBO(likelihood,model,num_data=len(Xtr))
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(ytr)),batch_size=args.gp_batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    best_mean=math.inf; best_prob=math.inf; mean_epoch=-1; prob_epoch=-1; mean_state=None; mean_like=None; prob_state=None; prob_like=None; stale=0
    progress(f"[START][GP] phase={phase} fold={fold} target={target} candidate={formulation}__{kernel_name} m={inducing_count} seed={seed} train={len(Xtr):,}")
    for epoch in range(1,args.gp_max_epochs+1):
        model.train();likelihood.train();total=0.0;seen=0
        for xb,yb in loader:
            xb=xb.to(device);yb=yb.to(device);optimizer.zero_grad(set_to_none=True)
            loss=-mll(model(xb),yb);loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(likelihood.parameters()),10.0);optimizer.step()
            total+=float(loss.item())*len(xb);seen+=len(xb)
        mu_s,var_s=gp_predict(model,likelihood,Xv,args.prediction_batch_size,device)
        mu=base_val+mu_s*target_std+target_mean; var=var_s*target_std**2
        nrmse=float(np.sqrt(np.mean((mu-y_val)**2))/y_train.std()); nll=float(gaussian_nll(y_val,mu,var).mean())
        improved=False
        if nrmse < best_mean-1e-5:
            best_mean=nrmse;mean_epoch=epoch;mean_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};mean_like={k:v.detach().cpu().clone() for k,v in likelihood.state_dict().items()};improved=True
        if nll < best_prob-1e-4:
            best_prob=nll;prob_epoch=epoch;prob_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};prob_like={k:v.detach().cpu().clone() for k,v in likelihood.state_dict().items()};improved=True
        stale=0 if improved else stale+1
        if epoch==1 or epoch%args.progress_every==0:
            progress(f"[HEARTBEAT][GP] phase={phase} fold={fold} target={target} candidate={formulation}__{kernel_name} m={inducing_count} seed={seed} epoch={epoch}/{args.gp_max_epochs} neg_elbo={total/seen:.6f} val_nrmse={nrmse:.6f} best_mean={best_mean:.6f}@{mean_epoch} val_nll={nll:.6f} best_prob={best_prob:.6f}@{prob_epoch} stale={stale} elapsed={time.perf_counter()-started:.1f}s")
        if epoch>=args.gp_min_epochs and stale>=args.gp_patience:
            break
    if any(x is None for x in (mean_state,mean_like,prob_state,prob_like)):
        raise ContractError("GP failed to produce both checkpoints")
    predictions:dict[str,np.ndarray]={}
    for checkpoint,state,like_state in (("mean",mean_state,mean_like),("prob",prob_state,prob_like)):
        model.load_state_dict(state);likelihood.load_state_dict(like_state)
        vm,vv=gp_predict(model,likelihood,Xv,args.prediction_batch_size,device);em,ev=gp_predict(model,likelihood,Xe,args.prediction_batch_size,device)
        predictions[f"validation_{checkpoint}_mean"]=base_val+vm*target_std+target_mean
        predictions[f"validation_{checkpoint}_var"]=vv*target_std**2
        predictions[f"evaluation_{checkpoint}_mean"]=base_eval+em*target_std+target_mean
        predictions[f"evaluation_{checkpoint}_var"]=ev*target_std**2
    summary={
        "phase":phase,"fold":fold,"family":"gp","target":target,"candidate":f"{formulation}__{kernel_name}","seed":seed,
        "feature_set":"history","formulation":formulation,"kernel":kernel_name,"inducing_points":inducing_count,
        "selection_checkpoint":"dual","best_epoch":mean_epoch,"prob_best_epoch":prob_epoch,"stopped_epoch":epoch,
        "validation_nrmse":best_mean,"validation_nll":best_prob,
        "evaluation_nrmse":float(np.sqrt(np.mean((predictions['evaluation_mean_mean']-y_eval)**2))/y_train.std()),
        "evaluation_nll":float(gaussian_nll(y_eval,predictions['evaluation_prob_mean'],predictions['evaluation_prob_var']).mean()),
        "alpha":np.nan,"selected_global":False,
    }
    atomic_torch_save(cache,{
        "kind":"svgp","input_dim":Xtr.shape[1],"inducing":centers,"kernel":kernel_name,"calendar_indices":calendar_indices,
        "formulation":formulation,"x_mean":scaler.mean_,"x_scale":scaler.scale_,"target_mean":target_mean,"target_std":target_std,
        "mean_state":mean_state,"mean_likelihood_state":mean_like,"prob_state":prob_state,"prob_likelihood_state":prob_like,
        "predictions":predictions,"summary":summary,
    })
    progress(f"[DONE][GP] phase={phase} fold={fold} target={target} candidate={formulation}__{kernel_name} m={inducing_count} seed={seed} mean={best_mean:.6f}@{mean_epoch} prob={best_prob:.6f}@{prob_epoch} stopped={epoch} elapsed={time.perf_counter()-started:.1f}s")
    return predictions,summary


def temporal_indices(frame: pd.DataFrame, definition: dict[str, Any]) -> dict[str, np.ndarray]:
    eligible=frame["forensic_eligible"].to_numpy(bool); target=frame["date_t1"]
    return {
        "train":np.flatnonzero(eligible & target.le(pd.Timestamp(definition["train_end"]))),
        "validation":np.flatnonzero(eligible & target.dt.year.eq(int(definition["validation_year"]))),
        "evaluation":np.flatnonzero(eligible & target.dt.year.eq(int(definition["evaluation_year"]))),
    }


def choose_global(metrics: pd.DataFrame, family_prefix: str, candidates: Iterable[str], states: list[str]) -> dict[str,str]:
    subset=metrics.loc[(metrics["phase"].eq("temporal"))&(metrics["split"].eq("validation"))&(metrics["weighting"].eq("row"))&(metrics["metric"].eq("nrmse"))&(metrics["model"].isin(list(candidates)))&(metrics["target"].isin(states))]
    selected={}
    for target in states:
        g=subset.loc[subset["target"].eq(target)].groupby("model")["value"].median().sort_values()
        if g.empty: raise ContractError(f"No {family_prefix} selection metrics for {target}")
        selected[target]=str(g.index[0])
    return selected


def combine_probabilistic(means:list[np.ndarray],variances:list[np.ndarray])->tuple[np.ndarray,np.ndarray]:
    stack=np.stack(means,axis=0); mean=stack.mean(axis=0)
    variance=np.mean(np.stack(variances,axis=0)+stack**2,axis=0)-mean**2
    return mean,np.maximum(variance,1e-12)


def bootstrap_skill(
    y:np.ndarray,predictions:dict[str,np.ndarray],reference:str,states:list[str],scales:np.ndarray,cell_ids:np.ndarray,replicates:int,fold:int
)->list[dict[str,Any]]:
    rng=np.random.default_rng(20260728+fold);cells=pd.unique(cell_ids.astype(str));by_cell={c:np.flatnonzero(cell_ids.astype(str)==c) for c in cells}
    def macro(ids:np.ndarray,model:str)->float:
        return float(np.mean([np.sqrt(np.mean((predictions[model][ids,j]-y[ids,j])**2))/scales[j] for j in range(len(states))]))
    ref_all=macro(np.arange(len(y)),reference);rows=[]
    for model in predictions:
        observed=0.0 if model==reference else 1.0-macro(np.arange(len(y)),model)/ref_all
        samples=[]
        for _ in range(replicates):
            chosen=rng.choice(cells,len(cells),replace=True);ids=np.concatenate([by_cell[c] for c in chosen]);ref=macro(ids,reference)
            samples.append(0.0 if model==reference else 1.0-macro(ids,model)/ref)
        rows.append({"phase":"spatial","fold":fold,"split":"evaluation","weighting":"whole_cell_bootstrap","model":model,"target":"__macro__","metric":f"skill_vs_{reference}","value":observed,"ci_low":float(np.quantile(samples,.025)),"ci_high":float(np.quantile(samples,.975)),"rows":len(y),"cells":len(cells)})
    return rows


def missingness_audit(frame:pd.DataFrame,assignments:pd.DataFrame,states:list[str],forcing:list[str],paths_core:Any,audit:Audit)->pd.DataFrame:
    merged=frame.merge(assignments[["cell_id","spatial_fold"]],on="cell_id",how="left",validate="many_to_one")
    audit.hard(merged["spatial_fold"].notna().all(),"Every closure row maps to a frozen spatial fold")
    records=[]
    pre=merged.loc[merged["date_t1"].le(FORENSIC_CUTOFF)].copy();pre["year"]=pre["date_t1"].dt.year;pre["month"]=pre["date_t1"].dt.month
    for (fold,year),g in pre.groupby(["spatial_fold","year"]):
        records.append({"audit_type":"fold_year_retention","spatial_fold":int(fold),"year":int(year),"month":np.nan,"lag_months":np.nan,"variable":"__all__","denominator":len(g),"missing_rows":int((~g["forensic_eligible"]).sum()),"fraction":float(g["forensic_eligible"].mean()),"checked_rows":np.nan,"mismatch_count":np.nan,"max_abs_difference":np.nan,"note":"fraction is full-history retention"})
    raw_lag_cols=[]
    for lag in LAGS:
        for variable in [*[f"{x}_t" for x in states],*[f"{x}_t" for x in forcing]]:
            raw_lag_cols.append((lag,variable,f"{variable}_lag{lag}"))
    for (fold,year,month),g in pre.groupby(["spatial_fold","year","month"]):
        for lag,variable,column in raw_lag_cols:
            missing=int(g[column].isna().sum())
            records.append({"audit_type":"lag_feature_missingness","spatial_fold":int(fold),"year":int(year),"month":int(month),"lag_months":lag,"variable":variable,"denominator":len(g),"missing_rows":missing,"fraction":missing/len(g),"checked_rows":np.nan,"mismatch_count":np.nan,"max_abs_difference":np.nan,"note":"fraction is missingness"})
    source_cols=[*[f"{x}_t" for x in states],*[f"{x}_t" for x in forcing]]
    source=pd.read_parquet(paths_core.transitions_all,columns=["cell_id","date_t",*source_cols]);source["date_t"]=pd.to_datetime(source["date_t"])
    source=source.set_index(["cell_id","date_t"])
    sample=pre.sample(min(2000,len(pre)),random_state=20260728)
    for lag,variable,column in raw_lag_cols:
        checked=0;mismatch=0;max_abs=0.0
        for row in sample[["cell_id","date_t",column]].itertuples(index=False):
            observed=getattr(row,column)
            key=(str(row.cell_id),pd.Timestamp(row.date_t)-pd.DateOffset(months=lag))
            if key not in source.index: continue
            expected=source.loc[key,variable]
            if isinstance(expected,pd.Series): expected=expected.iloc[0]
            if pd.isna(observed) and pd.isna(expected): continue
            checked+=1
            if pd.isna(observed)!=pd.isna(expected): mismatch+=1;continue
            diff=abs(float(observed)-float(expected));max_abs=max(max_abs,diff)
            if diff>1e-10*max(1.0,abs(float(expected))): mismatch+=1
        records.append({"audit_type":"sampled_lag_value_check","spatial_fold":np.nan,"year":np.nan,"month":np.nan,"lag_months":lag,"variable":variable,"denominator":np.nan,"missing_rows":np.nan,"fraction":np.nan,"checked_rows":checked,"mismatch_count":mismatch,"max_abs_difference":max_abs,"note":"sampled exact source cell/month equality"})
    out=pd.DataFrame(records)
    checks=out.loc[out["audit_type"].eq("sampled_lag_value_check")]
    audit.hard((checks["mismatch_count"].fillna(0)==0).all(),"Sampled lag values exactly match transitions_all source cell/months",str(checks.loc[checks["mismatch_count"].fillna(0)>0].to_dict(orient="records")))
    return out


def feature_arrays(frame:pd.DataFrame,idx:dict[str,np.ndarray],base:list[str],full:list[str],states:list[str])->dict[str,np.ndarray]:
    arrays={}
    for split,ids in idx.items():
        arrays[f"Xb_{split}"]=frame.iloc[ids][base].to_numpy(float)
        arrays[f"Xh_{split}"]=frame.iloc[ids][full].to_numpy(float)
        arrays[f"y_{split}"]=frame.iloc[ids][[f"{x}_t1" for x in states]].to_numpy(float)
        arrays[f"cells_{split}"]=frame.iloc[ids]["cell_id"].astype(str).to_numpy()
    return arrays


def fit_linear_by_name(name:str,Xb_train:np.ndarray,Xh_train:np.ndarray,y_train:np.ndarray,Xb_val:np.ndarray,Xh_val:np.ndarray,y_val:np.ndarray,target_index:int,alphas:list[float])->LinearBundle:
    feature_set="base13" if name.endswith("base13") else "history";Xtr=Xb_train if feature_set=="base13" else Xh_train;Xv=Xb_val if feature_set=="base13" else Xh_val
    scaler=StandardScaler().fit(Xtr);Xt=scaler.transform(Xtr);Xvs=scaler.transform(Xv)
    if name.startswith("ols"):
        estimator=LinearRegression().fit(Xt,y_train[:,target_index]);alpha=None
    else:
        candidates=[]
        for a in alphas:
            model=Ridge(alpha=a).fit(Xt,y_train[:,target_index]);score=np.sqrt(np.mean((model.predict(Xvs)-y_val[:,target_index])**2))/y_train[:,target_index].std();candidates.append((score,a,model))
        _,alpha,estimator=min(candidates,key=lambda x:(x[0],x[1]))
    return LinearBundle(name,feature_set,scaler,estimator,None if alpha is None else float(alpha))


def load_mlp_bundle(path:Path)->dict[str,Any]:
    payload=load_torch_cache(path)
    if payload is None: raise ContractError(f"Missing MLP cache: {path}")
    return payload


def mlp_bundle_predict(bundle:dict[str,Any],X:np.ndarray,device:torch.device,target_index:int|None=None)->np.ndarray:
    Xs=((X-bundle["x_mean"])/bundle["x_scale"]).astype(np.float32)
    if bundle["kind"]=="scalar_mlp":
        spec=mlp_variant_spec(bundle["variant"]);model=ScalarMLP(bundle["input_dim"],spec["hidden"],spec["dropout"]).to(device);model.load_state_dict(bundle["state_dict"]);model.eval()
        with torch.no_grad(): out=model(torch.from_numpy(Xs).to(device)).cpu().numpy().astype(float)*bundle["y_std"]+bundle["y_mean"]
        return out
    spec=mlp_variant_spec(bundle["variant"]);model=SharedMLP(bundle["input_dim"],spec["hidden"],bundle["output_dim"],spec["dropout"]).to(device);model.load_state_dict(bundle["state_dict"]);model.eval()
    with torch.no_grad(): out=model(torch.from_numpy(Xs).to(device)).cpu().numpy().astype(float)*bundle["y_std"]+bundle["y_mean"]
    return out if target_index is None else out[:,target_index]


def gp_bundle_predict(bundle:dict[str,Any],X:np.ndarray,checkpoint:str,device:torch.device,args:argparse.Namespace,baseline:np.ndarray)->tuple[np.ndarray,np.ndarray]:
    Xs=((X-bundle["x_mean"])/bundle["x_scale"]).astype(np.float32)
    model=ClosureSVGP(torch.from_numpy(np.asarray(bundle["inducing"],dtype=np.float32)).to(device),bundle["input_dim"],bundle["kernel"],tuple(bundle["calendar_indices"])).to(device)
    likelihood=gpytorch.likelihoods.GaussianLikelihood().to(device)
    model.load_state_dict(bundle[f"{checkpoint}_state"]);likelihood.load_state_dict(bundle[f"{checkpoint}_likelihood_state"])
    mean,var=gp_predict(model,likelihood,Xs,args.prediction_batch_size,device)
    if bundle["formulation"]=="direct": baseline=np.zeros_like(mean)
    return baseline+mean*bundle["target_std"]+bundle["target_mean"],var*bundle["target_std"]**2


def model_cache_name(phase:str,fold:int,variant:str,target:str,seed:int)->str:
    return f"{phase}_f{fold}__{variant}__{target}__seed{seed}.pt"


def gp_cache_name(phase:str,fold:int,target:str,candidate:str,m:int,seed:int)->str:
    return f"{phase}_f{fold}__gp__{target}__{candidate}__m{m}__seed{seed}.pt"


def require_finite_rollout_matrix(
    X: np.ndarray, columns: list[str], cells: np.ndarray, date_t: pd.Timestamp, label: str,
) -> None:
    """Fail early with the exact offending rollout feature and cell."""
    bad = ~np.isfinite(X)
    if not bad.any():
        return
    row, column = np.argwhere(bad)[0]
    cell = str(cells[int(row) % len(cells)]) if len(cells) else "<none>"
    value = X[row, column]
    raise ContractError(
        f"Non-finite {label} rollout feature before prediction: "
        f"date_t={date_t.date()} row={int(row)} cell_id={cell} "
        f"feature={columns[int(column)]} value={value!r}"
    )


def build_rollout_features(
    full:list[str],base:list[str],states:list[str],forcing:list[str],static_values:dict[str,np.ndarray],source_lookup:pd.DataFrame,
    cells:np.ndarray,date_t:pd.Timestamp,state_history:dict[pd.Timestamp,np.ndarray],particles:int=1,
)->tuple[np.ndarray,np.ndarray]:
    n=len(cells);values:dict[str,np.ndarray]={}
    current_state=state_history[date_t]
    if current_state.ndim==2: current_state=np.broadcast_to(current_state,(particles,n,len(states)))
    for j,target in enumerate(states): values[f"{target}_t"]=current_state[:,:,j]
    for f in forcing:
        arr=np.array([float(source_lookup.loc[(cell,date_t),f"{f}_t"]) for cell in cells])
        values[f"{f}_t"]=np.broadcast_to(arr,(particles,n))
    for name,arr in static_values.items(): values[name]=np.broadcast_to(arr,(particles,n))
    target_month=(date_t+pd.DateOffset(months=1)).month
    values["target_month_sin"]=np.full((particles,n),np.sin(2*np.pi*target_month/12.0));values["target_month_cos"]=np.full((particles,n),np.cos(2*np.pi*target_month/12.0))
    for lag in LAGS:
        lag_date=date_t-pd.DateOffset(months=lag)
        if lag_date in state_history:
            lag_state=state_history[lag_date]
            if lag_state.ndim==2: lag_state=np.broadcast_to(lag_state,(particles,n,len(states)))
        else:
            lag_state=np.empty((particles,n,len(states)),float)
            for j,target in enumerate(states):
                arr=np.array([float(source_lookup.loc[(cell,lag_date),f"{target}_t"]) for cell in cells]);lag_state[:,:,j]=np.broadcast_to(arr,(particles,n))
        for j,target in enumerate(states): values[f"{target}_t_lag{lag}"]=lag_state[:,:,j]
        for f in forcing:
            arr=np.array([float(source_lookup.loc[(cell,lag_date),f"{f}_t"]) for cell in cells]);values[f"{f}_t_lag{lag}"]=np.broadcast_to(arr,(particles,n))
    for radar in RADAR_NAMES:
        for suffix in ["_t",*[f"_t_lag{lag}" for lag in LAGS]]:
            raw=f"{radar}{suffix}";log=raw.replace("_linear","_log10");values[log]=np.log10(np.maximum(values[raw],1e-8))
    Xfull=np.column_stack([values[col].reshape(-1) for col in full]);Xbase=np.column_stack([values[col].reshape(-1) for col in base])
    require_finite_rollout_matrix(Xbase,base,cells,date_t,"base13")
    require_finite_rollout_matrix(Xfull,full,cells,date_t,"history")
    return Xbase,Xfull


def recursive_rollout(
    frame:pd.DataFrame,paths_core:Any,base:list[str],full:list[str],states:list[str],forcing:list[str],
    selected_linear:dict[str,str],selected_mlp:dict[str,str],selected_gp_mean:dict[str,str],selected_gp_prob:dict[str,str],
    linear_bundles:list[dict[str,LinearBundle]],cache_root:Path,args:argparse.Namespace,device:torch.device,
)->pd.DataFrame:
    fold=2;idx=temporal_indices(frame,TEMPORAL_FOLDS[fold]);arrays=feature_arrays(frame,idx,base,full,states)
    ytrain=arrays["y_train"];scales=ytrain.std(axis=0)
    dates=[ROLLOUT_START+pd.DateOffset(months=i) for i in range(12)]
    eligible=frame.loc[frame["date_t"].isin(dates)].groupby("cell_id")["date_t"].nunique()
    start_ok=set(frame.loc[frame["date_t"].eq(ROLLOUT_START)&frame["forensic_eligible"],"cell_id"].astype(str))
    candidate_cells=np.array(sorted([str(c) for c,count in eligible.items() if count==12 and str(c) in start_ok]),dtype=str)
    if len(candidate_cells)<1000:
        raise ContractError(f"Recursive chain candidate cohort unexpectedly small: {len(candidate_cells)}")

    state_cols=[f"{x}_t" for x in states];forcing_cols_source=[f"{x}_t" for x in forcing]
    source_cols=[*state_cols,*forcing_cols_source]
    source=pd.read_parquet(paths_core.transitions_all,columns=["cell_id","date_t",*source_cols])
    source["cell_id"]=source["cell_id"].astype(str)
    source["date_t"]=pd.to_datetime(source["date_t"],errors="coerce")
    source[source_cols]=source[source_cols].apply(pd.to_numeric,errors="coerce")
    if source["date_t"].isna().any() or source.duplicated(["cell_id","date_t"]).any():
        raise ContractError("Rollout source has unparseable dates or duplicate cell-month keys")
    source=source.set_index(["cell_id","date_t"]).sort_index()

    # To evaluate a 12-month history-aware recursive rollout, every cell needs:
    #   * all 13 observed state months from Dec-2021 through Dec-2022, because
    #     later steps query every pre-start month through the 12-month lag; and
    #   * all 24 forcing months from Dec-2021 through Nov-2023, because forcing
    #     remains recorded (not recursively predicted) at every current/lag date.
    state_dates=list(pd.date_range(ROLLOUT_START-pd.DateOffset(months=12),ROLLOUT_START,freq="MS"))
    forcing_dates=list(pd.date_range(ROLLOUT_START-pd.DateOffset(months=12),ROLLOUT_START+pd.DateOffset(months=11),freq="MS"))

    def finite_source_mask(required_dates:list[pd.Timestamp],columns:list[str])->np.ndarray:
        keys=pd.MultiIndex.from_product([candidate_cells,required_dates],names=["cell_id","date_t"])
        block=source.reindex(keys)[columns].to_numpy(dtype=float)
        return np.isfinite(block).reshape(len(candidate_cells),len(required_dates),len(columns)).all(axis=(1,2))

    finite_state_history=finite_source_mask(state_dates,state_cols)
    finite_forcing_path=finite_source_mask(forcing_dates,forcing_cols_source)
    keep=finite_state_history&finite_forcing_path
    cells=candidate_cells[keep]
    progress(
        f"[ROLLOUT-COHORT] eligible_chain={len(candidate_cells):,} "
        f"finite_state_history={int(finite_state_history.sum()):,} "
        f"finite_forcing_path={int(finite_forcing_path.sum()):,} "
        f"final={len(cells):,} excluded_nonfinite={int((~keep).sum()):,}"
    )
    if len(cells)<1000:
        raise ContractError(
            f"Finite recursive rollout cohort unexpectedly small: {len(cells)}; "
            "inspect the printed state-history and forcing-path retention counts"
        )
    progress(f"[ROLLOUT] exact finite 12-month chain cohort cells={len(cells):,}")
    start_rows=frame.loc[frame["date_t"].eq(ROLLOUT_START)&frame["cell_id"].astype(str).isin(cells)].set_index("cell_id").loc[cells]
    dynamic=[f"{x}_t" for x in states];forcing_cols=[f"{x}_t" for x in forcing];static=[x for x in base if x not in dynamic and x not in forcing_cols]
    static_values={name:start_rows[name].to_numpy(float) for name in static}
    if static_values and not np.isfinite(np.column_stack(list(static_values.values()))).all():
        raise ContractError("Non-finite static context remains in the finite rollout cohort")
    target_lookup=frame.set_index(["cell_id","date_t"])
    actual_states={}
    for date in [ROLLOUT_START-pd.DateOffset(months=i) for i in range(12,-1,-1)]:
        actual_states[date]=np.column_stack([[float(source.loc[(cell,date),f"{t}_t"]) for cell in cells] for t in states])
    model_histories={name:{date:arr.copy() for date,arr in actual_states.items()} for name in ("persistence","linear_selected","mlp_selected","gp_mean_selected")}
    particles=args.rollout_particles
    gp_prob_history={date:np.broadcast_to(arr,(particles,len(cells),len(states))).copy() for date,arr in actual_states.items()}
    rng=np.random.default_rng(20260728)
    records=[]
    mlp_bundle_cache:dict[tuple[str,str,int],dict[str,Any]]={};gp_bundle_cache:dict[tuple[str,str,int,str],dict[str,Any]]={}
    for step,date_t in enumerate(dates,1):
        progress(f"[ROLLOUT] step={step}/12 date_t={date_t.date()}")
        keys=pd.MultiIndex.from_arrays([cells,np.repeat(date_t,len(cells))],names=["cell_id","date_t"])
        actual=np.column_stack([target_lookup.loc[keys,f"{t}_t1"].to_numpy(float) for t in states])
        if not np.isfinite(actual).all():
            raise ContractError(f"Non-finite observed rollout target at date_t={date_t.date()}")
        next_date=date_t+pd.DateOffset(months=1)
        # Multi-step persistence keeps the initial state unchanged under recursive application.
        persistence_next=model_histories["persistence"][date_t].copy()
        model_histories["persistence"][next_date]=persistence_next
        # Linear recursive state.
        Xb,Xh=build_rollout_features(full,base,states,forcing,static_values,source,cells,date_t,model_histories["linear_selected"])
        linear_next=np.empty((len(cells),len(states)))
        for j,target in enumerate(states):
            bundle=linear_bundles[fold][target]
            linear_next[:,j]=bundle.predict(Xb if bundle.feature_set=="base13" else Xh)
        if not np.isfinite(linear_next).all(): raise ContractError(f"Linear rollout produced non-finite state at {next_date.date()}")
        model_histories["linear_selected"][next_date]=linear_next
        # Selected MLP recursive state.
        Xb,Xh=build_rollout_features(full,base,states,forcing,static_values,source,cells,date_t,model_histories["mlp_selected"])
        mlp_next=np.empty_like(linear_next)
        shared_predictions:dict[tuple[str,int],np.ndarray]={}
        for j,target in enumerate(states):
            variant=selected_mlp[target];spec=mlp_variant_spec(variant);preds=[]
            for s in range(args.mlp_seeds):
                seed=20260728+1009*s+100_000*fold+(0 if spec["shared"] else 10_000*j)
                cache=cache_root/model_cache_name("temporal",fold,variant,"shared" if spec["shared"] else target,seed)
                key=(variant,"shared" if spec["shared"] else target,seed)
                if key not in mlp_bundle_cache:
                    mlp_bundle_cache[key]=load_mlp_bundle(cache)
                bundle=mlp_bundle_cache[key]
                X=Xb if spec["feature_set"]=="base13" else Xh
                preds.append(mlp_bundle_predict(bundle,X,device,j if spec["shared"] else None))
            mlp_next[:,j]=np.mean(preds,axis=0)
        if not np.isfinite(mlp_next).all(): raise ContractError(f"MLP rollout produced non-finite state at {next_date.date()}")
        model_histories["mlp_selected"][next_date]=mlp_next
        # Mean-selected GP recursive state.
        Xb,Xh=build_rollout_features(full,base,states,forcing,static_values,source,cells,date_t,model_histories["gp_mean_selected"])
        gp_next=np.empty_like(linear_next)
        for j,target in enumerate(states):
            candidate=selected_gp_mean[target];formulation,kernel=candidate.split("__",1);means=[]
            baseline_bundle=linear_bundles[fold][target];baseline=baseline_bundle.predict(Xb if baseline_bundle.feature_set=="base13" else Xh)
            for s in range(3):
                seed=20260728+31_337*s+100_000*fold+10_000*j
                cache=cache_root/gp_cache_name("temporal",fold,target,candidate,args.gp_screen_inducing,seed)
                key=(target,candidate,seed,"mean")
                if key not in gp_bundle_cache:
                    loaded=load_torch_cache(cache)
                    if loaded is None: raise ContractError(f"Missing GP cache {cache}")
                    gp_bundle_cache[key]=loaded
                bundle=gp_bundle_cache[key]
                mean,_=gp_bundle_predict(bundle,Xh,"mean",device,args,baseline);means.append(mean)
            gp_next[:,j]=np.mean(means,axis=0)
        if not np.isfinite(gp_next).all(): raise ContractError(f"Mean-GP rollout produced non-finite state at {next_date.date()}")
        model_histories["gp_mean_selected"][next_date]=gp_next
        # Probabilistic GP particles with recorded forcing and recursive state.
        Xbp,Xhp=build_rollout_features(full,base,states,forcing,static_values,source,cells,date_t,gp_prob_history,particles)
        sampled=np.empty((particles,len(cells),len(states)));mean_state=np.empty((len(cells),len(states)));var_state=np.empty_like(mean_state)
        for j,target in enumerate(states):
            candidate=selected_gp_prob[target];baseline_bundle=linear_bundles[fold][target];baseline=baseline_bundle.predict(Xbp if baseline_bundle.feature_set=="base13" else Xhp)
            means=[];variances=[]
            for s in range(3):
                seed=20260728+31_337*s+100_000*fold+10_000*j
                cache=cache_root/gp_cache_name("temporal",fold,target,candidate,args.gp_screen_inducing,seed)
                key=(target,candidate,seed,"prob")
                if key not in gp_bundle_cache:
                    loaded=load_torch_cache(cache)
                    if loaded is None: raise ContractError(f"Missing GP cache {cache}")
                    gp_bundle_cache[key]=loaded
                bundle=gp_bundle_cache[key]
                mean,var=gp_bundle_predict(bundle,Xhp,"prob",device,args,baseline);means.append(mean);variances.append(var)
            mean,var=combine_probabilistic(means,variances);mean=mean.reshape(particles,len(cells));var=var.reshape(particles,len(cells))
            z_half=rng.standard_normal((particles//2,len(cells)));z=np.concatenate([z_half,-z_half],axis=0)
            sampled[:,:,j]=mean+np.sqrt(var)*z
            mean_state[:,j]=sampled[:,:,j].mean(axis=0);var_state[:,j]=sampled[:,:,j].var(axis=0,ddof=1)
        if not np.isfinite(sampled).all(): raise ContractError(f"Probabilistic GP rollout produced non-finite particles at {next_date.date()}")
        gp_prob_history[next_date]=sampled
        if step in ROLLOUT_HORIZONS:
            predictions={"persistence":persistence_next,"linear_selected":linear_next,"mlp_selected":mlp_next,"gp_mean_selected":gp_next,"gp_prob_mc_mean":mean_state}
            for model,pred in predictions.items():
                records.extend(long_metric_records(actual,pred,states,scales,phase="rollout",fold=fold,split=f"horizon_{step}",model=model,weighting="row",cell_ids=cells))
                for j,target in enumerate(states):
                    train_min=float(ytrain[:,j].min());train_max=float(ytrain[:,j].max());fraction=float(((pred[:,j]<train_min)|(pred[:,j]>train_max)).mean())
                    records.append({"phase":"rollout","fold":fold,"split":f"horizon_{step}","weighting":"row","model":model,"target":target,"metric":"outside_training_range_fraction","value":fraction,"ci_low":np.nan,"ci_high":np.nan,"rows":len(cells),"cells":len(cells)})
            records.extend(probabilistic_metric_records(actual,mean_state,np.maximum(var_state,1e-12),states,scales,phase="rollout",fold=fold,split=f"horizon_{step}",model="gp_prob_mc"))
    return pd.DataFrame(records)


def publish_five(paths:ClosurePaths,files:list[Path],args:argparse.Namespace)->None:
    temp=paths.output.with_name(paths.output.name+".publish")
    if temp.exists(): shutil.rmtree(temp)
    temp.mkdir(parents=True)
    for path in files: shutil.copy2(path,temp/path.name)
    if paths.output.exists(): shutil.rmtree(paths.output)
    temp.replace(paths.output)


def main()->None:
    global __CORE__
    args=parse_args();started=time.perf_counter();root=args.project_root.expanduser().resolve();audit=Audit()
    if gpytorch is None: raise ContractError("gpytorch is required in the PeatSim environment")
    core_path=locate_core_script(root,args.core_script);__CORE__=load_core(core_path)
    device=resolve_device(args.device,audit);configure(20260728,args.threads)
    paths=ClosurePaths.make(root,args.output_name);prereg=preregistration(args,core_path);prepare_work(paths,prereg,args,audit)
    progress(f"[RUNTIME] version={SCRIPT_VERSION} device={device} core={core_path.name} resume={'disabled' if args.no_resume else 'enabled'} caches={len(list(paths.cache.glob('*')))}")
    core_paths=__CORE__.Paths.make(root,args.output_name,args.stress_name);core_paths=core_paths.__class__(**{**core_paths.__dict__,"work":paths.work,"output":paths.output})
    progress("[STAGE 1/6] rebuilding the audited history frame and targeted missingness audit")
    frame,schema,dataset_report,base,full,states,forcing=__CORE__.build_history_frame(core_paths,audit,args)
    assignments=pd.read_csv(core_paths.spatial_assignments);missingness=missingness_audit(frame,assignments,states,forcing,core_paths,audit)
    missing_path=paths.work/"missingness_and_retention_audit.csv";missingness.to_csv(missing_path,index=False)
    calendar_indices=(full.index("target_month_sin"),full.index("target_month_cos"))
    metric_rows=[];run_rows=[];linear_by_fold=[];temporal_mlp_predictions:dict[tuple[int,str],tuple[np.ndarray,np.ndarray]]={}
    progress("[STAGE 2/6] temporal linear baselines and MLP factorial ablation")
    for definition in TEMPORAL_FOLDS:
        fold=int(definition["fold"]);idx=temporal_indices(frame,definition);arrays=feature_arrays(frame,idx,base,full,states)
        for split in ("train","validation","evaluation"):
            audit.hard(len(idx[split])>1000,f"Closure temporal fold {fold} {split} is substantial",f"rows={len(idx[split]):,}")
            audit.hard(frame.iloc[idx[split]]["date_t1"].max()<=FORENSIC_CUTOFF,f"Closure temporal fold {fold} {split} excludes 2024-2025")
        bundles,val_linear,eval_linear,runs=fit_linear_fold(arrays["Xb_train"],arrays["Xb_validation"],arrays["Xb_evaluation"],arrays["Xh_train"],arrays["Xh_validation"],arrays["Xh_evaluation"],arrays["y_train"],arrays["y_validation"],arrays["y_evaluation"],states,args.ridge_alphas,fold)
        linear_by_fold.append({name:{target:bundles[name][j] for j,target in enumerate(states)} for name in LINEAR_CANDIDATES});run_rows.extend(runs);scales=arrays["y_train"].std(axis=0)
        for name in LINEAR_CANDIDATES:
            metric_rows.extend(long_metric_records(arrays["y_validation"],val_linear[name],states,scales,phase="temporal",fold=fold,split="validation",model=name,cell_ids=arrays["cells_validation"]))
            metric_rows.extend(long_metric_records(arrays["y_evaluation"],eval_linear[name],states,scales,phase="temporal",fold=fold,split="evaluation",model=name,cell_ids=arrays["cells_evaluation"]))
        seeds=[20260728+1009*s+100_000*fold for s in range(args.mlp_seeds)]
        for variant in MLP_VARIANTS:
            spec=mlp_variant_spec(variant);Xtr=arrays["Xb_train"] if spec["feature_set"]=="base13" else arrays["Xh_train"];Xv=arrays["Xb_validation"] if spec["feature_set"]=="base13" else arrays["Xh_validation"];Xe=arrays["Xb_evaluation"] if spec["feature_set"]=="base13" else arrays["Xh_evaluation"]
            if spec["shared"]:
                vp=[];ep=[]
                for s,seed0 in enumerate(seeds):
                    seed=seed0;cache=paths.cache/model_cache_name("temporal",fold,variant,"shared",seed)
                    val,eva,summary=train_shared_mlp(cache,Xtr,Xv,Xe,arrays["y_train"],arrays["y_validation"],arrays["y_evaluation"],variant,seed,device,args,fold);vp.append(val);ep.append(eva);run_rows.append(summary)
                val_pred=np.mean(vp,axis=0);eval_pred=np.mean(ep,axis=0)
            else:
                val_pred=np.empty_like(arrays["y_validation"]);eval_pred=np.empty_like(arrays["y_evaluation"])
                for j,target in enumerate(states):
                    vp=[];ep=[]
                    for s,seed0 in enumerate(seeds):
                        seed=seed0+10_000*j;cache=paths.cache/model_cache_name("temporal",fold,variant,target,seed)
                        val,eva,summary=train_scalar_mlp(cache,Xtr,Xv,Xe,arrays["y_train"][:,j],arrays["y_validation"][:,j],arrays["y_evaluation"][:,j],variant,target,seed,device,args,fold,"temporal");vp.append(val);ep.append(eva);run_rows.append(summary)
                    val_pred[:,j]=np.mean(vp,axis=0);eval_pred[:,j]=np.mean(ep,axis=0)
            temporal_mlp_predictions[(fold,variant)]=(val_pred,eval_pred)
            metric_rows.extend(long_metric_records(arrays["y_validation"],val_pred,states,scales,phase="temporal",fold=fold,split="validation",model=variant,cell_ids=arrays["cells_validation"]))
            metric_rows.extend(long_metric_records(arrays["y_evaluation"],eval_pred,states,scales,phase="temporal",fold=fold,split="evaluation",model=variant,cell_ids=arrays["cells_evaluation"]))
    metrics=pd.DataFrame(metric_rows)
    selected_linear=choose_global(metrics,"linear",LINEAR_CANDIDATES,states);selected_mlp=choose_global(metrics,"mlp",MLP_VARIANTS,states)
    progress(f"[SELECTION][LINEAR] {selected_linear}");progress(f"[SELECTION][MLP] {selected_mlp}")
    progress("[STAGE 3/6] temporal GP screening, finalist robustness and 1024 sensitivity")
    gp_screen:dict[tuple[int,str,str,int],tuple[dict[str,np.ndarray],dict[str,Any]]]={}
    for definition in TEMPORAL_FOLDS:
        fold=int(definition["fold"]);idx=temporal_indices(frame,definition);a=feature_arrays(frame,idx,base,full,states)
        for j,target in enumerate(states):
            linear_name=selected_linear[target];bundle=linear_by_fold[fold][linear_name][target];Xtr_lin=a["Xb_train"] if bundle.feature_set=="base13" else a["Xh_train"];Xv_lin=a["Xb_validation"] if bundle.feature_set=="base13" else a["Xh_validation"];Xe_lin=a["Xb_evaluation"] if bundle.feature_set=="base13" else a["Xh_evaluation"]
            baseline_train=bundle.predict(Xtr_lin);baseline_val=bundle.predict(Xv_lin);baseline_eval=bundle.predict(Xe_lin)
            for formulation,kernel in GP_SCREEN_CANDIDATES:
                candidate=f"{formulation}__{kernel}";seed=20260728+100_000*fold+10_000*j
                cache=paths.cache/gp_cache_name("temporal",fold,target,candidate,args.gp_screen_inducing,seed)
                preds,summary=train_gp(cache,a["Xh_train"],a["Xh_validation"],a["Xh_evaluation"],a["y_train"][:,j],a["y_validation"][:,j],a["y_evaluation"][:,j],baseline_train,baseline_val,baseline_eval,formulation,kernel,target,seed,args.gp_screen_inducing,calendar_indices,device,args,fold,"temporal")
                gp_screen[(fold,target,candidate,seed)]=(preds,summary);run_rows.append(summary)
    gp_runs=pd.DataFrame([r for r in run_rows if r.get("family")=="gp"])
    selected_gp_mean={};selected_gp_prob={}
    for target in states:
        g=gp_runs.loc[gp_runs["target"].eq(target)]
        selected_gp_mean[target]=str(g.groupby("candidate")["validation_nrmse"].median().sort_values().index[0])
        selected_gp_prob[target]=str(g.groupby("candidate")["validation_nll"].median().sort_values().index[0])
    progress(f"[SELECTION][GP-MEAN] {selected_gp_mean}");progress(f"[SELECTION][GP-PROB] {selected_gp_prob}")
    for definition in TEMPORAL_FOLDS:
        fold=int(definition["fold"]);idx=temporal_indices(frame,definition);a=feature_arrays(frame,idx,base,full,states);scales=a["y_train"].std(axis=0)
        mean_pred=np.empty_like(a["y_evaluation"]);prob_mean=np.empty_like(a["y_evaluation"]);prob_var=np.empty_like(a["y_evaluation"]);val_mean=np.empty_like(a["y_validation"]);val_prob_mean=np.empty_like(a["y_validation"]);val_prob_var=np.empty_like(a["y_validation"])
        for j,target in enumerate(states):
            linear_name=selected_linear[target];bundle=linear_by_fold[fold][linear_name][target];Xtr_lin=a["Xb_train"] if bundle.feature_set=="base13" else a["Xh_train"];Xv_lin=a["Xb_validation"] if bundle.feature_set=="base13" else a["Xh_validation"];Xe_lin=a["Xb_evaluation"] if bundle.feature_set=="base13" else a["Xh_evaluation"]
            bt=bundle.predict(Xtr_lin);bv=bundle.predict(Xv_lin);be=bundle.predict(Xe_lin)
            candidates=set([selected_gp_mean[target],selected_gp_prob[target]])
            units:dict[str,list[dict[str,np.ndarray]]]={c:[] for c in candidates}
            for candidate in candidates:
                formulation,kernel=candidate.split("__",1)
                for s in range(3):
                    seed=20260728+31_337*s+100_000*fold+10_000*j;cache=paths.cache/gp_cache_name("temporal",fold,target,candidate,args.gp_screen_inducing,seed)
                    preds,summary=train_gp(cache,a["Xh_train"],a["Xh_validation"],a["Xh_evaluation"],a["y_train"][:,j],a["y_validation"][:,j],a["y_evaluation"][:,j],bt,bv,be,formulation,kernel,target,seed,args.gp_screen_inducing,calendar_indices,device,args,fold,"temporal");units[candidate].append(preds)
                    if s>0: run_rows.append(summary)
            m_units=units[selected_gp_mean[target]];val_mean[:,j]=np.mean([u["validation_mean_mean"] for u in m_units],axis=0);mean_pred[:,j]=np.mean([u["evaluation_mean_mean"] for u in m_units],axis=0)
            p_units=units[selected_gp_prob[target]];val_prob_mean[:,j],val_prob_var[:,j]=combine_probabilistic([u["validation_prob_mean"] for u in p_units],[u["validation_prob_var"] for u in p_units]);prob_mean[:,j],prob_var[:,j]=combine_probabilistic([u["evaluation_prob_mean"] for u in p_units],[u["evaluation_prob_var"] for u in p_units])
            if fold==2:
                candidate=selected_gp_mean[target];formulation,kernel=candidate.split("__",1);seed=20260728+9_000_000+10_000*j;cache=paths.cache/gp_cache_name("temporal_sensitivity",fold,target,candidate,args.gp_sensitivity_inducing,seed)
                sens,summary=train_gp(cache,a["Xh_train"],a["Xh_validation"],a["Xh_evaluation"],a["y_train"][:,j],a["y_validation"][:,j],a["y_evaluation"][:,j],bt,bv,be,formulation,kernel,target,seed,args.gp_sensitivity_inducing,calendar_indices,device,args,fold,"temporal_sensitivity");run_rows.append(summary)
                metric_rows.extend(long_metric_records(a["y_evaluation"][:,[j]],sens["evaluation_mean_mean"][:,None],[target],np.array([scales[j]]),phase="temporal_sensitivity",fold=fold,split="evaluation",model="gp_mean_m1024",cell_ids=a["cells_evaluation"]))
        metric_rows.extend(long_metric_records(a["y_validation"],val_mean,states,scales,phase="temporal",fold=fold,split="validation",model="gp_mean_selected",cell_ids=a["cells_validation"]))
        metric_rows.extend(long_metric_records(a["y_evaluation"],mean_pred,states,scales,phase="temporal",fold=fold,split="evaluation",model="gp_mean_selected",cell_ids=a["cells_evaluation"]))
        metric_rows.extend(probabilistic_metric_records(a["y_validation"],val_prob_mean,val_prob_var,states,scales,phase="temporal",fold=fold,split="validation",model="gp_prob_selected"))
        metric_rows.extend(probabilistic_metric_records(a["y_evaluation"],prob_mean,prob_var,states,scales,phase="temporal",fold=fold,split="evaluation",model="gp_prob_selected"))
    progress("[STAGE 4/6] frozen blocked-spatial confirmation")
    merged=frame.merge(assignments[["cell_id","spatial_fold"]],on="cell_id",how="left",validate="many_to_one")
    for fold in sorted(assignments["spatial_fold"].unique()):
        fold=int(fold);tr=merged.loc[merged["forensic_eligible"]&merged["date_t1"].le(SPATIAL_TRAIN_END)&merged["spatial_fold"].ne(fold)];va=merged.loc[merged["forensic_eligible"]&merged["date_t1"].dt.year.eq(SPATIAL_VALIDATION_YEAR)&merged["spatial_fold"].ne(fold)];ev=merged.loc[merged["forensic_eligible"]&merged["date_t1"].dt.year.eq(SPATIAL_EVALUATION_YEAR)&merged["spatial_fold"].eq(fold)]
        audit.hard(min(len(tr),len(va),len(ev))>1000,f"Closure spatial fold {fold} has substantial cohorts",f"{len(tr):,}/{len(va):,}/{len(ev):,}")
        Xbt=tr[base].to_numpy(float);Xbv=va[base].to_numpy(float);Xbe=ev[base].to_numpy(float);Xht=tr[full].to_numpy(float);Xhv=va[full].to_numpy(float);Xhe=ev[full].to_numpy(float);yt=tr[[f"{x}_t1" for x in states]].to_numpy(float);yv=va[[f"{x}_t1" for x in states]].to_numpy(float);ye=ev[[f"{x}_t1" for x in states]].to_numpy(float);scales=yt.std(axis=0);cells=ev["cell_id"].astype(str).to_numpy()
        predictions={};spatial_linear={};linear_validation_predictions={}
        for name in LINEAR_CANDIDATES:
            pred=np.empty_like(ye);val_pred=np.empty_like(yv);bundles={}
            for j,target in enumerate(states):
                bundle=fit_linear_by_name(name,Xbt,Xht,yt,Xbv,Xhv,yv,j,args.ridge_alphas);bundles[target]=bundle
                val_pred[:,j]=bundle.predict(Xbv if bundle.feature_set=="base13" else Xhv)
                pred[:,j]=bundle.predict(Xbe if bundle.feature_set=="base13" else Xhe)
            predictions[name]=pred;linear_validation_predictions[name]=val_pred;spatial_linear[name]=bundles
        linear_selected_pred=np.column_stack([predictions[selected_linear[target]][:,j] for j,target in enumerate(states)])
        linear_selected_val=np.column_stack([linear_validation_predictions[selected_linear[target]][:,j] for j,target in enumerate(states)])
        predictions["linear_selected"]=linear_selected_pred
        mlp_pred=np.empty_like(ye);mlp_seed_predictions=np.empty((args.mlp_seeds,len(ye),len(states)));mlp_seed_validation=np.empty((args.mlp_seeds,len(yv),len(states)))
        shared_cache:dict[tuple[str,int],tuple[np.ndarray,np.ndarray,dict[str,Any]]]={}
        for j,target in enumerate(states):
            variant=selected_mlp[target];spec=mlp_variant_spec(variant);Xtr=Xbt if spec["feature_set"]=="base13" else Xht;Xv=Xbv if spec["feature_set"]=="base13" else Xhv;Xe=Xbe if spec["feature_set"]=="base13" else Xhe
            for s in range(args.mlp_seeds):
                seed=20260728+1_000_000+100_000*fold+10_000*j+1009*s
                if spec["shared"]:
                    shared_seed=20260728+1_000_000+100_000*fold+1009*s;key=(variant,shared_seed)
                    if key not in shared_cache:
                        cache=paths.cache/model_cache_name("spatial",fold,variant,"shared",shared_seed);shared_cache[key]=train_shared_mlp(cache,Xtr,Xv,Xe,yt,yv,ye,variant,shared_seed,device,args,fold)
                        run_rows.append({**shared_cache[key][2],"phase":"spatial"})
                    mlp_seed_validation[s,:,j]=shared_cache[key][0][:,j];mlp_seed_predictions[s,:,j]=shared_cache[key][1][:,j]
                else:
                    cache=paths.cache/model_cache_name("spatial",fold,variant,target,seed);valp,eva,summary=train_scalar_mlp(cache,Xtr,Xv,Xe,yt[:,j],yv[:,j],ye[:,j],variant,target,seed,device,args,fold,"spatial");mlp_seed_validation[s,:,j]=valp;mlp_seed_predictions[s,:,j]=eva;run_rows.append(summary)
            mlp_pred[:,j]=mlp_seed_predictions[:,:,j].mean(axis=0)
        predictions["mlp_selected"]=mlp_pred
        gp_mean_pred=np.empty_like(ye);gp_prob_mean=np.empty_like(ye);gp_prob_var=np.empty_like(ye)
        for j,target in enumerate(states):
            linear_name=selected_linear[target];baseline_bundle=spatial_linear[linear_name][target];bt=baseline_bundle.predict(Xbt if baseline_bundle.feature_set=="base13" else Xht);bv=baseline_bundle.predict(Xbv if baseline_bundle.feature_set=="base13" else Xhv);be=baseline_bundle.predict(Xbe if baseline_bundle.feature_set=="base13" else Xhe)
            units={}
            for candidate in set([selected_gp_mean[target],selected_gp_prob[target]]):
                formulation,kernel=candidate.split("__",1);units[candidate]=[]
                for s in range(3):
                    seed=20260728+2_000_000+100_000*fold+10_000*j+31_337*s;cache=paths.cache/gp_cache_name("spatial",fold,target,candidate,args.gp_screen_inducing,seed)
                    preds,summary=train_gp(cache,Xht,Xhv,Xhe,yt[:,j],yv[:,j],ye[:,j],bt,bv,be,formulation,kernel,target,seed,args.gp_screen_inducing,calendar_indices,device,args,fold,"spatial");units[candidate].append(preds);run_rows.append(summary)
            gp_mean_pred[:,j]=np.mean([u["evaluation_mean_mean"] for u in units[selected_gp_mean[target]]],axis=0);gp_prob_mean[:,j],gp_prob_var[:,j]=combine_probabilistic([u["evaluation_prob_mean"] for u in units[selected_gp_prob[target]]],[u["evaluation_prob_var"] for u in units[selected_gp_prob[target]]])
        predictions["gp_mean_selected"]=gp_mean_pred
        for model,pred in predictions.items():
            metric_rows.extend(long_metric_records(ye,pred,states,scales,phase="spatial",fold=fold,split="evaluation",model=model,weighting="row",cell_ids=cells));metric_rows.extend(long_metric_records(ye,pred,states,scales,phase="spatial",fold=fold,split="evaluation",model=model,weighting="equal_cell",cell_ids=cells))
        # Validation-only calibration of a Gaussian MLP-ensemble comparator.
        ensemble_mean=mlp_seed_predictions.mean(axis=0);ensemble_var=mlp_seed_predictions.var(axis=0,ddof=1)
        val_ensemble_mean=mlp_seed_validation.mean(axis=0);val_ensemble_var=mlp_seed_validation.var(axis=0,ddof=1)
        noise=np.maximum(np.mean((yv-val_ensemble_mean)**2-val_ensemble_var,axis=0),1e-12);mlp_var=ensemble_var+noise
        linear_noise=np.maximum(np.mean((yv-linear_selected_val)**2,axis=0),1e-12)
        linear_var=np.broadcast_to(linear_noise,(len(ye),len(states))).copy()
        metric_rows.extend(probabilistic_metric_records(ye,linear_selected_pred,linear_var,states,scales,phase="spatial",fold=fold,split="evaluation",model="linear_selected_gaussian"))
        metric_rows.extend(probabilistic_metric_records(ye,ensemble_mean,mlp_var,states,scales,phase="spatial",fold=fold,split="evaluation",model="mlp_ensemble_gaussian_sensitivity"));metric_rows.extend(probabilistic_metric_records(ye,gp_prob_mean,gp_prob_var,states,scales,phase="spatial",fold=fold,split="evaluation",model="gp_prob_selected"))
        metric_rows.extend(bootstrap_skill(ye,predictions,"linear_selected",states,scales,cells,args.bootstrap_replicates,fold))
    progress("[STAGE 5/6] recursive rollout of temporally locked finalists")
    # Refit the globally selected linear bundle per target in each temporal fold for rollout access.
    selected_linear_bundles=[]
    for definition in TEMPORAL_FOLDS:
        fold=int(definition["fold"]);idx=temporal_indices(frame,definition);a=feature_arrays(frame,idx,base,full,states);mapping={}
        for j,target in enumerate(states): mapping[target]=fit_linear_by_name(selected_linear[target],a["Xb_train"],a["Xh_train"],a["y_train"],a["Xb_validation"],a["Xh_validation"],a["y_validation"],j,args.ridge_alphas)
        selected_linear_bundles.append(mapping)
    rollout=recursive_rollout(frame,core_paths,base,full,states,forcing,selected_linear,selected_mlp,selected_gp_mean,selected_gp_prob,selected_linear_bundles,paths.cache,args,device)
    rollout_path=paths.work/"recursive_rollout_metrics.csv";rollout.to_csv(rollout_path,index=False)
    progress("[STAGE 6/6] final tables, report and atomic publication")
    metrics=pd.DataFrame(metric_rows);metrics_path=paths.work/"closure_metrics.csv";metrics.to_csv(metrics_path,index=False)
    runs=pd.DataFrame(run_rows)
    if not runs.empty:
        runs["selected_global"]=False
        for target in states:
            runs.loc[(runs["family"].eq("linear"))&(runs["target"].eq(target))&(runs["candidate"].eq(selected_linear[target])),"selected_global"]=True
            runs.loc[(runs["family"].eq("mlp"))&((runs["target"].eq(target))|(runs["target"].eq("__shared__")))&(runs["candidate"].eq(selected_mlp[target])),"selected_global"]=True
            runs.loc[(runs["family"].eq("gp"))&(runs["target"].eq(target))&(runs["candidate"].isin([selected_gp_mean[target],selected_gp_prob[target]])),"selected_global"]=True
    runs_path=paths.work/"closure_runs.csv";runs.to_csv(runs_path,index=False)
    selected_map={**{f"linear::{k}":v for k,v in selected_linear.items()},**{f"mlp::{k}":v for k,v in selected_mlp.items()},**{f"gp_mean::{k}":v for k,v in selected_gp_mean.items()},**{f"gp_prob::{k}":v for k,v in selected_gp_prob.items()}}
    temporal_macro=metrics.loc[(metrics["phase"].eq("temporal"))&(metrics["split"].eq("evaluation"))&(metrics["weighting"].eq("row"))&(metrics["target"].eq("__macro__"))&(metrics["metric"].eq("nrmse"))].groupby("model")["value"].mean().sort_values().to_dict()
    spatial_macro=metrics.loc[(metrics["phase"].eq("spatial"))&(metrics["split"].eq("evaluation"))&(metrics["weighting"].eq("row"))&(metrics["target"].eq("__macro__"))&(metrics["metric"].eq("nrmse"))].groupby("model")["value"].mean().sort_values().to_dict()
    report={
        "status":"PASS","script_version":SCRIPT_VERSION,"generated_at_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.perf_counter()-started,
        "project_root":str(root),"protocol":prereg,"environment":{"python":platform.python_version(),"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__,"torch":torch.__version__,"gpytorch":gpytorch.__version__,"device":str(device),"threads":args.threads},
        "selected_models":selected_map,"temporal_outer_macro_nrmse":temporal_macro,"spatial_macro_nrmse":spatial_macro,
        "rollout_chain_cells":int(rollout["cells"].dropna().max()) if not rollout.empty else 0,
        "stage_decision_contract":{"stage_1_data_foundation":"complete_subject_to_targeted_missingness_review","stage_2_observational_world_model":"close_only_after_reviewing_these_outputs","stage_3_action_design":"not_started","stage_4_intervention_simulator":"not_started","no_action_or_causal_claim":True},
        "checks":audit.checks,"warnings":audit.warnings,
        "analysis_files":{},
    }
    for path in (metrics_path,runs_path,missing_path,rollout_path): report["analysis_files"][path.name]={"size_bytes":path.stat().st_size,"sha256":sha256(path)}
    report_path=paths.work/"closure_report.json";atomic_text(report_path,json.dumps(report,indent=2))
    publish_five(paths,[report_path,metrics_path,runs_path,missing_path,rollout_path],args)
    print("\n"+"="*100);print("FINAL OBSERVATIONAL WORLD-MODEL CLOSURE COMPLETE");print(f"Published: {paths.output}");print("Upload exactly these five files for review:");
    for name in ("closure_report.json","closure_metrics.csv","closure_runs.csv","missingness_and_retention_audit.csv","recursive_rollout_metrics.csv"): print(f"  - {name}")
    print("="*100)


__CORE__:Any=None
if __name__=="__main__":
    main()
