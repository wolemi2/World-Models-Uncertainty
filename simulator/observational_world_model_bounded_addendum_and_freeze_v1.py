#!/usr/bin/env python3
"""Bounded evaluation addendum and tested-model freeze for the PeatSim world model.

This script is intentionally evaluation-led. It does not reopen broad architecture,
kernel, inducing-point or feature search. It consumes the completed
``observational-world-model-closure-v1`` run and performs the remaining bounded
checks before freezing the GP-led observational model:

1. Verify the published closure and all four analysis-file hashes.
2. Recompute fold-local temporal selection summaries from existing closure
   predictions/runs (linear, MLP and GP screening candidates).
3. Extend only the Ridge alpha boundary and determine whether the original
   residual-GP baselines would require refitting.
4. Run rolling-origin recursive evaluation across every target month in each
   temporal validation/evaluation year at 1/3/6/12 months, using the already
   trained fixed global finalists and exact finite comparison cohorts.
5. Fit target- and horizon-specific multiplicative GP variance calibration on
   each fold's validation year and evaluate it only on the following year.
6. Audit representativeness of the exact 12-month rollout cohort.
7. If the decision gates pass, atomically freeze the tested fold-2 GP ensemble
   (trained through 2021, selected/calibrated on 2022, evaluated on 2023), its
   exact residual linear baselines, the fixed two-hidden-layer MLP challenger,
   feature contract, implementation sources, calibration factors and hashes.

No 2024--2025 data are used. No actions are invented. The frozen package is an
observational dynamics model, not a causal intervention model.

Place this file and ``frozen_gp_world_model_runtime_v1.py`` in the PeatSim project
root, then run this file from the existing PeatSim virtual environment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd
import sklearn
import torch
from scipy.stats import ks_2samp
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

try:
    import gpytorch
except ImportError:
    gpytorch = None  # type: ignore[assignment]

SCRIPT_VERSION = "2026-07-29-peat-sim-observational-addendum-freeze-v1"
DEFAULT_CLOSURE_OUTPUT = "observational-world-model-closure-v1"
DEFAULT_ADDENDUM_OUTPUT = "observational-world-model-closure-addendum-v1"
DEFAULT_FREEZE_OUTPUT = "observational-world-model-freeze-v1"
DEFAULT_STRESS_OUTPUT = "observational-stress-tests-v1"
EXPECTED_CELLS = 2_422
CUTOFF = pd.Timestamp("2023-12-01")
HORIZONS = (1, 3, 6, 12)
LAGS = (1, 3, 6, 12)
RADAR_NAMES = ("vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear")
TEMPORAL_FOLDS = (
    {"fold": 0, "train_end": "2019-12-01", "validation_year": 2020, "evaluation_year": 2021},
    {"fold": 1, "train_end": "2020-12-01", "validation_year": 2021, "evaluation_year": 2022},
    {"fold": 2, "train_end": "2021-12-01", "validation_year": 2022, "evaluation_year": 2023},
)
ORIGINAL_RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
DEFAULT_EXTENDED_RIDGE_ALPHAS = (
    0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 1316.07,
    3000.0, 10000.0, 30000.0,
)
LINEAR_CANDIDATES = ("ols_base13", "ridge_base13", "ols_history", "ridge_history")
MLP_VARIANTS = (
    "shared_base13_1h",
    "independent_base13_1h",
    "independent_history_1h",
    "independent_history_2h",
)
STATE_LABELS = {
    "ndvi": "NDVI",
    "ndwi": "NDWI",
    "vv_asc_linear": "VV ascending",
    "vh_asc_linear": "VH ascending",
    "vv_desc_linear": "VV descending",
    "vh_desc_linear": "VH descending",
}


class ContractError(RuntimeError):
    """Raised when a frozen scientific or file-integrity contract is violated."""


@dataclass(frozen=True)
class AddendumPaths:
    root: Path
    closure_output: Path
    closure_work: Path
    closure_cache: Path
    addendum_output: Path
    addendum_work: Path
    addendum_cache: Path
    freeze_output: Path
    freeze_work: Path

    @classmethod
    def make(
        cls,
        root: Path,
        closure_name: str,
        addendum_name: str,
        freeze_name: str,
    ) -> "AddendumPaths":
        wm = root / "data" / "processed" / "world-models"
        closure_output = wm / closure_name
        addendum_output = wm / addendum_name
        freeze_output = wm / freeze_name
        return cls(
            root=root,
            closure_output=closure_output,
            closure_work=closure_output.with_name(closure_output.name + ".work"),
            closure_cache=closure_output.with_name(closure_output.name + ".work") / "cache",
            addendum_output=addendum_output,
            addendum_work=addendum_output.with_name(addendum_output.name + ".work"),
            addendum_cache=addendum_output.with_name(addendum_output.name + ".work") / "cache",
            freeze_output=freeze_output,
            freeze_work=freeze_output.with_name(freeze_output.name + ".work"),
        )


@dataclass
class PortableLinear:
    name: str
    feature_set: str
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    alpha: float | None

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=float) - self.mean) / self.scale
        return np.asarray(Xs @ self.coef + self.intercept, dtype=float).reshape(-1)


@dataclass
class SourceCube:
    cells: np.ndarray
    dates: list[pd.Timestamp]
    date_to_index: dict[pd.Timestamp, int]
    state: np.ndarray
    forcing: np.ndarray
    static: np.ndarray
    static_names: list[str]
    state_names: list[str]
    forcing_names: list[str]
    cell_to_index: dict[str, int]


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


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temp, path)


def load_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ContractError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def locate_file(root: Path, explicit: Path | None, preferred: Iterable[str], glob_pattern: str) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise ContractError(f"Required file does not exist: {path}")
        return path
    for name in preferred:
        path = root / name
        if path.is_file():
            return path.resolve()
    candidates = sorted(root.glob(glob_pattern), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    if not candidates:
        raise ContractError(f"Could not locate a file matching {glob_pattern} in {root}")
    return candidates[0].resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(os.environ.get("PEAT_SIM_ROOT", ".")),
    )
    parser.add_argument("--closure-script", type=Path, default=None)
    parser.add_argument("--core-script", type=Path, default=None)
    parser.add_argument("--runtime-source", type=Path, default=None)
    parser.add_argument("--closure-output-name", default=DEFAULT_CLOSURE_OUTPUT)
    parser.add_argument("--addendum-output-name", default=DEFAULT_ADDENDUM_OUTPUT)
    parser.add_argument("--freeze-output-name", default=DEFAULT_FREEZE_OUTPUT)
    parser.add_argument("--stress-name", default=DEFAULT_STRESS_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prediction-batch-size", type=int, default=4096)
    parser.add_argument("--rollout-particles", type=int, default=16)
    parser.add_argument("--extended-ridge-alphas", type=float, nargs="+", default=list(DEFAULT_EXTENDED_RIDGE_ALPHAS))
    parser.add_argument("--ridge-material-threshold", type=float, default=0.005)
    parser.add_argument("--variance-scale-min", type=float, default=0.05)
    parser.add_argument("--variance-scale-max", type=float, default=100.0)
    parser.add_argument("--minimum-rollout-cells", type=int, default=500)
    parser.add_argument("--minimum-approved-coverage95", type=float, default=0.75)
    parser.add_argument("--maximum-approved-target-nrmse", type=float, default=1.50)
    parser.add_argument("--overwrite-addendum", action="store_true")
    parser.add_argument("--overwrite-freeze", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--force-freeze",
        action="store_true",
        help="Package a model even when decision gates fail; manifest will be marked FORCED_UNREVIEWED.",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.prediction_batch_size < 128:
        parser.error("--prediction-batch-size must be >= 128")
    if args.rollout_particles < 4 or args.rollout_particles % 2:
        parser.error("--rollout-particles must be an even integer >= 4")
    if not 0 < args.ridge_material_threshold < 0.1:
        parser.error("--ridge-material-threshold must lie in (0, 0.1)")
    if args.variance_scale_min <= 0 or args.variance_scale_max <= args.variance_scale_min:
        parser.error("Invalid variance-scale bounds")
    return args


def prepare_output(path: Path, overwrite: bool, resume: bool) -> None:
    if path.exists() and not overwrite:
        raise ContractError(f"Published output already exists: {path}")
    work = path.with_name(path.name + ".work")
    if overwrite and path.exists():
        shutil.rmtree(path)
    if overwrite and work.exists() and not resume:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ContractError("CUDA was requested but torch.cuda.is_available() is false")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure(seed: int, threads: int) -> None:
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(threads, 2)))
    except RuntimeError:
        pass


def verify_closure(paths: AddendumPaths) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = {
        "closure_report.json": paths.closure_output / "closure_report.json",
        "closure_metrics.csv": paths.closure_output / "closure_metrics.csv",
        "closure_runs.csv": paths.closure_output / "closure_runs.csv",
        "missingness_and_retention_audit.csv": paths.closure_output / "missingness_and_retention_audit.csv",
        "recursive_rollout_metrics.csv": paths.closure_output / "recursive_rollout_metrics.csv",
    }
    for name, path in required.items():
        if not path.is_file():
            raise ContractError(f"Missing completed closure file: {name} at {path}")
    report = json.loads(required["closure_report.json"].read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise ContractError(f"Closure report status is not PASS: {report.get('status')}")
    closure_version = str(report.get("script_version", ""))
    if not closure_version.startswith("2026-07-28-peat-sim-final-observational-closure-v1"):
        raise ContractError(f"Unexpected closure script version: {closure_version}")
    if report.get("protocol", {}).get("2024_2025_use") != "forbidden for fitting, selection, calibration and reported closure evaluation":
        raise ContractError("Closure does not preserve the frozen 2024-2025 exclusion contract")
    analysis_files = report.get("analysis_files", {})
    for name in ("closure_metrics.csv", "closure_runs.csv", "missingness_and_retention_audit.csv", "recursive_rollout_metrics.csv"):
        expected = analysis_files.get(name, {}).get("sha256")
        actual = sha256(required[name])
        if expected != actual:
            raise ContractError(f"Closure hash mismatch for {name}: expected={expected} actual={actual}")
    if not paths.closure_cache.is_dir():
        raise ContractError(f"Closure cache directory is missing: {paths.closure_cache}")
    metrics = pd.read_csv(required["closure_metrics.csv"])
    runs = pd.read_csv(required["closure_runs.csv"])
    missingness = pd.read_csv(required["missingness_and_retention_audit.csv"])
    original_rollout = pd.read_csv(required["recursive_rollout_metrics.csv"])
    return report, metrics, runs, missingness, original_rollout


def get_selected_map(report: dict[str, Any], role: str, states: list[str]) -> dict[str, str]:
    selected = report.get("selected_models", {})
    out: dict[str, str] = {}
    for target in states:
        key = f"{role}::{target}"
        if key not in selected:
            raise ContractError(f"Closure report lacks selected model {key}")
        out[target] = str(selected[key])
    return out


def portable_linear_from_bundle(bundle: Any) -> PortableLinear:
    estimator = bundle.estimator
    coef = np.asarray(estimator.coef_, dtype=float).reshape(-1)
    return PortableLinear(
        name=str(bundle.name),
        feature_set=str(bundle.feature_set),
        mean=np.asarray(bundle.scaler.mean_, dtype=float),
        scale=np.asarray(bundle.scaler.scale_, dtype=float),
        coef=coef,
        intercept=float(np.asarray(estimator.intercept_).reshape(-1)[0]),
        alpha=None if bundle.alpha is None else float(bundle.alpha),
    )


def save_portable_linears(path: Path, bundles: dict[str, PortableLinear], states: list[str]) -> None:
    arrays: dict[str, Any] = {"states": np.asarray(states, dtype="U64")}
    metadata: dict[str, Any] = {}
    for target in states:
        bundle = bundles[target]
        prefix = target
        arrays[f"{prefix}__mean"] = bundle.mean
        arrays[f"{prefix}__scale"] = bundle.scale
        arrays[f"{prefix}__coef"] = bundle.coef
        arrays[f"{prefix}__intercept"] = np.asarray([bundle.intercept], dtype=float)
        metadata[target] = {
            "name": bundle.name,
            "feature_set": bundle.feature_set,
            "alpha": bundle.alpha,
        }
    arrays["metadata_json"] = np.asarray([json.dumps(metadata, sort_keys=True)], dtype="U65535")
    atomic_npz(path, **arrays)


def temporal_arrays(closure: Any, frame: pd.DataFrame, fold_def: dict[str, Any], base: list[str], full: list[str], states: list[str]) -> dict[str, np.ndarray]:
    idx = closure.temporal_indices(frame, fold_def)
    return closure.feature_arrays(frame, idx, base, full, states)


def fold_metric_value(
    metrics: pd.DataFrame,
    fold: int,
    split: str,
    model: str,
    target: str,
    metric: str,
) -> float:
    selected = metrics.loc[
        metrics["phase"].eq("temporal")
        & metrics["fold"].eq(fold)
        & metrics["split"].eq(split)
        & metrics["weighting"].eq("row")
        & metrics["model"].eq(model)
        & metrics["target"].eq(target)
        & metrics["metric"].eq(metric),
        "value",
    ]
    if len(selected) != 1:
        raise ContractError(
            f"Expected one metric row for fold={fold} split={split} model={model} "
            f"target={target} metric={metric}; found {len(selected)}"
        )
    return float(selected.iloc[0])


def nested_temporal_summary(
    closure_metrics: pd.DataFrame,
    closure_runs: pd.DataFrame,
    states: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fold_def in TEMPORAL_FOLDS:
        fold = int(fold_def["fold"])
        for target_index, target in enumerate(states):
            # Linear and MLP candidates have ensemble metrics in closure_metrics.
            for family, candidates in (("linear", LINEAR_CANDIDATES), ("mlp", MLP_VARIANTS)):
                candidates_table = []
                for candidate in candidates:
                    validation = fold_metric_value(closure_metrics, fold, "validation", candidate, target, "nrmse")
                    evaluation = fold_metric_value(closure_metrics, fold, "evaluation", candidate, target, "nrmse")
                    candidates_table.append((validation, candidate, evaluation))
                validation, candidate, evaluation = min(candidates_table, key=lambda x: (x[0], x[1]))
                rows.append({
                    "fold": fold,
                    "validation_year": int(fold_def["validation_year"]),
                    "evaluation_year": int(fold_def["evaluation_year"]),
                    "family": family,
                    "selection_metric": "validation_nrmse",
                    "target": target,
                    "selected_candidate": candidate,
                    "validation_value": validation,
                    "evaluation_value": evaluation,
                    "selection_scope": "fold_local_fully_nested",
                    "seed_treatment": "three-seed ensemble" if family == "mlp" else "closed form",
                })

            # GP candidate selection uses the preregistered one-seed screening unit
            # for this fold/target. This is candidate-nested, while the residual
            # baseline family remains the globally locked closure baseline.
            screen_seed = 20260728 + 100_000 * fold + 10_000 * target_index
            gp = closure_runs.loc[
                closure_runs["phase"].eq("temporal")
                & closure_runs["family"].eq("gp")
                & closure_runs["target"].eq(target)
                & closure_runs["seed"].eq(float(screen_seed))
                & closure_runs["inducing_points"].eq(512.0)
            ].copy()
            if gp["candidate"].nunique() != 4:
                raise ContractError(
                    f"Expected four GP screen candidates for fold={fold} target={target}; "
                    f"found {gp['candidate'].nunique()}"
                )
            mean_row = gp.sort_values(["validation_nrmse", "candidate"]).iloc[0]
            prob_row = gp.sort_values(["validation_nll", "candidate"]).iloc[0]
            rows.append({
                "fold": fold,
                "validation_year": int(fold_def["validation_year"]),
                "evaluation_year": int(fold_def["evaluation_year"]),
                "family": "gp_mean",
                "selection_metric": "validation_nrmse",
                "target": target,
                "selected_candidate": str(mean_row["candidate"]),
                "validation_value": float(mean_row["validation_nrmse"]),
                "evaluation_value": float(mean_row["evaluation_nrmse"]),
                "selection_scope": "fold_local_candidate_nested_global_residual_baseline_fixed",
                "seed_treatment": "one preregistered screening seed",
            })
            rows.append({
                "fold": fold,
                "validation_year": int(fold_def["validation_year"]),
                "evaluation_year": int(fold_def["evaluation_year"]),
                "family": "gp_prob",
                "selection_metric": "validation_nll",
                "target": target,
                "selected_candidate": str(prob_row["candidate"]),
                "validation_value": float(prob_row["validation_nll"]),
                "evaluation_value": float(prob_row["evaluation_nll"]),
                "selection_scope": "fold_local_candidate_nested_global_residual_baseline_fixed",
                "seed_treatment": "one preregistered screening seed",
            })
    out = pd.DataFrame(rows)
    macro_rows = []
    for (fold, family), group in out.loc[out["family"].isin(["linear", "mlp", "gp_mean"])].groupby(["fold", "family"]):
        macro_rows.append({
            "fold": int(fold),
            "validation_year": int(group["validation_year"].iloc[0]),
            "evaluation_year": int(group["evaluation_year"].iloc[0]),
            "family": family,
            "selection_metric": "macro_nrmse",
            "target": "__macro__",
            "selected_candidate": "target_specific_fold_local",
            "validation_value": float(group["validation_value"].mean()),
            "evaluation_value": float(group["evaluation_value"].mean()),
            "selection_scope": str(group["selection_scope"].iloc[0]),
            "seed_treatment": str(group["seed_treatment"].iloc[0]),
        })
    return pd.concat([out, pd.DataFrame(macro_rows)], ignore_index=True)


def fit_ridge_boundary(
    closure: Any,
    frame: pd.DataFrame,
    base: list[str],
    full: list[str],
    states: list[str],
    closure_runs: pd.DataFrame,
    selected_linear: dict[str, str],
    alphas: list[float],
    material_threshold: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold_def in TEMPORAL_FOLDS:
        fold = int(fold_def["fold"])
        arrays = temporal_arrays(closure, frame, fold_def, base, full, states)
        for target_index, target in enumerate(states):
            scale_y = float(arrays["y_train"][:, target_index].std())
            for feature_set, Xtr, Xv, Xe in (
                ("base13", arrays["Xb_train"], arrays["Xb_validation"], arrays["Xb_evaluation"]),
                ("history", arrays["Xh_train"], arrays["Xh_validation"], arrays["Xh_evaluation"]),
            ):
                scaler = StandardScaler().fit(Xtr)
                Xtr_s = scaler.transform(Xtr)
                Xv_s = scaler.transform(Xv)
                Xe_s = scaler.transform(Xe)
                ytr = arrays["y_train"][:, target_index]
                yv = arrays["y_validation"][:, target_index]
                ye = arrays["y_evaluation"][:, target_index]
                fold_rows: list[dict[str, Any]] = []
                for alpha in sorted(set(float(a) for a in alphas)):
                    model = Ridge(alpha=alpha).fit(Xtr_s, ytr)
                    validation = float(np.sqrt(np.mean((model.predict(Xv_s) - yv) ** 2)) / scale_y)
                    evaluation = float(np.sqrt(np.mean((model.predict(Xe_s) - ye) ** 2)) / scale_y)
                    fold_rows.append({
                        "fold": fold,
                        "target": target,
                        "candidate": f"ridge_{feature_set}",
                        "feature_set": feature_set,
                        "alpha": alpha,
                        "validation_nrmse": validation,
                        "evaluation_nrmse": evaluation,
                        "is_original_grid": alpha in ORIGINAL_RIDGE_ALPHAS,
                        "selected_within_fold": False,
                        "selected_extended_global_family": False,
                    })
                winner = min(fold_rows, key=lambda row: (row["validation_nrmse"], row["alpha"]))
                winner["selected_within_fold"] = True
                rows.extend(fold_rows)
    table = pd.DataFrame(rows)
    summary_targets: dict[str, Any] = {}
    selected_within = table.loc[table["selected_within_fold"]].copy()
    for target in states:
        target_selected = selected_within.loc[selected_within["target"].eq(target)]
        family_scores = (
            target_selected.groupby("candidate", as_index=False)["validation_nrmse"]
            .median()
            .sort_values(["validation_nrmse", "candidate"])
        )
        best_family = str(family_scores.iloc[0]["candidate"])
        best_rows = target_selected.loc[target_selected["candidate"].eq(best_family)].sort_values("fold")
        old_name = selected_linear[target]
        old_runs = closure_runs.loc[
            closure_runs["phase"].eq("temporal")
            & closure_runs["family"].eq("linear")
            & closure_runs["target"].eq(target)
            & closure_runs["candidate"].eq(old_name)
        ]
        if old_runs.empty:
            raise ContractError(f"No original selected linear runs for {target}")
        old_score = float(old_runs["validation_nrmse"].median())
        new_score = float(best_rows["validation_nrmse"].median())
        improvement = 1.0 - new_score / old_score
        materially_better = bool(improvement >= material_threshold)
        summary_targets[target] = {
            "original_candidate": old_name,
            "original_median_validation_nrmse": old_score,
            "extended_best_candidate": best_family,
            "extended_fold_alphas": {
                str(int(row.fold)): float(row.alpha) for row in best_rows.itertuples(index=False)
            },
            "extended_median_validation_nrmse": new_score,
            "relative_improvement": improvement,
            "materially_better": materially_better,
        }
        table.loc[
            table["target"].eq(target) & table["candidate"].eq(best_family),
            "selected_extended_global_family",
        ] = True
    return table, {
        "targets": summary_targets,
        "material_threshold": material_threshold,
        "any_material_change": any(v["materially_better"] for v in summary_targets.values()),
    }

def fit_original_linear_bundles(
    closure: Any,
    frame: pd.DataFrame,
    fold_def: dict[str, Any],
    base: list[str],
    full: list[str],
    states: list[str],
    selected_linear: dict[str, str],
) -> dict[str, PortableLinear]:
    arrays = temporal_arrays(closure, frame, fold_def, base, full, states)
    out: dict[str, PortableLinear] = {}
    for index, target in enumerate(states):
        bundle = closure.fit_linear_by_name(
            selected_linear[target],
            arrays["Xb_train"], arrays["Xh_train"], arrays["y_train"],
            arrays["Xb_validation"], arrays["Xh_validation"], arrays["y_validation"],
            index, list(ORIGINAL_RIDGE_ALPHAS),
        )
        out[target] = portable_linear_from_bundle(bundle)
    return out


def build_source_cube(
    core_paths: Any,
    frame: pd.DataFrame,
    base: list[str],
    states: list[str],
    forcing: list[str],
) -> SourceCube:
    cells = np.array(sorted(frame["cell_id"].astype(str).unique()), dtype=str)
    if len(cells) != EXPECTED_CELLS:
        raise ContractError(f"Expected {EXPECTED_CELLS} cells, found {len(cells)}")
    cell_to_index = {cell: i for i, cell in enumerate(cells)}
    state_cols = [f"{name}_t" for name in states]
    forcing_cols = [f"{name}_t" for name in forcing]
    source = pd.read_parquet(core_paths.transitions_all, columns=["cell_id", "date_t", *state_cols, *forcing_cols])
    source["cell_id"] = source["cell_id"].astype(str)
    source["date_t"] = pd.to_datetime(source["date_t"])
    dates = sorted(pd.Timestamp(value) for value in source["date_t"].unique())
    date_to_index = {date: i for i, date in enumerate(dates)}
    state = np.full((len(dates), len(cells), len(states)), np.nan, dtype=np.float64)
    force = np.full((len(dates), len(cells), len(forcing)), np.nan, dtype=np.float64)
    for row in source.itertuples(index=False):
        di = date_to_index[pd.Timestamp(row.date_t)]
        ci = cell_to_index[str(row.cell_id)]
        state[di, ci] = [float(getattr(row, col)) for col in state_cols]
        force[di, ci] = [float(getattr(row, col)) for col in forcing_cols]
    dynamic = set(state_cols)
    forcing_base = set(forcing_cols)
    static_names = [name for name in base if name not in dynamic and name not in forcing_base]
    static_frame = (
        frame[["cell_id", *static_names]]
        .assign(cell_id=lambda x: x["cell_id"].astype(str))
        .drop_duplicates("cell_id")
        .set_index("cell_id")
        .reindex(cells)
    )
    static = static_frame[static_names].to_numpy(float)
    if not np.isfinite(static).all():
        raise ContractError("Static feature cube contains non-finite values")
    return SourceCube(
        cells=cells,
        dates=dates,
        date_to_index=date_to_index,
        state=state,
        forcing=force,
        static=static,
        static_names=static_names,
        state_names=states,
        forcing_names=forcing,
        cell_to_index=cell_to_index,
    )


def date_index(cube: SourceCube, date: pd.Timestamp) -> int:
    date = pd.Timestamp(date)
    if date not in cube.date_to_index:
        raise ContractError(f"Source cube does not contain {date.date()}")
    return cube.date_to_index[date]


def finite_scenario_cells(cube: SourceCube, start: pd.Timestamp, horizon: int) -> np.ndarray:
    mask = np.ones(len(cube.cells), dtype=bool)
    # Require exactly the observed state months that the recursive lag window
    # will read.  State dates after the origin are model-generated, whereas
    # current state at the origin and non-positive lag offsets are observed.
    required_state_offsets = {0}
    required_forcing_offsets: set[int] = set()
    for step in range(horizon):
        required_forcing_offsets.add(step)
        for lag in LAGS:
            state_offset = step - lag
            if state_offset <= 0:
                required_state_offsets.add(state_offset)
            required_forcing_offsets.add(state_offset)
    for offset in sorted(required_state_offsets):
        mask &= np.isfinite(
            cube.state[date_index(cube, start + pd.DateOffset(months=offset))]
        ).all(axis=1)
    for offset in sorted(required_forcing_offsets):
        mask &= np.isfinite(
            cube.forcing[date_index(cube, start + pd.DateOffset(months=offset))]
        ).all(axis=1)
    target_date = start + pd.DateOffset(months=horizon)
    mask &= np.isfinite(cube.state[date_index(cube, target_date)]).all(axis=1)
    mask &= np.isfinite(cube.static).all(axis=1)
    return np.flatnonzero(mask)


def build_features(
    cube: SourceCube,
    indices: np.ndarray,
    date_t: pd.Timestamp,
    state_history: dict[pd.Timestamp, np.ndarray],
    base: list[str],
    full: list[str],
    states: list[str],
    forcing: list[str],
    particles: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(indices)
    values: dict[str, np.ndarray] = {}
    current = state_history[pd.Timestamp(date_t)]
    if current.ndim == 2:
        current = np.broadcast_to(current, (particles, n, len(states)))
    for j, target in enumerate(states):
        values[f"{target}_t"] = current[:, :, j]
    current_forcing = cube.forcing[date_index(cube, date_t), indices]
    for j, name in enumerate(forcing):
        values[f"{name}_t"] = np.broadcast_to(current_forcing[:, j], (particles, n))
    for j, name in enumerate(cube.static_names):
        values[name] = np.broadcast_to(cube.static[indices, j], (particles, n))
    target_month = int((pd.Timestamp(date_t) + pd.DateOffset(months=1)).month)
    values["target_month_sin"] = np.full((particles, n), np.sin(2.0 * np.pi * target_month / 12.0))
    values["target_month_cos"] = np.full((particles, n), np.cos(2.0 * np.pi * target_month / 12.0))
    for lag in LAGS:
        lag_date = pd.Timestamp(date_t) - pd.DateOffset(months=lag)
        if lag_date in state_history:
            lag_state = state_history[lag_date]
            if lag_state.ndim == 2:
                lag_state = np.broadcast_to(lag_state, (particles, n, len(states)))
        else:
            observed = cube.state[date_index(cube, lag_date), indices]
            lag_state = np.broadcast_to(observed, (particles, n, len(states)))
        for j, target in enumerate(states):
            values[f"{target}_t_lag{lag}"] = lag_state[:, :, j]
        lag_forcing = cube.forcing[date_index(cube, lag_date), indices]
        for j, name in enumerate(forcing):
            values[f"{name}_t_lag{lag}"] = np.broadcast_to(lag_forcing[:, j], (particles, n))
    for radar in RADAR_NAMES:
        for suffix in ("_t", *[f"_t_lag{lag}" for lag in LAGS]):
            raw = f"{radar}{suffix}"
            values[raw.replace("_linear", "_log10")] = np.log10(np.maximum(values[raw], 1e-8))
    Xh = np.column_stack([values[name].reshape(-1) for name in full])
    Xb = np.column_stack([values[name].reshape(-1) for name in base])
    if not np.isfinite(Xb).all() or not np.isfinite(Xh).all():
        raise ContractError(f"Non-finite recursive feature at {pd.Timestamp(date_t).date()}")
    return Xb, Xh


def mlp_cache_paths(
    closure: Any,
    cache_root: Path,
    fold: int,
    target_index: int,
    target: str,
    variant: str,
    seeds: int = 3,
) -> list[Path]:
    spec = closure.mlp_variant_spec(variant)
    paths: list[Path] = []
    for seed_index in range(seeds):
        base_seed = 20260728 + 1009 * seed_index + 100_000 * fold
        if spec["shared"]:
            seed = base_seed
            cache_target = "shared"
        else:
            seed = base_seed + 10_000 * target_index
            cache_target = target
        path = cache_root / closure.model_cache_name("temporal", fold, variant, cache_target, seed)
        if not path.is_file():
            raise ContractError(f"Missing temporal MLP cache: {path}")
        paths.append(path)
    return paths


def gp_cache_paths(
    closure: Any,
    cache_root: Path,
    fold: int,
    target_index: int,
    target: str,
    candidate: str,
    seeds: int = 3,
) -> list[Path]:
    paths: list[Path] = []
    for seed_index in range(seeds):
        seed = 20260728 + 31_337 * seed_index + 100_000 * fold + 10_000 * target_index
        path = cache_root / closure.gp_cache_name("temporal", fold, target, candidate, 512, seed)
        if not path.is_file():
            raise ContractError(f"Missing temporal GP cache: {path}")
        paths.append(path)
    return paths



class InferenceCache:
    """Keep frozen neural/GP modules in memory for one temporal fold."""

    def __init__(self, closure: Any, device: torch.device, prediction_batch_size: int) -> None:
        self.closure = closure
        self.device = device
        self.prediction_batch_size = prediction_batch_size
        self.payloads: dict[Path, dict[str, Any]] = {}
        self.mlp_models: dict[Path, tuple[dict[str, Any], Any]] = {}
        self.gp_models: dict[tuple[Path, str], tuple[dict[str, Any], Any, Any]] = {}

    def payload(self, path: Path) -> dict[str, Any]:
        if path not in self.payloads:
            loaded = self.closure.load_torch_cache(path)
            if loaded is None:
                raise ContractError(f"Could not load model cache: {path}")
            self.payloads[path] = loaded
        return self.payloads[path]

    def predict_mlp(self, path: Path, X: np.ndarray, target_index: int | None) -> np.ndarray:
        if path not in self.mlp_models:
            payload = self.payload(path)
            spec = self.closure.mlp_variant_spec(payload["variant"])
            if payload["kind"] == "scalar_mlp":
                model = self.closure.ScalarMLP(
                    payload["input_dim"], spec["hidden"], spec["dropout"]
                ).to(self.device)
            else:
                model = self.closure.SharedMLP(
                    payload["input_dim"], spec["hidden"], payload["output_dim"], spec["dropout"]
                ).to(self.device)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            self.mlp_models[path] = (payload, model)
        payload, model = self.mlp_models[path]
        Xs = ((np.asarray(X, dtype=float) - payload["x_mean"]) / payload["x_scale"]).astype(np.float32)
        outputs = []
        with torch.no_grad():
            for start in range(0, len(Xs), self.prediction_batch_size):
                outputs.append(model(torch.from_numpy(Xs[start:start + self.prediction_batch_size]).to(self.device)).cpu().numpy())
        raw = np.concatenate(outputs, axis=0).astype(float)
        prediction = raw * payload["y_std"] + payload["y_mean"]
        if payload["kind"] == "shared_mlp" and target_index is not None:
            prediction = prediction[:, target_index]
        return np.asarray(prediction, dtype=float).reshape(-1)

    def predict_gp(
        self,
        path: Path,
        X_history: np.ndarray,
        baseline: np.ndarray,
        checkpoint: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (path, checkpoint)
        if key not in self.gp_models:
            payload = self.payload(path)
            inducing = torch.from_numpy(np.asarray(payload["inducing"], dtype=np.float32)).to(self.device)
            model = self.closure.ClosureSVGP(
                inducing,
                int(payload["input_dim"]),
                str(payload["kernel"]),
                tuple(payload["calendar_indices"]),
            ).to(self.device)
            likelihood = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
            model.load_state_dict(payload[f"{checkpoint}_state"])
            likelihood.load_state_dict(payload[f"{checkpoint}_likelihood_state"])
            model.eval(); likelihood.eval()
            self.gp_models[key] = (payload, model, likelihood)
        payload, model, likelihood = self.gp_models[key]
        Xs = ((np.asarray(X_history, dtype=float) - payload["x_mean"]) / payload["x_scale"]).astype(np.float32)
        mean_s, variance_s = self.closure.gp_predict(
            model, likelihood, Xs, self.prediction_batch_size, self.device
        )
        if payload["formulation"] == "direct":
            baseline = np.zeros_like(mean_s)
        mean = np.asarray(baseline, dtype=float).reshape(-1) + mean_s * payload["target_std"] + payload["target_mean"]
        variance = variance_s * payload["target_std"] ** 2
        return mean, np.maximum(variance, 1e-12)

def predict_mlp_ensemble(
    inference: InferenceCache,
    cache_paths: list[Path],
    X: np.ndarray,
    target_index: int,
) -> np.ndarray:
    predictions = [inference.predict_mlp(path, X, target_index) for path in cache_paths]
    return np.mean(predictions, axis=0)

def predict_gp_ensemble(
    inference: InferenceCache,
    cache_paths: list[Path],
    X_history: np.ndarray,
    baseline: np.ndarray,
    checkpoint: str,
) -> tuple[np.ndarray, np.ndarray]:
    means: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    for path in cache_paths:
        mean, variance = inference.predict_gp(path, X_history, baseline, checkpoint)
        means.append(np.asarray(mean, dtype=float).reshape(-1))
        variances.append(np.asarray(variance, dtype=float).reshape(-1))
    return inference.closure.combine_probabilistic(means, variances)

def scenario_cache_path(
    cache_root: Path,
    split: str,
    fold: int,
    start: pd.Timestamp,
    horizon: int,
    particles: int,
    signature: str,
) -> Path:
    return cache_root / (
        f"rolling_{split}_f{fold}__start{start:%Y%m}__h{horizon}__p{particles}__{signature[:10]}.npz"
    )


def run_rollout_scenario(
    *,
    closure: Any,
    cube: SourceCube,
    fold: int,
    split: str,
    start: pd.Timestamp,
    horizon: int,
    base: list[str],
    full: list[str],
    states: list[str],
    forcing: list[str],
    selected_linear_bundles: dict[str, PortableLinear],
    selected_mlp: dict[str, str],
    selected_gp_mean: dict[str, str],
    selected_gp_prob: dict[str, str],
    closure_cache: Path,
    addendum_cache: Path,
    particles: int,
    device: torch.device,
    prediction_batch_size: int,
    no_resume: bool,
    minimum_cells: int,
    cache_signature: str,
    inference: InferenceCache,
) -> dict[str, Any]:
    cache_path = scenario_cache_path(
        addendum_cache, split, fold, start, horizon, particles, cache_signature,
    )
    if cache_path.is_file() and not no_resume:
        loaded = np.load(cache_path, allow_pickle=False)
        return {key: loaded[key] for key in loaded.files}

    indices = finite_scenario_cells(cube, start, horizon)
    if len(indices) < minimum_cells:
        raise ContractError(
            f"Rolling scenario cohort too small: fold={fold} split={split} "
            f"start={start.date()} h={horizon} cells={len(indices)}"
        )
    n = len(indices)
    initial_history = {
        start + pd.DateOffset(months=offset): cube.state[date_index(cube, start + pd.DateOffset(months=offset)), indices].copy()
        for offset in range(-12, 1)
    }
    histories: dict[str, dict[pd.Timestamp, np.ndarray]] = {
        "persistence": {date: value.copy() for date, value in initial_history.items()},
        "linear": {date: value.copy() for date, value in initial_history.items()},
        "mlp_selected": {date: value.copy() for date, value in initial_history.items()},
        "mlp_fixed_2h": {date: value.copy() for date, value in initial_history.items()},
        "gp_mean": {date: value.copy() for date, value in initial_history.items()},
    }
    gp_prob_history: dict[pd.Timestamp, np.ndarray] = {
        date: np.broadcast_to(value, (particles, n, len(states))).copy()
        for date, value in initial_history.items()
    }
    rng = np.random.default_rng(20260729 + 100_000 * fold + 100 * horizon + int(start.month))

    mlp_cache_selected: dict[str, list[Path]] = {}
    mlp_cache_fixed: dict[str, list[Path]] = {}
    gp_mean_caches: dict[str, list[Path]] = {}
    gp_prob_caches: dict[str, list[Path]] = {}
    for j, target in enumerate(states):
        mlp_cache_selected[target] = mlp_cache_paths(
            closure, closure_cache, fold, j, target, selected_mlp[target]
        )
        mlp_cache_fixed[target] = mlp_cache_paths(
            closure, closure_cache, fold, j, target, "independent_history_2h"
        )
        gp_mean_caches[target] = gp_cache_paths(
            closure, closure_cache, fold, j, target, selected_gp_mean[target]
        )
        gp_prob_caches[target] = gp_cache_paths(
            closure, closure_cache, fold, j, target, selected_gp_prob[target]
        )

    for step in range(1, horizon + 1):
        date_t = start + pd.DateOffset(months=step - 1)
        progress(
            f"[ROLLING-STEP] fold={fold} split={split} start={start.date()} "
            f"h={horizon} step={step}/{horizon} date_t={date_t.date()} cells={n:,}"
        )
        next_date = date_t + pd.DateOffset(months=1)
        # Persistence is recursive identity.
        histories["persistence"][next_date] = histories["persistence"][date_t].copy()

        # Target-selected original linear baseline.
        Xb, Xh = build_features(cube, indices, date_t, histories["linear"], base, full, states, forcing, 1)
        linear_next = np.empty((n, len(states)), dtype=float)
        for j, target in enumerate(states):
            bundle = selected_linear_bundles[target]
            linear_next[:, j] = bundle.predict(Xb if bundle.feature_set == "base13" else Xh)
        histories["linear"][next_date] = linear_next

        # Validation-selected MLP map.
        Xb, Xh = build_features(cube, indices, date_t, histories["mlp_selected"], base, full, states, forcing, 1)
        mlp_next = np.empty((n, len(states)), dtype=float)
        for j, target in enumerate(states):
            variant = selected_mlp[target]
            feature_set = closure.mlp_variant_spec(variant)["feature_set"]
            mlp_next[:, j] = predict_mlp_ensemble(
                inference,
                mlp_cache_selected[target],
                Xb if feature_set == "base13" else Xh,
                j,
            )
        histories["mlp_selected"][next_date] = mlp_next

        # Fixed two-hidden-layer history MLP challenger.
        Xb, Xh = build_features(cube, indices, date_t, histories["mlp_fixed_2h"], base, full, states, forcing, 1)
        fixed_next = np.empty((n, len(states)), dtype=float)
        for j, target in enumerate(states):
            fixed_next[:, j] = predict_mlp_ensemble(
                inference, mlp_cache_fixed[target], Xh, j,
            )
        histories["mlp_fixed_2h"][next_date] = fixed_next

        # Three-seed mean-selected GP ensemble.
        Xb, Xh = build_features(cube, indices, date_t, histories["gp_mean"], base, full, states, forcing, 1)
        gp_next = np.empty((n, len(states)), dtype=float)
        for j, target in enumerate(states):
            baseline_bundle = selected_linear_bundles[target]
            baseline = baseline_bundle.predict(Xb if baseline_bundle.feature_set == "base13" else Xh)
            mean, _ = predict_gp_ensemble(
                inference, gp_mean_caches[target], Xh, baseline, "mean",
            )
            gp_next[:, j] = mean
        histories["gp_mean"][next_date] = gp_next

        # Three-seed probabilistic GP with particle propagation.
        Xb_p, Xh_p = build_features(
            cube, indices, date_t, gp_prob_history, base, full, states, forcing, particles,
        )
        sampled_next = np.empty((particles, n, len(states)), dtype=float)
        for j, target in enumerate(states):
            baseline_bundle = selected_linear_bundles[target]
            baseline = baseline_bundle.predict(Xb_p if baseline_bundle.feature_set == "base13" else Xh_p)
            mean, variance = predict_gp_ensemble(
                inference, gp_prob_caches[target], Xh_p, baseline, "prob",
            )
            sampled_next[:, :, j] = rng.normal(mean, np.sqrt(np.maximum(variance, 1e-12))).reshape(particles, n)
        gp_prob_history[next_date] = sampled_next

    target_date = start + pd.DateOffset(months=horizon)
    actual = cube.state[date_index(cube, target_date), indices]
    gp_particles = gp_prob_history[target_date]
    gp_prob_mean = gp_particles.mean(axis=0)
    gp_prob_var = gp_particles.var(axis=0, ddof=1)
    arrays: dict[str, Any] = {
        "cell_indices": indices.astype(np.int32),
        "actual": actual,
        "persistence": histories["persistence"][target_date],
        "linear": histories["linear"][target_date],
        "mlp_selected": histories["mlp_selected"][target_date],
        "mlp_fixed_2h": histories["mlp_fixed_2h"][target_date],
        "gp_mean": histories["gp_mean"][target_date],
        "gp_prob_mean": gp_prob_mean,
        "gp_prob_var": np.maximum(gp_prob_var, 1e-12),
        "fold": np.asarray([fold], dtype=np.int16),
        "horizon": np.asarray([horizon], dtype=np.int16),
        "start_ordinal": np.asarray([pd.Timestamp(start).toordinal()], dtype=np.int32),
        "target_ordinal": np.asarray([pd.Timestamp(target_date).toordinal()], dtype=np.int32),
    }
    atomic_npz(cache_path, **arrays)
    return arrays


def deterministic_metric_rows(
    actual: np.ndarray,
    prediction: np.ndarray,
    scales: np.ndarray,
    states: list[str],
    *,
    fold: int,
    split: str,
    horizon: int,
    start: pd.Timestamp,
    target_date: pd.Timestamp,
    model: str,
    cells: int,
) -> list[dict[str, Any]]:
    error = prediction - actual
    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    bias = np.mean(error, axis=0)
    nrmse = rmse / scales
    rows = []
    for j, target in enumerate(states):
        for metric, value in (("rmse", rmse[j]), ("mae", mae[j]), ("bias", bias[j]), ("nrmse", nrmse[j])):
            rows.append({
                "fold": fold, "split": split, "horizon_months": horizon,
                "origin_date": str(start.date()), "target_date": str(target_date.date()),
                "target_month": int(target_date.month), "model": model,
                "target": target, "metric": metric, "value": float(value), "cells": cells,
            })
    for metric, value in (
        ("rmse", float(rmse.mean())),
        ("mae", float(mae.mean())),
        ("bias", float(bias.mean())),
        ("nrmse", float(nrmse.mean())),
    ):
        rows.append({
            "fold": fold, "split": split, "horizon_months": horizon,
            "origin_date": str(start.date()), "target_date": str(target_date.date()),
            "target_month": int(target_date.month), "model": model,
            "target": "__macro__", "metric": metric, "value": float(value), "cells": cells,
        })
    return rows


def probabilistic_metric_rows(
    actual: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    scales: np.ndarray,
    states: list[str],
    *,
    fold: int,
    split: str,
    horizon: int,
    start: pd.Timestamp,
    target_date: pd.Timestamp,
    model: str,
    cells: int,
) -> list[dict[str, Any]]:
    nll = closure_gaussian_nll(actual, mean, variance)
    crps = closure_gaussian_crps(actual, mean, variance)
    std = np.sqrt(np.maximum(variance, 1e-12))
    absolute = np.abs(actual - mean)
    rows = []
    z_values = {"coverage_50": 0.67448975, "coverage_80": 1.28155157, "coverage_95": 1.95996398}
    target_values: dict[str, list[float]] = {name: [] for name in ("gaussian_nll", "normalised_crps", *z_values)}
    for j, target in enumerate(states):
        values = {
            "gaussian_nll": float(nll[:, j].mean()),
            "crps": float(crps[:, j].mean()),
            "normalised_crps": float(crps[:, j].mean() / scales[j]),
            "mean_predictive_std": float(std[:, j].mean()),
            "uncertainty_error_spearman": safe_spearman(std[:, j], absolute[:, j]),
        }
        for name, z in z_values.items():
            values[name] = float((absolute[:, j] <= z * std[:, j]).mean())
        for name in target_values:
            target_values[name].append(values[name])
        for metric, value in values.items():
            rows.append({
                "fold": fold, "split": split, "horizon_months": horizon,
                "origin_date": str(start.date()), "target_date": str(target_date.date()),
                "target_month": int(target_date.month), "model": model,
                "target": target, "metric": metric, "value": float(value), "cells": cells,
            })
    macro = {
        "gaussian_nll": float(nll.mean()),
        "crps": float(crps.mean()),
        "normalised_crps": float(np.mean(crps.mean(axis=0) / scales)),
        "mean_predictive_std": float(np.mean(std.mean(axis=0) / scales)),
        "uncertainty_error_spearman": float(np.nanmean([
            safe_spearman(std[:, j], absolute[:, j]) for j in range(len(states))
        ])),
        **{name: float(np.mean(values)) for name, values in target_values.items() if name.startswith("coverage_")},
    }
    for metric, value in macro.items():
        rows.append({
            "fold": fold, "split": split, "horizon_months": horizon,
            "origin_date": str(start.date()), "target_date": str(target_date.date()),
            "target_month": int(target_date.month), "model": model,
            "target": "__macro__", "metric": metric, "value": float(value), "cells": cells,
        })
    return rows


def closure_gaussian_nll(y: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    variance = np.maximum(variance, 1e-12)
    return 0.5 * (np.log(2.0 * np.pi * variance) + (y - mean) ** 2 / variance)


def closure_gaussian_crps(y: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    std = np.sqrt(np.maximum(variance, 1e-12))
    z = (y - mean) / std
    return std * (
        z * (2.0 * ndtr(z) - 1.0)
        + 2.0 * np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
        - 1.0 / np.sqrt(np.pi)
    )


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < 2:
        return float("nan")
    xf, yf = x[finite], y[finite]
    if np.ptp(xf) == 0.0 or np.ptp(yf) == 0.0:
        return float("nan")
    value = spearmanr(xf, yf).statistic
    return float(value) if np.isfinite(value) else float("nan")


def rolling_origins(year: int, horizon: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    pairs = []
    for month in range(1, 13):
        target = pd.Timestamp(year=year, month=month, day=1)
        start = target - pd.DateOffset(months=horizon)
        pairs.append((start, target))
    return pairs


def run_rolling_evaluation(
    *,
    closure: Any,
    cube: SourceCube,
    frame: pd.DataFrame,
    base: list[str],
    full: list[str],
    states: list[str],
    forcing: list[str],
    selected_linear: dict[str, str],
    selected_mlp: dict[str, str],
    selected_gp_mean: dict[str, str],
    selected_gp_prob: dict[str, str],
    closure_cache: Path,
    addendum_cache: Path,
    particles: int,
    device: torch.device,
    prediction_batch_size: int,
    no_resume: bool,
    minimum_cells: int,
    variance_min: float,
    variance_max: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache_signature = hashlib.sha256(json.dumps({
        "version": SCRIPT_VERSION,
        "base": base,
        "full": full,
        "states": states,
        "forcing": forcing,
        "selected_linear": selected_linear,
        "selected_mlp": selected_mlp,
        "selected_gp_mean": selected_gp_mean,
        "selected_gp_prob": selected_gp_prob,
        "particles": particles,
    }, sort_keys=True).encode("utf-8")).hexdigest()
    scenario_results: dict[tuple[int, str, int, int], dict[str, Any]] = {}
    linear_by_fold: dict[int, dict[str, PortableLinear]] = {}
    scales_by_fold: dict[int, np.ndarray] = {}
    for fold_def in TEMPORAL_FOLDS:
        fold = int(fold_def["fold"])
        linear_by_fold[fold] = fit_original_linear_bundles(
            closure, frame, fold_def, base, full, states, selected_linear,
        )
        inference = InferenceCache(closure, device, prediction_batch_size)
        arrays = temporal_arrays(closure, frame, fold_def, base, full, states)
        scales_by_fold[fold] = arrays["y_train"].std(axis=0)
        for split, year in (("validation", int(fold_def["validation_year"])), ("evaluation", int(fold_def["evaluation_year"]))):
            for horizon in HORIZONS:
                for start, target in rolling_origins(year, horizon):
                    progress(
                        f"[ROLLING] fold={fold} split={split} h={horizon} "
                        f"start={start.date()} target={target.date()}"
                    )
                    result = run_rollout_scenario(
                        closure=closure,
                        cube=cube,
                        fold=fold,
                        split=split,
                        start=start,
                        horizon=horizon,
                        base=base,
                        full=full,
                        states=states,
                        forcing=forcing,
                        selected_linear_bundles=linear_by_fold[fold],
                        selected_mlp=selected_mlp,
                        selected_gp_mean=selected_gp_mean,
                        selected_gp_prob=selected_gp_prob,
                        closure_cache=closure_cache,
                        addendum_cache=addendum_cache,
                        particles=particles,
                        device=device,
                        prediction_batch_size=prediction_batch_size,
                        no_resume=no_resume,
                        minimum_cells=minimum_cells,
                        cache_signature=cache_signature,
                        inference=inference,
                    )
                    scenario_results[(fold, split, horizon, int(target.month))] = result

    # Validation-only multiplicative variance calibration, separately by fold,
    # target and horizon. c = mean((y-mu)^2 / variance) is the NLL-optimal scale.
    calibration_rows: list[dict[str, Any]] = []
    calibration: dict[tuple[int, int, int], float] = {}
    for fold_def in TEMPORAL_FOLDS:
        fold = int(fold_def["fold"])
        for horizon in HORIZONS:
            for target_index, target in enumerate(states):
                ratios = []
                for month in range(1, 13):
                    result = scenario_results[(fold, "validation", horizon, month)]
                    y = np.asarray(result["actual"], dtype=float)[:, target_index]
                    mean = np.asarray(result["gp_prob_mean"], dtype=float)[:, target_index]
                    variance = np.asarray(result["gp_prob_var"], dtype=float)[:, target_index]
                    ratios.append((y - mean) ** 2 / np.maximum(variance, 1e-12))
                raw = float(np.mean(np.concatenate(ratios)))
                scale = float(np.clip(raw, variance_min, variance_max))
                calibration[(fold, horizon, target_index)] = scale
                calibration_rows.append({
                    "fold": fold,
                    "validation_year": int(fold_def["validation_year"]),
                    "evaluation_year": int(fold_def["evaluation_year"]),
                    "horizon_months": horizon,
                    "target": target,
                    "raw_variance_scale": raw,
                    "applied_variance_scale": scale,
                    "clipped": bool(scale != raw),
                    "fit_split": "validation_rolling_origins",
                    "evaluation_split": "following_year_rolling_origins",
                })

    metric_rows: list[dict[str, Any]] = []
    for fold_def in TEMPORAL_FOLDS:
        fold = int(fold_def["fold"])
        scales = scales_by_fold[fold]
        for split, year in (("validation", int(fold_def["validation_year"])), ("evaluation", int(fold_def["evaluation_year"]))):
            for horizon in HORIZONS:
                for start, target_date in rolling_origins(year, horizon):
                    result = scenario_results[(fold, split, horizon, int(target_date.month))]
                    actual = np.asarray(result["actual"], dtype=float)
                    cells = int(len(result["cell_indices"]))
                    for model_key, model_label in (
                        ("persistence", "persistence"),
                        ("linear", "linear_selected"),
                        ("mlp_selected", "mlp_selected"),
                        ("mlp_fixed_2h", "mlp_fixed_history_2h"),
                        ("gp_mean", "gp_mean_selected"),
                        ("gp_prob_mean", "gp_prob_mc_mean"),
                    ):
                        metric_rows.extend(deterministic_metric_rows(
                            actual,
                            np.asarray(result[model_key], dtype=float),
                            scales,
                            states,
                            fold=fold,
                            split=split,
                            horizon=horizon,
                            start=start,
                            target_date=target_date,
                            model=model_label,
                            cells=cells,
                        ))
                    raw_variance = np.asarray(result["gp_prob_var"], dtype=float)
                    raw_mean = np.asarray(result["gp_prob_mean"], dtype=float)
                    metric_rows.extend(probabilistic_metric_rows(
                        actual, raw_mean, raw_variance, scales, states,
                        fold=fold, split=split, horizon=horizon, start=start,
                        target_date=target_date, model="gp_prob_uncalibrated", cells=cells,
                    ))
                    calibrated = raw_variance.copy()
                    for target_index in range(len(states)):
                        calibrated[:, target_index] *= calibration[(fold, horizon, target_index)]
                    metric_rows.extend(probabilistic_metric_rows(
                        actual, raw_mean, calibrated, scales, states,
                        fold=fold, split=split, horizon=horizon, start=start,
                        target_date=target_date, model="gp_prob_calibrated", cells=cells,
                    ))
    return pd.DataFrame(metric_rows), pd.DataFrame(calibration_rows)


def representativeness_audit(
    cube: SourceCube,
    frame: pd.DataFrame,
    assignments: pd.DataFrame,
    start: pd.Timestamp,
    horizon: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    included_indices = finite_scenario_cells(cube, start, horizon)
    included = np.zeros(len(cube.cells), dtype=bool)
    included[included_indices] = True
    assignment_map = assignments.assign(cell_id=assignments["cell_id"].astype(str)).set_index("cell_id")["spatial_fold"]
    retention = (
        frame.loc[frame["date_t1"].dt.year.between(2019, 2023)]
        .assign(cell_id=lambda x: x["cell_id"].astype(str))
        .groupby("cell_id")["forensic_eligible"]
        .mean()
        .reindex(cube.cells)
        .to_numpy(float)
    )
    variables = {name: cube.static[:, i] for i, name in enumerate(cube.static_names)}
    variables["full_history_row_retention_2019_2023"] = retention
    variables["spatial_fold"] = assignment_map.reindex(cube.cells).to_numpy(float)
    rows: list[dict[str, Any]] = []
    for name, values in variables.items():
        values = np.asarray(values, dtype=float)
        if name == "spatial_fold":
            for fold in sorted(np.unique(values[np.isfinite(values)])):
                rows.append({
                    "variable": name,
                    "category": int(fold),
                    "included_value": float(np.mean(values[included] == fold)),
                    "excluded_value": float(np.mean(values[~included] == fold)),
                    "standardised_mean_difference": np.nan,
                    "ks_statistic": np.nan,
                    "included_cells": int(included.sum()),
                    "excluded_cells": int((~included).sum()),
                })
            continue
        a = values[included & np.isfinite(values)]
        b = values[(~included) & np.isfinite(values)]
        pooled = math.sqrt((float(np.var(a, ddof=1)) + float(np.var(b, ddof=1))) / 2.0) if len(a) > 1 and len(b) > 1 else 0.0
        smd = (float(np.mean(a)) - float(np.mean(b))) / pooled if pooled > 0 else 0.0
        ks = float(ks_2samp(a, b).statistic) if len(a) and len(b) else float("nan")
        rows.append({
            "variable": name,
            "category": np.nan,
            "included_value": float(np.mean(a)),
            "excluded_value": float(np.mean(b)),
            "standardised_mean_difference": smd,
            "ks_statistic": ks,
            "included_cells": int(included.sum()),
            "excluded_cells": int((~included).sum()),
        })
    return pd.DataFrame(rows), included_indices


def month_balanced_summary(rolling: pd.DataFrame) -> pd.DataFrame:
    evaluation = rolling.loc[rolling["split"].eq("evaluation")].copy()
    # Each target month has one row per fold/model/target/metric. Mean across
    # months first, then folds, so cloudy/sparse months do not gain row weight.
    return (
        evaluation.groupby(["fold", "horizon_months", "model", "target", "metric"], as_index=False)["value"]
        .mean()
        .groupby(["horizon_months", "model", "target", "metric"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": "month_balanced_value"})
    )


def decision_gates(
    closure_report: dict[str, Any],
    nested: pd.DataFrame,
    ridge_summary: dict[str, Any],
    rolling_summary: pd.DataFrame,
    representativeness: pd.DataFrame,
    args: argparse.Namespace,
) -> dict[str, Any]:
    spatial = closure_report.get("spatial_macro_nrmse", {})
    gp_spatial = float(spatial.get("gp_mean_selected", math.inf))
    mlp_spatial = float(spatial.get("mlp_selected", math.inf))
    linear_spatial = float(spatial.get("linear_selected", math.inf))
    gates: dict[str, Any] = {}
    gates["closure_pass"] = closure_report.get("status") == "PASS"
    gates["gp_leads_spatial"] = gp_spatial < min(mlp_spatial, linear_spatial)
    selected_models = closure_report.get("selected_models", {})
    affected_residual_targets = []
    for target, info in ridge_summary["targets"].items():
        if not info["materially_better"]:
            continue
        mean_candidate = str(selected_models.get(f"gp_mean::{target}", ""))
        prob_candidate = str(selected_models.get(f"gp_prob::{target}", ""))
        if mean_candidate.startswith("linear_residual__") or prob_candidate.startswith("linear_residual__"):
            affected_residual_targets.append(target)
    gates["material_ridge_changes_affecting_residual_gp"] = affected_residual_targets
    gates["ridge_baseline_material_change_absent"] = not affected_residual_targets

    nested_macro = nested.loc[nested["target"].eq("__macro__") & nested["family"].isin(["linear", "mlp", "gp_mean"])]
    nested_mean = nested_macro.groupby("family")["evaluation_value"].mean().to_dict()
    gates["gp_nested_within_five_percent_of_best"] = float(nested_mean.get("gp_mean", math.inf)) <= 1.05 * min(
        float(nested_mean.get("mlp", math.inf)), float(nested_mean.get("linear", math.inf))
    )

    approved_horizons: list[int] = []
    horizon_details: dict[str, Any] = {}
    for horizon in HORIZONS:
        gp_macro_rows = rolling_summary.loc[
            rolling_summary["horizon_months"].eq(horizon)
            & rolling_summary["model"].eq("gp_mean_selected")
            & rolling_summary["target"].eq("__macro__")
            & rolling_summary["metric"].eq("nrmse")
        ]
        if gp_macro_rows.empty:
            horizon_details[str(horizon)] = {"approved": False, "reason": "missing GP macro NRMSE"}
            continue
        macro = float(gp_macro_rows["month_balanced_value"].iloc[0])
        target_rows = rolling_summary.loc[
            rolling_summary["horizon_months"].eq(horizon)
            & rolling_summary["model"].eq("gp_mean_selected")
            & rolling_summary["target"].ne("__macro__")
            & rolling_summary["metric"].eq("nrmse")
        ]
        worst_target = float(target_rows["month_balanced_value"].max())
        coverage_rows = rolling_summary.loc[
            rolling_summary["horizon_months"].eq(horizon)
            & rolling_summary["model"].eq("gp_prob_calibrated")
            & rolling_summary["target"].eq("__macro__")
            & rolling_summary["metric"].eq("coverage_95")
        ]
        coverage = float(coverage_rows["month_balanced_value"].iloc[0]) if not coverage_rows.empty else float("nan")
        approved = bool(
            macro < 1.0
            and worst_target <= args.maximum_approved_target_nrmse
            and np.isfinite(coverage)
            and coverage >= args.minimum_approved_coverage95
        )
        if approved:
            approved_horizons.append(horizon)
        horizon_details[str(horizon)] = {
            "approved": approved,
            "gp_macro_nrmse": macro,
            "worst_target_nrmse": worst_target,
            "calibrated_coverage95": coverage,
        }
    gates["approved_horizons"] = approved_horizons
    gates["horizon_details"] = horizon_details
    gates["one_month_approved"] = 1 in approved_horizons
    numeric_rep = representativeness.loc[representativeness["category"].isna()]
    gates["maximum_absolute_rollout_cohort_smd"] = float(numeric_rep["standardised_mean_difference"].abs().max())
    gates["representativeness_disclosed"] = True
    gates["all_required_for_freeze"] = bool(
        gates["closure_pass"]
        and gates["gp_leads_spatial"]
        and gates["ridge_baseline_material_change_absent"]
        and gates["gp_nested_within_five_percent_of_best"]
        and gates["one_month_approved"]
    )
    return gates


def copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + f".tmp-{os.getpid()}")
    shutil.copy2(source, temp)
    os.replace(temp, destination)


def freeze_models(
    *,
    paths: AddendumPaths,
    closure: Any,
    closure_script: Path,
    core_script: Path,
    runtime_source: Path,
    closure_report: dict[str, Any],
    addendum_report: dict[str, Any],
    base: list[str],
    full: list[str],
    states: list[str],
    forcing: list[str],
    selected_linear: dict[str, str],
    selected_gp_mean: dict[str, str],
    selected_gp_prob: dict[str, str],
    fold2_linears: dict[str, PortableLinear],
    calibration: pd.DataFrame,
    addendum_files: list[Path],
    force: bool,
    overwrite: bool,
) -> Path:
    gates = addendum_report["decision_gates"]
    if not gates["all_required_for_freeze"] and not force:
        raise ContractError(
            "Freeze decision gates did not pass. Addendum outputs were published, but no model was frozen. "
            "Review addendum_report.json or use --force-freeze only for an explicitly unreviewed package."
        )
    if paths.freeze_output.exists():
        if not overwrite:
            raise ContractError(f"Freeze output already exists: {paths.freeze_output}")
        shutil.rmtree(paths.freeze_output)
    if paths.freeze_work.exists():
        shutil.rmtree(paths.freeze_work)
    paths.freeze_work.mkdir(parents=True)

    implementation = paths.freeze_work / "implementation"
    models = paths.freeze_work / "models"
    calibration_dir = paths.freeze_work / "calibration"
    analysis_dir = paths.freeze_work / "analysis"
    implementation.mkdir(parents=True)
    models.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    analysis_dir.mkdir(parents=True)

    copy_atomic(closure_script, implementation / "closure_implementation.py")
    copy_atomic(core_script, implementation / "forensic_core_implementation.py")
    copy_atomic(runtime_source, paths.freeze_work / "frozen_gp_world_model_runtime_v1.py")

    # Exact tested residual baselines for temporal fold 2.
    save_portable_linears(paths.freeze_work / "linear_residual_baselines.npz", fold2_linears, states)

    role_files: dict[str, dict[str, list[str]]] = {"gp_mean": {}, "gp_prob": {}, "mlp_challenger": {}}
    for target_index, target in enumerate(states):
        for role, candidate in (("gp_mean", selected_gp_mean[target]), ("gp_prob", selected_gp_prob[target])):
            copied = []
            for source in gp_cache_paths(closure, paths.closure_cache, 2, target_index, target, candidate):
                destination = models / role / target / source.name
                copy_atomic(source, destination)
                copied.append(str(destination.relative_to(paths.freeze_work)))
            role_files[role][target] = copied
        copied_mlp = []
        for source in mlp_cache_paths(closure, paths.closure_cache, 2, target_index, target, "independent_history_2h"):
            destination = models / "mlp_challenger" / target / source.name
            copy_atomic(source, destination)
            copied_mlp.append(str(destination.relative_to(paths.freeze_work)))
        role_files["mlp_challenger"][target] = copied_mlp

    fold2_calibration = calibration.loc[calibration["fold"].eq(2)].copy()
    fold2_calibration.to_csv(calibration_dir / "fold2_horizon_variance_scales.csv", index=False)
    for source in addendum_files:
        copy_atomic(source, analysis_dir / source.name)

    feature_contract = {
        "version": SCRIPT_VERSION,
        "state_order": states,
        "target_columns": [f"{target}_t1" for target in states],
        "base13_feature_order": base,
        "history_feature_order": full,
        "forcing": forcing,
        "lags_months": list(LAGS),
        "radar_transform": "log10(max(linear_power, 1e-8)) for current and lagged radar features",
        "calendar_features": ["target_month_sin", "target_month_cos"],
        "training_contract": {
            "model_fold": 2,
            "training_targets_through": "2021-12-01",
            "validation_year": 2022,
            "held_out_evaluation_year": 2023,
            "2024_2025_used": False,
        },
        "usage_contract": {
            "observational_only": True,
            "no_action_effects": True,
            "approved_recursive_horizons_months": gates["approved_horizons"],
            "recorded_or_externally_supplied_future_forcing_required": True,
        },
    }
    atomic_text(paths.freeze_work / "feature_contract.json", json.dumps(feature_contract, indent=2))

    freeze_status = "FORCED_UNREVIEWED" if force and not gates["all_required_for_freeze"] else "FROZEN_OBSERVATIONAL_WORLD_MODEL"
    manifest = {
        "status": freeze_status,
        "freeze_version": SCRIPT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_closure": {
            "output": str(paths.closure_output),
            "report_sha256": sha256(paths.closure_output / "closure_report.json"),
            "script_version": closure_report.get("script_version"),
        },
        "source_addendum": {
            "output": str(paths.addendum_output),
            "report_sha256": sha256(paths.addendum_output / "addendum_report.json"),
        },
        "decision_gates": gates,
        "selected_models": {
            "linear_residual_baselines": selected_linear,
            "gp_mean": selected_gp_mean,
            "gp_probability": selected_gp_prob,
            "mlp_challenger": {target: "independent_history_2h" for target in states},
        },
        "model_files": role_files,
        "files": {},
        "prohibited_claims": [
            "causal restoration effect",
            "learned intervention effect",
            "safe annual open-loop planning",
            "use beyond approved horizons without a new validation protocol",
        ],
    }
    model_card = f"""# Frozen PeatSim observational world model\n\n**Status:** {freeze_status}\n\nThis package freezes the tested, GP-led observational dynamics model selected by the\ncompleted closure and bounded addendum. It is not an intervention-effect model and\ndoes not support causal restoration claims.\n\n## Tested model\n\n- Training targets through: **December 2021**\n- Validation: **2022**\n- Held-out temporal evaluation: **2023**\n- 2024--2025 used for fitting/selection/calibration: **No**\n- Mean model: target-specific three-seed sparse variational GP ensemble\n- Probability model: target-specific three-seed GP ensemble with validation-only\n  horizon variance calibration\n- MLP challenger: fixed independent history-aware 128x128 network, three seeds\n- Approved recursive horizons: **{', '.join(str(x) for x in gates['approved_horizons']) or 'none'} months**\n\n## Scientific restrictions\n\n1. Inputs must follow `feature_contract.json` exactly.\n2. Future rainfall and temperature must be recorded or externally supplied; they are\n   not action variables.\n3. No action effect is contained in this package. A future intervention simulator\n   must preserve the no-action identity with this observational model.\n4. Do not use unapproved horizons for policy optimisation. Receding-horizon use is\n   required.\n5. Fold-2 optical missingness and rollout-cohort representativeness are documented\n   in the copied addendum analysis.\n\n## Runtime\n\nUse `frozen_gp_world_model_runtime_v1.py` from this directory. It loads the exact\nmodel caches and exposes deterministic GP mean, calibrated GP probability and the\nMLP challenger.\n"""
    atomic_text(paths.freeze_work / "MODEL_CARD.md", model_card)

    # Hash every file except the manifest itself, then write the manifest last.
    for file in sorted(p for p in paths.freeze_work.rglob("*") if p.is_file() and p.name != "freeze_manifest.json"):
        manifest["files"][str(file.relative_to(paths.freeze_work))] = {
            "size_bytes": file.stat().st_size,
            "sha256": sha256(file),
        }
    atomic_text(paths.freeze_work / "freeze_manifest.json", json.dumps(manifest, indent=2))

    publish_temp = paths.freeze_output.with_name(paths.freeze_output.name + ".publish")
    if publish_temp.exists():
        shutil.rmtree(publish_temp)
    shutil.copytree(paths.freeze_work, publish_temp)
    publish_temp.replace(paths.freeze_output)
    return paths.freeze_output


def publish_addendum(paths: AddendumPaths, files: list[Path], overwrite: bool) -> None:
    if paths.addendum_output.exists():
        if not overwrite:
            raise ContractError(f"Addendum output already exists: {paths.addendum_output}")
        shutil.rmtree(paths.addendum_output)
    publish_temp = paths.addendum_output.with_name(paths.addendum_output.name + ".publish")
    if publish_temp.exists():
        shutil.rmtree(publish_temp)
    publish_temp.mkdir(parents=True)
    for source in files:
        shutil.copy2(source, publish_temp / source.name)
    publish_temp.replace(paths.addendum_output)


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    if gpytorch is None:
        raise ContractError("gpytorch is required in the PeatSim environment")
    root = args.project_root.expanduser().resolve()
    paths = AddendumPaths.make(
        root,
        args.closure_output_name,
        args.addendum_output_name,
        args.freeze_output_name,
    )
    closure_script = locate_file(
        root,
        args.closure_script,
        (
            "final_observational_world_model_closure_v1_fixed_v3_rollout_finite_resume.py",
            "final_observational_world_model_closure_v1_fixed_v2_resume.py",
            "final_observational_world_model_closure_v1.py",
        ),
        "final_observational_world_model_closure_v1*.py",
    )
    core_script = locate_file(
        root,
        args.core_script,
        (
            "run_forensic_world_model_respecification_fixed_v4_plot_duplicate_labels_resume.py",
            "run_forensic_world_model_respecification_fixed_v3_progress_resume.py",
        ),
        "run_forensic_world_model_respecification_fixed_v*.py",
    )
    runtime_source = args.runtime_source
    if runtime_source is None:
        runtime_source = Path(__file__).with_name("frozen_gp_world_model_runtime_v1.py")
    runtime_source = runtime_source.expanduser().resolve()
    if not runtime_source.is_file():
        raise ContractError(
            f"Frozen runtime source is missing: {runtime_source}. Place "
            "frozen_gp_world_model_runtime_v1.py beside this script or pass --runtime-source."
        )

    device = resolve_device(args.device)
    configure(20260729, args.threads)
    prepare_output(paths.addendum_output, args.overwrite_addendum, not args.no_resume)
    paths.addendum_cache.mkdir(parents=True, exist_ok=True)
    closure_report, closure_metrics, closure_runs, _, _ = verify_closure(paths)
    progress(
        f"[RUNTIME] version={SCRIPT_VERSION} device={device} closure={closure_script.name} "
        f"resume={'disabled' if args.no_resume else 'enabled'}"
    )

    closure = load_module(closure_script, "peat_sim_closure_runtime")
    core = load_module(core_script, "peat_sim_forensic_runtime")
    closure.__CORE__ = core
    core_paths = core.Paths.make(root, args.closure_output_name, args.stress_name)
    # Keep all regenerated audit side-products inside the addendum workspace;
    # the completed closure output and cache remain read-only evidence.
    scratch = paths.addendum_work / "core_audit_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    core_paths = core_paths.__class__(**{
        **core_paths.__dict__,
        "work": scratch,
        "output": paths.addendum_work,
    })
    build_args = SimpleNamespace(min_cell_retention=0.90)
    audit = closure.Audit()
    progress("[1/7] Rebuilding the audited history frame")
    frame, schema, dataset_report, base, full, states, forcing = core.build_history_frame(core_paths, audit, build_args)
    if frame.loc[frame["forensic_eligible"], "date_t1"].max() > CUTOFF:
        raise ContractError("A post-2023 row entered the addendum cohort")
    assignments = pd.read_csv(core_paths.spatial_assignments)

    selected_linear = get_selected_map(closure_report, "linear", states)
    selected_mlp = get_selected_map(closure_report, "mlp", states)
    selected_gp_mean = get_selected_map(closure_report, "gp_mean", states)
    selected_gp_prob = get_selected_map(closure_report, "gp_prob", states)

    progress("[2/7] Fold-local temporal selection summary from completed predictions")
    nested = nested_temporal_summary(closure_metrics, closure_runs, states)
    nested_path = paths.addendum_work / "nested_temporal_selection.csv"
    nested.to_csv(nested_path, index=False)

    progress("[3/7] Ridge boundary extension")
    ridge, ridge_summary = fit_ridge_boundary(
        closure,
        frame,
        base,
        full,
        states,
        closure_runs,
        selected_linear,
        list(args.extended_ridge_alphas),
        args.ridge_material_threshold,
    )
    ridge_path = paths.addendum_work / "ridge_boundary_sensitivity.csv"
    ridge.to_csv(ridge_path, index=False)

    progress("[4/7] Building vectorised source cube")
    cube = build_source_cube(core_paths, frame, base, states, forcing)

    progress("[5/7] Rolling-origin recursive evaluation and validation-only calibration")
    rolling, calibration = run_rolling_evaluation(
        closure=closure,
        cube=cube,
        frame=frame,
        base=base,
        full=full,
        states=states,
        forcing=forcing,
        selected_linear=selected_linear,
        selected_mlp=selected_mlp,
        selected_gp_mean=selected_gp_mean,
        selected_gp_prob=selected_gp_prob,
        closure_cache=paths.closure_cache,
        addendum_cache=paths.addendum_cache,
        particles=args.rollout_particles,
        device=device,
        prediction_batch_size=args.prediction_batch_size,
        no_resume=args.no_resume,
        minimum_cells=args.minimum_rollout_cells,
        variance_min=args.variance_scale_min,
        variance_max=args.variance_scale_max,
    )
    rolling_path = paths.addendum_work / "rolling_origin_metrics.csv"
    calibration_path = paths.addendum_work / "variance_calibration.csv"
    rolling.to_csv(rolling_path, index=False)
    calibration.to_csv(calibration_path, index=False)
    rolling_summary = month_balanced_summary(rolling)
    rolling_summary_path = paths.addendum_work / "rolling_origin_month_balanced_summary.csv"
    rolling_summary.to_csv(rolling_summary_path, index=False)

    progress("[6/7] Rollout-cohort representativeness")
    representativeness, included_indices = representativeness_audit(
        cube, frame, assignments, pd.Timestamp("2022-12-01"), 12,
    )
    representativeness_path = paths.addendum_work / "rollout_cohort_representativeness.csv"
    representativeness.to_csv(representativeness_path, index=False)

    gates = decision_gates(
        closure_report,
        nested,
        ridge_summary,
        rolling_summary,
        representativeness,
        args,
    )
    protocol = {
        "script_version": SCRIPT_VERSION,
        "created_before_addendum_execution": True,
        "source_closure_report_sha256": sha256(paths.closure_output / "closure_report.json"),
        "source_closure_script": {"path": str(closure_script), "sha256": sha256(closure_script)},
        "source_core_script": {"path": str(core_script), "sha256": sha256(core_script)},
        "cutoff": str(CUTOFF.date()),
        "ridge_alphas": sorted(set(float(x) for x in args.extended_ridge_alphas)),
        "rolling_origins": "all twelve target months in every validation and following evaluation year",
        "horizons_months": list(HORIZONS),
        "variance_calibration": "multiplicative scale fitted on validation rolling origins only, evaluated on following year",
        "frozen_model": "temporal fold 2 tested three-seed GP ensembles; no full-data post-test refit",
        "prohibited": [
            "2024-2025 use",
            "new broad family/kernel/feature search",
            "selection on rolling evaluation years",
            "fabricated actions",
            "causal intervention claims",
        ],
    }
    addendum_report = {
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "project_root": str(root),
        "protocol": protocol,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
            "gpytorch": gpytorch.__version__,
            "device": str(device),
            "threads": args.threads,
        },
        "selected_models_from_closure": {
            "linear": selected_linear,
            "mlp": selected_mlp,
            "gp_mean": selected_gp_mean,
            "gp_prob": selected_gp_prob,
        },
        "ridge_boundary_summary": ridge_summary,
        "decision_gates": gates,
        "rollout_fixed_cohort_cells": int(len(included_indices)),
        "analysis_files": {},
    }
    analysis_paths = [
        nested_path,
        ridge_path,
        rolling_path,
        rolling_summary_path,
        calibration_path,
        representativeness_path,
    ]
    for path in analysis_paths:
        addendum_report["analysis_files"][path.name] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    report_path = paths.addendum_work / "addendum_report.json"
    atomic_text(report_path, json.dumps(addendum_report, indent=2))
    published_files = [report_path, *analysis_paths]
    publish_addendum(paths, published_files, args.overwrite_addendum)

    progress("[7/7] Freezing tested GP-led observational model")
    fold2_linears = fit_original_linear_bundles(
        closure, frame, TEMPORAL_FOLDS[2], base, full, states, selected_linear,
    )
    try:
        frozen = freeze_models(
            paths=paths,
            closure=closure,
            closure_script=closure_script,
            core_script=core_script,
            runtime_source=runtime_source,
            closure_report=closure_report,
            addendum_report=addendum_report,
            base=base,
            full=full,
            states=states,
            forcing=forcing,
            selected_linear=selected_linear,
            selected_gp_mean=selected_gp_mean,
            selected_gp_prob=selected_gp_prob,
            fold2_linears=fold2_linears,
            calibration=calibration,
            addendum_files=[paths.addendum_output / path.name for path in published_files],
            force=args.force_freeze,
            overwrite=args.overwrite_freeze,
        )
        freeze_message = f"Frozen package: {frozen}"
    except ContractError as exc:
        if "Freeze decision gates did not pass" not in str(exc):
            raise
        freeze_message = str(exc)

    print("\n" + "=" * 100)
    print("BOUNDED OBSERVATIONAL ADDENDUM COMPLETE")
    print(f"Addendum: {paths.addendum_output}")
    print(freeze_message)
    print("Upload these seven addendum files for final review:")
    for name in (
        "addendum_report.json",
        "nested_temporal_selection.csv",
        "ridge_boundary_sensitivity.csv",
        "rolling_origin_metrics.csv",
        "rolling_origin_month_balanced_summary.csv",
        "variance_calibration.csv",
        "rollout_cohort_representativeness.csv",
    ):
        print(f"  - {name}")
    print("=" * 100)


if __name__ == "__main__":
    main()
