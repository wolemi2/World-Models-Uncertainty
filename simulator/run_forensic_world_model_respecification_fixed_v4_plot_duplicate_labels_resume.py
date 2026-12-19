#!/usr/bin/env python3
"""Preregistered forensic re-specification of the PeatSim observational world models.

Purpose
=======
This script tests whether the previously observed OLS > shared-MLP / mixed-GP
ordering was caused by an incomplete state, shared-target negative transfer,
loss/model-selection mismatch, or sparse-GP approximation capacity.

It never uses 2024--2025 for fitting, model selection, calibration, or reported
forensic evaluation.  All development evidence comes from expanding-window
chronological folds ending in 2021, 2022 and 2023, followed by a frozen 2023
geographically blocked evaluation.

Preregistered changes
---------------------
1. Re-audit units, ranges, target alignment, missingness and radar skew.
2. Compare the original 13-feature state with a richer observational state:
   target-month sine/cosine, exact 1/3/6/12-month state and forcing lags, and
   log10 radar-history features.  Targets remain on their original scale.
3. Train six independent target-specific MLPs (direct and OLS-residual), not a
   single shared six-output network.
4. Train six independent OLS-residual Matérn-5/2 SVGPs at 192/512/1024 inducing
   points.  Select a mean model by validation NRMSE and a probabilistic model by
   validation NLL, with CRPS reported separately.
5. Run an exact-GP versus SVGP diagnostic on the same representative subset.
6. Evaluate frozen finalists on four contiguous unseen-cell folds in 2023.

The script is deliberately resumable. Expensive completed MLP/GP units are
cached under ``<output>.work/cache``; rerunning with the same output name reuses
them. An interrupted unit restarts from the beginning, while every previously
completed unit is skipped. Progress is flushed to the terminal for every fit
and periodically within long fits. No action variable is created and no
intervention effect is estimated.

Cohort note
-----------
Exact complete-case 1/3/6/12-month history can legitimately exclude a
small number of cells when one or more historical observations are missing.
The script audits and reports retention rather than incorrectly requiring
all 2,422 cells to survive that stricter history requirement.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from scipy.special import ndtr
from scipy.stats import norm, spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

try:
    import gpytorch
except ImportError:
    gpytorch = None  # type: ignore[assignment]

SCRIPT_VERSION = "2026-07-24-peat-sim-forensic-world-model-respec-v3"
RUNTIME_REVISION = "2026-07-26-progress-resume-atomic-cache-plot-dedup-v2"
EXPECTED_SCHEMA_VERSION = "2026-07-22-peat-sim-world-model-feature-schema-v1"
EXPECTED_DATASET_VERSION = "2026-07-22-peat-sim-build-model-dataset-v1"
EXPECTED_ROWS = 216_564
EXPECTED_CELLS = 2_422
CELL_RE = re.compile(r"^E(?P<easting>\d+)_N(?P<northing>\d+)$")
RADAR_NAMES = ["vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]
TARGET_LABELS = {
    "ndvi": "NDVI", "ndwi": "NDWI", "vv_asc_linear": "VV ASC",
    "vh_asc_linear": "VH ASC", "vv_desc_linear": "VV DESC",
    "vh_desc_linear": "VH DESC", "__macro__": "Macro",
}
LAGS = (1, 3, 6, 12)
TEMPORAL_FOLDS = (
    {"fold": 0, "train_end": "2019-12-01", "validation_year": 2020, "evaluation_year": 2021},
    {"fold": 1, "train_end": "2020-12-01", "validation_year": 2021, "evaluation_year": 2022},
    {"fold": 2, "train_end": "2021-12-01", "validation_year": 2022, "evaluation_year": 2023},
)
SPATIAL_TRAIN_END = pd.Timestamp("2021-12-01")
SPATIAL_VALIDATION_YEAR = 2022
SPATIAL_EVALUATION_YEAR = 2023
FORENSIC_CUTOFF = pd.Timestamp("2023-12-01")


class ContractError(RuntimeError):
    """Raised when a preregistered data or experiment contract is violated."""


def progress(message: str) -> None:
    """Emit an immediately visible timestamped progress line."""
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def atomic_write_text(path: Path, text: str) -> None:
    """Write a small cache file atomically so interruption cannot corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def atomic_savez(path: Path, **arrays: Any) -> None:
    """Write an NPZ cache atomically and preserve the exact requested basename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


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


@dataclass(frozen=True)
class Paths:
    root: Path
    transitions: Path
    transitions_all: Path
    schema: Path
    dataset_report: Path
    spatial_assignments: Path
    old_mlp_report: Path
    old_gp_report: Path
    output: Path
    work: Path

    @classmethod
    def make(cls, root: Path, output_name: str, stress_name: str) -> "Paths":
        spine = root / "data" / "processed" / "final-data-spine"
        wm = root / "data" / "processed" / "world-models"
        output = wm / output_name
        return cls(
            root=root,
            transitions=spine / "transitions_eligible.parquet",
            transitions_all=spine / "transitions_all.parquet",
            schema=spine / "model_feature_schema.json",
            dataset_report=spine / "model_dataset_build_report.json",
            spatial_assignments=wm / stress_name / "spatial_fold_assignments.csv",
            old_mlp_report=wm / "observational-mlp-v1" / "observational_mlp_report.json",
            old_gp_report=wm / "observational-gp-v1" / "probabilistic_gp_report.json",
            output=output,
            work=output.with_name(output.name + ".work"),
        )


@dataclass(frozen=True)
class MLPConfig:
    config_id: int
    hidden: tuple[int, ...]
    activation: str
    dropout: float
    weight_decay: float

    @property
    def name(self) -> str:
        widths = "x".join(str(x) for x in self.hidden)
        return f"mlp_{widths}_{self.activation}_drop{self.dropout:g}_wd{self.weight_decay:g}"


@dataclass
class UnitPrediction:
    target: str
    formulation: str
    candidate: str
    seed: int | None
    validation_mean: np.ndarray
    evaluation_mean: np.ndarray
    validation_variance: np.ndarray | None
    evaluation_variance: np.ndarray | None
    summary: dict[str, Any]
    history: pd.DataFrame


if gpytorch is not None:
    class IndependentSVGP(gpytorch.models.ApproximateGP):
        def __init__(self, inducing: torch.Tensor, input_dim: int) -> None:
            q = gpytorch.variational.MeanFieldVariationalDistribution(inducing.size(0))
            strategy = gpytorch.variational.VariationalStrategy(
                self, inducing, q, learn_inducing_locations=True
            )
            super().__init__(strategy)
            self.mean_module = gpytorch.means.ConstantMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=input_dim)
            )

        def forward(self, x: torch.Tensor) -> Any:
            return gpytorch.distributions.MultivariateNormal(
                self.mean_module(x), self.covar_module(x)
            )


    class ExactResidualGP(gpytorch.models.ExactGP):
        def __init__(self, x: torch.Tensor, y: torch.Tensor, likelihood: Any, input_dim: int) -> None:
            super().__init__(x, y, likelihood)
            self.mean_module = gpytorch.means.ConstantMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=input_dim)
            )

        def forward(self, x: torch.Tensor) -> Any:
            return gpytorch.distributions.MultivariateNormal(
                self.mean_module(x), self.covar_module(x)
            )
else:
    class IndependentSVGP:  # pragma: no cover
        pass
    class ExactResidualGP:  # pragma: no cover
        pass


class ScalarMLP(torch.nn.Module):
    def __init__(self, input_dim: int, config: MLPConfig) -> None:
        super().__init__()
        activation: type[torch.nn.Module]
        if config.activation == "gelu":
            activation = torch.nn.GELU
        elif config.activation == "relu":
            activation = torch.nn.ReLU
        elif config.activation == "silu":
            activation = torch.nn.SiLU
        else:
            raise ContractError(f"Unsupported activation: {config.activation}")
        layers: list[torch.nn.Module] = []
        previous = input_dim
        for width in config.hidden:
            layers.append(torch.nn.Linear(previous, width))
            layers.append(activation())
            if config.dropout > 0:
                layers.append(torch.nn.Dropout(config.dropout))
            previous = width
        layers.append(torch.nn.Linear(previous, 1))
        self.net = torch.nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the preregistered PeatSim world-model forensic re-specification.")
    p.add_argument("--project-root", type=Path, default=Path(os.environ.get("PEAT_SIM_ROOT", ".")))
    p.add_argument("--output-name", default="observational-forensic-respec-v3")
    p.add_argument("--stress-name", default="observational-stress-tests-v1")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--mlp-seeds", type=int, default=3)
    p.add_argument("--mlp-max-epochs", type=int, default=120)
    p.add_argument("--mlp-min-epochs", type=int, default=15)
    p.add_argument("--mlp-patience", type=int, default=15)
    p.add_argument("--mlp-batch-size", type=int, default=2048)
    p.add_argument("--gp-inducing-points", type=int, nargs="+", default=[192, 512, 1024])
    p.add_argument("--gp-max-epochs", type=int, default=8)
    p.add_argument("--gp-min-epochs", type=int, default=2)
    p.add_argument("--gp-patience", type=int, default=3)
    p.add_argument("--gp-batch-size", type=int, default=1024)
    p.add_argument("--prediction-batch-size", type=int, default=4096)
    p.add_argument("--mlp-progress-every-epochs", type=int, default=5,
                   help="Print an MLP heartbeat every N epochs, plus fit start/end lines.")
    p.add_argument("--gp-progress-every-epochs", type=int, default=1,
                   help="Print a GP heartbeat every N epochs, plus fit start/end lines.")
    p.add_argument("--exact-progress-every-iterations", type=int, default=5,
                   help="Print an exact-GP heartbeat every N optimisation iterations.")
    p.add_argument("--exact-gp-subset", type=int, default=512)
    p.add_argument("--exact-gp-iterations", type=int, default=25)
    p.add_argument("--bootstrap-replicates", type=int, default=1000)
    p.add_argument("--mi-sample", type=int, default=50_000)
    p.add_argument("--min-cell-retention", type=float, default=0.90,
                   help="Minimum fraction of canonical cells that must retain at least one complete 1/3/6/12-month history row.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--skip-exact-gp", action="store_true")
    args = p.parse_args()
    args.gp_inducing_points = sorted(set(args.gp_inducing_points))
    if args.mlp_seeds < 3:
        p.error("--mlp-seeds must be at least 3")
    if args.bootstrap_replicates < 200:
        p.error("--bootstrap-replicates must be at least 200")
    if any(x < 32 for x in args.gp_inducing_points):
        p.error("every inducing-point count must be >= 32")
    if args.threads < 1:
        p.error("--threads must be >= 1")
    if args.mlp_progress_every_epochs < 1 or args.gp_progress_every_epochs < 1 or args.exact_progress_every_iterations < 1:
        p.error("all progress intervals must be >= 1")
    if not 0.50 <= args.min_cell_retention <= 1.0:
        p.error("--min-cell-retention must lie in [0.50, 1.0]")
    return args


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256(path)}


def require(path: Path, label: str, audit: Audit) -> None:
    audit.hard(path.is_file(), f"{label} exists", str(path))
    audit.hard(path.stat().st_size > 0, f"{label} is non-empty", f"bytes={path.stat().st_size:,}")


def unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def resolve_device(name: str, audit: Audit) -> torch.device:
    if name == "cuda":
        audit.hard(torch.cuda.is_available(), "CUDA was requested and is available")
        return torch.device("cuda")
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def configure(seed: int, threads: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


def feature_columns(schema: dict[str, Any]) -> list[str]:
    dynamic = set(schema["dynamic_state"])
    forcing = set(schema["external_forcing"])
    return [f"{name}_t" if name in dynamic or name in forcing else name for name in schema["default_model_inputs_at_t"]]


def action_token(name: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", str(name).lower()))
    return bool(tokens & {"action", "actions", "intervention", "interventions"})


def parse_cell(cell_id: str) -> tuple[int, int]:
    match = CELL_RE.fullmatch(str(cell_id))
    if not match:
        raise ContractError(f"Cannot parse BNG coordinates from {cell_id!r}")
    return int(match.group("easting")), int(match.group("northing"))


def preregistration(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "script_version": SCRIPT_VERSION,
        "created_before_model_execution": True,
        "forensic_cutoff": str(FORENSIC_CUTOFF.date()),
        "2024_2025_use": "forbidden for fitting, selection, calibration and reported forensic evaluation",
        "hypotheses": {
            "H1_state_sufficiency": "calendar and exact lag history improve transfer over the original current-month state",
            "H2_negative_transfer": "six independent MLPs outperform a shared six-output MLP and may beat full-feature OLS",
            "H3_gp_capacity": "OLS-residual SVGP performance improves from 192 toward 512/1024 inducing points if approximation capacity was limiting",
            "H4_exact_gap": "an exact GP on the same subset quantifies the sparse approximation gap",
        },
        "feature_sets": {
            "base13": "frozen 13 observational inputs",
            "history": {
                "calendar": ["sin(target month)", "cos(target month)"],
                "lags_months": list(LAGS),
                "lagged_variables": "all six state variables and rainfall/temperature",
                "lag_source": "current-month observations from transitions_all; lag availability does not require the lag month itself to have an eligible next-month transition",
                "complete_case_policy": "a modelling row must have all preregistered 1/3/6/12-month lag values; retained/excluded cells and dates are audited explicitly",
                "radar_log_features": "log10(max(linear radar, 1e-8)) for current and all lagged radar inputs",
                "targets": "unchanged original-scale next-state channels",
            },
        },
        "temporal_folds": list(TEMPORAL_FOLDS),
        "spatial_protocol": {
            "train": "2018-2021 non-held cells",
            "validation": "2022 non-held cells",
            "evaluation": "2023 held cells",
            "folds": 4,
        },
        "mean_selection": "validation target-wise NRMSE; macro NRMSE is the whole-state primary metric",
        "probabilistic_selection": "raw validation Gaussian NLL; CRPS is separately reported and never collapsed into NLL",
        "mlp": {
            "target_sharing": "none; one independent scalar-output MLP per target",
            "formulations": ["direct", "OLS-residual"],
            "configs": [
                {"hidden": [64, 64], "activation": "gelu", "dropout": 0.0, "weight_decay": 1e-5},
                {"hidden": [128, 64], "activation": "gelu", "dropout": 0.05, "weight_decay": 1e-5},
                {"hidden": [128, 128], "activation": "relu", "dropout": 0.05, "weight_decay": 1e-4},
            ],
            "seeds": args.mlp_seeds,
        },
        "gp": {
            "formulation": "OLS-residual",
            "kernel": "Matérn-5/2 ARD",
            "inducing_points": args.gp_inducing_points,
            "variational_distribution": "mean-field for scalable matched capacity comparison",
            "exact_subset": args.exact_gp_subset,
        },
        "complete_history_cell_retention_threshold": args.min_cell_retention,
        "bootstrap": f"{args.bootstrap_replicates} whole-cell cluster resamples",
        "prohibited": [
            "test-driven use of 2024-2025", "fabricated actions", "retrospective feature changes",
            "selection by spatial evaluation", "claiming causal intervention effects",
        ],
    }


def prepare_work(paths: Paths, args: argparse.Namespace, prereg: dict[str, Any], audit: Audit) -> Path:
    if paths.output.exists():
        if not args.overwrite:
            raise ContractError(f"Output exists: {paths.output}; use --overwrite for a new canonical run")
        shutil.rmtree(paths.output)
    paths.work.mkdir(parents=True, exist_ok=True)
    (paths.work / "cache").mkdir(exist_ok=True)
    (paths.work / "figures").mkdir(exist_ok=True)
    prereg_path = paths.work / "PREREGISTRATION.json"
    if prereg_path.exists() and not args.no_resume:
        existing = read_json(prereg_path)
        audit.hard(existing == prereg, "Resume preregistration exactly matches current arguments")
    else:
        prereg_path.write_text(json.dumps(prereg, indent=2), encoding="utf-8")
    return paths.work


def build_history_frame(paths: Paths, audit: Audit, args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], list[str], list[str], list[str], list[str]]:
    for path, label in (
        (paths.transitions, "Eligible transitions"),
        (paths.transitions_all, "All transitions used only as the lag-history source"),
        (paths.schema, "Feature schema"),
        (paths.dataset_report, "Dataset report"),
    ):
        require(path, label, audit)
    schema = read_json(paths.schema)
    report = read_json(paths.dataset_report)
    audit.hard(schema.get("schema_version") == EXPECTED_SCHEMA_VERSION, "Expected feature-schema version is loaded", str(schema.get("schema_version")))
    audit.hard(report.get("script_version") == EXPECTED_DATASET_VERSION, "Expected passed dataset-build version is loaded", str(report.get("script_version")))
    base = feature_columns(schema)
    states = list(schema["next_state_targets"])
    forcing_names = list(schema["external_forcing"])
    state_t = [f"{x}_t" for x in states]
    state_t1 = [f"{x}_t1" for x in states]
    forcing_t = [f"{x}_t" for x in forcing_names]
    required = unique(["cell_id", "date_t", "date_t1", "transition_eligible", *base, *state_t, *state_t1, *forcing_t])
    frame = pd.read_parquet(paths.transitions, columns=required)
    frame["date_t"] = pd.to_datetime(frame["date_t"], errors="coerce")
    frame["date_t1"] = pd.to_datetime(frame["date_t1"], errors="coerce")
    audit.hard(len(frame) == EXPECTED_ROWS, "Eligible transition count is frozen", f"rows={len(frame):,}")
    audit.hard(frame["cell_id"].nunique() == EXPECTED_CELLS, "Every canonical cell is present", f"cells={frame['cell_id'].nunique():,}")
    audit.hard(frame["transition_eligible"].astype(bool).all(), "Every loaded transition is eligible")
    audit.hard(frame[["date_t", "date_t1"]].notna().all().all(), "All transition dates are parseable")
    audit.hard((frame["date_t"] + pd.offsets.MonthBegin(1) == frame["date_t1"]).all(), "Every target is exactly one month after its input")
    audit.hard(not frame.duplicated(["cell_id", "date_t"]).any(), "Transition input keys are unique")
    audit.hard(not any(action_token(x) for x in base), "No action/intervention input is present", str(base))
    numeric = unique([*base, *state_t, *state_t1, *forcing_t])
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    audit.hard(np.isfinite(frame[numeric].to_numpy(dtype=np.float64)).all(), "All base inputs and targets are finite")

    frame["target_month_sin"] = np.sin(2.0 * np.pi * frame["date_t1"].dt.month / 12.0)
    frame["target_month_cos"] = np.cos(2.0 * np.pi * frame["date_t1"].dt.month / 12.0)

    # History must be sourced from current-month observations, not from the
    # subset whose *next* month is also eligible.  Using transitions_eligible
    # as the lookup would incorrectly erase a valid s_{t-k} whenever
    # s_{t-k+1} happened to be missing.
    lag_source = unique([*state_t, *forcing_t])
    history = pd.read_parquet(
        paths.transitions_all, columns=["cell_id", "date_t", *lag_source]
    )
    history["date_t"] = pd.to_datetime(history["date_t"], errors="coerce")
    history[lag_source] = history[lag_source].apply(pd.to_numeric, errors="coerce")
    audit.hard(history["date_t"].notna().all(), "All lag-source dates are parseable")
    audit.hard(
        not history.duplicated(["cell_id", "date_t"]).any(),
        "Lag-source cell-month keys are unique",
    )
    audit.hard(
        history["cell_id"].nunique() == EXPECTED_CELLS,
        "Lag source contains every canonical cell",
        f"cells={history['cell_id'].nunique():,}",
    )

    out = frame.copy()
    lag_audit: list[dict[str, Any]] = []
    for lag in LAGS:
        lookup = history[["cell_id", "date_t", *lag_source]].copy()
        lookup["date_t"] = lookup["date_t"] + pd.DateOffset(months=lag)
        rename = {column: f"{column}_lag{lag}" for column in lag_source}
        lookup = lookup.rename(columns=rename)
        out = out.merge(lookup, on=["cell_id", "date_t"], how="left", validate="many_to_one")
        cols = list(rename.values())
        exact_rows = int(out[cols].notna().all(axis=1).sum())
        lag_audit.append({
            "lag_months": lag,
            "rows_with_complete_lag": exact_rows,
            "rows_total": len(out),
            "fraction_complete": exact_rows / len(out),
            "history_source": "transitions_all current-month observations",
        })

    full = [*base, "target_month_sin", "target_month_cos"]
    for lag in LAGS:
        full.extend([f"{column}_lag{lag}" for column in lag_source])
    radar_current = [f"{name}_t" for name in RADAR_NAMES]
    radar_history = [*radar_current]
    for lag in LAGS:
        radar_history.extend([f"{name}_t_lag{lag}" for name in RADAR_NAMES])
    for column in radar_history:
        log_name = column.replace("_linear", "_log10")
        out[log_name] = np.log10(np.maximum(pd.to_numeric(out[column], errors="coerce"), 1e-8))
        full.append(log_name)
    full = unique(full)

    out["forensic_eligible"] = out[full].notna().all(axis=1) & out["date_t1"].le(FORENSIC_CUTOFF)
    forensic = out.loc[out["forensic_eligible"]].copy()
    audit.hard(not forensic.empty, "Full-history forensic cohort is non-empty")
    audit.hard(forensic["date_t1"].max() <= FORENSIC_CUTOFF, "No 2024-2025 row enters forensic modelling")
    audit.hard(np.isfinite(forensic[[*full, *state_t1]].to_numpy(dtype=np.float64)).all(), "Forensic history cohort is finite")

    # Exact multi-lag complete-case requirements can legitimately remove a
    # small number of cells.  Treat that as an audited cohort property rather
    # than asserting an impossible universal guarantee.
    pre_cutoff = out.loc[out["date_t1"].le(FORENSIC_CUTOFF)].copy()
    base_counts = pre_cutoff.groupby("cell_id").size().rename("eligible_rows_pre2024")
    history_counts = forensic.groupby("cell_id").size().rename("full_history_rows_pre2024")
    first_date = forensic.groupby("cell_id")["date_t1"].min().rename("first_full_history_target")
    last_date = forensic.groupby("cell_id")["date_t1"].max().rename("last_full_history_target")
    cell_retention = (
        pd.DataFrame({"cell_id": sorted(out["cell_id"].astype(str).unique())})
        .set_index("cell_id")
        .join(base_counts)
        .join(history_counts)
        .join(first_date)
        .join(last_date)
        .fillna({"eligible_rows_pre2024": 0, "full_history_rows_pre2024": 0})
        .reset_index()
    )
    cell_retention["eligible_rows_pre2024"] = cell_retention["eligible_rows_pre2024"].astype(int)
    cell_retention["full_history_rows_pre2024"] = cell_retention["full_history_rows_pre2024"].astype(int)
    cell_retention["retained"] = cell_retention["full_history_rows_pre2024"].gt(0)
    cell_retention["row_retention_fraction"] = np.where(
        cell_retention["eligible_rows_pre2024"].gt(0),
        cell_retention["full_history_rows_pre2024"] / cell_retention["eligible_rows_pre2024"],
        np.nan,
    )
    cell_retention.to_csv(paths.work / "history_cell_retention.csv", index=False)

    retained_cells = int(cell_retention["retained"].sum())
    excluded_cells = EXPECTED_CELLS - retained_cells
    retention_fraction = retained_cells / EXPECTED_CELLS
    audit.hard(
        retention_fraction >= args.min_cell_retention,
        f"Full-history cohort retains at least {args.min_cell_retention:.0%} of canonical cells",
        f"retained={retained_cells:,}/{EXPECTED_CELLS:,} ({retention_fraction:.2%}); excluded={excluded_cells:,}",
    )
    audit.warn(
        retained_cells == EXPECTED_CELLS,
        f"Exact 1/3/6/12-month complete history excludes {excluded_cells:,} canonical cells; "
        "this is reported in history_cell_retention.csv and all comparisons use the same retained cohort.",
    )
    pd.DataFrame(lag_audit).to_csv(paths.work / "lag_alignment_audit.csv", index=False)
    return out, schema, report, base, full, states, forcing_names


def data_forensics(frame: pd.DataFrame, base: list[str], full: list[str], states: list[str], work: Path, args: argparse.Namespace, audit: Audit) -> dict[str, pd.DataFrame]:
    cohort = frame.loc[frame["forensic_eligible"]].copy()
    state_t = [f"{x}_t" for x in states]
    state_t1 = [f"{x}_t1" for x in states]
    summaries: list[dict[str, Any]] = []
    for column in unique([*base, *full, *state_t1]):
        values = cohort[column].to_numpy(dtype=np.float64)
        summaries.append({
            "column": column, "count": len(values), "missing": int(np.isnan(values).sum()),
            "min": float(np.nanmin(values)), "p01": float(np.nanquantile(values, 0.01)),
            "p50": float(np.nanmedian(values)), "p99": float(np.nanquantile(values, 0.99)),
            "max": float(np.nanmax(values)), "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)), "skew": float(pd.Series(values).skew()),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(work / "data_forensic_summary.csv", index=False)

    radar_rows: list[dict[str, Any]] = []
    for name in RADAR_NAMES:
        for suffix in ["_t", *[f"_t_lag{k}" for k in LAGS]]:
            linear_col = f"{name}{suffix}"
            log_col = linear_col.replace("_linear", "_log10")
            if linear_col not in cohort or log_col not in cohort:
                continue
            radar_rows.append({
                "variable": linear_col,
                "linear_skew": float(cohort[linear_col].skew()),
                "log10_skew": float(cohort[log_col].skew()),
                "linear_zero_or_negative": int((cohort[linear_col] <= 0).sum()),
                "rows": len(cohort),
            })
    radar = pd.DataFrame(radar_rows)
    radar.to_csv(work / "radar_distribution_audit.csv", index=False)
    audit.hard((radar["linear_zero_or_negative"] == 0).all(), "Every radar-history input is positive before log10")

    year_frame = frame.assign(target_year=frame["date_t1"].dt.year)
    cohort_rows = year_frame.groupby("target_year").agg(
        eligible_transitions=("cell_id", "size"),
        full_history_rows=("forensic_eligible", "sum"),
        eligible_cells=("cell_id", "nunique"),
    ).reset_index()
    full_cells = (
        year_frame.loc[year_frame["forensic_eligible"]]
        .groupby("target_year")["cell_id"]
        .nunique()
        .rename("full_history_cells")
        .reset_index()
    )
    cohort_rows = cohort_rows.merge(full_cells, on="target_year", how="left")
    cohort_rows["full_history_cells"] = cohort_rows["full_history_cells"].fillna(0).astype(int)
    cohort_rows["history_retention"] = cohort_rows["full_history_rows"] / cohort_rows["eligible_transitions"]
    cohort_rows["cell_retention"] = cohort_rows["full_history_cells"] / cohort_rows["eligible_cells"]
    cohort_rows.to_csv(work / "history_cohort_by_year.csv", index=False)

    dependence_rows: list[dict[str, Any]] = []
    sample = cohort.loc[cohort["date_t1"].le(pd.Timestamp("2021-12-01"))].copy()
    if len(sample) > args.mi_sample:
        sample = sample.sample(args.mi_sample, random_state=20260724)
    X = sample[full].to_numpy(dtype=np.float64)
    for target in states:
        y = sample[f"{target}_t1"].to_numpy(dtype=np.float64)
        mi = mutual_info_regression(X, y, random_state=20260724, n_neighbors=3)
        pearson = np.array([np.corrcoef(X[:, i], y)[0, 1] for i in range(X.shape[1])])
        for feature, m, r in zip(full, mi, pearson, strict=True):
            dependence_rows.append({"target": target, "feature": feature, "mutual_information": float(m), "pearson": float(r)})
    dependence = pd.DataFrame(dependence_rows)
    dependence.to_csv(work / "feature_target_dependence.csv", index=False)

    autocorr_rows: list[dict[str, Any]] = []
    for target in states:
        y = cohort[f"{target}_t1"].to_numpy(float)
        candidates = [("current", f"{target}_t"), *[(f"lag{k}", f"{target}_t_lag{k}") for k in LAGS]]
        for label, column in candidates:
            autocorr_rows.append({"target": target, "history": label, "pearson": float(np.corrcoef(cohort[column].to_numpy(float), y)[0, 1])})
    autocorr = pd.DataFrame(autocorr_rows)
    autocorr.to_csv(work / "target_history_correlations.csv", index=False)
    return {"summary": summary, "radar": radar, "cohort": cohort_rows, "dependence": dependence, "autocorr": autocorr}


def temporal_indices(frame: pd.DataFrame, definition: dict[str, Any]) -> dict[str, np.ndarray]:
    eligible = frame["forensic_eligible"].to_numpy(bool)
    target = frame["date_t1"]
    train = eligible & target.le(pd.Timestamp(definition["train_end"]))
    validation = eligible & target.dt.year.eq(int(definition["validation_year"]))
    evaluation = eligible & target.dt.year.eq(int(definition["evaluation_year"]))
    return {"train": np.flatnonzero(train), "validation": np.flatnonzero(validation), "evaluation": np.flatnonzero(evaluation)}


def metric_table(y: np.ndarray, predictions: dict[str, np.ndarray], states: list[str], scale: np.ndarray, scope: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for model, pred in predictions.items():
        rmse = np.sqrt(np.mean((pred - y) ** 2, axis=0))
        mae = np.mean(np.abs(pred - y), axis=0)
        bias = np.mean(pred - y, axis=0)
        for i, target in enumerate(states):
            records.append({**scope, "model": model, "target": target, "rows": len(y), "rmse": rmse[i], "mae": mae[i], "bias": bias[i], "nrmse": rmse[i] / scale[i]})
        records.append({**scope, "model": model, "target": "__macro__", "rows": len(y), "rmse": float(np.mean(rmse)), "mae": float(np.mean(mae)), "bias": float(np.mean(bias)), "nrmse": float(np.mean(rmse / scale))})
    return records


def gaussian_nll(y: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    v = np.maximum(variance, 1e-12)
    return 0.5 * (np.log(2.0 * np.pi * v) + (y - mean) ** 2 / v)


def gaussian_crps(y: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.maximum(variance, 1e-12))
    z = (y - mean) / std
    return std * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi) - 1.0 / np.sqrt(np.pi))


def probabilistic_records(y: np.ndarray, mean: np.ndarray, variance: np.ndarray, states: list[str], scale: np.ndarray, model: str, scope: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    nll = gaussian_nll(y, mean, variance)
    crps = gaussian_crps(y, mean, variance)
    for i, target in enumerate(states):
        records.append({**scope, "model": model, "target": target, "gaussian_nll": float(nll[:, i].mean()), "crps": float(crps[:, i].mean()), "normalised_crps": float(crps[:, i].mean() / scale[i]), "mean_predictive_std": float(np.sqrt(variance[:, i]).mean())})
    records.append({**scope, "model": model, "target": "__macro__", "gaussian_nll": float(nll.mean()), "crps": float(crps.mean()), "normalised_crps": float(np.mean(crps.mean(axis=0) / scale)), "mean_predictive_std": float(np.mean(np.sqrt(variance).mean(axis=0) / scale))})
    return records


def fit_ols(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, X_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    scaler = StandardScaler().fit(X_train)
    estimator = LinearRegression().fit(scaler.transform(X_train), y_train)
    return estimator.predict(scaler.transform(X_val)), estimator.predict(scaler.transform(X_eval)), {"x_scaler": scaler, "estimator": estimator}


def mlp_configs() -> list[MLPConfig]:
    return [
        MLPConfig(0, (64, 64), "gelu", 0.0, 1e-5),
        MLPConfig(1, (128, 64), "gelu", 0.05, 1e-5),
        MLPConfig(2, (128, 128), "relu", 0.05, 1e-4),
    ]


def cached_npz(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=True) as data:
            return {key: data[key] for key in data.files}
    except Exception as exc:
        progress(f"[CACHE-CORRUPT] {path.name}: {type(exc).__name__}: {exc}; deleting and retraining")
        path.unlink(missing_ok=True)
        return None


def train_mlp_unit(
    *, cache: Path, X_train: np.ndarray, X_val: np.ndarray, X_eval: np.ndarray,
    y_train: np.ndarray, y_val: np.ndarray, y_eval: np.ndarray,
    ols_train: np.ndarray, ols_val: np.ndarray, ols_eval: np.ndarray,
    target: str, formulation: str, config: MLPConfig, seed: int,
    device: torch.device, args: argparse.Namespace,
) -> UnitPrediction:
    if not args.no_resume:
        d = cached_npz(cache)
        if d is not None:
            summary = json.loads(str(d["summary"].item()))
            history = pd.DataFrame(json.loads(str(d["history"].item())))
            progress(
                f"[RESUME][MLP] target={target} formulation={formulation} config={config.name} "
                f"seed={seed} best_epoch={summary.get('best_epoch')} val_nrmse={summary.get('best_validation_nrmse', math.nan):.6f}"
            )
            return UnitPrediction(target, formulation, config.name, seed, d["validation_mean"], d["evaluation_mean"], None, None, summary, history)
    unit_started = time.perf_counter()
    progress(
        f"[START][MLP] target={target} formulation={formulation} config={config.name} seed={seed} "
        f"train={len(X_train):,} val={len(X_val):,} eval={len(X_eval):,} device={device}"
    )
    configure(seed, args.threads)
    x_scaler = StandardScaler().fit(X_train)
    Xtr = x_scaler.transform(X_train).astype(np.float32)
    Xv = x_scaler.transform(X_val).astype(np.float32)
    Xe = x_scaler.transform(X_eval).astype(np.float32)
    if formulation == "direct":
        raw_train, raw_val, raw_eval = y_train, y_val, y_eval
    elif formulation == "ols_residual":
        raw_train, raw_val, raw_eval = y_train - ols_train, y_val - ols_val, y_eval - ols_eval
    else:
        raise ContractError(formulation)
    target_mean = float(raw_train.mean())
    target_std = float(raw_train.std())
    if not target_std > 0:
        raise ContractError(f"Zero target std for {target}")
    train_scaled = ((raw_train - target_mean) / target_std).astype(np.float32)
    model = ScalarMLP(Xtr.shape[1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=config.weight_decay)
    loss_fn = torch.nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(train_scaled))
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.mlp_batch_size, shuffle=True, generator=generator, num_workers=0)
    Xv_t = torch.from_numpy(Xv).to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_val = math.inf
    best_epoch = -1
    stale = 0
    history_rows: list[dict[str, Any]] = []
    for epoch in range(1, args.mlp_max_epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.item()) * len(xb)
            seen += len(xb)
        model.eval()
        with torch.no_grad():
            val_component = model(Xv_t).cpu().numpy().astype(np.float64) * target_std + target_mean
        val_prediction = val_component + ols_val if formulation == "ols_residual" else val_component
        val_nrmse = float(np.sqrt(np.mean((val_prediction - y_val) ** 2)) / np.std(y_train))
        history_rows.append({"epoch": epoch, "train_standardised_mse": total / seen, "validation_nrmse": val_nrmse})
        if epoch == 1 or epoch % args.mlp_progress_every_epochs == 0:
            progress(
                f"[HEARTBEAT][MLP] target={target} formulation={formulation} config={config.name} seed={seed} "
                f"epoch={epoch}/{args.mlp_max_epochs} train_mse={total / seen:.6f} val_nrmse={val_nrmse:.6f} "
                f"best={best_val if np.isfinite(best_val) else val_nrmse:.6f} stale={stale} elapsed={time.perf_counter() - unit_started:.1f}s"
            )
        if val_nrmse < best_val - 1e-5:
            best_val = val_nrmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= args.mlp_min_epochs and stale >= args.mlp_patience:
            break
    if best_state is None:
        raise ContractError("MLP failed to produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_component = model(Xv_t).cpu().numpy().astype(np.float64) * target_std + target_mean
        eval_component = model(torch.from_numpy(Xe).to(device)).cpu().numpy().astype(np.float64) * target_std + target_mean
    val_pred = val_component + ols_val if formulation == "ols_residual" else val_component
    eval_pred = eval_component + ols_eval if formulation == "ols_residual" else eval_component
    summary = {
        "target": target, "formulation": formulation, "config_id": config.config_id,
        "config_name": config.name, "seed": seed, "parameter_count": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch, "stopped_epoch": epoch, "best_validation_nrmse": best_val,
        "evaluation_nrmse": float(np.sqrt(np.mean((eval_pred - y_eval) ** 2)) / np.std(y_train)),
    }
    atomic_savez(cache, validation_mean=val_pred, evaluation_mean=eval_pred, summary=json.dumps(summary), history=json.dumps(history_rows))
    progress(
        f"[DONE][MLP] target={target} formulation={formulation} config={config.name} seed={seed} "
        f"best_epoch={best_epoch} stopped_epoch={epoch} val_nrmse={best_val:.6f} "
        f"eval_nrmse={summary['evaluation_nrmse']:.6f} elapsed={time.perf_counter() - unit_started:.1f}s cache={cache.name}"
    )
    return UnitPrediction(target, formulation, config.name, seed, val_pred, eval_pred, None, None, summary, pd.DataFrame(history_rows))


def inducing_points(X: np.ndarray, count: int, seed: int) -> np.ndarray:
    if count >= len(X):
        return X.copy()
    model = MiniBatchKMeans(n_clusters=count, random_state=seed, batch_size=min(8192, len(X)), n_init=1, max_iter=100)
    model.fit(X)
    return model.cluster_centers_.astype(np.float32)


def predict_svgp(model: Any, likelihood: Any, X: np.ndarray, batch_size: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval(); likelihood.eval()
    means: list[np.ndarray] = []; variances: list[np.ndarray] = []
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        for start in range(0, len(X), batch_size):
            x = torch.from_numpy(X[start:start + batch_size].astype(np.float32)).to(device)
            dist = likelihood(model(x))
            means.append(dist.mean.cpu().numpy().astype(np.float64))
            variances.append(dist.variance.clamp_min(1e-10).cpu().numpy().astype(np.float64))
    return np.concatenate(means), np.concatenate(variances)


def train_gp_unit(
    *, cache: Path, X_train: np.ndarray, X_val: np.ndarray, X_eval: np.ndarray,
    y_train: np.ndarray, y_val: np.ndarray, y_eval: np.ndarray,
    ols_train: np.ndarray, ols_val: np.ndarray, ols_eval: np.ndarray,
    target: str, m: int, device: torch.device, args: argparse.Namespace, seed: int,
) -> UnitPrediction:
    if not args.no_resume:
        d = cached_npz(cache)
        if d is not None:
            summary = json.loads(str(d["summary"].item()))
            progress(
                f"[RESUME][SVGP] target={target} inducing={m} best_epoch={summary.get('best_epoch')} "
                f"val_nll={summary.get('best_validation_nll', math.nan):.6f}"
            )
            return UnitPrediction(target, "ols_residual", f"svgp_m{m}", None, d["validation_mean"], d["evaluation_mean"], d["validation_variance"], d["evaluation_variance"], summary, pd.DataFrame(json.loads(str(d["history"].item()))))
    unit_started = time.perf_counter()
    progress(
        f"[START][SVGP] target={target} inducing={m} train={len(X_train):,} val={len(X_val):,} "
        f"eval={len(X_eval):,} device={device}"
    )
    configure(seed, args.threads)
    x_scaler = StandardScaler().fit(X_train)
    Xtr = x_scaler.transform(X_train).astype(np.float32)
    Xv = x_scaler.transform(X_val).astype(np.float32)
    Xe = x_scaler.transform(X_eval).astype(np.float32)
    residual_train = y_train - ols_train
    residual_val = y_val - ols_val
    residual_mean = float(residual_train.mean())
    residual_std = float(residual_train.std())
    ytr = ((residual_train - residual_mean) / residual_std).astype(np.float32)
    centers = inducing_points(Xtr, min(m, len(Xtr)), seed)
    model = IndependentSVGP(torch.from_numpy(centers).to(device), Xtr.shape[1]).to(device)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    optimizer = torch.optim.Adam([{"params": model.parameters()}, {"params": likelihood.parameters()}], lr=0.01)
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=len(Xtr))
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=args.gp_batch_size, shuffle=True, generator=generator, num_workers=0)
    best = math.inf; best_epoch = -1; stale = 0; best_model = None; best_likelihood = None
    history_rows: list[dict[str, Any]] = []
    for epoch in range(1, args.gp_max_epochs + 1):
        model.train(); likelihood.train(); total = 0.0; seen = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = -mll(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(likelihood.parameters()), 10.0)
            optimizer.step()
            total += float(loss.item()) * len(xb); seen += len(xb)
        mu_s, var_s = predict_svgp(model, likelihood, Xv, args.prediction_batch_size, device)
        mu = ols_val + mu_s * residual_std + residual_mean
        var = var_s * residual_std**2
        val_nll = float(gaussian_nll(y_val, mu, var).mean())
        val_nrmse = float(np.sqrt(np.mean((mu - y_val) ** 2)) / np.std(y_train))
        val_crps = float(gaussian_crps(y_val, mu, var).mean() / np.std(y_train))
        history_rows.append({"epoch": epoch, "train_negative_elbo": total / seen, "validation_nll": val_nll, "validation_nrmse": val_nrmse, "validation_normalised_crps": val_crps})
        if epoch == 1 or epoch % args.gp_progress_every_epochs == 0:
            progress(
                f"[HEARTBEAT][SVGP] target={target} inducing={m} epoch={epoch}/{args.gp_max_epochs} "
                f"neg_elbo={total / seen:.6f} val_nll={val_nll:.6f} val_nrmse={val_nrmse:.6f} "
                f"val_crps={val_crps:.6f} best={best if np.isfinite(best) else val_nll:.6f} stale={stale} "
                f"elapsed={time.perf_counter() - unit_started:.1f}s"
            )
        if val_nll < best - 1e-4:
            best = val_nll; best_epoch = epoch; stale = 0
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_likelihood = {k: v.detach().cpu().clone() for k, v in likelihood.state_dict().items()}
        else:
            stale += 1
        if epoch >= args.gp_min_epochs and stale >= args.gp_patience:
            break
    if best_model is None or best_likelihood is None:
        raise ContractError("SVGP failed to produce a checkpoint")
    model.load_state_dict(best_model); likelihood.load_state_dict(best_likelihood)
    val_mu_s, val_var_s = predict_svgp(model, likelihood, Xv, args.prediction_batch_size, device)
    eval_mu_s, eval_var_s = predict_svgp(model, likelihood, Xe, args.prediction_batch_size, device)
    val_mean = ols_val + val_mu_s * residual_std + residual_mean
    eval_mean = ols_eval + eval_mu_s * residual_std + residual_mean
    val_var = val_var_s * residual_std**2
    eval_var = eval_var_s * residual_std**2
    summary = {
        "target": target, "inducing_points": m, "best_epoch": best_epoch, "stopped_epoch": epoch,
        "best_validation_nll": best,
        "validation_nrmse": float(np.sqrt(np.mean((val_mean - y_val) ** 2)) / np.std(y_train)),
        "validation_normalised_crps": float(gaussian_crps(y_val, val_mean, val_var).mean() / np.std(y_train)),
        "evaluation_nrmse": float(np.sqrt(np.mean((eval_mean - y_eval) ** 2)) / np.std(y_train)),
        "evaluation_nll": float(gaussian_nll(y_eval, eval_mean, eval_var).mean()),
        "evaluation_normalised_crps": float(gaussian_crps(y_eval, eval_mean, eval_var).mean() / np.std(y_train)),
    }
    atomic_savez(cache, validation_mean=val_mean, evaluation_mean=eval_mean, validation_variance=val_var, evaluation_variance=eval_var, summary=json.dumps(summary), history=json.dumps(history_rows))
    progress(
        f"[DONE][SVGP] target={target} inducing={m} best_epoch={best_epoch} stopped_epoch={epoch} "
        f"val_nll={best:.6f} val_nrmse={summary['validation_nrmse']:.6f} "
        f"eval_nrmse={summary['evaluation_nrmse']:.6f} elapsed={time.perf_counter() - unit_started:.1f}s cache={cache.name}"
    )
    return UnitPrediction(target, "ols_residual", f"svgp_m{m}", None, val_mean, eval_mean, val_var, eval_var, summary, pd.DataFrame(history_rows))


def run_temporal_models(frame: pd.DataFrame, base: list[str], full: list[str], states: list[str], paths: Paths, args: argparse.Namespace, device: torch.device, audit: Audit) -> dict[str, pd.DataFrame]:
    y_all = frame[[f"{x}_t1" for x in states]].to_numpy(float)
    current_all = frame[[f"{x}_t" for x in states]].to_numpy(float)
    temporal_metrics: list[dict[str, Any]] = []
    mlp_runs: list[dict[str, Any]] = []
    mlp_candidates: list[dict[str, Any]] = []
    gp_runs: list[dict[str, Any]] = []
    gp_prob: list[dict[str, Any]] = []
    temporal_predictions: list[pd.DataFrame] = []
    for definition in TEMPORAL_FOLDS:
        fold = int(definition["fold"])
        fold_started = time.perf_counter()
        progress(
            f"[FOLD-START][TEMPORAL] fold={fold} train_end={definition['train_end']} "
            f"validation_year={definition['validation_year']} evaluation_year={definition['evaluation_year']}"
        )
        idx = temporal_indices(frame, definition)
        for split, ids in idx.items():
            audit.hard(len(ids) > 1000, f"Temporal fold {fold} {split} is substantial", f"rows={len(ids):,}")
            audit.hard(frame.iloc[ids]["date_t1"].max() <= FORENSIC_CUTOFF, f"Temporal fold {fold} {split} excludes 2024-2025")
        Xb_train, Xb_val, Xb_eval = (frame.iloc[idx[s]][base].to_numpy(float) for s in ("train", "validation", "evaluation"))
        Xf_train, Xf_val, Xf_eval = (frame.iloc[idx[s]][full].to_numpy(float) for s in ("train", "validation", "evaluation"))
        y_train, y_val, y_eval = (y_all[idx[s]] for s in ("train", "validation", "evaluation"))
        current_val, current_eval = current_all[idx["validation"]], current_all[idx["evaluation"]]
        scale = y_train.std(axis=0)
        base_val, base_eval, _ = fit_ols(Xb_train, y_train, Xb_val, Xb_eval)
        full_val, full_eval, full_ols_bundle = fit_ols(Xf_train, y_train, Xf_val, Xf_eval)
        temporal_metrics.extend(metric_table(y_val, {"persistence": current_val, "ols_base13": base_val, "ols_history": full_val}, states, scale, {"temporal_fold": fold, "split": "validation"}))
        temporal_metrics.extend(metric_table(y_eval, {"persistence": current_eval, "ols_base13": base_eval, "ols_history": full_eval}, states, scale, {"temporal_fold": fold, "split": "evaluation"}))

        progress(f"[STAGE][TEMPORAL] fold={fold} OLS baselines complete; starting independent MLP fits")
        selected_mlp_val = np.empty_like(y_val); selected_mlp_eval = np.empty_like(y_eval)
        for j, target in enumerate(states):
            progress(f"[TARGET-START][TEMPORAL-MLP] fold={fold} target={target} ({j + 1}/{len(states)})")
            units: list[UnitPrediction] = []
            seeds = [20260724 + 1009 * s + 100_000 * fold + 10_000 * j for s in range(args.mlp_seeds)]
            for formulation in ("direct", "ols_residual"):
                for config in mlp_configs():
                    for seed in seeds:
                        cache = paths.work / "cache" / f"temporal_f{fold}__{target}__{formulation}__{config.name}__seed{seed}.npz"
                        unit = train_mlp_unit(
                            cache=cache, X_train=Xf_train, X_val=Xf_val, X_eval=Xf_eval,
                            y_train=y_train[:, j], y_val=y_val[:, j], y_eval=y_eval[:, j],
                            ols_train=full_ols_bundle["estimator"].predict(full_ols_bundle["x_scaler"].transform(Xf_train))[:, j],
                            ols_val=full_val[:, j], ols_eval=full_eval[:, j], target=target,
                            formulation=formulation, config=config, seed=seed, device=device, args=args,
                        )
                        unit.summary["temporal_fold"] = fold
                        mlp_runs.append(unit.summary)
                        units.append(unit)
            candidate_groups: list[dict[str, Any]] = []
            for (formulation, candidate), group in pd.DataFrame([u.summary for u in units]).groupby(["formulation", "config_name"]):
                rows = [u for u in units if u.formulation == formulation and u.candidate == candidate]
                vals = np.array([u.summary["best_validation_nrmse"] for u in rows])
                candidate_groups.append({"temporal_fold": fold, "target": target, "formulation": formulation, "candidate": candidate, "median_validation_nrmse": float(np.median(vals)), "q25": float(np.quantile(vals, .25)), "q75": float(np.quantile(vals, .75))})
            group_table = pd.DataFrame(candidate_groups).sort_values(["median_validation_nrmse", "candidate", "formulation"])
            winner = group_table.iloc[0]
            selected_units = [u for u in units if u.formulation == winner.formulation and u.candidate == winner.candidate]
            selected_mlp_val[:, j] = np.mean([u.validation_mean for u in selected_units], axis=0)
            selected_mlp_eval[:, j] = np.mean([u.evaluation_mean for u in selected_units], axis=0)
            group_table["selected"] = (group_table["formulation"].eq(winner.formulation) & group_table["candidate"].eq(winner.candidate))
            mlp_candidates.extend(group_table.to_dict(orient="records"))
            progress(
                f"[TARGET-DONE][TEMPORAL-MLP] fold={fold} target={target} selected={winner.formulation}/{winner.candidate} "
                f"median_val_nrmse={winner.median_validation_nrmse:.6f}"
            )
        temporal_metrics.extend(metric_table(y_val, {"independent_mlp": selected_mlp_val}, states, scale, {"temporal_fold": fold, "split": "validation"}))
        temporal_metrics.extend(metric_table(y_eval, {"independent_mlp": selected_mlp_eval}, states, scale, {"temporal_fold": fold, "split": "evaluation"}))

        progress(f"[STAGE][TEMPORAL] fold={fold} independent MLP fits complete; starting residual SVGP capacity fits")
        selected_gp_mean_val = np.empty_like(y_val); selected_gp_mean_eval = np.empty_like(y_eval)
        selected_gp_prob_val = np.empty_like(y_val); selected_gp_prob_eval = np.empty_like(y_eval)
        selected_gp_prob_val_var = np.empty_like(y_val); selected_gp_prob_eval_var = np.empty_like(y_eval)
        ols_train_full = full_ols_bundle["estimator"].predict(full_ols_bundle["x_scaler"].transform(Xf_train))
        for j, target in enumerate(states):
            progress(f"[TARGET-START][TEMPORAL-SVGP] fold={fold} target={target} ({j + 1}/{len(states)})")
            units: list[UnitPrediction] = []
            for m in args.gp_inducing_points:
                cache = paths.work / "cache" / f"temporal_f{fold}__{target}__svgp_m{m}.npz"
                unit = train_gp_unit(
                    cache=cache, X_train=Xf_train, X_val=Xf_val, X_eval=Xf_eval,
                    y_train=y_train[:, j], y_val=y_val[:, j], y_eval=y_eval[:, j],
                    ols_train=ols_train_full[:, j], ols_val=full_val[:, j], ols_eval=full_eval[:, j],
                    target=target, m=m, device=device, args=args, seed=20260724 + 100_000 * fold + 10_000 * j + m,
                )
                unit.summary["temporal_fold"] = fold
                gp_runs.append(unit.summary)
                units.append(unit)
            mean_unit = min(units, key=lambda u: (u.summary["validation_nrmse"], u.summary["inducing_points"]))
            prob_unit = min(units, key=lambda u: (u.summary["best_validation_nll"], u.summary["validation_normalised_crps"], u.summary["inducing_points"]))
            selected_gp_mean_val[:, j] = mean_unit.validation_mean
            selected_gp_mean_eval[:, j] = mean_unit.evaluation_mean
            selected_gp_prob_val[:, j] = prob_unit.validation_mean
            selected_gp_prob_eval[:, j] = prob_unit.evaluation_mean
            assert prob_unit.validation_variance is not None and prob_unit.evaluation_variance is not None
            selected_gp_prob_val_var[:, j] = prob_unit.validation_variance
            selected_gp_prob_eval_var[:, j] = prob_unit.evaluation_variance
            gp_prob.append({"temporal_fold": fold, "target": target, "mean_selected_m": mean_unit.summary["inducing_points"], "prob_selected_m": prob_unit.summary["inducing_points"]})
            progress(
                f"[TARGET-DONE][TEMPORAL-SVGP] fold={fold} target={target} mean_selected_m={mean_unit.summary['inducing_points']} "
                f"prob_selected_m={prob_unit.summary['inducing_points']}"
            )
        temporal_metrics.extend(metric_table(y_val, {"residual_svgp_mean": selected_gp_mean_val}, states, scale, {"temporal_fold": fold, "split": "validation"}))
        temporal_metrics.extend(metric_table(y_eval, {"residual_svgp_mean": selected_gp_mean_eval}, states, scale, {"temporal_fold": fold, "split": "evaluation"}))
        gp_prob.extend(probabilistic_records(y_val, selected_gp_prob_val, selected_gp_prob_val_var, states, scale, "residual_svgp_prob", {"temporal_fold": fold, "split": "validation"}))
        gp_prob.extend(probabilistic_records(y_eval, selected_gp_prob_eval, selected_gp_prob_eval_var, states, scale, "residual_svgp_prob", {"temporal_fold": fold, "split": "evaluation"}))

        pred = frame.iloc[idx["evaluation"]][["cell_id", "date_t", "date_t1"]].reset_index(drop=True)
        pred["temporal_fold"] = fold
        for j, target in enumerate(states):
            pred[f"actual__{target}"] = y_eval[:, j]
            pred[f"persistence__{target}"] = current_eval[:, j]
            pred[f"ols_base13__{target}"] = base_eval[:, j]
            pred[f"ols_history__{target}"] = full_eval[:, j]
            pred[f"independent_mlp__{target}"] = selected_mlp_eval[:, j]
            pred[f"residual_svgp_mean__{target}"] = selected_gp_mean_eval[:, j]
            pred[f"residual_svgp_prob_mean__{target}"] = selected_gp_prob_eval[:, j]
            pred[f"residual_svgp_prob_var__{target}"] = selected_gp_prob_eval_var[:, j]
        temporal_predictions.append(pred)
        progress(f"[FOLD-DONE][TEMPORAL] fold={fold} elapsed={time.perf_counter() - fold_started:.1f}s")
    outputs = {
        "metrics": pd.DataFrame(temporal_metrics),
        "mlp_runs": pd.DataFrame(mlp_runs),
        "mlp_candidates": pd.DataFrame(mlp_candidates),
        "gp_runs": pd.DataFrame(gp_runs),
        "gp_prob": pd.DataFrame(gp_prob),
        "predictions": pd.concat(temporal_predictions, ignore_index=True),
    }
    return outputs


def representative_subset(X: np.ndarray, count: int, seed: int) -> np.ndarray:
    count = min(count, len(X))
    km = MiniBatchKMeans(n_clusters=count, random_state=seed, batch_size=min(8192, len(X)), n_init=1, max_iter=100).fit(X)
    indices, _ = pairwise_distances_argmin_min(km.cluster_centers_, X)
    indices = np.unique(indices)
    if len(indices) < count:
        remaining = np.setdiff1d(np.arange(len(X)), indices)
        rng = np.random.default_rng(seed)
        indices = np.concatenate([indices, rng.choice(remaining, count - len(indices), replace=False)])
    return np.sort(indices[:count])


def exact_gp_diagnostic(frame: pd.DataFrame, full: list[str], states: list[str], paths: Paths, args: argparse.Namespace, device: torch.device) -> pd.DataFrame:
    if args.skip_exact_gp:
        return pd.DataFrame()
    definition = TEMPORAL_FOLDS[-1]
    idx = temporal_indices(frame, definition)
    Xtr_raw = frame.iloc[idx["train"]][full].to_numpy(float)
    Xv_raw = frame.iloc[idx["validation"]][full].to_numpy(float)
    ytr_all = frame.iloc[idx["train"]][[f"{x}_t1" for x in states]].to_numpy(float)
    yv_all = frame.iloc[idx["validation"]][[f"{x}_t1" for x in states]].to_numpy(float)
    scaler = StandardScaler().fit(Xtr_raw)
    Xtr = scaler.transform(Xtr_raw).astype(np.float32)
    Xv = scaler.transform(Xv_raw).astype(np.float32)
    subset = representative_subset(Xtr, args.exact_gp_subset, 20260724)
    val_take = np.linspace(0, len(Xv) - 1, min(5000, len(Xv)), dtype=int)
    Xtr_sub = Xtr[subset]
    Xv_sub = Xv[val_take]
    rows: list[dict[str, Any]] = []
    progress(f"[STAGE][EXACT-GP] starting matched exact-GP/SVGP diagnostic subset={len(subset):,}")
    for j, target in enumerate(states):
        cache = paths.work / "cache" / f"exact_diag__{target}.json"
        if cache.is_file() and not args.no_resume:
            try:
                cached_rows = json.loads(cache.read_text(encoding="utf-8"))
                rows.extend(cached_rows)
                progress(f"[RESUME][EXACT-GP] target={target} cache={cache.name}")
                continue
            except Exception as exc:
                progress(f"[CACHE-CORRUPT][EXACT-GP] target={target}: {exc}; deleting and retraining")
                cache.unlink(missing_ok=True)
        exact_started = time.perf_counter()
        progress(f"[START][EXACT-GP] target={target} ({j + 1}/{len(states)}) iterations={args.exact_gp_iterations}")
        ols = LinearRegression().fit(Xtr_raw, ytr_all[:, j])
        ols_tr = ols.predict(Xtr_raw)
        ols_val = ols.predict(Xv_raw[val_take])
        residual = ytr_all[:, j] - ols_tr
        mean = float(residual.mean()); std = float(residual.std())
        y_sub = ((residual[subset] - mean) / std).astype(np.float32)
        exact_likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
        exact = ExactResidualGP(torch.from_numpy(Xtr_sub).to(device), torch.from_numpy(y_sub).to(device), exact_likelihood, Xtr_sub.shape[1]).to(device)
        exact.train(); exact_likelihood.train()
        optimizer = torch.optim.Adam(list(exact.parameters()) + list(exact_likelihood.parameters()), lr=0.05)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(exact_likelihood, exact)
        for iteration in range(1, args.exact_gp_iterations + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = -mll(exact(torch.from_numpy(Xtr_sub).to(device)), torch.from_numpy(y_sub).to(device))
            loss.backward(); optimizer.step()
            if iteration == 1 or iteration % args.exact_progress_every_iterations == 0:
                progress(
                    f"[HEARTBEAT][EXACT-GP] target={target} iteration={iteration}/{args.exact_gp_iterations} "
                    f"negative_mll={float(loss.item()):.6f} elapsed={time.perf_counter() - exact_started:.1f}s"
                )
        exact.eval(); exact_likelihood.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            dist = exact_likelihood(exact(torch.from_numpy(Xv_sub).to(device)))
            exact_mu = ols_val + dist.mean.cpu().numpy() * std + mean
            exact_var = dist.variance.cpu().numpy() * std**2
        # Matched subset SVGP with at most 192 inducing points.
        local_args = copy.copy(args); local_args.gp_max_epochs = max(12, args.gp_max_epochs); local_args.gp_patience = 4
        svgp = train_gp_unit(
            cache=paths.work / "cache" / f"exact_diag_svgp__{target}.npz",
            X_train=Xtr_sub, X_val=Xv_sub, X_eval=Xv_sub,
            y_train=ytr_all[subset, j], y_val=yv_all[val_take, j], y_eval=yv_all[val_take, j],
            ols_train=ols_tr[subset], ols_val=ols_val, ols_eval=ols_val,
            target=target, m=min(192, len(Xtr_sub)), device=device, args=local_args, seed=20260724 + j,
        )
        yv = yv_all[val_take, j]
        scale = ytr_all[:, j].std()
        target_rows = [
            {"target": target, "model": "exact_gp_subset", "train_subset": len(subset), "validation_rows": len(val_take), "nrmse": float(np.sqrt(np.mean((exact_mu - yv) ** 2)) / scale), "nll": float(gaussian_nll(yv, exact_mu, exact_var).mean()), "normalised_crps": float(gaussian_crps(yv, exact_mu, exact_var).mean() / scale)},
            {"target": target, "model": "svgp_subset_m192", "train_subset": len(subset), "validation_rows": len(val_take), "nrmse": float(np.sqrt(np.mean((svgp.validation_mean - yv) ** 2)) / scale), "nll": float(gaussian_nll(yv, svgp.validation_mean, svgp.validation_variance).mean()), "normalised_crps": float(gaussian_crps(yv, svgp.validation_mean, svgp.validation_variance).mean() / scale)},
        ]
        atomic_write_text(cache, json.dumps(target_rows, indent=2))
        rows.extend(target_rows)
        progress(
            f"[DONE][EXACT-GP] target={target} exact_nll={target_rows[0]['nll']:.6f} "
            f"svgp_nll={target_rows[1]['nll']:.6f} elapsed={time.perf_counter() - exact_started:.1f}s"
        )
    return pd.DataFrame(rows)


def global_mlp_selection(candidates: pd.DataFrame) -> pd.DataFrame:
    grouped = candidates.groupby(["target", "formulation", "candidate"], as_index=False).agg(median_validation_nrmse=("median_validation_nrmse", "median"), folds=("temporal_fold", "nunique"))
    grouped = grouped.sort_values(["target", "median_validation_nrmse", "candidate", "formulation"])
    grouped["selected"] = False
    for target, group in grouped.groupby("target"):
        grouped.loc[group.index[0], "selected"] = True
    return grouped


def global_gp_selection(gp_runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    source = {"mean": "validation_nrmse", "prob": "best_validation_nll"}[metric]
    grouped = gp_runs.groupby(["target", "inducing_points"], as_index=False).agg(score=(source, "median"), folds=("temporal_fold", "nunique"))
    grouped = grouped.sort_values(["target", "score", "inducing_points"])
    grouped["selection_objective"] = metric
    grouped["selected"] = False
    for target, group in grouped.groupby("target"):
        grouped.loc[group.index[0], "selected"] = True
    return grouped


def bootstrap_spatial(pred: pd.DataFrame, states: list[str], scales: np.ndarray, replicates: int) -> pd.DataFrame:
    cells = pred["cell_id"].astype(str).unique()
    rng = np.random.default_rng(20260724)
    models = ["ols_history", "independent_mlp", "residual_svgp_mean", "persistence"]
    actual = {t: pred[f"actual__{t}"].to_numpy(float) for t in states}
    indices_by_cell = {cell: np.flatnonzero(pred["cell_id"].astype(str).to_numpy() == cell) for cell in cells}
    observed: dict[tuple[str, str], float] = {}
    samples: dict[tuple[str, str], list[float]] = {}
    for target_index, target in enumerate(states):
        y = actual[target]
        ols_rmse = np.sqrt(np.mean((pred[f"ols_history__{target}"].to_numpy(float) - y) ** 2)) / scales[target_index]
        for model in models:
            rmse = np.sqrt(np.mean((pred[f"{model}__{target}"].to_numpy(float) - y) ** 2)) / scales[target_index]
            observed[(model, target)] = 1.0 - rmse / ols_rmse if model != "ols_history" else 0.0
            samples[(model, target)] = []
    for _ in range(replicates):
        chosen = rng.choice(cells, len(cells), replace=True)
        ids = np.concatenate([indices_by_cell[c] for c in chosen])
        for target_index, target in enumerate(states):
            y = actual[target][ids]
            ols_rmse = np.sqrt(np.mean((pred[f"ols_history__{target}"].to_numpy(float)[ids] - y) ** 2)) / scales[target_index]
            for model in models:
                rmse = np.sqrt(np.mean((pred[f"{model}__{target}"].to_numpy(float)[ids] - y) ** 2)) / scales[target_index]
                samples[(model, target)].append(1.0 - rmse / ols_rmse if model != "ols_history" else 0.0)
    rows: list[dict[str, Any]] = []
    for (model, target), value in observed.items():
        arr = np.asarray(samples[(model, target)])
        rows.append({"model": model, "target": target, "skill_vs_ols": value, "ci_2_5": float(np.quantile(arr, .025)), "ci_97_5": float(np.quantile(arr, .975))})
    # Macro separately from equal-target NRMSE.
    def macro(ids: np.ndarray, model: str) -> float:
        values = []
        for i, target in enumerate(states):
            y = actual[target][ids]
            values.append(np.sqrt(np.mean((pred[f"{model}__{target}"].to_numpy(float)[ids] - y) ** 2)) / scales[i])
        return float(np.mean(values))
    all_ids = np.arange(len(pred)); ols_obs = macro(all_ids, "ols_history")
    for model in models:
        obs = 1.0 - macro(all_ids, model) / ols_obs if model != "ols_history" else 0.0
        vals = []
        for _ in range(replicates):
            chosen = rng.choice(cells, len(cells), replace=True)
            ids = np.concatenate([indices_by_cell[c] for c in chosen])
            o = macro(ids, "ols_history"); vals.append(1.0 - macro(ids, model) / o if model != "ols_history" else 0.0)
        rows.append({"model": model, "target": "__macro__", "skill_vs_ols": obs, "ci_2_5": float(np.quantile(vals, .025)), "ci_97_5": float(np.quantile(vals, .975))})
    return pd.DataFrame(rows)


def spatial_evaluation(frame: pd.DataFrame, full: list[str], states: list[str], assignments: pd.DataFrame, mlp_selection: pd.DataFrame, gp_mean_selection: pd.DataFrame, gp_prob_selection: pd.DataFrame, paths: Paths, args: argparse.Namespace, device: torch.device, audit: Audit) -> dict[str, pd.DataFrame]:
    merged = frame.merge(assignments[["cell_id", "spatial_fold", "easting_m", "northing_m"]], on="cell_id", how="left", validate="many_to_one")
    audit.hard(merged["spatial_fold"].notna().all(), "Every row maps to a frozen spatial fold")
    predictions: list[pd.DataFrame] = []; metrics: list[dict[str, Any]] = []; prob_records: list[dict[str, Any]] = []; run_rows: list[dict[str, Any]] = []
    y_cols = [f"{x}_t1" for x in states]; current_cols = [f"{x}_t" for x in states]
    for fold in sorted(assignments["spatial_fold"].unique()):
        fold_started = time.perf_counter()
        progress(f"[FOLD-START][SPATIAL] fold={int(fold)}")
        train_mask = merged["forensic_eligible"] & merged["date_t1"].le(SPATIAL_TRAIN_END) & merged["spatial_fold"].ne(fold)
        val_mask = merged["forensic_eligible"] & merged["date_t1"].dt.year.eq(SPATIAL_VALIDATION_YEAR) & merged["spatial_fold"].ne(fold)
        eval_mask = merged["forensic_eligible"] & merged["date_t1"].dt.year.eq(SPATIAL_EVALUATION_YEAR) & merged["spatial_fold"].eq(fold)
        tr, va, ev = merged.loc[train_mask], merged.loc[val_mask], merged.loc[eval_mask]
        audit.hard(min(len(tr), len(va), len(ev)) > 1000, f"Spatial fold {fold} has substantial train/validation/evaluation cohorts", f"{len(tr):,}/{len(va):,}/{len(ev):,}")
        Xtr, Xv, Xe = tr[full].to_numpy(float), va[full].to_numpy(float), ev[full].to_numpy(float)
        ytr, yv, ye = tr[y_cols].to_numpy(float), va[y_cols].to_numpy(float), ev[y_cols].to_numpy(float)
        cur_e = ev[current_cols].to_numpy(float); scale = ytr.std(axis=0)
        ols_v, ols_e, ols_bundle = fit_ols(Xtr, ytr, Xv, Xe)
        ols_tr = ols_bundle["estimator"].predict(ols_bundle["x_scaler"].transform(Xtr))
        mlp_e = np.empty_like(ye); gp_mean_e = np.empty_like(ye); gp_prob_e = np.empty_like(ye); gp_prob_var = np.empty_like(ye)
        for j, target in enumerate(states):
            progress(f"[TARGET-START][SPATIAL] fold={int(fold)} target={target} ({j + 1}/{len(states)})")
            row = mlp_selection.loc[mlp_selection["target"].eq(target) & mlp_selection["selected"]].iloc[0]
            config = next(c for c in mlp_configs() if c.name == row.candidate)
            seeds = [20260724 + 1_000_000 + 100_000 * int(fold) + 10_000 * j + 1009 * s for s in range(args.mlp_seeds)]
            units = []
            for seed in seeds:
                cache = paths.work / "cache" / f"spatial_f{fold}__{target}__{row.formulation}__{config.name}__seed{seed}.npz"
                unit = train_mlp_unit(cache=cache, X_train=Xtr, X_val=Xv, X_eval=Xe, y_train=ytr[:, j], y_val=yv[:, j], y_eval=ye[:, j], ols_train=ols_tr[:, j], ols_val=ols_v[:, j], ols_eval=ols_e[:, j], target=target, formulation=str(row.formulation), config=config, seed=seed, device=device, args=args)
                units.append(unit); run_rows.append({**unit.summary, "spatial_fold": int(fold)})
            mlp_e[:, j] = np.mean([u.evaluation_mean for u in units], axis=0)
            m_mean = int(gp_mean_selection.loc[gp_mean_selection["target"].eq(target) & gp_mean_selection["selected"], "inducing_points"].iloc[0])
            m_prob = int(gp_prob_selection.loc[gp_prob_selection["target"].eq(target) & gp_prob_selection["selected"], "inducing_points"].iloc[0])
            trained: dict[int, UnitPrediction] = {}
            for m in sorted({m_mean, m_prob}):
                cache = paths.work / "cache" / f"spatial_f{fold}__{target}__svgp_m{m}.npz"
                trained[m] = train_gp_unit(cache=cache, X_train=Xtr, X_val=Xv, X_eval=Xe, y_train=ytr[:, j], y_val=yv[:, j], y_eval=ye[:, j], ols_train=ols_tr[:, j], ols_val=ols_v[:, j], ols_eval=ols_e[:, j], target=target, m=m, device=device, args=args, seed=20260724 + 2_000_000 + 100_000 * int(fold) + 10_000 * j + m)
                run_rows.append({**trained[m].summary, "spatial_fold": int(fold)})
            gp_mean_e[:, j] = trained[m_mean].evaluation_mean
            gp_prob_e[:, j] = trained[m_prob].evaluation_mean
            assert trained[m_prob].evaluation_variance is not None
            gp_prob_var[:, j] = trained[m_prob].evaluation_variance
            progress(
                f"[TARGET-DONE][SPATIAL] fold={int(fold)} target={target} mlp={row.formulation}/{config.name} "
                f"gp_mean_m={m_mean} gp_prob_m={m_prob}"
            )
        metrics.extend(metric_table(ye, {"persistence": cur_e, "ols_history": ols_e, "independent_mlp": mlp_e, "residual_svgp_mean": gp_mean_e}, states, scale, {"spatial_fold": int(fold), "split": "evaluation"}))
        prob_records.extend(probabilistic_records(ye, gp_prob_e, gp_prob_var, states, scale, "residual_svgp_prob", {"spatial_fold": int(fold), "split": "evaluation"}))
        out = ev[["cell_id", "date_t", "date_t1", "spatial_fold", "easting_m", "northing_m"]].reset_index(drop=True)
        for j, target in enumerate(states):
            out[f"actual__{target}"] = ye[:, j]; out[f"persistence__{target}"] = cur_e[:, j]
            out[f"ols_history__{target}"] = ols_e[:, j]; out[f"independent_mlp__{target}"] = mlp_e[:, j]
            out[f"residual_svgp_mean__{target}"] = gp_mean_e[:, j]
            out[f"residual_svgp_prob_mean__{target}"] = gp_prob_e[:, j]
            out[f"residual_svgp_prob_var__{target}"] = gp_prob_var[:, j]
        predictions.append(out)
        progress(f"[FOLD-DONE][SPATIAL] fold={int(fold)} elapsed={time.perf_counter() - fold_started:.1f}s")
    pred = pd.concat(predictions, ignore_index=True)
    scales = merged.loc[merged["forensic_eligible"] & merged["date_t1"].le(SPATIAL_TRAIN_END), y_cols].to_numpy(float).std(axis=0)
    boot = bootstrap_spatial(pred, states, scales, args.bootstrap_replicates)
    return {"predictions": pred, "metrics": pd.DataFrame(metrics), "probabilistic_metrics": pd.DataFrame(prob_records), "runs": pd.DataFrame(run_rows), "bootstrap": boot, "target_scales": pd.DataFrame({"target": states, "scale": scales})}


def grid_patches(frame: pd.DataFrame, value: str) -> tuple[PatchCollection, np.ndarray]:
    rectangles = [Rectangle((row.easting_m, row.northing_m), 1000, 1000) for row in frame.itertuples()]
    values = frame[value].to_numpy(float)
    collection = PatchCollection(rectangles, array=values, edgecolor="none")
    return collection, values


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_plots(forensics: dict[str, pd.DataFrame], temporal: dict[str, pd.DataFrame], exact: pd.DataFrame, spatial: dict[str, pd.DataFrame], states: list[str], work: Path) -> None:
    figures = work / "figures"
    # 1. Data/state forensic panel.
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    cohort = forensics["cohort"].query("target_year <= 2023")
    axes[0, 0].plot(cohort["target_year"], cohort["history_retention"], marker="o")
    axes[0, 0].set_title("Retention after exact 12-month history requirement")
    axes[0, 0].set_ylabel("Retained fraction"); axes[0, 0].set_xlabel("Target year")
    target_summary = forensics["summary"].loc[forensics["summary"]["column"].str.endswith("_t1")].copy()
    axes[0, 1].bar(target_summary["column"].str.replace("_t1", "", regex=False), target_summary["std"])
    axes[0, 1].set_yscale("log"); axes[0, 1].tick_params(axis="x", rotation=35)
    axes[0, 1].set_title("Target standard deviations span different scales")
    radar = forensics["radar"]
    axes[1, 0].scatter(radar["linear_skew"], radar["log10_skew"], alpha=.7)
    lim = max(abs(radar[["linear_skew", "log10_skew"]].to_numpy()).max(), 1)
    axes[1, 0].plot([-lim, lim], [-lim, lim], linestyle="--")
    axes[1, 0].set_xlabel("Linear-scale skew"); axes[1, 0].set_ylabel("Log10-scale skew")
    axes[1, 0].set_title("Radar log transform reduces input skew")
    auto = forensics["autocorr"]
    for target in states:
        g = auto.loc[auto["target"].eq(target)]
        axes[1, 1].plot(g["history"], g["pearson"], marker="o", label=TARGET_LABELS[target])
    axes[1, 1].set_title("Next-state correlation with current and lagged state")
    axes[1, 1].set_ylabel("Pearson correlation"); axes[1, 1].legend(fontsize=8, ncol=2)
    fig.suptitle("Forensic data and state-sufficiency audit", fontsize=16); fig.tight_layout(); save_figure(fig, figures / "01_forensic_data_state_audit.png")

    # 2. Nested temporal hierarchy.
    tm = temporal["metrics"].query("split == 'evaluation'")
    models = ["persistence", "ols_base13", "ols_history", "independent_mlp", "residual_svgp_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    macro = tm.query("target == '__macro__'")
    means = macro.groupby("model")["nrmse"].mean().reindex(models)
    stds = macro.groupby("model")["nrmse"].std().reindex(models)
    axes[0].bar(np.arange(len(models)), means, yerr=stds, capsize=4)
    axes[0].set_xticks(np.arange(len(models)), [x.replace("_", "\n") for x in models], rotation=20)
    axes[0].set_ylabel("Outer-fold macro NRMSE"); axes[0].set_title("Three expanding-window evaluation folds")
    for model in models[1:]:
        g = tm.loc[tm["model"].eq(model) & tm["target"].isin(states)]
        values = g.groupby("target")["nrmse"].mean().reindex(states)
        axes[1].plot([TARGET_LABELS[s] for s in states], values, marker="o", label=model)
    axes[1].tick_params(axis="x", rotation=35); axes[1].set_ylabel("Mean target NRMSE")
    axes[1].set_title("Which targets drive the hierarchy?"); axes[1].legend(fontsize=8)
    fig.suptitle("Nested chronological world-model hierarchy — 2024–2025 never consulted", fontsize=16); fig.tight_layout(); save_figure(fig, figures / "02_nested_temporal_hierarchy.png")

    # 3. Ablation: history, independent MLP, residual GP.
    fig, ax = plt.subplots(figsize=(13, 7))
    # metric_table already writes one __macro__ row per model and fold.  The
    # groupby above therefore already contains __macro__; appending it again
    # creates a duplicate index label and pandas correctly refuses to reindex.
    eval_full = (
        tm.groupby(["model", "target"])["nrmse"]
        .mean()
        .unstack("model")
        .reindex([*states, "__macro__"])
    )
    if not eval_full.index.is_unique:
        raise ContractError(
            "Plot-3 temporal target index is unexpectedly non-unique after aggregation: "
            f"{eval_full.index[eval_full.index.duplicated()].tolist()}"
        )
    required_plot_models = {"ols_base13", "ols_history", "independent_mlp", "residual_svgp_mean"}
    missing_plot_models = sorted(required_plot_models.difference(eval_full.columns))
    if missing_plot_models:
        raise ContractError(f"Plot-3 temporal metrics are missing models: {missing_plot_models}")
    x = np.arange(len(states) + 1); labels = [TARGET_LABELS[s] for s in states] + ["Macro"]
    gains = {
        "History OLS vs base OLS": 1 - eval_full["ols_history"] / eval_full["ols_base13"],
        "Independent MLP vs history OLS": 1 - eval_full["independent_mlp"] / eval_full["ols_history"],
        "Residual SVGP vs history OLS": 1 - eval_full["residual_svgp_mean"] / eval_full["ols_history"],
    }
    width = .24
    for k, (label, series) in enumerate(gains.items()):
        vals = series.reindex([*states, "__macro__"]).to_numpy()
        ax.bar(x + (k - 1) * width, vals, width=width, label=label)
    ax.axhline(0, linewidth=1); ax.set_xticks(x, labels, rotation=30); ax.set_ylabel("Relative NRMSE skill (positive is better)")
    ax.set_title("Forensic ablation separates missing history from model-family effects"); ax.legend(); fig.tight_layout(); save_figure(fig, figures / "03_feature_and_model_ablation.png")

    # 4. Blocked spatial hierarchy and winner map.
    boot = spatial["bootstrap"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    target_order = [*states, "__macro__"]
    x = np.arange(len(target_order)); width = .25
    for k, model in enumerate(["independent_mlp", "residual_svgp_mean", "persistence"]):
        g = boot.loc[boot["model"].eq(model)].set_index("target").reindex(target_order)
        vals = g["skill_vs_ols"].to_numpy(); lower = vals - g["ci_2_5"].to_numpy(); upper = g["ci_97_5"].to_numpy() - vals
        axes[0].errorbar(x + (k - 1) * width, vals, yerr=np.vstack([lower, upper]), fmt="o", capsize=3, label=model)
    axes[0].axhline(0); axes[0].set_xticks(x, [TARGET_LABELS[t] for t in target_order], rotation=35)
    axes[0].set_ylabel("Skill versus full-history OLS"); axes[0].set_title("2023 genuinely unseen-cell evaluation"); axes[0].legend(fontsize=8)
    pred = spatial["predictions"]
    spatial_scales = spatial["target_scales"].set_index("target")["scale"].to_dict()
    cell_rows = []
    for cell, g in pred.groupby("cell_id"):
        scores = {}
        for model in ["ols_history", "independent_mlp", "residual_svgp_mean"]:
            n = []
            for target in states:
                y = g[f"actual__{target}"].to_numpy(float); p = g[f"{model}__{target}"].to_numpy(float)
                n.append(np.sqrt(np.mean((p - y) ** 2)) / spatial_scales[target])
            scores[model] = np.mean(n)
        best = min(scores, key=scores.get)
        cell_rows.append({"cell_id": cell, "winner": ["ols_history", "independent_mlp", "residual_svgp_mean"].index(best), "easting_m": g["easting_m"].iloc[0], "northing_m": g["northing_m"].iloc[0]})
    cells = pd.DataFrame(cell_rows)
    collection, _ = grid_patches(cells, "winner"); collection.set_clim(-.5, 2.5)
    axes[1].add_collection(collection); axes[1].autoscale_view(); axes[1].set_aspect("equal")
    axes[1].set_title("Per-cell lowest error: 0=OLS, 1=MLP, 2=GP"); axes[1].set_xlabel("BNG easting (m)"); axes[1].set_ylabel("BNG northing (m)")
    fig.colorbar(collection, ax=axes[1], ticks=[0, 1, 2]); fig.suptitle("Frozen blocked-spatial finalist comparison", fontsize=16); fig.tight_layout(); save_figure(fig, figures / "04_blocked_spatial_hierarchy.png")

    # 5. GP capacity and exact approximation gap.
    gp = temporal["gp_runs"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for target in states:
        g = gp.loc[gp["target"].eq(target)].groupby("inducing_points").agg(nll=("best_validation_nll", "median"), nrmse=("validation_nrmse", "median")).reset_index()
        axes[0].plot(g["inducing_points"], g["nll"], marker="o", label=TARGET_LABELS[target])
    axes[0].set_xscale("log"); axes[0].set_xlabel("Inducing points"); axes[0].set_ylabel("Median validation NLL")
    axes[0].set_title("Does sparse-GP capacity remain limiting?"); axes[0].legend(fontsize=8, ncol=2)
    if not exact.empty:
        pivot = exact.pivot(index="target", columns="model", values="nll").reindex(states)
        delta = pivot["svgp_subset_m192"] - pivot["exact_gp_subset"]
        axes[1].bar([TARGET_LABELS[s] for s in states], delta)
        axes[1].axhline(0); axes[1].tick_params(axis="x", rotation=35)
        axes[1].set_ylabel("SVGP NLL − exact-GP NLL")
        axes[1].set_title("Matched representative-subset approximation gap")
    else:
        axes[1].text(.5, .5, "Exact-GP diagnostic skipped", ha="center", va="center")
    fig.suptitle("GP capacity and approximation forensics", fontsize=16); fig.tight_layout(); save_figure(fig, figures / "05_gp_capacity_exact_diagnostic.png")


def write_captions(work: Path) -> None:
    text = """# Preregistered forensic world-model re-specification: five supervisor-ready plots

## 1. Forensic data and state audit
Shows how many transitions survive the exact 12-month history requirement, the large target-scale differences, whether log10 radar history reduces skew, and how much current and lagged states correlate with next month. These diagnostics distinguish data/state problems from model-family problems.

## 2. Nested temporal hierarchy
Compares persistence, original 13-feature OLS, history-aware OLS, six independent MLPs and OLS-residual SVGPs across three expanding-window outer evaluations ending in 2021, 2022 and 2023. No 2024-2025 row is used.

## 3. Feature and model ablation
Separates the gain from adding calendar/history from the gain or loss caused by replacing OLS with an independent nonlinear model. Positive bars mean lower NRMSE than the stated reference.

## 4. Blocked-spatial hierarchy
Evaluates frozen finalists on 2023 cells excluded from both training and 2022 validation. Intervals resample whole cells. The map is diagnostic: a cell winner is not a learned routing policy.

## 5. GP capacity and exact diagnostic
Tests whether 192 inducing points bottleneck the residual GP and compares an exact Matérn GP with an SVGP trained on the same representative subset. This diagnoses approximation capacity without consulting 2024-2025.

These figures do not estimate interventions, actions, policies or causal restoration effects.
"""
    (work / "OLU_PLOT_CAPTIONS.md").write_text(text, encoding="utf-8")


def output_manifest(root: Path) -> dict[str, Any]:
    rows = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and "cache" not in path.parts:
            rows[str(path.relative_to(root))] = {"size_bytes": path.stat().st_size, "sha256": sha256(path)}
    return rows


def atomic_publish(work: Path, output: Path) -> None:
    temp = output.with_name(output.name + ".publish")
    if temp.exists(): shutil.rmtree(temp)
    shutil.copytree(work, temp, ignore=shutil.ignore_patterns("cache"))
    if output.exists(): shutil.rmtree(output)
    temp.replace(output)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    if gpytorch is None:
        raise ContractError("gpytorch is required: python -m pip install gpytorch")
    root = args.project_root.expanduser().resolve()
    paths = Paths.make(root, args.output_name, args.stress_name)
    audit = Audit()
    device = resolve_device(args.device, audit)
    configure(20260724, args.threads)
    prereg = preregistration(args)
    prepare_work(paths, args, prereg, audit)
    progress(f"[RUNTIME] revision={RUNTIME_REVISION}; scientific preregistration remains {SCRIPT_VERSION}")
    cache_count = len(list((paths.work / "cache").glob("*")))
    progress(
        f"[RESUME-STATUS] output_name={args.output_name} work_dir={paths.work} existing_cache_files={cache_count} "
        f"resume={'disabled' if args.no_resume else 'enabled'}"
    )
    progress("[STAGE] building and auditing lagged forensic dataset")
    frame, schema, dataset_report, base, full, states, forcing = build_history_frame(paths, audit, args)
    audit.hard(len(base) == 13, "Original feature set contains 13 inputs", str(base))
    audit.hard(len(states) == 6, "State contains six next-state targets", str(states))
    audit.hard(len(full) > len(base), "Forensic history feature set is strictly richer", f"base={len(base)}, history={len(full)}")
    audit.hard(frame.loc[frame["forensic_eligible"], "date_t1"].max().year == 2023, "Forensic cohort ends in 2023")
    progress("[STAGE] running data forensics")
    forensics = data_forensics(frame, base, full, states, paths.work, args, audit)
    progress("[STAGE] starting nested temporal model comparison")
    temporal = run_temporal_models(frame, base, full, states, paths, args, device, audit)
    for name, table in temporal.items():
        if name == "predictions": table.to_parquet(paths.work / "temporal_outer_fold_predictions.parquet", index=False)
        else: table.to_csv(paths.work / f"temporal_{name}.csv", index=False)
    mlp_selection = global_mlp_selection(temporal["mlp_candidates"])
    gp_mean_selection = global_gp_selection(temporal["gp_runs"], "mean")
    gp_prob_selection = global_gp_selection(temporal["gp_runs"], "prob")
    mlp_selection.to_csv(paths.work / "global_mlp_selection.csv", index=False)
    gp_mean_selection.to_csv(paths.work / "global_gp_mean_selection.csv", index=False)
    gp_prob_selection.to_csv(paths.work / "global_gp_probabilistic_selection.csv", index=False)
    progress("[STAGE] starting exact-GP approximation diagnostic")
    exact = exact_gp_diagnostic(frame, full, states, paths, args, device)
    exact.to_csv(paths.work / "exact_gp_subset_diagnostic.csv", index=False)

    require(paths.spatial_assignments, "Frozen spatial assignments", audit)
    assignments = pd.read_csv(paths.spatial_assignments)
    audit.hard(assignments["cell_id"].nunique() == EXPECTED_CELLS, "Spatial assignments retain every cell")
    retained_ids = set(frame.loc[frame["forensic_eligible"], "cell_id"].astype(str).unique())
    fold_retention = assignments.assign(
        retained_forensic=assignments["cell_id"].astype(str).isin(retained_ids)
    ).groupby("spatial_fold").agg(
        assigned_cells=("cell_id", "size"),
        retained_cells=("retained_forensic", "sum"),
    ).reset_index()
    fold_retention["retention_fraction"] = fold_retention["retained_cells"] / fold_retention["assigned_cells"]
    fold_retention.to_csv(paths.work / "history_cell_retention_by_spatial_fold.csv", index=False)
    audit.hard(
        len(fold_retention) == 4
        and int(fold_retention["retained_cells"].min()) >= 100
        and float(fold_retention["retention_fraction"].min()) >= args.min_cell_retention,
        f"Every frozen spatial fold retains at least {args.min_cell_retention:.0%} of its cells and at least 100 cells",
        str(fold_retention.to_dict(orient="records")),
    )
    progress("[STAGE] starting frozen blocked-spatial confirmation")
    spatial = spatial_evaluation(frame, full, states, assignments, mlp_selection, gp_mean_selection, gp_prob_selection, paths, args, device, audit)
    spatial["predictions"].to_parquet(paths.work / "spatial_forensic_predictions.parquet", index=False)
    spatial["metrics"].to_csv(paths.work / "spatial_forensic_metrics.csv", index=False)
    spatial["probabilistic_metrics"].to_csv(paths.work / "spatial_forensic_probabilistic_metrics.csv", index=False)
    spatial["runs"].to_csv(paths.work / "spatial_forensic_training_runs.csv", index=False)
    spatial["bootstrap"].to_csv(paths.work / "spatial_forensic_bootstrap.csv", index=False)
    spatial["target_scales"].to_csv(paths.work / "spatial_target_scales.csv", index=False)

    progress("[STAGE] writing diagnostics, plots, report and manifest")
    make_plots(forensics, temporal, exact, spatial, states, paths.work)
    write_captions(paths.work)
    figures = list((paths.work / "figures").glob("*.png"))
    audit.hard(len(figures) == 5, "Exactly five supervisor-ready figures were generated", f"count={len(figures)}")

    tm_eval = temporal["metrics"].query("split == 'evaluation' and target == '__macro__'").groupby("model")["nrmse"].mean().to_dict()
    sp_macro = spatial["bootstrap"].query("target == '__macro__'").set_index("model").to_dict(orient="index")
    gp_capacity = temporal["gp_runs"].groupby("inducing_points")["best_validation_nll"].median().to_dict()
    exact_pivot = exact.pivot(index="target", columns="model", values="nll") if not exact.empty else pd.DataFrame()
    approximation_gap = float((exact_pivot["svgp_subset_m192"] - exact_pivot["exact_gp_subset"]).median()) if not exact.empty else math.nan
    report = {
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "project_root": str(root),
        "protocol": prereg,
        "inputs": {
            "transitions_eligible": metadata(paths.transitions),
            "transitions_all_history_source": metadata(paths.transitions_all),
            "schema": metadata(paths.schema),
            "dataset_report": metadata(paths.dataset_report),
            "spatial_assignments": metadata(paths.spatial_assignments),
        },
        "feature_counts": {"base13": len(base), "history": len(full)},
        "state_targets": states,
        "forensic_rows": int(frame["forensic_eligible"].sum()),
        "forensic_cells": int(frame.loc[frame["forensic_eligible"], "cell_id"].nunique()),
        "forensic_cell_retention_fraction": float(frame.loc[frame["forensic_eligible"], "cell_id"].nunique() / EXPECTED_CELLS),
        "temporal_outer_macro_nrmse": tm_eval,
        "spatial_macro_skill_vs_history_ols": sp_macro,
        "gp_capacity_median_validation_nll": {str(k): v for k, v in gp_capacity.items()},
        "exact_minus_svgp_diagnostic": {"median_svgp_nll_minus_exact_nll": approximation_gap},
        "automatic_diagnosis": {
            "data_alignment_or_finiteness_failure": False,
            "history_improves_ols": bool(tm_eval.get("ols_history", math.inf) < tm_eval.get("ols_base13", -math.inf)),
            "independent_mlp_beats_history_ols_temporally": bool(tm_eval.get("independent_mlp", math.inf) < tm_eval.get("ols_history", -math.inf)),
            "residual_gp_beats_history_ols_temporally": bool(tm_eval.get("residual_svgp_mean", math.inf) < tm_eval.get("ols_history", -math.inf)),
            "independent_mlp_beats_history_ols_spatially": bool(sp_macro.get("independent_mlp", {}).get("ci_2_5", -1) > 0),
            "residual_gp_beats_history_ols_spatially": bool(sp_macro.get("residual_svgp_mean", {}).get("ci_2_5", -1) > 0),
            "higher_inducing_capacity_improves_nll": bool(gp_capacity.get(max(args.gp_inducing_points), math.inf) < gp_capacity.get(min(args.gp_inducing_points), -math.inf)),
            "material_sparse_approximation_gap": bool(approximation_gap > 0.02) if np.isfinite(approximation_gap) else None,
        },
        "interpretation_contract": {
            "2024_2025_remain_excluded": True,
            "spatial_2023_is_development_evidence_not_new_test": True,
            "no_action_or_causal_claim": True,
            "next_step_requires_scientific_review": True,
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__, "gpytorch": gpytorch.__version__, "device": str(device), "threads": args.threads, "runtime_revision": RUNTIME_REVISION},
        "checks": audit.checks,
        "warnings": audit.warnings,
    }
    (paths.work / "forensic_respecification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = output_manifest(paths.work)
    (paths.work / "output_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    atomic_publish(paths.work, paths.output)
    print("\n" + "=" * 100)
    print("PREREGISTERED FORENSIC WORLD-MODEL RE-SPECIFICATION COMPLETE")
    print("=" * 100)
    print(f"Output directory: {paths.output}")
    print("Outer-fold macro NRMSE:")
    for model, value in sorted(tm_eval.items(), key=lambda item: item[1]):
        print(f"  {model}: {value:.6f}")
    print("Blocked-spatial macro skill versus history OLS:")
    for model, values in sp_macro.items():
        print(f"  {model}: {values['skill_vs_ols']:.4f} [{values['ci_2_5']:.4f}, {values['ci_97_5']:.4f}]")
    print(f"Warnings: {len(audit.warnings)}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
