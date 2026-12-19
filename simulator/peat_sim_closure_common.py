#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

try:
    import gpytorch
except ImportError:
    gpytorch = None

SCRIPT_VERSION = "2026-08-17-peat-sim-final-question-closure-common-v1"
PROJECT_DEFAULT = Path(os.environ.get("PEAT_SIM_ROOT", str(Path(__file__).resolve().parent)))
OUT_NAME = "final_question_closure_20260817"
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
Q1_CELLS = (
    "E400000_N435000", "E410000_N358000", "E431000_N369000",
    "E415000_N440000", "E410000_N372000", "E413000_N360000",
)
MODEL_FREE_TRAIN_CELLS = (
    "E400000_N435000", "E396000_N360000", "E410000_N358000", "E413000_N374000",
    "E431000_N369000", "E430000_N368000", "E415000_N440000", "E428000_N393000",
    "E410000_N372000", "E423000_N381000", "E413000_N360000", "E419000_N372000",
)
MODEL_FREE_EVAL_CELLS = (
    "E416000_N374000", "E399000_N407000", "E402000_N370000",
    "E409000_N396000", "E426000_N368000", "E414000_N373000",
)
MODEL_FREE_BUDGETS = (1000, 2500, 5000, 10000, 25000)
MODEL_FREE_SEEDS = (20260813, 20261813, 20262813)
PRODUCTION_PARTICLES = 2048
SEQUENCE_BATCH_SIZE = 4
BOOTSTRAP_REPS = 5000


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(*parts: Any) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def configure(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    threads = max(1, int(threads))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(threads)
    torch.set_num_threads(threads)


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def root_out(root: Path) -> tuple[Path, Path, Path]:
    out = root / "outputs" / OUT_NAME
    work = out / ".work"
    review = out / "review"
    return out, work, review


def fraction_slug(frac: float) -> str:
    return f"f{int(round(frac * 100)):03d}"


def load_p22(root: Path) -> Any:
    return load_module(root / "run_peat_sim_gp_native_steps4_7_20260812.py", f"peat_sim_p22_{os.getpid()}")


def p22_args(root: Path, *, threads: int = 2, prediction_batch_size: int = 4096) -> tuple[Any, argparse.Namespace]:
    p22 = load_p22(root)
    old = sys.argv[:]
    old_env = os.environ.get("PEAT_SIM_ROOT")
    try:
        os.environ["PEAT_SIM_ROOT"] = str(root)
        sys.argv = [str(root / "run_peat_sim_gp_native_steps4_7_20260812.py"), "status"]
        args = p22.parse_args()
    finally:
        sys.argv = old
        if old_env is None:
            os.environ.pop("PEAT_SIM_ROOT", None)
        else:
            os.environ["PEAT_SIM_ROOT"] = old_env
    args.threads = int(threads)
    args.prediction_batch_size = int(prediction_batch_size)
    args.sequence_batch_size = SEQUENCE_BATCH_SIZE
    return p22, args


def load_full_ctx(root: Path, device: torch.device, *, threads: int = 2, prediction_batch_size: int = 4096) -> tuple[Any, argparse.Namespace, Any]:
    p22, args = p22_args(root, threads=threads, prediction_batch_size=prediction_batch_size)
    step5 = p22.load_json(args.step5_dir / "01_step5_integrated_parity_report.json")
    if step5.get("status") != "PASS_STEP5_INTEGRATED_PARITY":
        raise RuntimeError("Final GP-native integrated parity is not PASS")
    ctx = p22.load_runtime_context(args, device)
    ctx.parameters = dict(ctx.parameters)
    ctx.parameters["sequence_batch_size"] = SEQUENCE_BATCH_SIZE
    return p22, args, ctx


def load_modelling_stack(root: Path, *, threads: int = 2) -> tuple[Any, Any, Any, Any, Any, pd.DataFrame, list[str], list[str], list[str], list[str]]:
    repair = load_module(root / "run_peat_sim_bounded_gp_repair_v1_20260811.py", f"peat_sim_repair_{os.getpid()}")
    core = load_module(root / "run_forensic_world_model_respecification_fixed_v4_plot_duplicate_labels_resume.py", f"peat_sim_core_{os.getpid()}")
    closure = load_module(root / "final_observational_world_model_closure_v1_fixed_v3_rollout_finite_resume.py", f"peat_sim_closure_{os.getpid()}")
    
    
    
    closure.__CORE__ = core

    if (
        getattr(closure, "__CORE__", None) is not core
        or not callable(getattr(core, "inducing_points", None))
    ):
        raise RuntimeError(
            "Failed to wire forensic core into observational closure module"
        )
    
    
    
    addendum = load_module(root / "observational_world_model_bounded_addendum_and_freeze_v1.py", f"peat_sim_addendum_{os.getpid()}")
    paths = core.Paths.make(root, "observational-world-model-closure-v1", "observational-stress-tests-v1")
    _, work, _ = root_out(root)
    scratch = work / "shared_history_build"
    scratch.mkdir(parents=True, exist_ok=True)
    paths = paths.__class__(**{**paths.__dict__, "work": scratch, "output": scratch / "unused_output"})
    audit = closure.Audit()
    frame, schema, dataset_report, base, full, states, forcing = core.build_history_frame(
        paths, audit, SimpleNamespace(min_cell_retention=0.90)
    )
    return repair, core, closure, addendum, paths, frame, base, full, states, forcing


def selected_gp_and_baseline_specs(root: Path, repair: Any, closure: Any, states: list[str]) -> dict[str, Any]:
    wm = root / "data/processed/world-models"
    repair_report = json.loads((wm / "observational-world-model-gp-repair-v1/01_gp_repair_report.json").read_text())
    closure_report = json.loads((wm / "observational-world-model-closure-v1/closure_report.json").read_text())
    addendum_report = json.loads((wm / "observational-world-model-closure-addendum-v1/addendum_report.json").read_text())
    mean = {k: str(v) for k, v in repair_report["selected_models"]["gp_mean_repaired"].items()}
    prob = {k: str(v) for k, v in repair_report["selected_models"]["gp_prob_repaired"].items()}
    original_linear = repair.selected_map(closure_report, "linear", states)
    affected = set(map(str, repair_report["affected_targets"]))
    ridge_summary = addendum_report["ridge_boundary_summary"]
    baselines: dict[str, dict[str, Any]] = {}
    for target in states:
        if target in affected:
            name = str(ridge_summary["targets"][target]["extended_best_candidate"])
            alphas = list(map(float, repair.EXPECTED_EXTENDED_ALPHAS))
        else:
            name = str(original_linear[target])
            alphas = list(map(float, repair.ORIGINAL_RIDGE_ALPHAS))
        baselines[target] = {"name": name, "alpha_grid": alphas}
    return {"mean": mean, "prob": prob, "baselines": baselines, "affected_targets": sorted(affected)}


def build_nested_cell_subsets(root: Path, frame: pd.DataFrame, closure: Any) -> dict[str, Any]:
    fold = closure.TEMPORAL_FOLDS[2]
    idx = closure.temporal_indices(frame, fold)
    train_rows = frame.iloc[idx["train"]][["cell_id"]].copy()
    cells = sorted(train_rows["cell_id"].astype(str).unique())
    spatial_path = root / "data/processed/world-models/observational-stress-tests-v1/spatial_fold_assignments.csv"
    if spatial_path.is_file():
        spatial = pd.read_csv(spatial_path, low_memory=False)
        ccol = "cell_id"
        fcol = next((c for c in ("spatial_fold", "fold", "block") if c in spatial.columns), None)
        if fcol is None:
            groups = {"all": cells}
        else:
            spatial[ccol] = spatial[ccol].astype(str)
            groups = {
                str(g): sorted(set(df[ccol]).intersection(cells))
                for g, df in spatial.groupby(fcol, sort=True)
            }
    else:
        groups = {"all": cells}
    ordered: dict[str, list[str]] = {}
    for g, members in groups.items():
        ordered[g] = sorted(members, key=lambda c: (stable_seed("q23-cell-order", c), c))
    result: dict[str, Any] = {"full_training_cells": len(cells), "fractions": {}}
    previous: set[str] = set()
    for frac in FRACTIONS:
        chosen: set[str] = set()
        for g, members in ordered.items():
            if frac >= 1.0:
                k = len(members)
            else:
                k = max(1, int(math.floor(frac * len(members))))
            chosen.update(members[:k])
        if not previous.issubset(chosen):
            raise RuntimeError("Training fractions are not nested")
        previous = chosen
        row_count = int(frame.iloc[idx["train"]]["cell_id"].astype(str).isin(chosen).sum())
        result["fractions"][fraction_slug(frac)] = {
            "fraction": frac,
            "cells": sorted(chosen),
            "cell_count": len(chosen),
            "row_count": row_count,
            "cell_fraction_realised": len(chosen) / max(len(cells), 1),
            "row_fraction_realised": row_count / max(len(idx["train"]), 1),
        }
    return result


def baseline_to_json(bundle: Any) -> dict[str, Any]:
    scaler = bundle.scaler
    est = bundle.estimator
    return {
        "name": str(bundle.name),
        "feature_set": str(bundle.feature_set),
        "alpha": None if bundle.alpha is None else float(bundle.alpha),
        "x_mean": np.asarray(scaler.mean_, float).tolist(),
        "x_scale": np.where(np.abs(np.asarray(scaler.scale_, float)) > 1e-15, np.asarray(scaler.scale_, float), 1.0).tolist(),
        "coef": np.asarray(est.coef_, float).reshape(-1).tolist(),
        "intercept": float(np.asarray(est.intercept_).reshape(-1)[0]),
    }


def json_to_frozen_baseline(p22: Any, payload: Mapping[str, Any]) -> Any:
    return p22.FrozenBaseline(
        feature_set=str(payload["feature_set"]),
        x_mean=np.asarray(payload["x_mean"], float),
        x_scale=np.asarray(payload["x_scale"], float),
        coef=np.asarray(payload["coef"], float),
        intercept=float(payload["intercept"]),
    )


def combine_probabilistic(means: Sequence[np.ndarray], variances: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stack = np.stack(list(means), axis=0)
    mean = stack.mean(axis=0)
    variance = np.mean(np.stack(list(variances), axis=0) + stack**2, axis=0) - mean**2
    return mean, np.maximum(variance, 1e-12)


def gaussian_nll(y: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(var, float), 1e-12)
    return 0.5 * (np.log(2 * np.pi * v) + (np.asarray(y, float) - np.asarray(mean, float))**2 / v)


def nearest_corr(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, float)
    c = (c + c.T) / 2
    vals, vecs = np.linalg.eigh(c)
    vals = np.maximum(vals, 1e-8)
    c = (vecs * vals) @ vecs.T
    d = np.sqrt(np.maximum(np.diag(c), 1e-12))
    c = c / np.outer(d, d)
    np.fill_diagonal(c, 1.0)
    return (c + c.T) / 2


def bootstrap_mean(values: Sequence[float], reps: int = BOOTSTRAP_REPS, seed: int = 20260817) -> tuple[float, float]:
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(int(reps), len(x)))
    boot = x[idx].mean(axis=1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def make_fraction_ctx(root: Path, full_ctx: Any, p22: Any, frac: float, device: torch.device, *, require_uncertainty: bool = True) -> Any:
    if abs(frac - 1.0) < 1e-12:
        return full_ctx
    _, work, _ = root_out(root)
    d = work / "q23" / "fractions" / fraction_slug(frac)
    baselines: dict[str, Any] = {}
    mean_payloads: dict[str, list[dict[str, Any]]] = {}
    prob_payloads: dict[str, list[dict[str, Any]]] = {}
    for target in full_ctx.states:
        b = json.loads((d / target / "baseline.json").read_text())
        baselines[target] = json_to_frozen_baseline(p22, b)
        mean_payloads[target] = []
        prob_payloads[target] = []
        for seed_index in range(3):
            mp = torch.load(d / target / f"mean_seed{seed_index}.pt", map_location="cpu", weights_only=False)
            pp = torch.load(d / target / f"prob_seed{seed_index}.pt", map_location="cpu", weights_only=False)
            mean_payloads[target].append(mp)
            prob_payloads[target].append(pp)
    if require_uncertainty:
        unc = np.load(d / "uncertainty_spec.npz", allow_pickle=False)
        variance_scales = np.asarray(unc["variance_scales"], float)
        process_excess_sd = np.asarray(unc["process_excess_sd"], float)
        residual_correlation = np.asarray(unc["residual_correlation"], float)
    else:
        variance_scales = np.ones(len(full_ctx.states), dtype=float)
        process_excess_sd = np.zeros(len(full_ctx.states), dtype=float)
        residual_correlation = np.eye(len(full_ctx.states), dtype=float)
    ctx = copy.copy(full_ctx)
    ctx.baselines = baselines
    ctx.gp_mean_payloads = mean_payloads
    ctx.gp_prob_payloads = prob_payloads
    ctx.variance_scales = variance_scales
    ctx.process_excess_sd = process_excess_sd
    ctx.residual_correlation = residual_correlation
    ctx.device = device
    ctx.parameters = dict(full_ctx.parameters)
    ctx.parameters["sequence_batch_size"] = SEQUENCE_BATCH_SIZE
    return ctx


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required files: " + "; ".join(missing))
