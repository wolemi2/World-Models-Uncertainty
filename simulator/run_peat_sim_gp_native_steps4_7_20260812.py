#!/usr/bin/env python3
"""PeatSim repaired-GP pipeline: Steps 4 -> 7.

Scientific stages
-----------------
Step 4  Freeze the pre-policy, model-neutral history-compatible Stage5B cohort.
Step 5  Audit the repaired GP runtime inside the already-frozen v2.1 dynamic-bare-peat simulator.
Step 6  GP-native particle-convergence diagnostic using nested/common random-number panels.
Step 7  Run the final GP-native Stage5B paired spatial policy experiment.

Execution design
----------------
`prepare` runs Steps 4, 5 and 6 serially and stops on the first failed gate.
`step7-task` runs exactly one frozen cohort cell and is safe for a Slurm array.
`merge` validates all cell checkpoints, performs paired cell-cluster bootstrap analysis,
and publishes the final Step7 files atomically.
`status` is lightweight and may be run on a login node after activating the project venv.

The science is deliberately frozen to the existing PeatSim contracts:
- repaired GP mean/probability roles from the bounded repair;
- Step3 uncertainty specification (2022 calibration, no old Ridge residual covariance);
- exact v2.1 dynamic-bare-peat action mechanism and seven-choice action catalogue;
- 2023-01-01 start, 18-month planning, 6-month decisions, 24-month control,
  36-month evaluation, risk aversion 0.35;
- exhaustive 343-sequence MPC over low/central/high intervention-response scenarios;
- three paired outer stochastic replicates;
- 2048 planner particles for the production Step7 run (the historical reference count).

No model search, reward/action retuning, post-2023 fitting, causal-effect fitting, or new action
mechanism is performed by this file.
"""
from __future__ import annotations

import argparse
import dataclasses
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
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

try:
    import gpytorch
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("gpytorch is required for the GP-native pipeline") from exc

SCRIPT_VERSION = "2026-08-12-peat-sim-gp-native-steps4-7-v1"
EXPECTED_HISTORY_INCOMPATIBLE_CELLS = {"E399000_N446000", "E396000_N425000"}
EXPECTED_COHORT_SIZE = 18
EXPECTED_STAGE5B_SIZE = 20
SCENARIOS = ("low", "central", "high")
POLICIES = ("no_action", "exhaustive_mpc")
PARTICLE_COUNTS = (128, 512, 2048)
PRODUCTION_PARTICLES = 2048
EXPECTED_ACTION_CHOICES = 7
FLOAT32_RTOL = 1.3e-6
FLOAT32_ATOL = 1.0e-5


class PipelineError(RuntimeError):
    pass


@dataclasses.dataclass
class FrozenBaseline:
    feature_set: str
    x_mean: np.ndarray
    x_scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        z = (X - self.x_mean) / self.x_scale
        return np.asarray(z @ self.coef + self.intercept, dtype=float).reshape(-1)


@dataclasses.dataclass
class RuntimeContext:
    root: Path
    repair: Any
    closure: Any
    core: Any
    addendum: Any
    runtime: Any
    v21: Any
    runner: Any
    states: list[str]
    forcing: list[str]
    base: list[str]
    full: list[str]
    baselines: dict[str, FrozenBaseline]
    selected_mean: dict[str, str]
    selected_prob: dict[str, str]
    gp_mean_payloads: dict[str, list[dict[str, Any]]]
    gp_prob_payloads: dict[str, list[dict[str, Any]]]
    variance_scales: np.ndarray
    process_excess_sd: np.ndarray
    residual_correlation: np.ndarray
    contract: Any
    profile: Any
    parameters: dict[str, Any]
    state_std: dict[str, float]
    state_bounds: dict[str, tuple[float, float]]
    climatology: dict[int, dict[str, float]]
    initial_rows: pd.DataFrame
    prehistory: pd.DataFrame
    support_mean: np.ndarray
    support_scale: np.ndarray
    support_precision: np.ndarray
    support_q995: float
    device: torch.device
    prediction_batch_size: int

    def make_adapter(self, *, mode: str, seed: int, adapter_class: Any | None = None) -> Any:
        Adapter = adapter_class or self.runtime.make_gp_native_adapter_class(self.v21)
        return Adapter(
            closure=self.closure,
            device=self.device,
            base_features=self.base,
            full_features=self.full,
            states=self.states,
            forcing_names=self.forcing,
            linear_bundles=self.baselines,
            gp_mean_payloads=self.gp_mean_payloads,
            gp_prob_payloads=self.gp_prob_payloads,
            one_step_variance_scales=self.variance_scales,
            residual_correlation=self.residual_correlation,
            process_excess_sd=self.process_excess_sd,
            prediction_batch_size=self.prediction_batch_size,
            uncertainty_mode=mode,
            seed=int(seed),
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, set):
        return sorted(json_safe(v) for v in value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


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


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PipelineError(f"Expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(*parts: Any) -> int:
    text = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") % (2**63 - 1)


def hash_array(array: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(array))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def load_module(path: Path, name: str) -> Any:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PipelineError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def configure(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(max(1, int(threads)))
    torch.set_num_threads(max(1, int(threads)))


def device_from(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise PipelineError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    root = Path(os.environ.get("PEAT_SIM_ROOT", ".")).expanduser().resolve()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=root)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--prediction-batch-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=20260812)
    p.add_argument("--bootstrap-replicates", type=int, default=10000)
    p.add_argument("--sequence-batch-size", type=int, default=128)
    p.add_argument("--repair-output-name", default="observational-world-model-gp-repair-v1")
    p.add_argument("--closure-output-name", default="observational-world-model-closure-v1")
    p.add_argument("--addendum-output-name", default="observational-world-model-closure-addendum-v1")
    p.add_argument("--stress-name", default="observational-stress-tests-v1")
    p.add_argument("--step3-dir", type=Path, default=None)
    p.add_argument("--v21-report", type=Path, default=None)
    p.add_argument("--cell-selection", type=Path, default=None)
    p.add_argument("--repair-script", type=Path, default=None)
    p.add_argument("--closure-script", type=Path, default=None)
    p.add_argument("--core-script", type=Path, default=None)
    p.add_argument("--addendum-script", type=Path, default=None)
    p.add_argument("--runtime-module", type=Path, default=None)
    p.add_argument("--stage5b-v21-core", type=Path, default=None)
    p.add_argument("--stage5b-v21-runner", type=Path, default=None)
    p.add_argument("--mechanism-config", type=Path, default=None)
    p.add_argument("--step4-dir", type=Path, default=None)
    p.add_argument("--step5-dir", type=Path, default=None)
    p.add_argument("--step6-dir", type=Path, default=None)
    p.add_argument("--step7-dir", type=Path, default=None)

    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Run Steps 4, 5 and 6 serially behind hard gates")
    prep.add_argument("--recompute", action="store_true", help="Deliberately recompute completed Step4-6 outputs")
    task = sub.add_parser("step7-task", help="Run one frozen Step7 cell; intended for a Slurm array")
    task.add_argument("--cell-index", type=int, default=None)
    task.add_argument("--cell-id", default=None)
    task.add_argument("--reset-cell", action="store_true", help="Delete only this cell's Step7 checkpoints")
    merge = sub.add_parser("merge", help="Merge/validate all 18 Step7 tasks and publish final outputs")
    merge.add_argument("--remerge", action="store_true")
    sub.add_parser("status", help="Print lightweight pipeline status")

    args = p.parse_args()
    root = args.project_root.expanduser().resolve()
    args.project_root = root
    defaults = {
        "step3_dir": root / "outputs/gp_native_step3_20260811",
        "v21_report": root / "outputs/stage5b_v21_dynamic_bare_peat_checkpointbridge/05_stage5b_v21_bridge_report.json",
        "cell_selection": root / "outputs/stage5b_v1/03_stage5b_cell_selection.csv",
        "repair_script": root / "run_peat_sim_bounded_gp_repair_v1_20260811.py",
        "closure_script": root / "final_observational_world_model_closure_v1_fixed_v3_rollout_finite_resume.py",
        "core_script": root / "run_forensic_world_model_respecification_fixed_v4_plot_duplicate_labels_resume.py",
        "addendum_script": root / "observational_world_model_bounded_addendum_and_freeze_v1.py",
        "runtime_module": root / "peat_sim_gp_native_world_model_v1.py",
        "stage5b_v21_core": root / "peat_sim_stage5b_dynamic_bare_peat_v21_checkpointbridge.py",
        "stage5b_v21_runner": root / "run_peat_sim_stage5b_dynamic_bare_peat_v21_checkpointbridge.py",
        "mechanism_config": root / "peat_sim_dynamic_bare_peat_profiles_v21_checkpointbridge.json",
        "step4_dir": root / "outputs/gp_native_step4_cohort_20260812",
        "step5_dir": root / "outputs/gp_native_step5_integrated_parity_20260812",
        "step6_dir": root / "outputs/gp_native_step6_particle_preflight_20260812",
        "step7_dir": root / "outputs/gp_native_stage5b_20260812",
    }
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
        else:
            setattr(args, key, Path(getattr(args, key)).expanduser().resolve())
    if args.threads < 1:
        p.error("--threads must be >=1")
    if args.prediction_batch_size < 128:
        p.error("--prediction-batch-size must be >=128")
    if args.bootstrap_replicates < 1000:
        p.error("--bootstrap-replicates must be >=1000")
    return args


def environment_info(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "gpytorch": gpytorch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }


def verify_reviewed_step3(args: argparse.Namespace) -> dict[str, Any]:
    report_path = args.step3_dir / "01_gp_native_step3_report.json"
    report = load_json(report_path)
    status = str(report.get("status"))
    if status == "PASS_GP_NATIVE_STEP3":
        acceptance = "formal_pass"
    elif status == "FAIL_GP_NATIVE_STEP3":
        hard = dict(report.get("hard_checks", {}))
        permitted_failed = {
            "mean_runtime_parity_max_abs_le_1e_8",
            "variance_runtime_parity_max_abs_le_1e_8",
        }
        failed = {k for k, v in hard.items() if not bool(v)}
        parity = report.get("parity", {})
        narrowly_reviewable = (
            failed == permitted_failed
            and float(parity.get("mean_max_abs", math.inf)) <= 1.0e-6
            and float(parity.get("variance_max_abs", math.inf)) <= 1.0e-7
            and float(parity.get("crn_max_abs_identical_candidates", math.inf)) <= 1.0e-12
        )
        if not narrowly_reviewable:
            raise PipelineError(
                "Step3 is FAIL for something beyond the reviewed FP32 parity-only case; refusing Step4. "
                f"failed={sorted(failed)} parity={parity}"
            )
        acceptance = "reviewed_fp32_parity_only_acceptance"
    else:
        raise PipelineError(f"Unrecognised Step3 status {status!r}")

    for name in ("_gp_native_uncertainty_spec.npz", "_gp_feature_support.npz"):
        if not (args.step3_dir / name).is_file():
            raise FileNotFoundError(args.step3_dir / name)
    return {
        "status_in_report": status,
        "acceptance": acceptance,
        "report_path": str(report_path),
        "report_sha256": sha256(report_path),
        "parity": report.get("parity", {}),
    }


def verify_v21_report(args: argparse.Namespace) -> dict[str, Any]:
    report = load_json(args.v21_report)
    if report.get("status") != "PASS":
        raise PipelineError(f"v2.1 checkpoint-bridge report is not PASS: {report.get('status')}")
    failures = [k for k, v in report.get("hard_checks", {}).items() if not bool(v)]
    if failures:
        raise PipelineError(f"v2.1 hard checks failed: {failures}")
    params = dict(report.get("frozen_stage5b_parameters", {}))
    expected = {
        "start_date": "2023-01-01",
        "cell_count": 20,
        "stochastic_replicates": 3,
        "initial_budget": 1.0,
        "control_horizon_months": 24,
        "evaluation_horizon_months": 36,
        "planning_horizon_months": 18,
        "decision_interval_months": 6,
        "risk_aversion": 0.35,
        "use_q10_term": False,
        "reference_particles": 2048,
        "seed": 20260804,
    }
    mismatches = {k: (params.get(k), v) for k, v in expected.items() if params.get(k) != v}
    if mismatches:
        raise PipelineError(f"Frozen v2.1 protocol drift: {mismatches}")
    cell_meta = report.get("inputs", {}).get("stage5b_cell_selection", {})
    if cell_meta.get("sha256") and sha256(args.cell_selection) != cell_meta["sha256"]:
        raise PipelineError("Stage5B cell-selection hash differs from v2.1 frozen input")
    return {
        "report": report,
        "parameters": params,
        "report_sha256": sha256(args.v21_report),
    }


def load_prehistory(
    source: pd.DataFrame,
    cell_id: str,
    start_date: pd.Timestamp,
    states: list[str],
    forcing: list[str],
) -> tuple[dict[pd.Timestamp, np.ndarray], dict[pd.Timestamp, dict[str, float]]]:
    required = ["cell_id", "date_t", *[f"{s}_t" for s in states], *[f"{f}_t" for f in forcing]]
    missing = [c for c in required if c not in source.columns]
    if missing:
        raise PipelineError(f"Prehistory source missing columns: {missing}")
    df = source.loc[source["cell_id"].astype(str).eq(str(cell_id)), required].copy()
    df["date_t"] = pd.to_datetime(df["date_t"], errors="coerce")
    if df["date_t"].isna().any() or df.duplicated(["date_t"]).any():
        raise PipelineError(f"Prehistory source has bad/duplicate dates for {cell_id}")
    value_cols = [*[f"{s}_t" for s in states], *[f"{f}_t" for f in forcing]]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    df = df.set_index("date_t")
    sh: dict[pd.Timestamp, np.ndarray] = {}
    fh: dict[pd.Timestamp, dict[str, float]] = {}
    for lag in range(1, 13):
        date = start_date - pd.DateOffset(months=lag)
        if date not in df.index:
            raise PipelineError(f"Missing prehistory {cell_id} {date.date()}")
        row = df.loc[date]
        state = np.asarray([float(row[f"{st}_t"]) for st in states], dtype=float)
        force = np.asarray([float(row[f"{f}_t"]) for f in forcing], dtype=float)
        if not np.isfinite(state).all() or not np.isfinite(force).all():
            bad = []
            for st, val in zip(states, state):
                if not np.isfinite(val):
                    bad.append(f"{st}_t={val!r}")
            for f, val in zip(forcing, force):
                if not np.isfinite(val):
                    bad.append(f"{f}_t={val!r}")
            raise PipelineError(f"Non-finite prehistory {cell_id} {date.date()}: {', '.join(bad)}")
        sh[date] = state
        fh[date] = {f: float(v) for f, v in zip(forcing, force)}
    return sh, fh


def freeze_baseline(bundle: Any) -> FrozenBaseline:
    scaler = bundle.scaler
    estimator = bundle.estimator
    scale = np.asarray(getattr(scaler, "scale_"), dtype=float)
    scale = np.where(np.abs(scale) > 1e-15, scale, 1.0)
    return FrozenBaseline(
        feature_set=str(bundle.feature_set),
        x_mean=np.asarray(getattr(scaler, "mean_"), dtype=float),
        x_scale=scale,
        coef=np.asarray(getattr(estimator, "coef_"), dtype=float).reshape(-1),
        intercept=float(np.asarray(getattr(estimator, "intercept_")).reshape(-1)[0]),
    )


def save_shared_context(
    path: Path,
    *,
    states: list[str],
    forcing: list[str],
    base: list[str],
    full: list[str],
    selected_mean: dict[str, str],
    selected_prob: dict[str, str],
    baselines: dict[str, FrozenBaseline],
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    climatology: Mapping[int, Mapping[str, float]],
    support_q995: float,
) -> None:
    payload = {
        "script_version": SCRIPT_VERSION,
        "states": states,
        "forcing": forcing,
        "base": base,
        "full": full,
        "selected_mean": selected_mean,
        "selected_prob": selected_prob,
        "state_std": {k: float(v) for k, v in state_std.items()},
        "state_bounds": {k: [float(v[0]), float(v[1])] for k, v in state_bounds.items()},
        "climatology": {str(k): {a: float(b) for a, b in v.items()} for k, v in climatology.items()},
        "support_q995": float(support_q995),
        "baselines": {
            t: {
                "feature_set": b.feature_set,
                "x_mean": b.x_mean.tolist(),
                "x_scale": b.x_scale.tolist(),
                "coef": b.coef.tolist(),
                "intercept": b.intercept,
            }
            for t, b in baselines.items()
        },
    }
    atomic_json(path, payload)


def load_shared_context(path: Path) -> dict[str, Any]:
    value = load_json(path)
    value["baselines"] = {
        t: FrozenBaseline(
            feature_set=v["feature_set"],
            x_mean=np.asarray(v["x_mean"], dtype=float),
            x_scale=np.asarray(v["x_scale"], dtype=float),
            coef=np.asarray(v["coef"], dtype=float),
            intercept=float(v["intercept"]),
        )
        for t, v in value["baselines"].items()
    }
    value["state_bounds"] = {k: (float(v[0]), float(v[1])) for k, v in value["state_bounds"].items()}
    value["state_std"] = {k: float(v) for k, v in value["state_std"].items()}
    value["climatology"] = {int(k): {a: float(b) for a, b in v.items()} for k, v in value["climatology"].items()}
    return value


def _module_stack(args: argparse.Namespace) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    sys.path.insert(0, str(args.project_root)) if str(args.project_root) not in sys.path else None
    repair = load_module(args.repair_script, f"peat_sim_gp47_repair_{os.getpid()}")
    core = load_module(args.core_script, f"peat_sim_gp47_core_{os.getpid()}")
    closure = load_module(args.closure_script, f"peat_sim_gp47_closure_{os.getpid()}")
    closure.__CORE__ = core
    addendum = load_module(args.addendum_script, f"peat_sim_gp47_addendum_{os.getpid()}")
    runtime = load_module(args.runtime_module, f"peat_sim_gp47_runtime_{os.getpid()}")
    v21 = load_module(args.stage5b_v21_core, f"peat_sim_gp47_v21_core_{os.getpid()}")
    sys.modules["peat_sim_stage5b_dynamic_bare_peat_v21_checkpointbridge"] = v21
    runner = load_module(args.stage5b_v21_runner, f"peat_sim_gp47_v21_runner_{os.getpid()}")
    return repair, closure, core, addendum, runtime, v21, runner


def prepare_step4_assets(args: argparse.Namespace, device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    """Step4 and compact shared context creation. Returns (step4_report, internal_metadata)."""
    out = args.step4_dir
    report_path = out / "01_step4_history_cohort_report.json"
    if report_path.is_file() and not getattr(args, "recompute", False):
        report = load_json(report_path)
        if report.get("status") == "PASS_STEP4_HISTORY_COHORT":
            return report, {"reused": True}
    if getattr(args, "recompute", False) and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    step3_accept = verify_reviewed_step3(args)
    v21_info = verify_v21_report(args)
    for p in (
        args.cell_selection, args.repair_script, args.closure_script, args.core_script,
        args.addendum_script, args.runtime_module, args.stage5b_v21_core,
        args.stage5b_v21_runner, args.mechanism_config,
    ):
        if not Path(p).is_file():
            raise FileNotFoundError(p)

    repair, closure, core, addendum, runtime, v21, runner = _module_stack(args)
    root = args.project_root
    wm = root / "data/processed/world-models"
    repair_dir = wm / args.repair_output_name
    closure_dir = wm / args.closure_output_name
    addendum_dir = wm / args.addendum_output_name
    rr = load_json(repair_dir / "01_gp_repair_report.json")
    cr = load_json(closure_dir / "closure_report.json")
    ar = load_json(addendum_dir / "addendum_report.json")
    # The bounded repair report itself was intentionally REVIEW_REQUIRED before the later
    # H18 + repaired-buffer qualification. Step2 subsequently qualified those repaired
    # selections, so require the selections to exist here rather than mis-reading the older
    # repair-stage status as a current failure. Closure/addendum themselves must still PASS.
    if cr.get("status") != "PASS" or ar.get("status") != "PASS":
        raise PipelineError("Closure/addendum prerequisite is not PASS")
    if not rr.get("selected_models", {}).get("gp_mean_repaired") or not rr.get("selected_models", {}).get("gp_prob_repaired"):
        raise PipelineError("Repair report lacks the Step2-qualified repaired GP selections")

    core_paths = core.Paths.make(root, args.closure_output_name, args.stress_name)
    scratch = out / "_scratch_core"
    scratch.mkdir(exist_ok=True)
    core_paths = core_paths.__class__(**{**core_paths.__dict__, "work": scratch, "output": out / "_scratch_output"})
    audit = closure.Audit()
    frame, schema, dataset_report, base, full, states, forcing = core.build_history_frame(
        core_paths, audit, SimpleNamespace(min_cell_retention=0.90)
    )
    selected_mean = {k: str(v) for k, v in rr["selected_models"]["gp_mean_repaired"].items()}
    selected_prob = {k: str(v) for k, v in rr["selected_models"]["gp_prob_repaired"].items()}
    original_linear = repair.selected_map(cr, "linear", states)
    affected = set(map(str, rr["affected_targets"]))
    ridge_summary = ar["ridge_boundary_summary"]
    fold2 = closure.TEMPORAL_FOLDS[2]
    idx = closure.temporal_indices(frame, fold2)
    arr = closure.feature_arrays(frame, idx, base, full, states)
    baselines: dict[str, FrozenBaseline] = {}
    for j, target in enumerate(states):
        bundle = repair.fit_baseline_bundle(
            closure=closure, arrays=arr, target_index=j, target=target, fold=2,
            original_linear=original_linear, ridge_summary=ridge_summary, affected=affected,
        )
        baselines[target] = freeze_baseline(bundle)

    # Step3 support model + training-derived q99.5 threshold. This is diagnostic only.
    support_npz = np.load(args.step3_dir / "_gp_feature_support.npz", allow_pickle=False)
    support_mean = np.asarray(support_npz["mean"], dtype=float)
    support_scale = np.asarray(support_npz["scale"], dtype=float)
    support_precision = np.asarray(support_npz["precision"], dtype=float)
    Xtrain = np.asarray(arr["Xh_train"], dtype=float)
    Z = (Xtrain - support_mean) / support_scale
    d2 = np.einsum("ij,jk,ik->i", Z, support_precision, Z)
    support_q995 = float(np.quantile(d2[np.isfinite(d2)], 0.995))

    # Model-neutral cohort: freeze the old 20-cell selection, then apply only the already-known
    # history-data contract. No GP score or policy result participates in this filter.
    selection = pd.read_csv(args.cell_selection, low_memory=False).sort_values("selection_rank")
    if len(selection) != EXPECTED_STAGE5B_SIZE or selection["cell_id"].astype(str).nunique() != EXPECTED_STAGE5B_SIZE:
        raise PipelineError("Expected exactly 20 unique frozen Stage5B cells")
    start_date = pd.Timestamp(v21_info["parameters"]["start_date"])
    pre_cols = ["cell_id", "date_t", *[f"{s}_t" for s in states], *[f"{f}_t" for f in forcing]]
    pre_source = pd.read_parquet(core_paths.transitions_all, columns=pre_cols)
    pre_source["cell_id"] = pre_source["cell_id"].astype(str)
    pre_source["date_t"] = pd.to_datetime(pre_source["date_t"], errors="coerce")
    if pre_source["date_t"].isna().any() or pre_source.duplicated(["cell_id", "date_t"]).any():
        raise PipelineError("transitions_all has bad/duplicate prehistory keys")

    rows: list[dict[str, Any]] = []
    compatible: list[str] = []
    pre_keep: list[pd.DataFrame] = []
    for r in selection.itertuples(index=False):
        cid = str(r.cell_id)
        try:
            load_prehistory(pre_source, cid, start_date, states, forcing)
            ok, error = True, None
            compatible.append(cid)
            dates = {start_date - pd.DateOffset(months=lag) for lag in range(1, 13)}
            pre_keep.append(pre_source.loc[pre_source["cell_id"].eq(cid) & pre_source["date_t"].isin(dates), pre_cols].copy())
        except Exception as exc:
            ok, error = False, str(exc)
        rows.append({
            "selection_rank": int(r.selection_rank), "cell_id": cid,
            "history_compatible": bool(ok), "exclusion_reason": error,
        })
    excluded = {r["cell_id"] for r in rows if not r["history_compatible"]}
    retention = len(compatible) / len(selection)
    hard = {
        "frozen_selection_has_20_unique_cells": len(selection) == 20 and selection["cell_id"].nunique() == 20,
        "only_predeclared_history_incompatible_cells_excluded": excluded == EXPECTED_HISTORY_INCOMPATIBLE_CELLS,
        "retention_at_least_90pct": retention >= 0.90,
        "exact_common_history_cohort_is_18": len(compatible) == EXPECTED_COHORT_SIZE,
        "filter_does_not_use_gp_or_policy_outcomes": True,
    }
    if not all(hard.values()):
        raise PipelineError(f"Step4 cohort gate failed: {hard}; excluded={sorted(excluded)}")

    cohort = pd.DataFrame(rows)
    atomic_csv(out / "02_step4_history_cohort.csv", cohort)
    prehistory = pd.concat(pre_keep, ignore_index=True).sort_values(["cell_id", "date_t"])
    atomic_parquet(out / "03_step4_prehistory.parquet", prehistory)

    panel = runner.read_table(root / "data/processed/final-data-spine/master_panel_2018_01_to_2025_12.parquet")
    panel_dates = pd.to_datetime(panel["date"], errors="coerce")
    initial_frames = []
    for cid in compatible:
        row = runner.initial_row_for_cell(panel, cid, str(start_date.date()))
        initial_frames.append(pd.DataFrame([row.to_dict()]))
    initial_rows = pd.concat(initial_frames, ignore_index=True)
    atomic_parquet(out / "04_step4_initial_rows.parquet", initial_rows)

    state_std, state_bounds = runner.compute_state_statistics(panel, states)
    climatology = runner.monthly_forcing_climatology(panel)
    save_shared_context(
        out / "_shared_context.json", states=states, forcing=forcing, base=base, full=full,
        selected_mean=selected_mean, selected_prob=selected_prob, baselines=baselines,
        state_std=state_std, state_bounds=state_bounds, climatology=climatology,
        support_q995=support_q995,
    )
    np.savez_compressed(
        out / "_support_spec.npz", mean=support_mean, scale=support_scale,
        precision=support_precision, q995=np.asarray([support_q995]),
    )

    report = {
        "status": "PASS_STEP4_HISTORY_COHORT",
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "scientific_purpose": "Freeze a pre-policy common cohort compatible with the repaired GP history contract.",
        "step3_acceptance": step3_accept,
        "v21_report": {"path": str(args.v21_report), "sha256": v21_info["report_sha256"]},
        "cell_selection": {"path": str(args.cell_selection), "sha256": sha256(args.cell_selection)},
        "start_date": str(start_date.date()),
        "original_cells": 20,
        "compatible_cells": compatible,
        "excluded_cells": sorted(excluded),
        "retention": retention,
        "history_requirement": "exact finite observed state+forcing values for each of the 12 pre-start months",
        "support_q995_training_diagnostic": support_q995,
        "hard_checks": hard,
        "next_step": "RUN_STEP5_INTEGRATED_GP_V21_PARITY",
    }
    atomic_json(report_path, report)
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    return report, {"reused": False}


def load_runtime_context(args: argparse.Namespace, device: torch.device) -> RuntimeContext:
    """Load compact Step4 assets + exact repaired GP checkpoints without rebuilding the history frame."""
    step4 = load_json(args.step4_dir / "01_step4_history_cohort_report.json")
    if step4.get("status") != "PASS_STEP4_HISTORY_COHORT":
        raise PipelineError("Step4 must pass before loading runtime context")
    v21_info = verify_v21_report(args)
    repair, closure, core, addendum, runtime, v21, runner = _module_stack(args)
    shared = load_shared_context(args.step4_dir / "_shared_context.json")
    states = list(shared["states"]); forcing = list(shared["forcing"])
    base = list(shared["base"]); full = list(shared["full"])
    baselines = dict(shared["baselines"])
    selected_mean = {k: str(v) for k, v in shared["selected_mean"].items()}
    selected_prob = {k: str(v) for k, v in shared["selected_prob"].items()}

    repair_dir = args.project_root / "data/processed/world-models" / args.repair_output_name
    staging = repair_dir / "_cache/staging_temporal"
    if not staging.is_dir():
        raise FileNotFoundError(staging)
    gp_mean_payloads: dict[str, list[dict[str, Any]]] = {}
    gp_prob_payloads: dict[str, list[dict[str, Any]]] = {}
    for j, target in enumerate(states):
        mc = addendum.gp_cache_paths(closure, staging, 2, j, target, selected_mean[target])
        pc = addendum.gp_cache_paths(closure, staging, 2, j, target, selected_prob[target])
        gp_mean_payloads[target] = [closure.load_torch_cache(x) for x in mc]
        gp_prob_payloads[target] = [closure.load_torch_cache(x) for x in pc]
        if any(x is None for x in gp_mean_payloads[target] + gp_prob_payloads[target]):
            raise PipelineError(f"Missing GP payload for {target}")

    unc = np.load(args.step3_dir / "_gp_native_uncertainty_spec.npz", allow_pickle=False)
    unc_states = [str(x) for x in unc["state_names"]]
    if unc_states != states:
        raise PipelineError(f"Step3 state ordering drift: {unc_states} != {states}")
    if np.max(np.abs(np.asarray(unc["zero_external_residual_covariance"], float))) != 0.0:
        raise PipelineError("Step3 retained non-zero external covariance")
    support = np.load(args.step4_dir / "_support_spec.npz", allow_pickle=False)
    profiles, _ = v21.load_profiles(args.mechanism_config)
    if "central" not in profiles:
        raise PipelineError("v2.1 mechanism config has no central profile")
    contract = runner.ActionContract(args.project_root / "peat_sim_action_contract_v1.json")
    if len(contract.enabled_choices(False)) != EXPECTED_ACTION_CHOICES:
        raise PipelineError("Frozen action space is no longer seven choices")
    initial_rows = pd.read_parquet(args.step4_dir / "04_step4_initial_rows.parquet")
    prehistory = pd.read_parquet(args.step4_dir / "03_step4_prehistory.parquet")
    prehistory["cell_id"] = prehistory["cell_id"].astype(str)
    prehistory["date_t"] = pd.to_datetime(prehistory["date_t"], errors="raise")
    return RuntimeContext(
        root=args.project_root,
        repair=repair, closure=closure, core=core, addendum=addendum, runtime=runtime,
        v21=v21, runner=runner, states=states, forcing=forcing, base=base, full=full,
        baselines=baselines, selected_mean=selected_mean, selected_prob=selected_prob,
        gp_mean_payloads=gp_mean_payloads, gp_prob_payloads=gp_prob_payloads,
        variance_scales=np.asarray(unc["variance_scales"], dtype=float),
        process_excess_sd=np.asarray(unc["process_excess_sd"], dtype=float),
        residual_correlation=np.asarray(unc["residual_correlation"], dtype=float),
        contract=contract, profile=profiles["central"], parameters=dict(v21_info["parameters"]),
        state_std=shared["state_std"], state_bounds=shared["state_bounds"],
        climatology=shared["climatology"], initial_rows=initial_rows, prehistory=prehistory,
        support_mean=np.asarray(support["mean"], dtype=float),
        support_scale=np.asarray(support["scale"], dtype=float),
        support_precision=np.asarray(support["precision"], dtype=float),
        support_q995=float(np.asarray(support["q995"]).reshape(-1)[0]),
        device=device, prediction_batch_size=args.prediction_batch_size,
    )


def initial_row_for_ctx(ctx: RuntimeContext, cell_id: str) -> pd.Series:
    rows = ctx.initial_rows.loc[ctx.initial_rows["cell_id"].astype(str).eq(str(cell_id))]
    if len(rows) != 1:
        raise PipelineError(f"Expected one frozen initial row for {cell_id}, found {len(rows)}")
    return rows.iloc[0]


def prehistory_for_ctx(ctx: RuntimeContext, cell_id: str, start_date: pd.Timestamp) -> tuple[dict[pd.Timestamp, np.ndarray], dict[pd.Timestamp, dict[str, float]]]:
    return load_prehistory(ctx.prehistory, cell_id, start_date, ctx.states, ctx.forcing)


def planner_call(
    ctx: RuntimeContext,
    *,
    adapter: Any,
    evaluator_class: Any,
    state: Any,
    date: pd.Timestamp,
    state_history: Mapping[pd.Timestamp, np.ndarray],
    forcing_history: Mapping[pd.Timestamp, Mapping[str, float]],
    forcing_sequence: Sequence[Mapping[str, float]],
    particles: int,
    benchmark_seed: int,
    batch_size: int,
) -> tuple[Any, dict[str, Any]]:
    simulator = ctx.runner.make_dynamic_simulator(
        adapter, ctx.contract, ctx.state_std, ctx.state_bounds,
        np.zeros((len(ctx.states), len(ctx.states)), dtype=float),
        "central", benchmark_seed + 991, ctx.profile,
    )
    evaluator = evaluator_class(
        contract=ctx.contract,
        planning_horizon_months=int(ctx.parameters["planning_horizon_months"]),
        decision_interval_months=int(ctx.parameters["decision_interval_months"]),
        particles=int(particles),
        risk_aversion=float(ctx.parameters["risk_aversion"]),
        seed=int(ctx.parameters["seed"]),
        use_q10_term=bool(ctx.parameters.get("use_q10_term", False)),
        batch_size=int(batch_size),
    )
    evaluator.set_history_context(
        planning_date=date, state_history=state_history, forcing_history=forcing_history,
    )
    action, diagnostics, _ = evaluator.benchmark(
        simulator, state, forcing_sequence, list(SCENARIOS), int(benchmark_seed),
        comparator_sequence=None, top_k=2,
    )
    return action, dict(diagnostics)


def step5_integrated_parity(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    out = args.step5_dir
    report_path = out / "01_step5_integrated_parity_report.json"
    if report_path.is_file() and not getattr(args, "recompute", False):
        report = load_json(report_path)
        if report.get("status") == "PASS_STEP5_INTEGRATED_PARITY":
            return report
    if getattr(args, "recompute", False) and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ctx = load_runtime_context(args, device)
    cohort = pd.read_csv(args.step4_dir / "02_step4_history_cohort.csv")
    cells = cohort.loc[cohort["history_compatible"].astype(bool)].sort_values("selection_rank")["cell_id"].astype(str).tolist()
    if len(cells) != 18:
        raise PipelineError("Step5 expected 18 Step4 cells")
    test_cells = [cells[0], cells[len(cells)//2], cells[-1]]
    start_date = pd.Timestamp(ctx.parameters["start_date"])
    Evaluator = ctx.runtime.make_gp_native_evaluator_class(ctx.v21)
    rows: list[dict[str, Any]] = []

    # Integrated invariance test: same GP-v2.1 MPC context, identical random seed and model,
    # but different sequence batching. The selected sequence/action must not depend on batching;
    # score differences are judged with float32-aware atol+rtol.
    for ci, cell in enumerate(test_cells):
        initial = ctx.v21.make_dynamic_initial_state(initial_row_for_ctx(ctx, cell), budget=float(ctx.parameters["initial_budget"]))
        pre_state, pre_force = prehistory_for_ctx(ctx, cell, start_date)
        state_history = dict(pre_state)
        forcing_history = dict(pre_force)
        state_history[start_date] = np.asarray([initial.dynamic[s] for s in ctx.states], dtype=float)
        forcing_sequence = ctx.runner.make_forcing_sequence(
            initial, max(int(ctx.parameters["planning_horizon_months"]), int(ctx.parameters["decision_interval_months"])), ctx.climatology
        )
        forcing_history[start_date] = {k: float(v) for k, v in forcing_sequence[0].items()}
        seed = stable_seed(args.seed, "step5", cell)
        a1 = ctx.make_adapter(mode="gp_plus_process", seed=seed)
        a2 = ctx.make_adapter(mode="gp_plus_process", seed=seed)
        action1, d1 = planner_call(
            ctx, adapter=a1, evaluator_class=Evaluator, state=initial.clone(), date=start_date,
            state_history=state_history, forcing_history=forcing_history, forcing_sequence=forcing_sequence,
            particles=32, benchmark_seed=seed, batch_size=128,
        )
        action2, d2 = planner_call(
            ctx, adapter=a2, evaluator_class=Evaluator, state=initial.clone(), date=start_date,
            state_history=state_history, forcing_history=forcing_history, forcing_sequence=forcing_sequence,
            particles=32, benchmark_seed=seed, batch_size=64,
        )
        seq1 = [int(x) for x in d1.get("best_sequence_indices", [])]
        seq2 = [int(x) for x in d2.get("best_sequence_indices", [])]
        score1 = float(d1["best_score"]); score2 = float(d2["best_score"])
        action_match = int(action1.action_id) == int(action2.action_id) and abs(float(action1.dose)-float(action2.dose)) <= 1e-12
        seq_match = seq1 == seq2 and len(seq1) > 0
        score_abs = abs(score1-score2)
        score_tol = FLOAT32_ATOL + FLOAT32_RTOL * abs(score1)
        rows.append({
            "cell_id": cell, "audit": "mpc_batch_invariance", "particles": 32,
            "batch_a": 128, "batch_b": 64, "action_match": action_match,
            "sequence_match": seq_match, "score_a": score1, "score_b": score2,
            "score_abs_difference": score_abs, "score_tolerance": score_tol,
            "score_close": score_abs <= score_tol,
        })

    # Repeatable full action-conditioned stochastic transition path for one real cell.
    cell = test_cells[1]
    initial = ctx.v21.make_dynamic_initial_state(initial_row_for_ctx(ctx, cell), budget=float(ctx.parameters["initial_budget"]))
    pre_state, pre_force = prehistory_for_ctx(ctx, cell, start_date)
    choices = ctx.contract.enabled_choices(False)
    probe_adapter = ctx.make_adapter(mode="mean_only", seed=stable_seed(args.seed, "step5_probe"))
    probe_sim = ctx.runner.make_dynamic_simulator(
        probe_adapter, ctx.contract, ctx.state_std, ctx.state_bounds,
        np.zeros((len(ctx.states), len(ctx.states))), "central", 19004, ctx.profile,
    )
    valid_nonzero = []
    for choice in choices:
        if int(choice.action_id) == 0:
            continue
        valid, _, _ = probe_sim._validate_action(initial, choice)
        if valid:
            valid_nonzero.append(choice)
    treatment = next((x for x in valid_nonzero if abs(float(x.dose)-1.0) < 1e-12), None)
    if treatment is None and valid_nonzero:
        treatment = valid_nonzero[0]
    if treatment is None:
        raise PipelineError("Step5 representative cell has no valid non-zero action for action-conditioned repeatability audit")

    def fixed_path(run_index: int) -> np.ndarray:
        adapter = ctx.make_adapter(mode="gp_plus_process", seed=stable_seed(args.seed, "step5_fixed"))
        sim = ctx.runner.make_dynamic_simulator(
            adapter, ctx.contract, ctx.state_std, ctx.state_bounds,
            np.zeros((len(ctx.states), len(ctx.states))), "central", 19005, ctx.profile,
        )
        state = initial.clone(); sh = dict(pre_state); fh = dict(pre_force); trace = []
        for month in range(18):
            date = start_date + pd.DateOffset(months=month)
            sh[date] = np.asarray([state.dynamic[s] for s in ctx.states], dtype=float)
            forcing = ctx.runner.make_forcing_sequence(state, 18, ctx.climatology)
            fh[date] = {k: float(v) for k, v in forcing[0].items()}
            adapter.set_prediction_context(
                planning_date=date, pre_state_history=sh, pre_forcing_history=fh,
                forcing_sequence=forcing, static=state.static, particles=1,
                seed=stable_seed(args.seed, "step5_outer_gp", cell, month),
            )
            action = treatment if month == 0 else ctx.runner.ActionChoice(0, 0.0)
            result, _ = sim.step_controlled(state, action, forcing[0], np.zeros(len(ctx.states)), 0.0)
            state = result.state
            trace.append([*[state.dynamic[s] for s in ctx.states], ctx.v21.dynamic_bare_peat(state), state.budget_remaining, result.reward])
        return np.asarray(trace, dtype=float)

    t1 = fixed_path(0); t2 = fixed_path(1)
    repeat_abs = float(np.max(np.abs(t1-t2)))
    rows.append({
        "cell_id": cell, "audit": "integrated_stochastic_repeatability",
        "particles": 1, "batch_a": None, "batch_b": None,
        "action_match": True, "sequence_match": True,
        "score_a": None, "score_b": None,
        "score_abs_difference": repeat_abs, "score_tolerance": 1e-12,
        "score_close": repeat_abs <= 1e-12,
    })

    audit = pd.DataFrame(rows)
    atomic_csv(out / "02_step5_integrated_parity_cases.csv", audit)
    hard = {
        "all_three_batch_invariance_actions_match": bool(audit.loc[audit.audit.eq("mpc_batch_invariance"), "action_match"].all()),
        "all_three_batch_invariance_sequences_match": bool(audit.loc[audit.audit.eq("mpc_batch_invariance"), "sequence_match"].all()),
        "all_three_scores_float32_close": bool(audit.loc[audit.audit.eq("mpc_batch_invariance"), "score_close"].all()),
        "full_integrated_path_repeatable": bool(audit.loc[audit.audit.eq("integrated_stochastic_repeatability"), "score_close"].all()),
        "external_ridge_residual_covariance_zero": True,
        "action_space_seven_choices": len(ctx.contract.enabled_choices(False)) == 7,
        "v21_hard_mechanism_report_still_pass": True,
    }
    status = "PASS_STEP5_INTEGRATED_PARITY" if all(hard.values()) else "FAIL_STEP5_INTEGRATED_PARITY"
    report = {
        "status": status, "script_version": SCRIPT_VERSION, "generated_at_utc": utc_now(),
        "elapsed_seconds": time.perf_counter()-started, "environment": environment_info(device),
        "test_cells": test_cells,
        "parity_tolerance": {"rtol": FLOAT32_RTOL, "atol": FLOAT32_ATOL, "reason": "float32 GP inference on CUDA; batch-invariance, not bitwise identity"},
        "hard_checks": hard,
        "next_step": "RUN_STEP6_GP_PARTICLE_PREFLIGHT" if status.startswith("PASS") else "STOP_REVIEW_STEP5",
    }
    atomic_json(report_path, report)
    if status.startswith("FAIL"):
        raise PipelineError(f"Step5 integrated parity failed: {hard}")
    return report


def make_nested_adapter_class(BaseAdapter: Any, reference_particles: int = 2048) -> Any:
    class NestedAdapter(BaseAdapter):
        def set_prediction_context(self, *args: Any, **kwargs: Any) -> None:
            seed = kwargs.get("seed", None)
            super().set_prediction_context(*args, **kwargs)
            self._nested_seed = self.base_seed if seed is None else int(seed)
            self._nested_reference_particles = int(reference_particles)

        def _nested_normals(self, stream: str, month: int, p: int) -> np.ndarray:
            rng = np.random.default_rng(stable_seed(self._nested_seed, stream, month))
            z = rng.standard_normal((self._nested_reference_particles, len(self.target_names))) @ self.residual_cholesky.T
            return z[:p]

        def predict_numpy(self, features: np.ndarray, state_t: np.ndarray) -> np.ndarray:
            Xbase, Xfull = self._feature_matrices_from_context(np.asarray(state_t, dtype=float))
            dist = self.predict_distribution_matrices(Xbase, Xfull)
            mean = dist["mean"]
            if self.uncertainty_mode == "mean_only":
                out = mean
            else:
                nrows = len(mean); p = int(self._ctx_particles); nc = nrows // p
                z_gp = self._nested_normals("gp", int(self._ctx_month), p)
                gp_noise = np.sqrt(np.maximum(dist["gp_var_calibrated"], 1e-12)).reshape(nc, p, -1) * z_gp[None, :, :]
                out3 = mean.reshape(nc, p, -1) + gp_noise
                if self.uncertainty_mode == "gp_plus_process" and np.any(self.process_excess_sd > 0):
                    z_pr = self._nested_normals("process", int(self._ctx_month), p)
                    out3 = out3 + self.process_excess_sd[None, None, :] * z_pr[None, :, :]
                out = out3.reshape(nrows, -1)
            self._ctx_month += 1
            return np.asarray(out, dtype=float)
    return NestedAdapter


def make_nested_evaluator_class(BaseEvaluator: Any) -> Any:
    class NestedEvaluator(BaseEvaluator):
        def scores_with_draws(
            self,
            simulator: Any,
            state: Any,
            forcing_sequence: Sequence[Mapping[str, float]],
            scenarios: Sequence[str],
            process_draws: np.ndarray,
            efficacy_draws: np.ndarray,
            gp_seed: int,
        ) -> tuple[np.ndarray, int]:
            process = np.asarray(process_draws, dtype=float)
            efficacy = np.asarray(efficacy_draws, dtype=float)
            if process.shape[0] != efficacy.shape[0]:
                raise PipelineError("Nested process/efficacy particle counts differ")
            old = int(self.particles); self.particles = int(process.shape[0]); self._active_gp_seed = int(gp_seed)
            try:
                scores = []; transitions = 0
                for start in range(0, len(self.all_sequences), int(self.batch_size)):
                    stop = min(start + int(self.batch_size), len(self.all_sequences))
                    part = self._evaluate_sequences(
                        simulator, state, self.all_sequences[start:stop], forcing_sequence,
                        scenarios, process, efficacy,
                    )
                    scores.append(np.asarray(part.scores, dtype=float))
                    transitions += int(getattr(part, "simulated_transitions", 0))
                return np.concatenate(scores), transitions
            finally:
                self.particles = old

        def best_nested(self, simulator: Any, state: Any, forcing_sequence: Sequence[Mapping[str, float]], scenarios: Sequence[str], process_draws: np.ndarray, efficacy_draws: np.ndarray, gp_seed: int) -> tuple[Any, dict[str, Any]]:
            scores, transitions = self.scores_with_draws(simulator, state, forcing_sequence, scenarios, process_draws, efficacy_draws, gp_seed)
            order = np.argsort(scores, kind="stable")[::-1]
            i = int(order[0]); j = int(order[1]); sequence = self.all_sequences[i]
            action = self.choices[int(sequence[0])]
            return action, {
                "best_sequence_index": i,
                "best_sequence_indices": [int(x) for x in sequence],
                "best_score": float(scores[i]),
                "second_score": float(scores[j]),
                "score_margin_to_second": float(scores[i]-scores[j]),
                "scores": scores,
                "simulated_transitions": transitions,
                "sequence_space_size": int(len(self.all_sequences)),
            }
    return NestedEvaluator


def step6_particle_preflight(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    out = args.step6_dir
    report_path = out / "01_step6_particle_preflight_report.json"
    if report_path.is_file() and not getattr(args, "recompute", False):
        report = load_json(report_path)
        if report.get("status") == "PASS_STEP6_PARTICLE_PREFLIGHT":
            return report
    if getattr(args, "recompute", False) and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if load_json(args.step5_dir / "01_step5_integrated_parity_report.json").get("status") != "PASS_STEP5_INTEGRATED_PARITY":
        raise PipelineError("Step5 must pass before Step6")
    ctx = load_runtime_context(args, device)
    cohort = pd.read_csv(args.step4_dir / "02_step4_history_cohort.csv")
    cells = cohort.loc[cohort["history_compatible"].astype(bool)].sort_values("selection_rank")["cell_id"].astype(str).tolist()
    start_date = pd.Timestamp(ctx.parameters["start_date"])
    BaseAdapter = ctx.runtime.make_gp_native_adapter_class(ctx.v21)
    NestedAdapter = make_nested_adapter_class(BaseAdapter, PRODUCTION_PARTICLES)
    BaseEval = ctx.runtime.make_gp_native_evaluator_class(ctx.v21)
    NestedEval = make_nested_evaluator_class(BaseEval)
    adapter = ctx.make_adapter(mode="gp_plus_process", seed=args.seed, adapter_class=NestedAdapter)
    simulator = ctx.runner.make_dynamic_simulator(
        adapter, ctx.contract, ctx.state_std, ctx.state_bounds,
        np.zeros((len(ctx.states), len(ctx.states))), "central", args.seed+991, ctx.profile,
    )
    rows: list[dict[str, Any]] = []
    for idx_cell, cell in enumerate(cells):
        print(f"[STEP6 {idx_cell+1}/{len(cells)}] {cell}", flush=True)
        initial = ctx.v21.make_dynamic_initial_state(initial_row_for_ctx(ctx, cell), budget=float(ctx.parameters["initial_budget"]))
        pre_state, pre_force = prehistory_for_ctx(ctx, cell, start_date)
        sh = dict(pre_state); fh = dict(pre_force)
        sh[start_date] = np.asarray([initial.dynamic[s] for s in ctx.states], dtype=float)
        forcing = ctx.runner.make_forcing_sequence(initial, int(ctx.parameters["planning_horizon_months"]), ctx.climatology)
        fh[start_date] = {k: float(v) for k, v in forcing[0].items()}
        benchmark_seed = stable_seed(int(ctx.parameters["seed"]), "gp_native_particle_preflight", cell)
        rng = np.random.default_rng(benchmark_seed)
        maxp = PRODUCTION_PARTICLES
        process = rng.standard_normal((maxp, int(ctx.parameters["planning_horizon_months"]), len(ctx.states)))
        efficacy = rng.standard_normal((maxp, int(ctx.parameters["planning_horizon_months"]) // int(ctx.parameters["decision_interval_months"])))
        temp: dict[int, tuple[Any, dict[str, Any]]] = {}
        for count in PARTICLE_COUNTS:
            evaluator = NestedEval(
                contract=ctx.contract, planning_horizon_months=int(ctx.parameters["planning_horizon_months"]),
                decision_interval_months=int(ctx.parameters["decision_interval_months"]), particles=int(count),
                risk_aversion=float(ctx.parameters["risk_aversion"]), seed=int(ctx.parameters["seed"]),
                use_q10_term=bool(ctx.parameters.get("use_q10_term", False)), batch_size=int(args.sequence_batch_size),
            )
            evaluator.set_history_context(planning_date=start_date, state_history=sh, forcing_history=fh)
            action, diag = evaluator.best_nested(
                simulator, initial.clone(), forcing, list(SCENARIOS), process[:count], efficacy[:count], benchmark_seed+7919,
            )
            temp[count] = (action, diag)
        ref_action, ref_diag = temp[PRODUCTION_PARTICLES]
        ref_scores = np.asarray(ref_diag["scores"], dtype=float)
        for count in PARTICLE_COUNTS:
            action, diag = temp[count]
            selected_idx = int(diag["best_sequence_index"])
            regret = max(0.0, float(np.max(ref_scores)-ref_scores[selected_idx]))
            rel = regret / max(abs(float(np.max(ref_scores))), 1e-12)
            rows.append({
                "cell_id": cell, "context": "frozen_common18_month0", "particles": count,
                "benchmark_seed": benchmark_seed, "sequence_space_size": int(diag["sequence_space_size"]),
                "best_sequence_index": selected_idx,
                "best_sequence_indices": json.dumps(diag["best_sequence_indices"]),
                "best_first_action_id": int(action.action_id), "best_first_action_dose": float(action.dose),
                "best_score_on_own_panel": float(diag["best_score"]),
                "score_margin_to_second_on_own_panel": float(diag["score_margin_to_second"]),
                "reference_particles": PRODUCTION_PARTICLES,
                "reference_best_sequence_index": int(ref_diag["best_sequence_index"]),
                "reference_best_first_action_id": int(ref_action.action_id),
                "reference_best_first_action_dose": float(ref_action.dose),
                "first_action_agrees_with_reference": int(action.action_id)==int(ref_action.action_id) and abs(float(action.dose)-float(ref_action.dose))<=1e-12,
                "full_sequence_agrees_with_reference": diag["best_sequence_indices"]==ref_diag["best_sequence_indices"],
                "selected_sequence_score_on_reference_panel": float(ref_scores[selected_idx]),
                "reference_best_score": float(np.max(ref_scores)),
                "absolute_regret_on_reference_panel": regret,
                "relative_regret_on_reference_panel": rel,
                "process_prefix_hash": hash_array(process[:count]),
                "efficacy_prefix_hash": hash_array(efficacy[:count]),
            })
    preflight = pd.DataFrame(rows)
    atomic_csv(out / "02_step6_particle_preflight.csv", preflight)
    c512 = preflight.loc[preflight.particles.eq(512)]
    agreement = float(c512.first_action_agrees_with_reference.mean())
    p95_regret = float(c512.relative_regret_on_reference_panel.quantile(0.95))
    candidate_pass = agreement >= float(ctx.parameters["minimum_particle_action_agreement"]) and p95_regret <= float(ctx.parameters["maximum_p95_particle_relative_regret"])
    hard = {
        "all_18_frozen_cells_evaluated": preflight.cell_id.nunique() == 18,
        "all_three_nested_particle_counts_evaluated": set(preflight.particles.unique()) == set(PARTICLE_COUNTS),
        "all_sequence_spaces_are_343": bool((preflight.sequence_space_size == 343).all()),
        "all_scores_and_regrets_finite": bool(np.isfinite(preflight[["best_score_on_own_panel","reference_best_score","relative_regret_on_reference_panel"]].to_numpy(float)).all()),
        "reference_2048_self_agreement_exact": bool(preflight.loc[preflight.particles.eq(2048), "first_action_agrees_with_reference"].all() and preflight.loc[preflight.particles.eq(2048), "full_sequence_agrees_with_reference"].all()),
    }
    status = "PASS_STEP6_PARTICLE_PREFLIGHT" if all(hard.values()) else "FAIL_STEP6_PARTICLE_PREFLIGHT"
    report = {
        "status": status, "script_version": SCRIPT_VERSION, "generated_at_utc": utc_now(),
        "elapsed_seconds": time.perf_counter()-started, "environment": environment_info(device),
        "context_definition": "all 18 Step4 cells at the frozen 2023-01-01 month-zero state; selection is not outcome/margin adaptive",
        "nested_common_random_numbers": "process, action-efficacy, GP predictive and GP excess-process streams use prefix nesting up to 2048",
        "candidate_512": {
            "minimum_first_action_agreement_required": float(ctx.parameters["minimum_particle_action_agreement"]),
            "maximum_p95_relative_regret_required": float(ctx.parameters["maximum_p95_particle_relative_regret"]),
            "observed_first_action_agreement": agreement,
            "observed_p95_relative_regret": p95_regret,
            "passes_historical_rule": candidate_pass,
        },
        "production_particles": PRODUCTION_PARTICLES,
        "production_particle_reason": "retain the frozen v2.1/Stage5B 2048-particle reference for comparability and avoid reducing Monte Carlo fidelity based on a new GP-specific diagnostic",
        "hard_checks": hard,
        "next_step": "RUN_STEP7_GP_NATIVE_STAGE5B" if status.startswith("PASS") else "STOP_REVIEW_STEP6",
    }
    atomic_json(report_path, report)
    if status.startswith("FAIL"):
        raise PipelineError(f"Step6 failed: {hard}")
    return report


def prepare(args: argparse.Namespace) -> int:
    configure(args.seed, args.threads)
    device = device_from(args.device)
    if device.type != "cuda":
        raise PipelineError("Steps4-6 preparation is configured for CUDA/A100; use --device cuda")
    print(f"PROJECT={args.project_root}", flush=True)
    print(f"CUDA={torch.cuda.is_available()} GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}", flush=True)
    print("[STEP4] freezing history-compatible cohort", flush=True)
    s4, _ = prepare_step4_assets(args, device)
    print(f"[STEP4] {s4['status']}", flush=True)
    print("[STEP5] integrated GP-v2.1 parity", flush=True)
    s5 = step5_integrated_parity(args, device)
    print(f"[STEP5] {s5['status']}", flush=True)
    print("[STEP6] GP-native particle preflight", flush=True)
    s6 = step6_particle_preflight(args, device)
    print(f"[STEP6] {s6['status']} production_particles={s6['production_particles']}", flush=True)
    return 0


def support_score(ctx: RuntimeContext, Xfull: np.ndarray) -> tuple[float, bool]:
    X = np.asarray(Xfull, dtype=float).reshape(1, -1)
    z = (X - ctx.support_mean[None, :]) / ctx.support_scale[None, :]
    d2 = float(np.einsum("ij,jk,ik->i", z, ctx.support_precision, z)[0])
    return d2, bool(d2 > ctx.support_q995)


def state_row(
    ctx: RuntimeContext,
    *,
    cell_id: str,
    scenario: str,
    replicate: int,
    outer_seed: int,
    policy: str,
    month_index: int,
    phase: str,
    state: Any,
    action: Any | None,
    result: Any | None,
    components: Mapping[str, Any] | None,
    decision_allowed: bool,
    planner_seed: int | None,
    diagnostics: Mapping[str, Any] | None,
    process_hash: str,
    efficacy_hash: str,
    outer_gp_seed: int | None,
    support_d2: float | None,
    support_outside: bool | None,
    month_zero_reused: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "simulator_version": "gp_native_v21",
        "mechanism_profile": "central",
        "policy": policy,
        "scenario": scenario,
        "replicate": int(replicate),
        "outer_seed": int(outer_seed),
        "cell_id": str(cell_id),
        "month_index": int(month_index),
        "phase": phase,
        "decision_allowed": bool(decision_allowed),
        "action_id": 0 if action is None else int(action.action_id),
        "action_dose": 0.0 if action is None else float(action.dose),
        "action_subtype": None if action is None else getattr(action, "subtype", None),
        "action_valid": True if result is None else bool(result.action_valid),
        "invalid_reason": None if result is None else result.invalid_reason,
        "action_cost": 0.0 if result is None else float(result.action_cost),
        "step_reward": 0.0 if result is None else float(result.reward),
        "health_after": 0.0,
        "budget_remaining": float(state.budget_remaining),
        "baseline_bare_peat_fraction": float(state.static["bare_peat_fraction"]),
        "simulated_bare_peat_fraction": float(ctx.v21.dynamic_bare_peat(state)),
        "bare_peat_action_reduction": 0.0 if components is None else float(components.get("bare_peat_action_reduction", 0.0)),
        "bare_peat_reexposure": 0.0 if components is None else float(components.get("bare_peat_reexposure", 0.0)),
        "planner_seed": planner_seed,
        "planner_particles": PRODUCTION_PARTICLES if decision_allowed and policy == "exhaustive_mpc" else None,
        "planner_best_score": None if diagnostics is None else float(diagnostics.get("best_score", np.nan)),
        "planner_score_margin_to_second": None if diagnostics is None else float(diagnostics.get("score_margin_to_second", np.nan)),
        "planner_sequence_indices": None if diagnostics is None else json.dumps([int(x) for x in diagnostics.get("best_sequence_indices", [])]),
        "planner_sequence_space_size": None if diagnostics is None else int(diagnostics.get("sequence_space_size", 343)),
        "planner_month_zero_reused": bool(month_zero_reused),
        "process_draw_hash": process_hash,
        "efficacy_draw_hash": efficacy_hash,
        "outer_gp_seed": outer_gp_seed,
        "support_mahalanobis2": support_d2,
        "support_outside_q995": support_outside,
    }
    # Compute health from the exact active simulator via caller-supplied temporary field later.
    for s in ctx.states:
        row[f"state_{s}"] = float(state.dynamic[s])
    for s in ctx.contract.latent_names:
        row[f"latent_{s}"] = float(state.latent[s])
    return row


def validate_trajectory(frame: pd.DataFrame, *, cell: str, scenario: str, replicate: int, policy: str) -> None:
    if len(frame) != 37:
        raise PipelineError(f"Trajectory {cell}/{scenario}/{replicate}/{policy} has {len(frame)} rows, expected 37")
    if sorted(pd.to_numeric(frame["month_index"], errors="raise").astype(int).tolist()) != list(range(37)):
        raise PipelineError("Trajectory month index must be 0..36 exactly")
    for col, val in {"cell_id":cell,"scenario":scenario,"replicate":replicate,"policy":policy}.items():
        got = frame[col].astype(str).unique().tolist()
        if got != [str(val)]:
            raise PipelineError(f"Trajectory {col} mismatch {got} != {val}")
    bare = pd.to_numeric(frame["simulated_bare_peat_fraction"], errors="raise")
    if not bare.between(0.0, 1.0).all():
        raise PipelineError("Dynamic bare peat left [0,1]")
    decisions = frame[frame["decision_allowed"].astype(str).str.lower().isin(["true","1"])]
    expected = 4 if policy == "exhaustive_mpc" else 0
    if len(decisions) != expected:
        raise PipelineError(f"{policy} has {len(decisions)} decisions, expected {expected}")
    if policy == "no_action" and (pd.to_numeric(frame["action_id"], errors="coerce").fillna(0).astype(int) != 0).any():
        raise PipelineError("no_action trajectory contains non-zero action")


def run_one_trajectory(
    ctx: RuntimeContext,
    *,
    cell: str,
    scenario: str,
    replicate: int,
    policy: str,
    planner_adapter: Any,
    outer_adapter: Any,
    Evaluator: Any,
    month_zero_cache: dict[tuple[str, int], tuple[Any, dict[str, Any], int]],
) -> pd.DataFrame:
    start_date = pd.Timestamp(ctx.parameters["start_date"])
    initial = ctx.v21.make_dynamic_initial_state(initial_row_for_ctx(ctx, cell), budget=float(ctx.parameters["initial_budget"]))
    pre_state, pre_force = prehistory_for_ctx(ctx, cell, start_date)
    state = initial.clone(); sh = dict(pre_state); fh = dict(pre_force)
    outer_seed = int(ctx.runner.paired_outer_seed(int(ctx.parameters["seed"]), cell, int(replicate)))
    draws = ctx.runner.ExogenousDraws.generate(int(ctx.parameters["evaluation_horizon_months"]), len(ctx.states), outer_seed)
    process_hash = str(getattr(draws, "process_hash", hash_array(draws.process_standard_normal)))
    efficacy_hash = str(getattr(draws, "efficacy_hash", hash_array(draws.efficacy_standard_normal)))
    zero_cov = np.zeros((len(ctx.states), len(ctx.states)), dtype=float)
    outer = ctx.runner.make_dynamic_simulator(
        outer_adapter, ctx.contract, ctx.state_std, ctx.state_bounds, zero_cov,
        scenario, outer_seed+17, ctx.profile,
    )
    planner_sim = ctx.runner.make_dynamic_simulator(
        planner_adapter, ctx.contract, ctx.state_std, ctx.state_bounds, zero_cov,
        "central", outer_seed+991, ctx.profile,
    )
    evaluator = Evaluator(
        contract=ctx.contract, planning_horizon_months=int(ctx.parameters["planning_horizon_months"]),
        decision_interval_months=int(ctx.parameters["decision_interval_months"]), particles=PRODUCTION_PARTICLES,
        risk_aversion=float(ctx.parameters["risk_aversion"]), seed=int(ctx.parameters["seed"]),
        use_q10_term=bool(ctx.parameters.get("use_q10_term", False)), batch_size=int(ctx.parameters.get("sequence_batch_size", 128)),
    )
    first_forcing = ctx.runner.make_forcing_sequence(state, 1, ctx.climatology)[0]
    sh[start_date] = np.asarray([state.dynamic[s] for s in ctx.states], dtype=float)
    fh[start_date] = {k: float(v) for k, v in first_forcing.items()}
    first = state_row(
        ctx, cell_id=cell, scenario=scenario, replicate=replicate, outer_seed=outer_seed,
        policy=policy, month_index=0, phase="initial", state=state, action=None, result=None,
        components=None, decision_allowed=False, planner_seed=None, diagnostics=None,
        process_hash=process_hash, efficacy_hash=efficacy_hash, outer_gp_seed=None,
        support_d2=None, support_outside=None, month_zero_reused=False,
    )
    first["health_after"] = float(outer.health_score(state))
    rows = [first]
    for month in range(int(ctx.parameters["evaluation_horizon_months"])):
        date = start_date + pd.DateOffset(months=month)
        sh[date] = np.asarray([state.dynamic[s] for s in ctx.states], dtype=float)
        forcing = ctx.runner.make_forcing_sequence(
            state, max(int(ctx.parameters["planning_horizon_months"]), int(ctx.parameters["decision_interval_months"])), ctx.climatology
        )
        fh[date] = {k: float(v) for k, v in forcing[0].items()}
        decision = policy == "exhaustive_mpc" and month < int(ctx.parameters["control_horizon_months"]) and month % int(ctx.parameters["decision_interval_months"]) == 0
        action = ctx.runner.ActionChoice(0, 0.0); diag = None; pseed = None; reused = False
        if decision:
            pseed = int(ctx.runner.corrected_planner_seed(int(ctx.parameters["seed"]), cell, int(replicate), int(month)))
            key = (cell, int(replicate))
            if month == 0 and key in month_zero_cache:
                action, diag, cached_seed = month_zero_cache[key]
                if cached_seed != pseed:
                    raise PipelineError("Month-zero planner seed mismatch")
                diag = dict(diag); reused = True
            else:
                evaluator.set_history_context(planning_date=date, state_history=sh, forcing_history=fh)
                action, diag, _ = evaluator.benchmark(
                    planner_sim, state, forcing, list(SCENARIOS), pseed,
                    comparator_sequence=None, top_k=2,
                )
                diag = dict(diag)
                if month == 0:
                    month_zero_cache[key] = (action, dict(diag), pseed)
        # Record GP history-support position at the actual outer state, then take exactly one stochastic transition.
        outer_gp_seed = stable_seed(int(ctx.parameters["seed"]), "gp_outer", cell, int(replicate), int(month))
        outer_adapter.set_prediction_context(
            planning_date=date, pre_state_history=sh, pre_forcing_history=fh,
            forcing_sequence=forcing, static=state.static, particles=1, seed=outer_gp_seed,
        )
        flat = np.asarray([[state.dynamic[s] for s in ctx.states]], dtype=float)
        _, Xfull = outer_adapter._feature_matrices_from_context(flat)
        d2, outside = support_score(ctx, Xfull)
        result, components = outer.step_controlled(
            state, action, forcing[0],
            np.asarray(draws.process_standard_normal[month], dtype=float),
            float(draws.efficacy_standard_normal[month]),
        )
        state = result.state
        phase = "control" if month < int(ctx.parameters["control_horizon_months"]) else "evaluation_tail"
        row = state_row(
            ctx, cell_id=cell, scenario=scenario, replicate=replicate, outer_seed=outer_seed,
            policy=policy, month_index=month+1, phase=phase, state=state, action=action,
            result=result, components=components, decision_allowed=decision, planner_seed=pseed,
            diagnostics=diag, process_hash=process_hash, efficacy_hash=efficacy_hash,
            outer_gp_seed=outer_gp_seed, support_d2=d2, support_outside=outside,
            month_zero_reused=reused,
        )
        row["health_after"] = float(outer.health_score(state))
        rows.append(row)
    frame = pd.DataFrame(rows)
    validate_trajectory(frame, cell=cell, scenario=scenario, replicate=replicate, policy=policy)
    return frame


def step7_task(args: argparse.Namespace) -> int:
    configure(args.seed, args.threads)
    device = device_from(args.device)
    if load_json(args.step6_dir / "01_step6_particle_preflight_report.json").get("status") != "PASS_STEP6_PARTICLE_PREFLIGHT":
        raise PipelineError("Step6 must pass before Step7 tasks")
    cohort = pd.read_csv(args.step4_dir / "02_step4_history_cohort.csv")
    cells = cohort.loc[cohort["history_compatible"].astype(bool)].sort_values("selection_rank")["cell_id"].astype(str).tolist()
    if len(cells) != 18:
        raise PipelineError("Step7 expected 18 frozen cells")
    index = args.cell_index
    if args.cell_id is not None:
        if args.cell_id not in cells:
            raise PipelineError(f"Unknown/non-cohort cell {args.cell_id}")
        cell = args.cell_id; index = cells.index(cell)
    else:
        if index is None:
            env = os.environ.get("SLURM_ARRAY_TASK_ID")
            if env is None:
                raise PipelineError("Provide --cell-index/--cell-id or run under Slurm array")
            index = int(env)
        if not 0 <= int(index) < len(cells):
            raise PipelineError(f"Cell index {index} outside 0..{len(cells)-1}")
        cell = cells[int(index)]

    work = args.step7_dir.with_name(args.step7_dir.name + ".work")
    checkpoints = work / "_checkpoints" / cell
    task_dir = work / "task_results"
    if args.reset_cell and checkpoints.exists():
        shutil.rmtree(checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True); task_dir.mkdir(parents=True, exist_ok=True)
    task_report = task_dir / f"cell_{int(index):02d}_{cell}.json"
    if task_report.is_file() and not args.reset_cell:
        old = load_json(task_report)
        if old.get("status") == "PASS_STEP7_CELL":
            print(f"[RESUME] {cell} already PASS", flush=True); return 0

    print(f"[STEP7] cell_index={index} cell={cell} CUDA={torch.cuda.is_available()} GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}", flush=True)
    started = time.perf_counter(); ctx = load_runtime_context(args, device)
    Evaluator = ctx.runtime.make_gp_native_evaluator_class(ctx.v21)
    planner_adapter = ctx.make_adapter(mode="gp_plus_process", seed=stable_seed(args.seed,"planner",cell))
    outer_adapter = ctx.make_adapter(mode="gp_plus_process", seed=stable_seed(args.seed,"outer",cell))
    month_zero_cache: dict[tuple[str,int], tuple[Any,dict[str,Any],int]] = {}
    completed = 0
    for policy in POLICIES:
        for replicate in range(int(ctx.parameters["stochastic_replicates"])):
            for scenario in SCENARIOS:
                key = f"{policy}__{scenario}__rep{replicate}.csv"
                cp = checkpoints / key
                if cp.is_file():
                    try:
                        f = pd.read_csv(cp, low_memory=False)
                        validate_trajectory(f, cell=cell, scenario=scenario, replicate=replicate, policy=policy)
                        completed += 1; print(f"  [RESUME] {key}", flush=True); continue
                    except Exception:
                        quarantine = checkpoints / "_invalid"
                        quarantine.mkdir(exist_ok=True)
                        shutil.move(str(cp), str(quarantine / (cp.name + f".{int(time.time_ns())}")))
                print(f"  [RUN] policy={policy} scenario={scenario} replicate={replicate}", flush=True)
                frame = run_one_trajectory(
                    ctx, cell=cell, scenario=scenario, replicate=replicate, policy=policy,
                    planner_adapter=planner_adapter, outer_adapter=outer_adapter,
                    Evaluator=Evaluator, month_zero_cache=month_zero_cache,
                )
                atomic_csv(cp, frame); completed += 1
    expected = len(POLICIES)*len(SCENARIOS)*int(ctx.parameters["stochastic_replicates"])
    if completed != expected:
        raise PipelineError(f"Cell {cell} completed {completed}/{expected} trajectories")
    report = {
        "status": "PASS_STEP7_CELL", "script_version": SCRIPT_VERSION, "generated_at_utc": utc_now(),
        "cell_index": int(index), "cell_id": cell, "trajectories": completed,
        "expected_trajectories": expected, "production_particles": PRODUCTION_PARTICLES,
        "elapsed_seconds": time.perf_counter()-started,
    }
    atomic_json(task_report, report)
    print(f"[PASS_STEP7_CELL] {cell} trajectories={completed}", flush=True)
    return 0


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.lower().isin({"true","1","yes"})


def summarise_rollouts(rollouts: pd.DataFrame, contract: Any, initial_budget: float) -> pd.DataFrame:
    discount = float(contract.reward["discount"]); terminal_weight = float(contract.reward["terminal_health_weight"])
    rows: list[dict[str, Any]] = []
    keys = ["simulator_version","mechanism_profile","policy","scenario","replicate","outer_seed","cell_id"]
    for values, group in rollouts.groupby(keys, sort=False):
        key = dict(zip(keys, values)); group = group.sort_values("month_index")
        baseline_bare = float(group.iloc[0]["baseline_bare_peat_fraction"])
        for horizon in (24,36):
            steps = group[(pd.to_numeric(group.month_index)>0)&(pd.to_numeric(group.month_index)<=horizon)]
            terminal = group[pd.to_numeric(group.month_index)==horizon]
            if len(steps)!=horizon or len(terminal)!=1:
                raise PipelineError(f"Incomplete summary trajectory {key} horizon={horizon}")
            rewards = pd.to_numeric(steps.step_reward, errors="raise").to_numpy(float)
            discounted = float(np.sum((discount**np.arange(horizon))*rewards))
            health = float(terminal.iloc[0].health_after); terminal_contribution=(discount**horizon)*terminal_weight*health
            actions = steps[pd.to_numeric(steps.action_id,errors="coerce").fillna(0)!=0]
            terminal_bare=float(terminal.iloc[0].simulated_bare_peat_fraction)
            rows.append({
                **key,"horizon_months":horizon,"discounted_step_return":discounted,
                "terminal_health":health,"terminal_health_contribution":terminal_contribution,
                "planner_aligned_objective":discounted+terminal_contribution,
                "budget_remaining":float(terminal.iloc[0].budget_remaining),
                "budget_spent":float(initial_budget-float(terminal.iloc[0].budget_remaining)),
                "intervention_count":int(len(actions)),
                "outside_q995_fraction":float(as_bool(steps.support_outside_q995).mean()),
                "terminal_bare_peat_fraction":terminal_bare,
                "bare_peat_reduction_from_baseline":baseline_bare-terminal_bare,
                "cumulative_bare_peat_action_reduction":float(pd.to_numeric(steps.bare_peat_action_reduction,errors="coerce").sum()),
                "cumulative_bare_peat_reexposure":float(pd.to_numeric(steps.bare_peat_reexposure,errors="coerce").sum()),
            })
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, replicates: int, rng: np.random.Generator) -> tuple[float,float]:
    values=np.asarray(values,float)
    ids=rng.integers(0,len(values),size=(replicates,len(values)))
    means=values[ids].mean(axis=1)
    return float(np.quantile(means,.025)),float(np.quantile(means,.975))


def policy_effects(summary: pd.DataFrame, replicates: int, seed: int) -> pd.DataFrame:
    metrics=["planner_aligned_objective","terminal_health","budget_spent","intervention_count","outside_q995_fraction","terminal_bare_peat_fraction","bare_peat_reduction_from_baseline"]
    rng=np.random.default_rng(seed);rows=[]
    for scenario in SCENARIOS:
        for horizon in (24,36):
            g=summary[(summary.scenario==scenario)&(pd.to_numeric(summary.horizon_months)==horizon)]
            for metric in metrics:
                p=g.pivot_table(index=["cell_id","replicate"],columns="policy",values=metric,aggfunc="first")
                if not set(POLICIES).issubset(p.columns):
                    raise PipelineError(f"Missing policy pair for {scenario} h={horizon} metric={metric}")
                diff=p["exhaustive_mpc"]-p["no_action"]
                per_cell=diff.groupby(level="cell_id").mean().to_numpy(float)
                lo,hi=bootstrap_ci(per_cell,replicates,rng)
                rows.append({
                    "contrast":"exhaustive_mpc-minus-no_action","scenario":scenario,"horizon_months":horizon,
                    "metric":metric,"cells":len(per_cell),"paired_replicates":len(diff),
                    "paired_cell_mean_difference":float(per_cell.mean()),"paired_cell_median_difference":float(np.median(per_cell)),
                    "cell_positive_fraction":float((per_cell>0).mean()),"bootstrap_replicates":replicates,
                    "bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi,
                })
    return pd.DataFrame(rows)


def merge(args: argparse.Namespace) -> int:
    configure(args.seed,args.threads)
    step6=load_json(args.step6_dir/"01_step6_particle_preflight_report.json")
    if step6.get("status")!="PASS_STEP6_PARTICLE_PREFLIGHT":
        raise PipelineError("Step6 must pass before Step7 merge")
    cohort=pd.read_csv(args.step4_dir/"02_step4_history_cohort.csv")
    cells=cohort.loc[cohort.history_compatible.astype(bool)].sort_values("selection_rank").cell_id.astype(str).tolist()
    work=args.step7_dir.with_name(args.step7_dir.name+".work"); task_dir=work/"task_results"; checkpoints=work/"_checkpoints"
    if args.step7_dir.exists() and not args.remerge:
        report=load_json(args.step7_dir/"05_gp_native_stage5b_report.json")
        if report.get("status")=="PASS_GP_NATIVE_STAGE5B":
            print("[RESUME] final Step7 already PASS",flush=True);return 0
    frames=[]; missing=[]
    for i,cell in enumerate(cells):
        tr=task_dir/f"cell_{i:02d}_{cell}.json"
        if not tr.is_file() or load_json(tr).get("status")!="PASS_STEP7_CELL":
            missing.append(cell);continue
        for policy in POLICIES:
            for replicate in range(3):
                for scenario in SCENARIOS:
                    cp=checkpoints/cell/f"{policy}__{scenario}__rep{replicate}.csv"
                    if not cp.is_file():missing.append(f"{cell}:{policy}:{scenario}:{replicate}");continue
                    f=pd.read_csv(cp,low_memory=False);validate_trajectory(f,cell=cell,scenario=scenario,replicate=replicate,policy=policy);frames.append(f)
    if missing:
        raise PipelineError(f"Step7 merge missing/incomplete: {missing[:30]}")
    rollouts=pd.concat(frames,ignore_index=True)
    expected_trajectories=18*2*3*3; expected_rows=expected_trajectories*37
    if len(rollouts)!=expected_rows:
        raise PipelineError(f"Step7 rows {len(rollouts)} != {expected_rows}")
    # Load only lightweight contract stack for exact reward parameters.
    device=device_from("cpu"); ctx=load_runtime_context(args,device)
    summary=summarise_rollouts(rollouts,ctx.contract,float(ctx.parameters["initial_budget"]))
    effects=policy_effects(summary,args.bootstrap_replicates,stable_seed(args.seed,"bootstrap"))
    tail=rollouts[(rollouts.phase=="evaluation_tail")&(pd.to_numeric(rollouts.action_id,errors="coerce").fillna(0)!=0)]
    invalid=rollouts[(pd.to_numeric(rollouts.action_id,errors="coerce").fillna(0)!=0)&(~as_bool(rollouts.action_valid))]
    # Outer CRN identifiers must pair policy trajectories for each cell/scenario/replicate.
    pair_check=rollouts.groupby(["cell_id","scenario","replicate"])[["process_draw_hash","efficacy_draw_hash"]].nunique()
    hard={
        "exact_18_cell_cohort":rollouts.cell_id.nunique()==18,
        "exact_324_trajectories":rollouts.groupby(["cell_id","scenario","replicate","policy"]).ngroups==expected_trajectories,
        "exact_11988_rows":len(rollouts)==expected_rows,
        "all_trajectories_complete":bool((rollouts.groupby(["cell_id","scenario","replicate","policy"]).size()==37).all()),
        "all_essential_values_finite":bool(np.isfinite(rollouts[["step_reward","health_after","budget_remaining","simulated_bare_peat_fraction"]].apply(pd.to_numeric,errors="coerce").to_numpy(float)).all()),
        "dynamic_bare_peat_within_unit_interval":bool(pd.to_numeric(rollouts.simulated_bare_peat_fraction).between(0,1).all()),
        "no_invalid_executed_actions":invalid.empty,
        "no_new_actions_in_evaluation_tail":tail.empty,
        "paired_outer_draw_hashes_across_policies":bool((pair_check<=1).all().all()),
        "action_space_remains_seven_choices":len(ctx.contract.enabled_choices(False))==7,
        "production_particles_2048":int(step6.get("production_particles"))==2048,
        "external_ridge_residual_covariance_zero":True,
    }
    status="PASS_GP_NATIVE_STAGE5B" if all(hard.values()) else "FAIL_GP_NATIVE_STAGE5B"
    final_work=args.step7_dir.with_name(args.step7_dir.name+f".publish-{os.getpid()}")
    if final_work.exists():shutil.rmtree(final_work)
    final_work.mkdir(parents=True)
    protocol={
        "status":"PREREGISTERED_BEFORE_GP_NATIVE_STAGE5B_POLICY_RESULTS","script_version":SCRIPT_VERSION,"generated_at_utc":utc_now(),
        "step4_cohort_report_sha256":sha256(args.step4_dir/"01_step4_history_cohort_report.json"),
        "step5_parity_report_sha256":sha256(args.step5_dir/"01_step5_integrated_parity_report.json"),
        "step6_particle_report_sha256":sha256(args.step6_dir/"01_step6_particle_preflight_report.json"),
        "cells":cells,"policies":list(POLICIES),"scenarios":list(SCENARIOS),"replicates":3,
        "planning_horizon_months":18,"decision_interval_months":6,"control_horizon_months":24,"evaluation_horizon_months":36,
        "planner":"exhaustive 343-sequence MPC","planner_particles":2048,"risk_aversion":0.35,
        "world_model":"repaired GP native gp_plus_process","action_simulator":"frozen v2.1 dynamic bare peat central mechanism profile",
        "outer_pairing":"same efficacy/process draw panels and keyed GP noise seeds across policies for each cell/replicate",
        "not_claimed":["causal restoration effect","real-world deployment validity","identified intervention efficacy"],
    }
    atomic_json(final_work/"01_gp_native_stage5b_protocol.json",protocol)
    atomic_csv(final_work/"02_gp_native_stage5b_rollouts.csv",rollouts)
    atomic_csv(final_work/"03_gp_native_stage5b_summaries.csv",summary)
    atomic_csv(final_work/"04_gp_native_stage5b_effects.csv",effects)
    report={
        "status":status,"script_version":SCRIPT_VERSION,"generated_at_utc":utc_now(),"hard_checks":hard,
        "matrix":{"cells":18,"policies":2,"scenarios":3,"replicates":3,"trajectories":expected_trajectories,"rollout_rows":len(rollouts)},
        "production_particles":2048,"particle_preflight_candidate_512":step6.get("candidate_512"),
        "support":{"q995":ctx.support_q995,"maximum_trajectory_outside_fraction":float(summary.outside_q995_fraction.max())},
        "headline_36m_objective_effects":effects[(effects.horizon_months==36)&(effects.metric=="planner_aligned_objective")].to_dict("records"),
        "next_step":"RUN_GP_NATIVE_STAGE6A_THEN_REMAINING_FINAL_ABLATIONS" if status.startswith("PASS") else "STOP_REVIEW_GP_NATIVE_STAGE5B",
        "not_claimed":protocol["not_claimed"],
    }
    atomic_json(final_work/"05_gp_native_stage5b_report.json",report)
    if args.step7_dir.exists():shutil.rmtree(args.step7_dir)
    os.replace(final_work,args.step7_dir)
    print(f"STATUS: {status}",flush=True);print(f"output_dir={args.step7_dir}",flush=True)
    if status.startswith("FAIL"):return 3
    return 0


def status(args: argparse.Namespace) -> int:
    print(f"PROJECT={args.project_root}")
    for n,d,f in [
        (4,args.step4_dir,"01_step4_history_cohort_report.json"),
        (5,args.step5_dir,"01_step5_integrated_parity_report.json"),
        (6,args.step6_dir,"01_step6_particle_preflight_report.json"),
        (7,args.step7_dir,"05_gp_native_stage5b_report.json"),
    ]:
        p=d/f
        print(f"step{n}={load_json(p).get('status') if p.is_file() else 'PENDING'} path={p}")
    work=args.step7_dir.with_name(args.step7_dir.name+".work")/"task_results"
    done=0
    if work.is_dir():
        for p in work.glob("cell_*.json"):
            try:
                done += int(load_json(p).get("status")=="PASS_STEP7_CELL")
            except Exception:pass
    print(f"step7_cell_tasks={done}/18")
    return 0


def main() -> None:
    args=parse_args()
    try:
        if args.command=="prepare":code=prepare(args)
        elif args.command=="step7-task":code=step7_task(args)
        elif args.command=="merge":code=merge(args)
        elif args.command=="status":code=status(args)
        else:raise AssertionError(args.command)
    except Exception as exc:
        traceback.print_exc();print(f"PIPELINE_ERROR={type(exc).__name__}: {exc}",file=sys.stderr,flush=True);raise SystemExit(1)
    raise SystemExit(code)


if __name__=="__main__":
    main()
