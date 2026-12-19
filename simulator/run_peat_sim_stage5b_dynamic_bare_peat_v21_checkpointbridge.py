#!/usr/bin/env python3
"""Run PeatSim Stage 5B-v2.1: corrected dynamic bare peat + profile sensitivity.

This is a versioned follow-up to the completed Stage 5B-v2 experiment.
The only simulator correction is that direct stabilisation of dynamic bare peat
is referenced to the simulated exposed bare peat present when the action starts,
not permanently to the static mapped baseline b0.

The experiment then runs the corrected central mechanism on all 20 Stage-5B
cells, while conservative/optimistic mechanism profiles are restricted to a
deterministic diagnostic-cell union: every completed-v2 policy-disagreement
cell plus the pre-existing low/median/high bare-peat audit cells. Robust month-zero
MPC plans are computed once per cell/replicate/profile and reused across outer
low/central/high evaluation scenarios. All actions, rewards, horizons, seeds and
2048-particle exhaustive risk-sensitive MPC semantics remain frozen.

With --resume, the runner also scans the interrupted original 1080-job v2.1
checkpoint directory dynamically and salvages only scientifically compatible jobs
needed by this reduced matrix. No progress counter (e.g. 250/1080) is assumed.

Stage 5B-v1 and Stage 5B-v2 remain immutable references.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import random
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from peat_sim_fast_cem_v3 import FastFrozenLinearModelAdapter
from peat_sim_intervention_simulator_v2 import (
    ActionChoice,
    ActionContract,
    compute_state_statistics,
    estimate_residual_covariance,
    monthly_forcing_climatology,
    sha256_file,
)
from peat_sim_stage5a_core_v1 import ExogenousDraws, TrainingSupportModel
from peat_sim_stage5b_core_v1 import corrected_planner_seed, json_safe, paired_outer_seed, stable_hash
from run_peat_sim_first_mbrl_v2 import make_forcing_sequence, read_table
from run_peat_sim_stage5b_v1 import file_manifest, initial_row_for_cell, load_json, rollout_row as stage5b_rollout_row
from peat_sim_stage5b_dynamic_bare_peat_v21_checkpointbridge import (
    BARE_PEAT_KEY,
    SCRIPT_VERSION as CORE_SCRIPT_VERSION,
    BarePeatProfile,
    DynamicBarePeatControlledSimulator,
    DynamicBarePeatExhaustiveEvaluator,
    dynamic_bare_peat,
    initialise_dynamic_bare_peat,
    load_profiles,
    make_dynamic_initial_state,
)

SCRIPT_VERSION = "2026-08-08-peat-sim-stage5b-dynamic-bare-peat-runner-v2.1-checkpointbridge"
OUTPUT_NAMES = [
    "01_stage5b_v21_bridge_protocol.json",
    "02_stage5b_v21_bridge_mechanism_audit.csv",
    "03_stage5b_v21_bridge_rollouts.csv",
    "04_stage5b_v21_bridge_effects.csv",
    "05_stage5b_v21_bridge_report.json",
]
POLICIES = ["no_action", "exhaustive_mpc"]
SCENARIOS = ["low", "central", "high"]
PROFILE_ORDER = ["conservative", "central", "optimistic"]
EXPECTED_V2_REPORT_SHA256 = "599c95955cd490cf7df86c11bacf73191e530740b48964b3421b561b914cca3e"
EXPECTED_V2_ROLLOUT_SHA256 = "4d62b0199a234e6373299c65221121864b76b266a204d067cbbb1e16d5ccdb39"
EXPECTED_STAGE5B_CODE_HASHES = {
    "peat_sim_stage5b_core_v1.py": "477bde3fefbd135f5332d0024f729d17a2cb70d6a6a7632157b9e99a1b8c884a",
    "run_peat_sim_stage5b_v1.py": "df6b53480d74cd8d0b0287c4b88ae79eee857a5d4a93b4f947981443c1f7935a",
}

# Exact provenance of the original 1080-job v2.1 bundle that this bridge may reuse.
# These hashes are checked before *any* legacy checkpoint is accepted.
EXPECTED_LEGACY_V21_HASHES = {
    "core": "6bd4362dfe5fcb2ebddf0dfa386061d3c2bc529c0cf0d5e9b703929106c3669b",
    "runner": "9e64cb7f7fb7f5a304642b35b644f43bf0803fec6c420c241582fd2457e438b9",
    "config": "ac4e0c12653e22118c65873f2b94b07be3b9697d03eecf7a4f72a284a257cfc5",
}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(value), handle, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def configure(seed: int, threads: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    count = str(max(1, int(threads)))
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[key] = count


def as_bool_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False).astype(bool)
    text = values.astype("string").str.strip().str.lower()
    mapping = {
        "true": True, "1": True, "yes": True, "y": True,
        "false": False, "0": False, "no": False, "n": False,
        "": False, "<na>": False, "nan": False, "none": False,
    }
    unknown = sorted(set(text.dropna()) - set(mapping))
    if unknown:
        raise ValueError(f"Unrecognised bool-like values: {unknown[:10]}")
    return text.map(mapping).fillna(False).astype(bool)


def parse_args() -> argparse.Namespace:
    root = Path(os.environ.get("PEAT_SIM_ROOT", "."))
    parser = argparse.ArgumentParser(
        description="Run Stage 5B-v2.1 corrected dynamic-bare-peat profile sensitivity."
    )
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument("--contract", type=Path, default=root / "peat_sim_action_contract_v1.json")
    parser.add_argument(
        "--mechanism-config",
        type=Path,
        default=root / "peat_sim_dynamic_bare_peat_profiles_v21_checkpointbridge.json",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=root / "data/processed/world-models/observational-linear-closure-v2/models/selected_ridge_direct.joblib",
    )
    parser.add_argument(
        "--model-report",
        type=Path,
        default=root / "data/processed/world-models/observational-linear-closure-v2/model1_closure_report.json",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=root / "data/processed/final-data-spine/master_panel_2018_01_to_2025_12.parquet",
    )
    parser.add_argument(
        "--transitions",
        type=Path,
        default=root / "data/processed/final-data-spine/transitions_eligible.parquet",
    )
    parser.add_argument(
        "--stage5b-cell-selection",
        type=Path,
        default=root / "outputs/stage5b_v1/03_stage5b_cell_selection.csv",
    )
    parser.add_argument(
        "--stage5b-v2-rollouts",
        type=Path,
        default=root / "outputs/stage5b_v2_dynamic_bare_peat/03_stage5b_v2_matched_rollouts.csv",
    )
    parser.add_argument(
        "--stage5b-v2-report",
        type=Path,
        default=root / "outputs/stage5b_v2_dynamic_bare_peat/05_stage5b_v2_report.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs/stage5b_v21_dynamic_bare_peat_checkpointbridge",
    )
    parser.add_argument(
        "--legacy-v21-output-dir",
        type=Path,
        default=root / "outputs/stage5b_v21_dynamic_bare_peat",
        help=("Original 1080-job v2.1 output directory. With --resume, every existing "
              "_checkpoints/*.csv is scanned dynamically; no completed-count assumption is used."),
    )
    parser.add_argument(
        "--legacy-v21-core",
        type=Path,
        default=root / "peat_sim_stage5b_dynamic_bare_peat_v21.py",
    )
    parser.add_argument(
        "--legacy-v21-runner",
        type=Path,
        default=root / "run_peat_sim_stage5b_dynamic_bare_peat_v21.py",
    )
    parser.add_argument(
        "--legacy-v21-config",
        type=Path,
        default=root / "peat_sim_dynamic_bare_peat_config_v21.json",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--sequence-batch-size", type=int, default=128)
    parser.add_argument("--fast-validation-rows", type=int, default=4096)
    parser.add_argument("--residual-max-rows", type=int, default=100000)
    parser.add_argument("--support-max-rows", type=int, default=200000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    required = [
        args.contract, args.mechanism_config, args.model, args.model_report,
        args.panel, args.transitions, args.stage5b_cell_selection,
        args.stage5b_v2_rollouts, args.stage5b_v2_report,
    ]
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + "; ".join(missing))
    if args.overwrite and args.resume:
        raise ValueError("Use either --overwrite or --resume, not both")
    if args.bootstrap_replicates < 1000:
        raise ValueError("Use at least 1000 cell-clustered bootstrap replicates")


def make_dynamic_simulator(
    model: FastFrozenLinearModelAdapter,
    contract: ActionContract,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    scenario: str,
    seed: int,
    profile: BarePeatProfile,
) -> DynamicBarePeatControlledSimulator:
    return DynamicBarePeatControlledSimulator(
        model=model,
        contract=contract,
        state_std=state_std,
        state_bounds=state_bounds,
        residual_covariance=covariance,
        scenario=scenario,
        seed=int(seed),
        bare_peat_profile=profile,
    )



@dataclasses.dataclass(frozen=True)
class CachedMonthZeroPlan:
    """Scenario-invariant robust MPC decision for one cell/replicate/profile."""
    action: ActionChoice
    diagnostics: dict[str, Any]
    planner_seed: int
    source: str


def _json_list(value: Any, field: str) -> list[Any]:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        raise ValueError(f"Missing {field} in cached month-zero decision")
    parsed = json.loads(str(value))
    if not isinstance(parsed, list):
        raise TypeError(f"{field} is not a JSON list")
    return parsed


def month_zero_plan_from_frame(frame: pd.DataFrame, source: str) -> CachedMonthZeroPlan:
    months = pd.to_numeric(frame["month_index"], errors="raise").astype(int)
    decision = frame[as_bool_series(frame["decision_allowed"]) & (months == 1)]
    if len(decision) != 1:
        raise RuntimeError(f"Expected exactly one month-zero decision in {source}")
    row = decision.iloc[0]
    subtype = "default" if pd.isna(row.get("action_subtype")) else str(row["action_subtype"])
    action = ActionChoice(
        int(pd.to_numeric(row["action_id"], errors="raise")),
        float(pd.to_numeric(row["action_dose"], errors="raise")),
        subtype,
    )
    diagnostics = {
        "best_score": float(pd.to_numeric(row["planner_score"], errors="raise")),
        "score_margin_to_second": (
            None if pd.isna(row.get("planner_score_margin_to_second"))
            else float(pd.to_numeric(row["planner_score_margin_to_second"], errors="raise"))
        ),
        "best_sequence_indices": [
            int(v) for v in _json_list(row["planner_sequence_indices"], "planner_sequence_indices")
        ],
        "best_sequence_labels": [
            str(v) for v in _json_list(row["planner_sequence_labels"], "planner_sequence_labels")
        ],
        "particles": int(pd.to_numeric(row["planner_particles"], errors="raise")),
        "sequence_space_size": int(pd.to_numeric(row["planner_sequence_space_size"], errors="raise")),
    }
    return CachedMonthZeroPlan(
        action=action,
        diagnostics=diagnostics,
        planner_seed=int(pd.to_numeric(row["planner_seed"], errors="raise")),
        source=str(source),
    )


def assert_same_month_zero_plan(
    existing: CachedMonthZeroPlan,
    candidate: CachedMonthZeroPlan,
    tolerance: float = 1e-10,
) -> None:
    same_action = (
        existing.action.action_id == candidate.action.action_id
        and abs(existing.action.dose - candidate.action.dose) <= tolerance
        and existing.action.subtype == candidate.action.subtype
    )
    same_seed = existing.planner_seed == candidate.planner_seed
    same_sequence = (
        existing.diagnostics["best_sequence_indices"]
        == candidate.diagnostics["best_sequence_indices"]
    )
    score_difference = abs(
        float(existing.diagnostics["best_score"])
        - float(candidate.diagnostics["best_score"])
    )
    if not (same_action and same_seed and same_sequence and score_difference <= tolerance):
        raise RuntimeError(
            "Scenario-invariant month-zero planner cache mismatch: "
            f"existing={existing} candidate={candidate}"
        )


def compute_month_zero_plan(
    initial_state: Any,
    replicate: int,
    model: FastFrozenLinearModelAdapter,
    contract: ActionContract,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    climatology: Mapping[int, Mapping[str, float]],
    profile: BarePeatProfile,
    parameters: Mapping[str, Any],
    planner_particles: int = 2048,
) -> CachedMonthZeroPlan:
    """Compute robust month-zero MPC once using a central shell simulator.

    The planner itself evaluates low/central/high response scenarios internally,
    so the outer evaluation scenario must not alter this initial decision.
    """
    outer_seed = paired_outer_seed(int(parameters["seed"]), initial_state.cell_id, replicate)
    simulator = make_dynamic_simulator(
        model, contract, state_std, state_bounds, covariance, "central", outer_seed + 17, profile
    )
    evaluator = DynamicBarePeatExhaustiveEvaluator(
        contract=contract,
        planning_horizon_months=int(parameters["planning_horizon_months"]),
        decision_interval_months=int(parameters["decision_interval_months"]),
        particles=int(planner_particles),
        risk_aversion=float(parameters["risk_aversion"]),
        seed=int(parameters["seed"]),
        use_q10_term=bool(parameters.get("use_q10_term", False)),
        batch_size=int(parameters["sequence_batch_size"]),
    )
    state = initialise_dynamic_bare_peat(initial_state)
    forcing_sequence = make_forcing_sequence(
        state,
        max(int(parameters["planning_horizon_months"]), int(parameters["decision_interval_months"])),
        climatology,
    )
    planner_seed = corrected_planner_seed(
        int(parameters["seed"]), state.cell_id, int(replicate), 0
    )
    action, diagnostics, _ = evaluator.benchmark(
        simulator,
        state,
        forcing_sequence,
        SCENARIOS,
        planner_seed,
        comparator_sequence=None,
        top_k=2,
    )
    return CachedMonthZeroPlan(
        action=action,
        diagnostics=dict(diagnostics),
        planner_seed=int(planner_seed),
        source="computed_once_by_v21_checkpointbridge",
    )


def identify_v2_policy_disagreement_cells(reference_rollouts: pd.DataFrame) -> list[str]:
    """Deterministically recover cells where completed v1 and v2 MPC decisions differed."""
    decisions = reference_rollouts[
        (reference_rollouts["policy"] == "exhaustive_mpc")
        & as_bool_series(reference_rollouts["decision_allowed"])
        & reference_rollouts["simulator_version"].isin(["stage5b_v1", "stage5b_v2"])
    ].copy()
    decisions["action_id"] = pd.to_numeric(decisions["action_id"], errors="raise").astype(int)
    decisions["action_dose"] = pd.to_numeric(decisions["action_dose"], errors="raise").astype(float)
    index = ["cell_id", "scenario", "replicate", "month_index"]
    id_p = decisions.pivot_table(index=index, columns="simulator_version", values="action_id", aggfunc="first")
    dose_p = decisions.pivot_table(index=index, columns="simulator_version", values="action_dose", aggfunc="first")
    required = {"stage5b_v1", "stage5b_v2"}
    if not required.issubset(id_p.columns) or not required.issubset(dose_p.columns):
        raise RuntimeError("Completed v2 reference lacks matched v1/v2 MPC decisions")
    idx = id_p.dropna().index.intersection(dose_p.dropna().index)
    disagree = (
        pd.to_numeric(id_p.loc[idx, "stage5b_v1"]).astype(int).to_numpy()
        != pd.to_numeric(id_p.loc[idx, "stage5b_v2"]).astype(int).to_numpy()
    ) | (
        np.abs(
            pd.to_numeric(dose_p.loc[idx, "stage5b_v1"]).to_numpy(float)
            - pd.to_numeric(dose_p.loc[idx, "stage5b_v2"]).to_numpy(float)
        ) > 1e-12
    )
    return sorted(set(idx.get_level_values("cell_id")[disagree].astype(str)))


def mechanism_audit_cells(cell_selection: pd.DataFrame) -> list[str]:
    ordered = cell_selection.sort_values("bare_peat_fraction")
    return list(dict.fromkeys([
        str(ordered.iloc[0]["cell_id"]),
        str(ordered.iloc[len(ordered) // 2]["cell_id"]),
        str(ordered.iloc[-1]["cell_id"]),
    ]))


def build_profile_cells(
    cell_selection: pd.DataFrame,
    reference_rollouts: pd.DataFrame,
) -> tuple[dict[str, list[str]], list[str], list[str]]:
    all_cells = cell_selection.sort_values("selection_rank")["cell_id"].astype(str).tolist()
    disagreement = identify_v2_policy_disagreement_cells(reference_rollouts)
    audit = mechanism_audit_cells(cell_selection)
    targeted = [cell for cell in all_cells if cell in set(disagreement).union(audit)]
    if not disagreement:
        raise RuntimeError("Expected completed v2 to contain at least one v1-v2 policy disagreement")
    if not set(disagreement).issubset(targeted):
        raise RuntimeError("Targeted mechanism set must contain every v2 policy-disagreement cell")
    return {
        "central": all_cells,
        "conservative": targeted,
        "optimistic": targeted,
    }, disagreement, audit



def final_checkpoint_path(
    checkpoints: Path,
    *,
    cell_id: str,
    scenario: str,
    replicate: int,
    profile_name: str,
    policy: str,
    config_hash: str,
    seed: int,
) -> Path:
    """Canonical checkpoint path for the reduced final-gate matrix."""
    scope = "full20" if profile_name == "central" else "targeted"
    key = stable_hash(
        "stage5b_v21_dynamic_bare_peat_checkpointbridge",
        cell_id,
        scenario,
        int(replicate),
        profile_name,
        policy,
        scope,
        2048,
        config_hash,
        int(seed),
    )[:24]
    return checkpoints / f"{key}.csv"


def _singleton(frame: pd.DataFrame, column: str) -> Any:
    if column not in frame.columns:
        raise ValueError(f"Legacy checkpoint missing {column}")
    values = frame[column].dropna().unique().tolist()
    if len(values) != 1:
        raise ValueError(f"Legacy checkpoint {column} is not singleton: {values[:5]}")
    return values[0]


def legacy_job_identity(frame: pd.DataFrame) -> tuple[str, str, int, str, str]:
    """Recover job identity from file contents, never from filename/order."""
    return (
        str(_singleton(frame, "cell_id")),
        str(_singleton(frame, "scenario")),
        int(pd.to_numeric(_singleton(frame, "replicate"), errors="raise")),
        str(_singleton(frame, "mechanism_profile")),
        str(_singleton(frame, "policy")),
    )


def profiles_numerically_equal(
    legacy_profiles: Mapping[str, BarePeatProfile],
    current_profiles: Mapping[str, BarePeatProfile],
) -> bool:
    if set(legacy_profiles) != set(current_profiles):
        return False
    # The profile manifest contains the mechanism parameters; config_version is
    # outside each manifest and therefore does not block scientifically identical reuse.
    return all(legacy_profiles[name].manifest() == current_profiles[name].manifest()
               for name in legacy_profiles)


def validate_legacy_checkpoint_for_reuse(
    frame: pd.DataFrame,
    *,
    profile_cells: Mapping[str, Sequence[str]],
    parameters: Mapping[str, Any],
    target_count: int,
) -> tuple[str, str, int, str, str]:
    """Validate one original-v2.1 checkpoint independently of its hash filename.

    Returns its recovered job identity only when it is complete, belongs to the
    reduced matrix, uses the exact paired draws, and (for MPC) uses the frozen
    planner seeds and 2,048 particles at every decision.
    """
    cell_id, scenario, replicate, profile_name, policy = legacy_job_identity(frame)
    if scenario not in SCENARIOS or profile_name not in PROFILE_ORDER or policy not in POLICIES:
        raise ValueError("Legacy checkpoint is outside recognised Stage5B-v2.1 job domains")
    if cell_id not in set(map(str, profile_cells.get(profile_name, []))):
        raise LookupError("Legacy checkpoint is scientifically valid but outside final-gate matrix")
    if replicate not in (0, 1, 2):
        raise ValueError(f"Unexpected replicate {replicate}")

    validate_checkpoint(
        frame,
        cell_id=cell_id,
        scenario=scenario,
        replicate=replicate,
        policy=policy,
        profile_name=profile_name,
    )

    outer_seed = paired_outer_seed(int(parameters["seed"]), cell_id, replicate)
    expected_draws = ExogenousDraws.generate(36, int(target_count), outer_seed)
    observed_process = str(_singleton(frame, "process_draw_hash"))
    observed_efficacy = str(_singleton(frame, "efficacy_draw_hash"))
    if observed_process != str(expected_draws.process_hash):
        raise ValueError("Legacy checkpoint process_draw_hash does not match frozen paired draw")
    if observed_efficacy != str(expected_draws.efficacy_hash):
        raise ValueError("Legacy checkpoint efficacy_draw_hash does not match frozen paired draw")

    decision = frame[as_bool_series(frame["decision_allowed"])].copy()
    decision_months = pd.to_numeric(decision["month_index"], errors="raise").astype(int) - 1
    if sorted(decision_months.tolist()) != [0, 6, 12, 18]:
        raise ValueError(f"Legacy checkpoint decision months are {sorted(decision_months.tolist())}")

    if policy == "exhaustive_mpc":
        particles = pd.to_numeric(decision["planner_particles"], errors="raise").astype(int)
        if not bool((particles == 2048).all()):
            raise ValueError("Legacy MPC checkpoint was not planned with 2048 particles")
        if "planner_sequence_space_size" in decision.columns:
            sizes = pd.to_numeric(decision["planner_sequence_space_size"], errors="raise").astype(int)
            if not bool((sizes == 343).all()):
                raise ValueError("Legacy MPC checkpoint does not use exhaustive 343-sequence space")
        observed_seeds = pd.to_numeric(decision["planner_seed"], errors="raise").astype(int).tolist()
        expected_seeds = [
            int(corrected_planner_seed(int(parameters["seed"]), cell_id, replicate, int(month)))
            for month in decision_months.tolist()
        ]
        if observed_seeds != expected_seeds:
            raise ValueError(
                f"Legacy planner seeds differ from frozen corrected seeds: "
                f"observed={observed_seeds} expected={expected_seeds}"
            )
    return cell_id, scenario, replicate, profile_name, policy


def bridge_legacy_v21_checkpoints(
    *,
    args: argparse.Namespace,
    checkpoints: Path,
    profile_cells: Mapping[str, Sequence[str]],
    profiles: Mapping[str, BarePeatProfile],
    parameters: Mapping[str, Any],
    target_count: int,
    config_hash: str,
) -> dict[str, Any]:
    """Dynamically salvage useful completed jobs from the interrupted 1080-job run.

    No progress number is assumed. Every *.csv currently present in the old
    _checkpoints directory is inspected. Valid jobs outside the reduced matrix are
    ignored; invalid/partial files are rejected and will simply be recomputed if
    needed. Existing valid bridge checkpoints always take precedence.
    """
    stats: dict[str, Any] = {
        "enabled": bool(args.resume),
        "legacy_output_dir": str(args.legacy_v21_output_dir),
        "legacy_checkpoint_dir": str(args.legacy_v21_output_dir / "_checkpoints"),
        "files_discovered": 0,
        "useful_valid_discovered": 0,
        "imported_to_bridge": 0,
        "already_present_in_bridge": 0,
        "valid_but_outside_finalgate": 0,
        "rejected_invalid_or_partial": 0,
        "duplicate_useful_jobs": 0,
        "rejection_examples": [],
        "imported_job_examples": [],
    }
    if not args.resume:
        return stats
    legacy_checkpoint_dir = args.legacy_v21_output_dir / "_checkpoints"
    if not legacy_checkpoint_dir.is_dir():
        stats["status"] = "NO_LEGACY_CHECKPOINT_DIRECTORY_FOUND"
        return stats

    provenance_paths = {
        "core": args.legacy_v21_core,
        "runner": args.legacy_v21_runner,
        "config": args.legacy_v21_config,
    }
    missing = [str(path) for path in provenance_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Legacy checkpoints exist but exact original v2.1 provenance files are missing: "
            + "; ".join(missing)
        )
    actual_hashes = {name: sha256_file(path) for name, path in provenance_paths.items()}
    mismatches = {
        name: {"expected": EXPECTED_LEGACY_V21_HASHES[name], "actual": actual_hashes[name]}
        for name in EXPECTED_LEGACY_V21_HASHES
        if actual_hashes[name] != EXPECTED_LEGACY_V21_HASHES[name]
    }
    if mismatches:
        raise RuntimeError(
            "Refusing legacy checkpoint reuse because original v2.1 code/config hashes differ: "
            + json.dumps(mismatches, sort_keys=True)
        )
    legacy_profiles, _ = load_profiles(args.legacy_v21_config)
    if not profiles_numerically_equal(legacy_profiles, profiles):
        raise RuntimeError(
            "Refusing legacy reuse: original v2.1 and checkpoint-bridge mechanism profiles are numerically different"
        )
    stats["legacy_provenance_hashes"] = actual_hashes
    stats["profile_manifests_identical"] = True

    seen_jobs: set[tuple[str, str, int, str, str]] = set()
    for legacy_path in sorted(legacy_checkpoint_dir.glob("*.csv")):
        stats["files_discovered"] += 1
        try:
            frame = pd.read_csv(legacy_path, low_memory=False)
            try:
                identity = validate_legacy_checkpoint_for_reuse(
                    frame,
                    profile_cells=profile_cells,
                    parameters=parameters,
                    target_count=target_count,
                )
            except LookupError:
                # Complete/recognisable but no longer scientifically needed.
                # We intentionally do not copy it into the reduced run.
                stats["valid_but_outside_finalgate"] += 1
                continue
            if identity in seen_jobs:
                stats["duplicate_useful_jobs"] += 1
                continue
            seen_jobs.add(identity)
            cell_id, scenario, replicate, profile_name, policy = identity
            stats["useful_valid_discovered"] += 1
            destination = final_checkpoint_path(
                checkpoints,
                cell_id=cell_id,
                scenario=scenario,
                replicate=replicate,
                profile_name=profile_name,
                policy=policy,
                config_hash=config_hash,
                seed=int(parameters["seed"]),
            )
            if destination.is_file():
                existing = pd.read_csv(destination, low_memory=False)
                validate_checkpoint(
                    existing,
                    cell_id=cell_id,
                    scenario=scenario,
                    replicate=replicate,
                    policy=policy,
                    profile_name=profile_name,
                )
                stats["already_present_in_bridge"] += 1
                continue

            imported = frame.copy()
            if "planner_month_zero_reused" not in imported.columns:
                imported["planner_month_zero_reused"] = False
            if "planner_month_zero_cache_source" not in imported.columns:
                imported["planner_month_zero_cache_source"] = None
            imported["checkpoint_origin"] = "legacy_v21_exact_compatible"
            imported["legacy_checkpoint_filename"] = legacy_path.name
            imported["legacy_checkpoint_sha256"] = sha256_file(legacy_path)
            atomic_csv(destination, imported)
            stats["imported_to_bridge"] += 1
            if len(stats["imported_job_examples"]) < 12:
                stats["imported_job_examples"].append({
                    "cell_id": cell_id,
                    "scenario": scenario,
                    "replicate": replicate,
                    "profile": profile_name,
                    "policy": policy,
                    "legacy_file": legacy_path.name,
                    "bridge_file": destination.name,
                })
        except Exception as exc:
            stats["rejected_invalid_or_partial"] += 1
            if len(stats["rejection_examples"]) < 12:
                stats["rejection_examples"].append({
                    "file": legacy_path.name,
                    "reason": f"{type(exc).__name__}: {exc}",
                })
    stats["status"] = "LEGACY_SCAN_COMPLETE"
    return stats


def augment_rollout_row(
    base: dict[str, Any],
    state: Any,
    components: Mapping[str, Any] | None,
    profile: str,
) -> dict[str, Any]:
    baseline = float(state.static["bare_peat_fraction"])
    bare = dynamic_bare_peat(state)
    before = bare if components is None else float(components["bare_peat_before"])
    reduction = 0.0 if components is None else float(components["bare_peat_action_reduction"])
    reexposure = 0.0 if components is None else float(components["bare_peat_reexposure"])
    base.update(
        {
            "simulator_version": "stage5b_v21",
            "bare_peat_state_mode": "explicit_simulated_dynamic_b_t_action_start_reference",
            "mechanism_profile": str(profile),
            "baseline_bare_peat_fraction": baseline,
            "simulated_bare_peat_fraction": bare,
            "bare_peat_change_from_baseline": bare - baseline,
            "bare_peat_before": before,
            "bare_peat_action_reduction": reduction,
            "bare_peat_reexposure": reexposure,
        }
    )
    return base


def validate_checkpoint(
    frame: pd.DataFrame,
    *,
    cell_id: str,
    scenario: str,
    replicate: int,
    policy: str,
    profile_name: str,
) -> None:
    required = {
        "cell_id", "scenario", "replicate", "policy", "month_index",
        "simulator_version", "mechanism_profile", "process_draw_hash",
        "efficacy_draw_hash", "action_id", "decision_allowed",
        "simulated_bare_peat_fraction",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Checkpoint missing columns: {missing}")
    if len(frame) != 37:
        raise ValueError(f"Checkpoint has {len(frame)} rows; expected 37")
    expected = {
        "cell_id": str(cell_id),
        "scenario": str(scenario),
        "replicate": int(replicate),
        "policy": str(policy),
        "simulator_version": "stage5b_v21",
        "mechanism_profile": str(profile_name),
    }
    for column, value in expected.items():
        observed = frame[column].dropna().unique().tolist()
        if len(observed) != 1 or str(observed[0]) != str(value):
            raise ValueError(f"Checkpoint {column}={observed!r}; expected {value!r}")
    months = pd.to_numeric(frame["month_index"], errors="raise").astype(int)
    if sorted(months.tolist()) != list(range(37)) or months.duplicated().any():
        raise ValueError("Checkpoint must contain month_index 0..36 exactly once")
    if frame["process_draw_hash"].nunique(dropna=False) != 1:
        raise ValueError("Checkpoint process draws are not paired within trajectory")
    if frame["efficacy_draw_hash"].nunique(dropna=False) != 1:
        raise ValueError("Checkpoint efficacy draws are not paired within trajectory")
    bare = pd.to_numeric(frame["simulated_bare_peat_fraction"], errors="raise")
    if not np.isfinite(bare.to_numpy(float)).all() or not bare.between(0.0, 1.0).all():
        raise ValueError("Checkpoint contains invalid dynamic bare peat")
    decision = as_bool_series(frame["decision_allowed"])
    if int(decision.sum()) != 4:
        raise ValueError(f"Checkpoint has {int(decision.sum())} decisions; expected 4")
    if policy == "no_action":
        action = pd.to_numeric(frame["action_id"], errors="coerce").fillna(0).astype(int)
        if bool((action != 0).any()):
            raise ValueError("No-action checkpoint contains a non-zero action")


def run_policy(
    policy: str,
    scenario: str,
    replicate: int,
    initial_state: Any,
    draws: ExogenousDraws,
    model: FastFrozenLinearModelAdapter,
    contract: ActionContract,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    climatology: Mapping[int, Mapping[str, float]],
    support: TrainingSupportModel,
    planner_particles: int,
    profile: BarePeatProfile,
    parameters: Mapping[str, Any],
    month_zero_plan: CachedMonthZeroPlan | None = None,
) -> pd.DataFrame:
    outer_seed = paired_outer_seed(int(parameters["seed"]), initial_state.cell_id, replicate)
    simulator = make_dynamic_simulator(
        model, contract, state_std, state_bounds, covariance, scenario, outer_seed + 17, profile
    )
    exhaustive = DynamicBarePeatExhaustiveEvaluator(
        contract=contract,
        planning_horizon_months=int(parameters["planning_horizon_months"]),
        decision_interval_months=int(parameters["decision_interval_months"]),
        particles=int(planner_particles),
        risk_aversion=float(parameters["risk_aversion"]),
        seed=int(parameters["seed"]),
        use_q10_term=bool(parameters.get("use_q10_term", False)),
        batch_size=int(parameters["sequence_batch_size"]),
    )
    state = initialise_dynamic_bare_peat(initial_state)
    first_forcing = make_forcing_sequence(state, 1, climatology)[0]
    first = stage5b_rollout_row(
        policy, scenario, replicate, outer_seed, state, simulator, support,
        first_forcing, draws.process_hash, draws.efficacy_hash, phase="initial",
    )
    first = augment_rollout_row(first, state, None, profile.name)
    first["planner_month_zero_reused"] = False
    first["planner_month_zero_cache_source"] = None
    rows = [first]
    control_horizon = int(parameters["control_horizon_months"])
    evaluation_horizon = int(parameters["evaluation_horizon_months"])
    planning_horizon = int(parameters["planning_horizon_months"])
    decision_interval = int(parameters["decision_interval_months"])
    seed = int(parameters["seed"])
    for month in range(evaluation_horizon):
        phase = "control" if month < control_horizon else "evaluation_tail"
        forcing_sequence = make_forcing_sequence(
            state, max(planning_horizon, decision_interval), climatology
        )
        decision_allowed = month < control_horizon and month % decision_interval == 0
        planner_seed: int | None = None
        diagnostics: dict[str, Any] | None = None
        reused_month_zero = False
        cache_source: str | None = None
        if not decision_allowed or policy == "no_action":
            action = ActionChoice(0, 0.0)
        elif policy == "exhaustive_mpc":
            planner_seed = corrected_planner_seed(seed, state.cell_id, replicate, month)
            if month == 0 and month_zero_plan is not None:
                if planner_seed != month_zero_plan.planner_seed:
                    raise RuntimeError("Cached month-zero planner seed does not match frozen seed")
                action = month_zero_plan.action
                diagnostics = dict(month_zero_plan.diagnostics)
                reused_month_zero = True
                cache_source = month_zero_plan.source
            else:
                action, diagnostics, _ = exhaustive.benchmark(
                    simulator,
                    state,
                    forcing_sequence,
                    SCENARIOS,
                    planner_seed,
                    comparator_sequence=None,
                    top_k=2,
                )
        else:
            raise ValueError(f"Unknown policy {policy!r}")
        result, components = simulator.step_controlled(
            state,
            action,
            forcing_sequence[0],
            draws.process_standard_normal[month],
            draws.efficacy_standard_normal[month],
        )
        state = result.state
        next_forcing = make_forcing_sequence(state, 1, climatology)[0]
        base = stage5b_rollout_row(
            policy, scenario, replicate, outer_seed, state, simulator, support,
            next_forcing, draws.process_hash, draws.efficacy_hash,
            phase=phase, action=action, result=result, components=components,
            planner_seed=planner_seed, planner_diagnostics=diagnostics,
            decision_allowed=decision_allowed,
        )
        row = augment_rollout_row(base, state, components, profile.name)
        row["planner_month_zero_reused"] = bool(reused_month_zero)
        row["planner_month_zero_cache_source"] = cache_source
        rows.append(row)
    return pd.DataFrame(rows)


def audit_row(check: str, status: bool, **details: Any) -> dict[str, Any]:
    return {"check": check, "status": "PASS" if status else "FAIL", **details}


def deterministic_path(
    simulator: DynamicBarePeatControlledSimulator,
    initial: Any,
    choices: Sequence[ActionChoice],
    climatology: Mapping[int, Mapping[str, float]],
    months: int,
) -> tuple[Any, list[dict[str, Any]]]:
    state = initial.clone()
    if BARE_PEAT_KEY not in state.latent:
        state = initialise_dynamic_bare_peat(state)
    rows: list[dict[str, Any]] = []
    zero = np.zeros(len(simulator.state_names), dtype=float)
    for month in range(months):
        action = choices[month] if month < len(choices) else ActionChoice(0, 0.0)
        forcing = make_forcing_sequence(state, 1, climatology)[0]
        result, components = simulator.step_controlled(state, action, forcing, zero, 0.0)
        state = result.state
        rows.append(
            {
                "month": month + 1,
                "bare": dynamic_bare_peat(state),
                "reduction": float(components["bare_peat_action_reduction"]),
                "reexposure": float(components["bare_peat_reexposure"]),
                "reward": float(result.reward),
            }
        )
    return state, rows


def run_mechanism_audits(
    model: FastFrozenLinearModelAdapter,
    contract: ActionContract,
    panel: pd.DataFrame,
    cell_selection: pd.DataFrame,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    climatology: Mapping[int, Mapping[str, float]],
    profiles: Mapping[str, BarePeatProfile],
    primary_profile: BarePeatProfile,
    parameters: Mapping[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rows.append(audit_row(
        "dynamic_bare_peat_not_in_reward",
        BARE_PEAT_KEY not in contract.reward["state_change_weights"],
    ))
    rows.append(audit_row(
        "action_catalogue_unchanged",
        len(contract.enabled_choices(False)) == 7,
        enabled_choice_count=len(contract.enabled_choices(False)),
    ))
    initial_values = []
    for cell_id in cell_selection["cell_id"].astype(str):
        state = make_dynamic_initial_state(
            initial_row_for_cell(panel, cell_id, str(parameters["start_date"])),
            budget=float(parameters["initial_budget"]),
        )
        initial_values.append(abs(dynamic_bare_peat(state) - float(state.static["bare_peat_fraction"])))
    rows.append(audit_row(
        "b0_equals_observed_baseline_for_all_cells",
        max(initial_values, default=0.0) <= 1e-15,
        maximum_absolute_difference=max(initial_values, default=0.0),
    ))

    ordered = cell_selection.sort_values("bare_peat_fraction")
    audit_cells = [
        str(ordered.iloc[0]["cell_id"]),
        str(ordered.iloc[len(ordered) // 2]["cell_id"]),
        str(ordered.iloc[-1]["cell_id"]),
    ]
    profile_terminal: dict[tuple[str, str, float], float] = {}
    for profile_name in PROFILE_ORDER:
        profile = profiles[profile_name]
        for cell_id in audit_cells:
            initial = make_dynamic_initial_state(
                initial_row_for_cell(panel, cell_id, str(parameters["start_date"])),
                budget=float(parameters["initial_budget"]),
            )
            for dose in [0.0, 0.5, 1.0]:
                simulator = make_dynamic_simulator(
                    model, contract, state_std, state_bounds, covariance, "central", 19001, profile
                )
                actions = [
                    ActionChoice(2, dose, "brash_spreading") if dose > 0 else ActionChoice(0, 0.0)
                ]
                terminal, path = deterministic_path(simulator, initial, actions, climatology, 36)
                terminal_bare = dynamic_bare_peat(terminal)
                profile_terminal[(profile_name, cell_id, dose)] = terminal_bare
                rows.append(audit_row(
                    "profile_path_bounds",
                    all(0.0 <= row["bare"] <= 1.0 for row in path),
                    profile=profile_name,
                    cell_id=cell_id,
                    dose=dose,
                    baseline=float(initial.static["bare_peat_fraction"]),
                    terminal_bare_peat=terminal_bare,
                    cumulative_action_reduction=float(sum(row["reduction"] for row in path)),
                    cumulative_reexposure=float(sum(row["reexposure"] for row in path)),
                ))
    for profile_name in PROFILE_ORDER:
        for cell_id in audit_cells:
            no = profile_terminal[(profile_name, cell_id, 0.0)]
            half = profile_terminal[(profile_name, cell_id, 0.5)]
            full = profile_terminal[(profile_name, cell_id, 1.0)]
            rows.append(audit_row(
                "dose_monotonicity_full_le_half_le_no_action",
                full <= half + 1e-12 and half <= no + 1e-12,
                profile=profile_name,
                cell_id=cell_id,
                no_action_terminal=no,
                half_dose_terminal=half,
                full_dose_terminal=full,
            ))
    for cell_id in audit_cells:
        conservative = profile_terminal[("conservative", cell_id, 1.0)]
        central = profile_terminal[("central", cell_id, 1.0)]
        optimistic = profile_terminal[("optimistic", cell_id, 1.0)]
        rows.append(audit_row(
            "profile_monotonicity_optimistic_le_central_le_conservative",
            optimistic <= central + 1e-12 and central <= conservative + 1e-12,
            cell_id=cell_id,
            conservative_terminal=conservative,
            central_terminal=central,
            optimistic_terminal=optimistic,
        ))

    # Missing v2 invariant: a cell mapped with b0 ~= 0 must be able to treat
    # bare peat that appears later through the explicit re-exposure process.
    zero_candidates = ordered[pd.to_numeric(ordered["bare_peat_fraction"], errors="coerce") <= 1e-12]
    if zero_candidates.empty:
        zero_cell = str(ordered.iloc[0]["cell_id"])
    else:
        zero_cell = str(zero_candidates.iloc[0]["cell_id"])
    exposure_state = make_dynamic_initial_state(
        initial_row_for_cell(panel, zero_cell, str(parameters["start_date"])),
        budget=float(parameters["initial_budget"]),
    )
    exposure_sim = make_dynamic_simulator(
        model, contract, state_std, state_bounds, covariance, "central", 19004, primary_profile
    )
    threshold = float(primary_profile.minimum_material_bare_peat_fraction)
    zero_noise = np.zeros(len(model.target_names), dtype=float)
    exposure_months = 0
    while dynamic_bare_peat(exposure_state) < max(threshold * 1.25, threshold + 1e-6) and exposure_months < 60:
        forcing = make_forcing_sequence(exposure_state, 1, climatology)[0]
        result, _ = exposure_sim.step_controlled(
            exposure_state, ActionChoice(0, 0.0), forcing, zero_noise, 0.0
        )
        exposure_state = result.state
        exposure_months += 1
    exposed = dynamic_bare_peat(exposure_state)
    rows.append(audit_row(
        "zero_baseline_can_reexpose_above_material_threshold",
        float(exposure_state.static["bare_peat_fraction"]) <= 1e-12 and exposed > threshold,
        cell_id=zero_cell,
        baseline=float(exposure_state.static["bare_peat_fraction"]),
        exposure_after_months=exposed,
        months_to_threshold=exposure_months,
        material_threshold=threshold,
    ))
    terminals: dict[float, float] = {}
    reductions: dict[float, float] = {}
    references: dict[float, float] = {}
    for dose in [0.0, 0.5, 1.0]:
        simulator = make_dynamic_simulator(
            model, contract, state_std, state_bounds, covariance, "central", 19005, primary_profile
        )
        action = ActionChoice(2, dose, "brash_spreading") if dose > 0 else ActionChoice(0, 0.0)
        terminal, path = deterministic_path(simulator, exposure_state, [action], climatology, 24)
        terminals[dose] = dynamic_bare_peat(terminal)
        reductions[dose] = float(sum(row["reduction"] for row in path))
        if dose > 0:
            stabilisations = [
                item for item in terminal.interventions
                if int(item.action_id) == int(primary_profile.stabilisation_action_id)
            ]
            references[dose] = float(getattr(stabilisations[-1], "bare_peat_at_action_start"))
    new_exposure_pass = (
        terminals[1.0] < terminals[0.5] - 1e-12
        and terminals[0.5] < terminals[0.0] - 1e-12
        and reductions[1.0] > reductions[0.5] > 0.0
        and abs(references[0.5] - exposed) <= 1e-12
        and abs(references[1.0] - exposed) <= 1e-12
    )
    rows.append(audit_row(
        "newly_reexposed_bare_peat_is_directly_treatable",
        new_exposure_pass,
        cell_id=zero_cell,
        exposure_at_action_start=exposed,
        no_action_terminal=terminals[0.0],
        half_dose_terminal=terminals[0.5],
        full_dose_terminal=terminals[1.0],
        half_cumulative_direct_reduction=reductions[0.5],
        full_cumulative_direct_reduction=reductions[1.0],
        half_reference=references.get(0.5),
        full_reference=references.get(1.0),
    ))

    # Dynamic Sphagnum gate and frozen observational-model semantics.
    test_cell = audit_cells[-1]
    state = make_dynamic_initial_state(
        initial_row_for_cell(panel, test_cell, str(parameters["start_date"])),
        budget=float(parameters["initial_budget"]),
    )
    simulator = make_dynamic_simulator(
        model, contract, state_std, state_bounds, covariance, "central", 19002, primary_profile
    )
    for name in ["surface_stability", "hydrological_recovery", "vegetation_establishment"]:
        state.latent[name] = 0.8
    state.latent["sphagnum_establishment"] = 0.1
    state.latent[BARE_PEAT_KEY] = min(1.0, primary_profile.sphagnum_max_dynamic_bare_peat_fraction + 0.05)
    valid_high, reason_high, _ = simulator._validate_action(state, ActionChoice(3, 0.5, "propagated_plug"))
    state.latent[BARE_PEAT_KEY] = max(0.0, primary_profile.sphagnum_max_dynamic_bare_peat_fraction - 0.01)
    valid_low, reason_low, _ = simulator._validate_action(state, ActionChoice(3, 0.5, "propagated_plug"))
    rows.append(audit_row(
        "sphagnum_dynamic_bare_peat_gate",
        (not valid_high) and reason_high == "dynamic_bare_peat_above_sphagnum_threshold" and valid_low,
        above_threshold_valid=valid_high,
        above_threshold_reason=reason_high,
        below_threshold_valid=valid_low,
        below_threshold_reason=reason_low,
    ))
    state.latent[BARE_PEAT_KEY] = 0.0
    forcing = make_forcing_sequence(state, 1, climatology)[0]
    feature = simulator._feature_dict(state, forcing)
    rows.append(audit_row(
        "frozen_model_uses_baseline_not_simulated_bare_peat",
        abs(float(feature["bare_peat_fraction"]) - float(state.static["bare_peat_fraction"])) <= 1e-15,
        model_feature=float(feature["bare_peat_fraction"]),
        baseline=float(state.static["bare_peat_fraction"]),
        simulated_bare_peat=dynamic_bare_peat(state),
    ))
    high = state.clone(); low = state.clone()
    high.latent[BARE_PEAT_KEY] = 0.9; low.latent[BARE_PEAT_KEY] = 0.0
    rows.append(audit_row(
        "no_direct_health_reward_for_bare_peat",
        abs(simulator.health_score(high) - simulator.health_score(low)) <= 1e-15,
        health_high=simulator.health_score(high),
        health_low=simulator.health_score(low),
    ))

    # Scalar/vector parity, including the new-exposure action-start edge case.
    evaluator = DynamicBarePeatExhaustiveEvaluator(
        contract=contract,
        planning_horizon_months=int(parameters["planning_horizon_months"]),
        decision_interval_months=int(parameters["decision_interval_months"]),
        particles=1,
        risk_aversion=float(parameters["risk_aversion"]),
        seed=int(parameters["seed"]),
        use_q10_term=bool(parameters.get("use_q10_term", False)),
        batch_size=1,
    )
    parity_states = [
        make_dynamic_initial_state(
            initial_row_for_cell(panel, test_cell, str(parameters["start_date"])),
            budget=float(parameters["initial_budget"]),
        ),
        exposure_state.clone(),
    ]
    choice_index = {
        (int(choice.action_id), float(choice.dose)): idx for idx, choice in enumerate(evaluator.choices)
    }
    sequences = [
        [choice_index.get((0, 0.0), 0)] * evaluator.decision_steps,
        [choice_index.get((2, 0.5), 0)] + [choice_index.get((0, 0.0), 0)] * (evaluator.decision_steps - 1),
        [choice_index.get((2, 1.0), 0)] + [choice_index.get((0, 0.0), 0)] * (evaluator.decision_steps - 1),
    ]
    max_difference = 0.0
    parity_cases = 0
    discount = float(contract.reward["discount"])
    terminal_weight = float(contract.reward["terminal_health_weight"])
    for initial in parity_states:
        forcing_sequence = make_forcing_sequence(
            initial, int(parameters["planning_horizon_months"]), climatology
        )
        for sequence in sequences:
            scalar_sim = make_dynamic_simulator(
                model, contract, state_std, state_bounds, covariance, "central", 19003, primary_profile
            )
            vector_eval, vector_trace = evaluator.trace_sequence(
                scalar_sim, initial, sequence, forcing_sequence, "central"
            )
            scalar_state = initial.clone()
            discounted = 0.0
            for month in range(int(parameters["planning_horizon_months"])):
                decision_index = month // int(parameters["decision_interval_months"])
                if month % int(parameters["decision_interval_months"]) == 0:
                    action = evaluator.choices[int(sequence[decision_index])]
                else:
                    action = ActionChoice(0, 0.0)
                result, _ = scalar_sim.step_controlled(
                    scalar_state, action, forcing_sequence[month],
                    np.zeros(len(model.target_names)), 0.0,
                )
                scalar_state = result.state
                discounted += (discount**month) * float(result.reward)
                trace = vector_trace[month]
                dyn_v = trace["dynamic"][0, 0]
                lat_v = trace["latent"][0, 0]
                bare_v = float(trace["bare_after"][0, 0])
                budget_v = float(trace["budget"][0, 0])
                diffs = [
                    np.max(np.abs(dyn_v - np.asarray([scalar_state.dynamic[n] for n in model.target_names]))),
                    np.max(np.abs(lat_v - np.asarray([scalar_state.latent[n] for n in contract.latent_names]))),
                    abs(bare_v - dynamic_bare_peat(scalar_state)),
                    abs(budget_v - scalar_state.budget_remaining),
                ]
                max_difference = max(max_difference, *(float(v) for v in diffs))
            scalar_score = discounted + (discount ** int(parameters["planning_horizon_months"])) * terminal_weight * scalar_sim.health_score(scalar_state)
            max_difference = max(max_difference, abs(float(vector_eval.scores[0]) - scalar_score))
            parity_cases += 1
    rows.append(audit_row(
        "scalar_vector_dynamic_bare_peat_parity_including_reexposure_edge_case",
        max_difference <= 1e-10,
        maximum_absolute_difference=max_difference,
        cases_tested=parity_cases,
    ))
    return pd.DataFrame(rows)


def summarise_rollouts(
    rollouts: pd.DataFrame,
    contract: ActionContract,
    initial_budget: float,
    horizons: Sequence[int] = (24, 36),
) -> pd.DataFrame:
    discount = float(contract.reward["discount"])
    terminal_weight = float(contract.reward["terminal_health_weight"])
    rows: list[dict[str, Any]] = []
    keys = [
        "simulator_version", "mechanism_profile", "policy", "scenario",
        "replicate", "outer_seed", "cell_id",
    ]
    for values, group in rollouts.groupby(keys, sort=False):
        key = dict(zip(keys, values))
        group = group.sort_values("month_index")
        baseline_bare = float(group.iloc[0]["baseline_bare_peat_fraction"])
        for horizon in horizons:
            steps = group[(pd.to_numeric(group["month_index"]) > 0) & (pd.to_numeric(group["month_index"]) <= horizon)]
            terminal = group[pd.to_numeric(group["month_index"]) == horizon]
            if len(steps) != horizon or len(terminal) != 1:
                raise ValueError(f"Incomplete rollout {key} horizon={horizon}")
            rewards = pd.to_numeric(steps["step_reward"], errors="raise").to_numpy(float)
            discounted = float(np.sum((discount ** np.arange(horizon)) * rewards))
            terminal_health = float(terminal.iloc[0]["health_after"])
            terminal_contribution = float((discount**horizon) * terminal_weight * terminal_health)
            actions = steps[pd.to_numeric(steps["action_id"], errors="coerce").fillna(0) != 0]
            terminal_bare = float(terminal.iloc[0]["simulated_bare_peat_fraction"])
            rows.append({
                **key,
                "horizon_months": int(horizon),
                "discounted_step_return": discounted,
                "terminal_health": terminal_health,
                "terminal_health_contribution": terminal_contribution,
                "planner_aligned_objective": discounted + terminal_contribution,
                "budget_remaining": float(terminal.iloc[0]["budget_remaining"]),
                "budget_spent": float(initial_budget - float(terminal.iloc[0]["budget_remaining"])),
                "intervention_count": int(len(actions)),
                "outside_q995_fraction": float(as_bool_series(steps["support_outside_q995"]).mean()),
                "terminal_bare_peat_fraction": terminal_bare,
                "bare_peat_reduction_from_baseline": baseline_bare - terminal_bare,
                "cumulative_bare_peat_action_reduction": float(pd.to_numeric(steps["bare_peat_action_reduction"], errors="coerce").sum()),
                "cumulative_bare_peat_reexposure": float(pd.to_numeric(steps["bare_peat_reexposure"], errors="coerce").sum()),
            })
    return pd.DataFrame(rows)


def _bootstrap_values(values: np.ndarray, replicates: int, rng: np.random.Generator) -> tuple[float, float]:
    if len(values) == 0:
        return np.nan, np.nan
    samples = rng.integers(0, len(values), size=(int(replicates), len(values)))
    means = np.mean(values[samples], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def effect_row(
    *,
    contrast_type: str,
    scenario: str,
    horizon: int,
    policy: str,
    metric: str,
    contrast: str,
    diff: pd.Series,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    cell = diff.dropna().groupby(level="cell_id").mean().to_numpy(float)
    low, high = _bootstrap_values(cell, replicates, rng)
    return {
        "contrast_type": contrast_type,
        "scenario": scenario,
        "horizon_months": int(horizon),
        "policy": policy,
        "metric": metric,
        "contrast": contrast,
        "cells": int(len(cell)),
        "paired_cell_mean_difference": float(np.mean(cell)) if len(cell) else np.nan,
        "paired_cell_median_difference": float(np.median(cell)) if len(cell) else np.nan,
        "cell_positive_fraction": float(np.mean(cell > 0)) if len(cell) else np.nan,
        "bootstrap_replicates": int(replicates),
        "bootstrap_ci95_low": low,
        "bootstrap_ci95_high": high,
    }


def compute_effects(
    new_summary: pd.DataFrame,
    reference_summary: pd.DataFrame,
    new_rollouts: pd.DataFrame,
    reference_rollouts: pd.DataFrame,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    metrics = [
        "planner_aligned_objective", "terminal_health", "budget_spent",
        "intervention_count", "outside_q995_fraction",
        "terminal_bare_peat_fraction", "bare_peat_reduction_from_baseline",
    ]
    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []

    # Core policy effect within each v2.1 profile.
    for profile in PROFILE_ORDER:
        for scenario in SCENARIOS:
            for horizon in [24, 36]:
                current = new_summary[
                    (new_summary["mechanism_profile"] == profile)
                    & (new_summary["scenario"] == scenario)
                    & (pd.to_numeric(new_summary["horizon_months"]) == horizon)
                ]
                for metric in metrics:
                    pivot = current.pivot_table(
                        index=["cell_id", "replicate"], columns="policy", values=metric, aggfunc="first"
                    )
                    if not set(POLICIES).issubset(pivot.columns):
                        continue
                    diff = pivot["exhaustive_mpc"] - pivot["no_action"]
                    rows.append(effect_row(
                        contrast_type="policy_effect_within_v21_profile",
                        scenario=scenario, horizon=horizon, policy=profile, metric=metric,
                        contrast="exhaustive_mpc-minus-no_action",
                        diff=diff, replicates=replicates, rng=rng,
                    ))

    # Sensitivity of policy gain relative to the central mechanism profile.
    for profile in ["conservative", "optimistic"]:
        for scenario in SCENARIOS:
            for horizon in [24, 36]:
                current = new_summary[
                    (new_summary["scenario"] == scenario)
                    & (pd.to_numeric(new_summary["horizon_months"]) == horizon)
                    & (new_summary["mechanism_profile"].isin(["central", profile]))
                ]
                for metric in metrics:
                    pivot = current.pivot_table(
                        index=["cell_id", "replicate"],
                        columns=["mechanism_profile", "policy"],
                        values=metric,
                        aggfunc="first",
                    )
                    required = [
                        ("central", "no_action"), ("central", "exhaustive_mpc"),
                        (profile, "no_action"), (profile, "exhaustive_mpc"),
                    ]
                    if not all(col in pivot.columns for col in required):
                        continue
                    diff = (
                        pivot[(profile, "exhaustive_mpc")] - pivot[(profile, "no_action")]
                        - pivot[("central", "exhaustive_mpc")] + pivot[("central", "no_action")]
                    )
                    rows.append(effect_row(
                        contrast_type="mechanism_profile_effect_on_policy_gain",
                        scenario=scenario, horizon=horizon, policy=profile, metric=metric,
                        contrast=f"({profile}_mpc-{profile}_no_action)-(central_mpc-central_no_action)",
                        diff=diff, replicates=replicates, rng=rng,
                    ))

    # Corrected central v2.1 vs completed v2 central reference, matched exactly.
    combined = pd.concat([reference_summary, new_summary[new_summary["mechanism_profile"] == "central"]], ignore_index=True, sort=False)
    for scenario in SCENARIOS:
        for horizon in [24, 36]:
            current = combined[(combined["scenario"] == scenario) & (pd.to_numeric(combined["horizon_months"]) == horizon)]
            for policy in POLICIES:
                subset = current[current["policy"] == policy]
                for metric in metrics:
                    pivot = subset.pivot_table(
                        index=["cell_id", "replicate"], columns="simulator_version", values=metric, aggfunc="first"
                    )
                    if not {"stage5b_v2", "stage5b_v21"}.issubset(pivot.columns):
                        continue
                    diff = pivot["stage5b_v21"] - pivot["stage5b_v2"]
                    rows.append(effect_row(
                        contrast_type="v21_central_vs_v2_central",
                        scenario=scenario, horizon=horizon, policy=policy, metric=metric,
                        contrast="stage5b_v21_central-minus-stage5b_v2_central",
                        diff=diff, replicates=replicates, rng=rng,
                    ))

    # Exact action agreement across profiles and against v2 central.
    decisions = new_rollouts[
        (new_rollouts["policy"] == "exhaustive_mpc") & as_bool_series(new_rollouts["decision_allowed"])
    ].copy()
    decisions["decision_month"] = pd.to_numeric(decisions["month_index"], errors="raise").astype(int) - 1
    for profile in ["conservative", "optimistic"]:
        for decision_month in [0, 6, 12, 18]:
            current = decisions[(decisions["decision_month"] == decision_month) & decisions["mechanism_profile"].isin(["central", profile])]
            id_p = current.pivot_table(index=["cell_id", "scenario", "replicate"], columns="mechanism_profile", values="action_id", aggfunc="first")
            dose_p = current.pivot_table(index=["cell_id", "scenario", "replicate"], columns="mechanism_profile", values="action_dose", aggfunc="first")
            idx = id_p.dropna().index.intersection(dose_p.dropna().index)
            agree = (
                pd.to_numeric(id_p.loc[idx, profile]).astype(int) == pd.to_numeric(id_p.loc[idx, "central"]).astype(int)
            ) & (
                np.abs(pd.to_numeric(dose_p.loc[idx, profile]).to_numpy(float) - pd.to_numeric(dose_p.loc[idx, "central"]).to_numpy(float)) <= 1e-12
            )
            rows.append({
                "contrast_type": "profile_action_agreement",
                "scenario": "all",
                "horizon_months": int(decision_month),
                "policy": profile,
                "metric": "exact_action_agreement_at_decision_month",
                "contrast": f"v21_{profile}-versus-v21_central",
                "cells": int(current["cell_id"].nunique()),
                "paired_cell_mean_difference": float(np.mean(agree)),
                "paired_cell_median_difference": float(np.median(agree.astype(float))),
                "cell_positive_fraction": float(np.mean(agree)),
                "bootstrap_replicates": 0,
                "bootstrap_ci95_low": np.nan,
                "bootstrap_ci95_high": np.nan,
            })

    ref_decisions = reference_rollouts[
        (reference_rollouts["simulator_version"] == "stage5b_v2")
        & (reference_rollouts["policy"] == "exhaustive_mpc")
        & as_bool_series(reference_rollouts["decision_allowed"])
    ].copy()
    ref_decisions["decision_month"] = pd.to_numeric(ref_decisions["month_index"], errors="raise").astype(int) - 1
    new_central = decisions[decisions["mechanism_profile"] == "central"].copy()
    for decision_month in [0, 6, 12, 18]:
        old = ref_decisions[ref_decisions["decision_month"] == decision_month].set_index(["cell_id", "scenario", "replicate"])
        new = new_central[new_central["decision_month"] == decision_month].set_index(["cell_id", "scenario", "replicate"])
        idx = old.index.intersection(new.index)
        agree = (
            pd.to_numeric(old.loc[idx, "action_id"]).astype(int).to_numpy()
            == pd.to_numeric(new.loc[idx, "action_id"]).astype(int).to_numpy()
        ) & (
            np.abs(pd.to_numeric(old.loc[idx, "action_dose"]).to_numpy(float) - pd.to_numeric(new.loc[idx, "action_dose"]).to_numpy(float)) <= 1e-12
        )
        rows.append({
            "contrast_type": "v21_central_vs_v2_action_agreement",
            "scenario": "all",
            "horizon_months": int(decision_month),
            "policy": "exhaustive_mpc",
            "metric": "exact_action_agreement_at_decision_month",
            "contrast": "stage5b_v21_central-versus-stage5b_v2_central",
            "cells": int(len(set(idx.get_level_values("cell_id")))),
            "paired_cell_mean_difference": float(np.mean(agree)),
            "paired_cell_median_difference": float(np.median(agree.astype(float))),
            "cell_positive_fraction": float(np.mean(agree)),
            "bootstrap_replicates": 0,
            "bootstrap_ci95_low": np.nan,
            "bootstrap_ci95_high": np.nan,
        })
    return pd.DataFrame(rows)


def prepare_reference_rollouts(path: Path, cell_selection: pd.DataFrame) -> pd.DataFrame:
    ref = pd.read_csv(path, low_memory=False)
    needed = ref[ref["simulator_version"].isin(["stage5b_v1", "stage5b_v2"]) & ref["policy"].isin(POLICIES)].copy()
    expected = 2 * 20 * 3 * 3 * len(POLICIES) * 37
    if len(needed) != expected:
        raise RuntimeError(f"v2 matched reference has {len(needed)} rows; expected {expected}")
    baseline_map = cell_selection.set_index(cell_selection["cell_id"].astype(str))["bare_peat_fraction"].to_dict()
    if "baseline_bare_peat_fraction" not in needed.columns:
        needed["baseline_bare_peat_fraction"] = needed["cell_id"].astype(str).map(baseline_map).astype(float)
    if "mechanism_profile" not in needed.columns:
        needed["mechanism_profile"] = np.where(needed["simulator_version"] == "stage5b_v2", "central", "none")
    return needed


def aggregate_action_counts(rollouts: pd.DataFrame) -> list[dict[str, Any]]:
    decisions = rollouts[
        (rollouts["policy"] == "exhaustive_mpc") & as_bool_series(rollouts["decision_allowed"])
    ].copy()
    decisions["action_id"] = pd.to_numeric(decisions["action_id"], errors="coerce").fillna(0).astype(int)
    decisions["action_dose"] = pd.to_numeric(decisions["action_dose"], errors="coerce").fillna(0.0)
    grouped = decisions.groupby(["mechanism_profile", "action_id", "action_dose"], dropna=False).size().reset_index(name="count")
    return grouped.to_dict("records")


def main() -> None:
    args = parse_args()
    configure(seed=20260804, threads=args.threads)
    started = time.perf_counter()
    report_path = args.output_dir / OUTPUT_NAMES[-1]
    try:
        validate_args(args)
        if args.output_dir.exists() and args.overwrite:
            shutil.rmtree(args.output_dir)
        elif args.output_dir.exists() and not args.resume:
            raise FileExistsError(f"Output directory exists: {args.output_dir}; use --overwrite or --resume")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoints = args.output_dir / "_checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)

        print("[1/8] Verifying completed Stage 5B-v2 and frozen upstream inputs", flush=True)
        if sha256_file(args.stage5b_v2_report) != EXPECTED_V2_REPORT_SHA256:
            raise RuntimeError("Stage 5B-v2 report hash differs from analysed completed output")
        if sha256_file(args.stage5b_v2_rollouts) != EXPECTED_V2_ROLLOUT_SHA256:
            raise RuntimeError("Stage 5B-v2 matched-rollout hash differs from analysed completed output")
        v2_report = load_json(args.stage5b_v2_report)
        if v2_report.get("status") != "PASS" or "STAGE5B_V2_DYNAMIC_BARE_PEAT_COMPLETE" not in str(v2_report.get("stage_decision")):
            raise RuntimeError("Stage 5B-v2 must be the completed passed reference")

        import peat_sim_stage5b_core_v1 as stage5b_core_module
        import run_peat_sim_stage5b_v1 as stage5b_runner_module
        actual_code_hashes = {
            "peat_sim_stage5b_core_v1.py": sha256_file(Path(stage5b_core_module.__file__).resolve()),
            "run_peat_sim_stage5b_v1.py": sha256_file(Path(stage5b_runner_module.__file__).resolve()),
        }
        mismatches = {
            name: {"expected": EXPECTED_STAGE5B_CODE_HASHES[name], "actual": actual}
            for name, actual in actual_code_hashes.items()
            if actual != EXPECTED_STAGE5B_CODE_HASHES[name]
        }
        if mismatches:
            raise RuntimeError("Imported Stage 5B-v1 code is not authoritative: " + json.dumps(mismatches))

        parameters = dict(v2_report["frozen_stage5b_parameters"])
        for key, expected in {
            "cell_count": 20,
            "stochastic_replicates": 3,
            "control_horizon_months": 24,
            "evaluation_horizon_months": 36,
            "planning_horizon_months": 18,
            "decision_interval_months": 6,
            "risk_aversion": 0.35,
            "seed": 20260804,
        }.items():
            if float(parameters[key]) != float(expected):
                raise RuntimeError(f"Frozen parameter {key}={parameters[key]} expected {expected}")
        parameters["sequence_batch_size"] = int(args.sequence_batch_size)

        expected_hashes = {
            "contract": v2_report["inputs"]["contract"]["sha256"],
            "model": v2_report["inputs"]["model"]["model_sha256"],
            "model_report": v2_report["inputs"]["model"]["report_sha256"],
            "panel": v2_report["inputs"]["panel"]["sha256"],
            "transitions": v2_report["inputs"]["transitions"]["sha256"],
            "cell_selection": v2_report["inputs"]["stage5b_cell_selection"]["sha256"],
        }
        actual_hashes = {
            "contract": sha256_file(args.contract),
            "model": sha256_file(args.model),
            "model_report": sha256_file(args.model_report),
            "panel": sha256_file(args.panel),
            "transitions": sha256_file(args.transitions),
            "cell_selection": sha256_file(args.stage5b_cell_selection),
        }
        hash_mismatches = {
            name: {"expected": expected_hashes[name], "actual": actual_hashes[name]}
            for name in expected_hashes if expected_hashes[name] != actual_hashes[name]
        }
        if hash_mismatches:
            raise RuntimeError("Frozen input hash mismatch: " + json.dumps(hash_mismatches))

        profiles, mechanism_raw = load_profiles(args.mechanism_config)
        if set(PROFILE_ORDER) != set(profiles):
            raise RuntimeError(f"Expected exactly profiles {PROFILE_ORDER}; got {sorted(profiles)}")
        primary_profile = profiles["central"]

        print("[2/8] Loading frozen model, data, covariance, support and v2 reference", flush=True)
        contract = ActionContract(args.contract)
        model = FastFrozenLinearModelAdapter(args.model, args.model_report)
        panel = read_table(args.panel)
        transitions = read_table(args.transitions)
        fast_validation = model.validate_fast_path(
            transitions,
            rows=args.fast_validation_rows,
            seed=int(parameters["seed"]),
            tolerance=float(parameters["fast_validation_tolerance"]),
        )
        state_std, state_bounds = compute_state_statistics(panel, model.target_names)
        covariance, residual_summary = estimate_residual_covariance(
            transitions, model, max_rows=args.residual_max_rows, seed=int(parameters["seed"])
        )
        climatology = monthly_forcing_climatology(panel)
        support = TrainingSupportModel.fit(
            panel,
            model.feature_names,
            train_end=str(parameters["support_train_end"]),
            max_rows=args.support_max_rows,
            seed=int(parameters["seed"]),
            shrinkage=float(parameters["support_shrinkage"]),
        )
        cell_selection = pd.read_csv(args.stage5b_cell_selection, low_memory=False)
        if len(cell_selection) != 20 or cell_selection["cell_id"].nunique() != 20:
            raise RuntimeError("Stage 5B cell selection must contain exactly 20 unique cells")
        reference_rollouts = prepare_reference_rollouts(args.stage5b_v2_rollouts, cell_selection)
        reference_summary = summarise_rollouts(
            reference_rollouts,
            contract,
            initial_budget=float(parameters["initial_budget"]),
        )
        profile_cells, disagreement_cells, audit_cells = build_profile_cells(
            cell_selection, reference_rollouts
        )
        targeted_cells = profile_cells["conservative"]
        total_profile_cell_count = sum(len(profile_cells[name]) for name in PROFILE_ORDER)
        total_jobs = total_profile_cell_count * 3 * 3 * len(POLICIES)
        expected_rows = total_jobs * 37

        # Write the protocol only after the targeted set has been deterministically
        # reconstructed from completed v2, but before any v2.1 policy result exists.
        protocol = {
            "status": "PREREGISTERED_BEFORE_STAGE5B_V21_CHECKPOINT_BRIDGE_POLICY_RESULTS",
            "script_version": SCRIPT_VERSION,
            "core_script_version": CORE_SCRIPT_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc),
            "scientific_label": "STAGE_5B_V21_ACTION_START_EXPOSURE_CORRECTION_TARGETED_SENSITIVITY_AND_CHECKPOINT_BRIDGE",
            "reference": "Stage 5B-v1 and completed Stage 5B-v2 remain immutable references.",
            "single_corrected_mechanism": (
                "stabilisation direct b_t removal is bounded by simulated bare-peat exposure present at action start, "
                "instead of static mapped b0"
            ),
            "reason_for_correction": (
                "Stage 5B-v2 policy disagreements were concentrated in near-zero-baseline cells where re-exposure created b_t>0 "
                "but direct stabilisation reduction remained tied to b0 and could therefore be zero."
            ),
            "unchanged": [
                "frozen Ridge observational model and static bare_peat_fraction feature",
                "action catalogue, doses, rewards and costs",
                "20 Stage 5B stress-test cells for the primary central-profile result",
                "low/central/high outer intervention-response scenarios",
                "three paired stochastic replicates",
                "2048-particle exhaustive all-scenario risk-sensitive MPC",
                "planner and outer-disturbance seeds",
                "24-month control and 36-month evaluation horizons",
            ],
            "compute_optimisations_without_scientific_change": [
                "compute each robust month-zero MPC plan once per cell/replicate/profile and reuse it across outer low/central/high evaluation scenarios",
                "run the corrected central profile on all 20 cells",
                "restrict conservative/optimistic mechanism sensitivity to a deterministic diagnostic-cell union",
            ],
            "legacy_checkpoint_bridge": {
                "enabled_when_resume": True,
                "legacy_output_dir": str(args.legacy_v21_output_dir),
                "legacy_checkpoint_dir": str(args.legacy_v21_output_dir / "_checkpoints"),
                "discovery_rule": "scan every currently present *.csv; never assume a completed progress count",
                "reuse_rule": (
                    "reuse only complete checkpoints from the exact original v2.1 code/config hashes that belong to this reduced matrix, "
                    "match frozen paired draws, and for MPC match corrected planner seeds and 2048 particles"
                ),
                "irrelevant_old_jobs": "validated/recognised old jobs outside the reduced matrix are ignored and never copied",
                "invalid_or_partial_old_jobs": "rejected and recomputed if the final-gate matrix needs them",
            },
            "targeted_profile_sensitivity": {
                "selection_rule": (
                    "union of all cells where completed Stage5B-v1 and Stage5B-v2 exhaustive-MPC decisions disagreed, "
                    "plus the pre-existing minimum/median/maximum baseline-bare-peat mechanism-audit cells"
                ),
                "v2_policy_disagreement_cells": disagreement_cells,
                "mechanism_audit_cells": audit_cells,
                "targeted_cells": targeted_cells,
                "targeted_cell_count": len(targeted_cells),
                "central_full_cells": profile_cells["central"],
                "central_full_cell_count": len(profile_cells["central"]),
                "conservative_cells": profile_cells["conservative"],
                "optimistic_cells": profile_cells["optimistic"],
                "confirmatory_vs_exploratory": (
                    "central 20-cell corrected run is the primary full spatial result; conservative/optimistic runs are targeted mechanism diagnostics"
                ),
            },
            "matrix": {
                "profiles": {
                    "central": {"cells": len(profile_cells["central"]), "scope": "full_20_cell"},
                    "conservative": {"cells": len(targeted_cells), "scope": "targeted_diagnostic"},
                    "optimistic": {"cells": len(targeted_cells), "scope": "targeted_diagnostic"},
                },
                "policies": POLICIES,
                "outer_scenarios": SCENARIOS,
                "replicates": 3,
                "planner_particles": 2048,
                "jobs": total_jobs,
                "expected_rollout_rows": expected_rows,
                "fresh_run_mpc_trajectories": total_profile_cell_count * 3 * 3,
                "fresh_run_nominal_mpc_decision_calls_without_month_zero_cache": total_profile_cell_count * 3 * 3 * 4,
                "fresh_run_month_zero_calls_after_cache": total_profile_cell_count * 3,
                "fresh_run_mpc_decision_calls_after_cache": (total_profile_cell_count * 3 * 3 * 4) - (total_profile_cell_count * 3 * 2),
                "full_three_profile_20_cell_jobs_not_run": 20 * 3 * 3 * 3 * len(POLICIES),
                "paired_draws_across_profiles_where_profiles_overlap": True,
            },
            "profiles": {name: profiles[name].manifest() for name in PROFILE_ORDER},
            "stop_rule": (
                "This is the final bare-peat promotion check. If hard mechanism gates pass, the corrected central 20-cell result "
                "preserves the qualitative Stage5B conclusion, and targeted conservative/optimistic diagnostics are non-pathological, "
                "promote v2.1 and proceed to Stage 6B. Otherwise retain v1 as primary and report v2/v2.1 as sensitivity; do not retune again."
            ),
            "not_claimed": [
                "The dynamic bare-peat coefficients are not identified causal effects.",
                "A simulated b_t trajectory is not an observed restoration trajectory.",
                "The 20 stress-test cells do not estimate the regional average.",
                "Targeted conservative/optimistic diagnostics are not a new representative spatial estimate.",
                "This run does not change the observational model, rewards or action space.",
            ],
        }
        atomic_json(args.output_dir / OUTPUT_NAMES[0], protocol)

        print("[3/8] Running corrected mechanism falsification and scalar/vector parity audits", flush=True)
        audit = run_mechanism_audits(
            model, contract, panel, cell_selection, state_std, state_bounds,
            covariance, climatology, profiles, primary_profile, parameters,
        )
        atomic_csv(args.output_dir / OUTPUT_NAMES[1], audit)
        failed_audits = audit[audit["status"] != "PASS"]
        if not failed_audits.empty:
            raise RuntimeError("Mechanism audits failed: " + "; ".join(failed_audits["check"].astype(str)))

        config_hash = sha256_file(args.mechanism_config)
        print("[4/8] Scanning old v2.1 checkpoints and importing only compatible final-gate jobs", flush=True)
        legacy_bridge = bridge_legacy_v21_checkpoints(
            args=args,
            checkpoints=checkpoints,
            profile_cells=profile_cells,
            profiles=profiles,
            parameters=parameters,
            target_count=len(model.target_names),
            config_hash=config_hash,
        )
        print(
            "  legacy scan: discovered={files_discovered} useful={useful_valid_discovered} "
            "imported={imported_to_bridge} outside_finalgate={valid_but_outside_finalgate} "
            "rejected={rejected_invalid_or_partial}".format(**legacy_bridge),
            flush=True,
        )

        print("[5/8] Running only missing checkpointed v2.1 jobs", flush=True)
        frames: list[pd.DataFrame] = []
        completed = 0
        checkpoint_stats = {
            "loaded_rollouts": 0,
            "newly_computed_rollouts": 0,
            "month_zero_plans_loaded_from_checkpoints": 0,
            "month_zero_plans_computed_once": 0,
            "month_zero_planner_calls_avoided": 0,
        }
        ordered_cells = cell_selection.sort_values("selection_rank")
        for cell in ordered_cells.itertuples(index=False):
            cell_id = str(cell.cell_id)
            active_profiles = [name for name in PROFILE_ORDER if cell_id in profile_cells[name]]
            if not active_profiles:
                continue
            initial = make_dynamic_initial_state(
                initial_row_for_cell(panel, cell_id, str(parameters["start_date"])),
                budget=float(parameters["initial_budget"]),
            )
            for replicate in range(3):
                outer_seed = paired_outer_seed(int(parameters["seed"]), cell_id, replicate)
                draws = ExogenousDraws.generate(36, len(model.target_names), outer_seed)
                loaded: dict[tuple[str, str, str], pd.DataFrame] = {}
                paths: dict[tuple[str, str, str], Path] = {}
                month_zero_cache: dict[str, CachedMonthZeroPlan] = {}

                # First scan compatible completed checkpoints. Any exhaustive-MPC
                # checkpoint can seed the scenario-invariant month-zero cache.
                for profile_name in active_profiles:
                    for scenario in SCENARIOS:
                        for policy in POLICIES:
                            checkpoint = final_checkpoint_path(
                                checkpoints,
                                cell_id=cell_id,
                                scenario=scenario,
                                replicate=replicate,
                                profile_name=profile_name,
                                policy=policy,
                                config_hash=config_hash,
                                seed=int(parameters["seed"]),
                            )
                            paths[(scenario, profile_name, policy)] = checkpoint
                            if args.resume and checkpoint.is_file():
                                frame = pd.read_csv(checkpoint, low_memory=False)
                                validate_checkpoint(
                                    frame, cell_id=cell_id, scenario=scenario,
                                    replicate=replicate, policy=policy, profile_name=profile_name,
                                )
                                loaded[(scenario, profile_name, policy)] = frame
                                checkpoint_stats["loaded_rollouts"] += 1
                                if policy == "exhaustive_mpc":
                                    candidate = month_zero_plan_from_frame(
                                        frame, source=f"checkpoint:{checkpoint.name}"
                                    )
                                    if profile_name in month_zero_cache:
                                        assert_same_month_zero_plan(month_zero_cache[profile_name], candidate)
                                    else:
                                        month_zero_cache[profile_name] = candidate
                                        checkpoint_stats["month_zero_plans_loaded_from_checkpoints"] += 1

                # Compute at most one month-zero robust plan per profile for all
                # missing outer scenarios, exactly as in the optimised Stage 6A runner.
                for profile_name in active_profiles:
                    pending = [
                        scenario for scenario in SCENARIOS
                        if (scenario, profile_name, "exhaustive_mpc") not in loaded
                    ]
                    had_cached = profile_name in month_zero_cache
                    if pending and not had_cached:
                        month_zero_cache[profile_name] = compute_month_zero_plan(
                            initial_state=initial,
                            replicate=replicate,
                            model=model,
                            contract=contract,
                            state_std=state_std,
                            state_bounds=state_bounds,
                            covariance=covariance,
                            climatology=climatology,
                            profile=profiles[profile_name],
                            parameters=parameters,
                            planner_particles=2048,
                        )
                        checkpoint_stats["month_zero_plans_computed_once"] += 1
                    if pending:
                        avoided = len(pending) if had_cached else max(0, len(pending) - 1)
                        checkpoint_stats["month_zero_planner_calls_avoided"] += int(avoided)

                for scenario in SCENARIOS:
                    for profile_name in active_profiles:
                        profile = profiles[profile_name]
                        for policy in POLICIES:
                            checkpoint = paths[(scenario, profile_name, policy)]
                            key_tuple = (scenario, profile_name, policy)
                            if key_tuple in loaded:
                                frame = loaded[key_tuple]
                            else:
                                frame = run_policy(
                                    policy, scenario, replicate, initial, draws, model,
                                    contract, state_std, state_bounds, covariance, climatology,
                                    support, 2048, profile, parameters,
                                    month_zero_plan=(
                                        month_zero_cache[profile_name]
                                        if policy == "exhaustive_mpc" else None
                                    ),
                                )
                                validate_checkpoint(
                                    frame, cell_id=cell_id, scenario=scenario,
                                    replicate=replicate, policy=policy, profile_name=profile_name,
                                )
                                frame = frame.copy()
                                frame["checkpoint_origin"] = "checkpointbridge_computed"
                                frame["legacy_checkpoint_filename"] = None
                                frame["legacy_checkpoint_sha256"] = None
                                atomic_csv(checkpoint, frame)
                                checkpoint_stats["newly_computed_rollouts"] += 1
                            frames.append(frame)
                            completed += 1
                            print(
                                f"  completed {completed}/{total_jobs}: cell={cell_id} rep={replicate} "
                                f"scenario={scenario} profile={profile_name} policy={policy}",
                                flush=True,
                            )
        v21 = pd.concat(frames, ignore_index=True)
        atomic_csv(args.output_dir / OUTPUT_NAMES[2], v21)

        print("[6/8] Computing profile and completed-v2 reference effects", flush=True)
        new_summary = summarise_rollouts(
            v21, contract, initial_budget=float(parameters["initial_budget"])
        )
        effects = compute_effects(
            new_summary, reference_summary, v21, reference_rollouts,
            args.bootstrap_replicates, int(parameters["seed"]) + 2_100_000,
        )
        atomic_csv(args.output_dir / OUTPUT_NAMES[3], effects)

        print("[7/8] Applying integrity and bounded-sensitivity diagnostics", flush=True)
        essential = [
            "month_index", "step_reward", "cumulative_reward", "budget_remaining",
            "health_after", "simulated_bare_peat_fraction", *model.target_names,
        ]
        reward_reconstruction = (
            pd.to_numeric(v21["health_change"], errors="coerce").fillna(0.0)
            - pd.to_numeric(v21["action_cost_penalty"], errors="coerce").fillna(0.0)
            - pd.to_numeric(v21["invalid_penalty"], errors="coerce").fillna(0.0)
            - pd.to_numeric(v21["clipping_penalty"], errors="coerce").fillna(0.0)
        )
        step_reward = pd.to_numeric(v21["step_reward"], errors="coerce").fillna(0.0)
        max_reward_error = float(np.max(np.abs(reward_reconstruction - step_reward)))
        draw_failures = []
        for keys, group in v21.groupby(["cell_id", "scenario", "replicate", "policy"]):
            # Each profile must see the same paired outer draw hashes.
            if group["process_draw_hash"].nunique() != 1 or group["efficacy_draw_hash"].nunique() != 1:
                draw_failures.append(keys)
        tail = v21[(v21["phase"] == "evaluation_tail") & (pd.to_numeric(v21["action_id"], errors="coerce").fillna(0) != 0)]
        action_valid = as_bool_series(v21["action_valid"])
        executed = pd.to_numeric(v21["action_id"], errors="coerce").fillna(0).astype(int) != 0
        invalid_executed = v21[executed & (~action_valid)]
        hard_checks = {
            "completed_v2_hash_bound": True,
            "authoritative_stage5b_code_hashes_match": not mismatches,
            "frozen_inputs_hash_match": not hash_mismatches,
            "all_corrected_mechanism_audits_passed": failed_audits.empty,
            "fast_affine_validation_passed": fast_validation.get("status") == "PASS",
            "expected_v21_rows": len(v21) == expected_rows,
            "legacy_bridge_import_count_within_matrix": int(legacy_bridge.get("imported_to_bridge", 0)) <= int(total_jobs),
            "central_profile_has_all_20_cells": (
                v21[v21["mechanism_profile"] == "central"]["cell_id"].nunique() == 20
            ),
            "targeted_profiles_use_exact_diagnostic_cell_set": all(
                set(v21[v21["mechanism_profile"] == profile]["cell_id"].astype(str).unique()) == set(targeted_cells)
                for profile in ["conservative", "optimistic"]
            ),
            "all_v2_policy_disagreement_cells_are_in_targeted_sensitivity": set(disagreement_cells).issubset(targeted_cells),
            "essential_values_finite": bool(np.isfinite(v21[essential].apply(pd.to_numeric, errors="coerce").to_numpy(float)).all()),
            "dynamic_bare_peat_within_unit_interval": bool(pd.to_numeric(v21["simulated_bare_peat_fraction"], errors="coerce").between(0.0, 1.0).all()),
            "reward_reconstruction_exact": max_reward_error <= 1e-12,
            "paired_outer_draw_hashes_match_profiles": not draw_failures,
            "no_invalid_executed_actions": invalid_executed.empty,
            "no_new_actions_in_evaluation_tail": tail.empty,
            "action_space_remains_seven_choices": len(contract.enabled_choices(False)) == 7,
            "bare_peat_has_no_direct_reward_weight": BARE_PEAT_KEY not in contract.reward["state_change_weights"],
        }
        failures = [name for name, passed in hard_checks.items() if not passed]

        # The central profile is the full 20-cell corrected result. Extreme profiles
        # are targeted diagnostics only; their intervals must not be described as a
        # second representative spatial evaluation.
        headline = effects[
            (effects["contrast_type"] == "policy_effect_within_v21_profile")
            & (effects["metric"] == "planner_aligned_objective")
            & (pd.to_numeric(effects["horizon_months"]) == 36)
        ].copy()
        qualitative = []
        for row in headline.itertuples(index=False):
            qualitative.append({
                "profile": row.policy,
                "scope": "full_20_cell" if row.policy == "central" else "targeted_diagnostic",
                "scenario": row.scenario,
                "mean_difference": row.paired_cell_mean_difference,
                "ci95_low": row.bootstrap_ci95_low,
                "ci95_high": row.bootstrap_ci95_high,
                "ci_excludes_zero_positive": bool(row.bootstrap_ci95_low > 0),
                "ci_includes_zero": bool(row.bootstrap_ci95_low <= 0 <= row.bootstrap_ci95_high),
            })

        status = "PASS" if not failures else "FAIL"
        decision = (
            "STAGE5B_V21_COMPLETE_READY_FOR_FINAL_PROMOTION_INTERPRETATION"
            if not failures else "BLOCK_STAGE5B_V21_PROMOTION"
        )

        print("[8/8] Writing compact report", flush=True)
        report = {
            "status": status,
            "script_version": SCRIPT_VERSION,
            "core_script_version": CORE_SCRIPT_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc),
            "elapsed_seconds": float(time.perf_counter() - started),
            "scientific_label": protocol["scientific_label"],
            "stage_decision": decision,
            "protocol": protocol,
            "inputs": {
                "contract": file_manifest(args.contract),
                "mechanism_config": file_manifest(args.mechanism_config),
                "model": model.manifest(),
                "panel": {**file_manifest(args.panel), "rows": int(len(panel))},
                "transitions": {**file_manifest(args.transitions), "rows": int(len(transitions))},
                "stage5b_cell_selection": file_manifest(args.stage5b_cell_selection),
                "stage5b_v2_rollouts": file_manifest(args.stage5b_v2_rollouts),
                "stage5b_v2_report": file_manifest(args.stage5b_v2_report),
            },
            "frozen_stage5b_parameters": parameters,
            "fast_path_validation": fast_validation,
            "residual_uncertainty": residual_summary,
            "training_support": support.manifest(),
            "matrix": {
                "central_full_cells": 20,
                "targeted_profile_cells": len(targeted_cells),
                "targeted_cells": targeted_cells,
                "v2_policy_disagreement_cells": disagreement_cells,
                "mechanism_audit_cells": audit_cells,
                "policies": len(POLICIES),
                "scenarios": 3,
                "replicates": 3,
                "rows": int(len(v21)),
                "jobs": total_jobs,
                "planner_particles": 2048,
            },
            "legacy_checkpoint_bridge": legacy_bridge,
            "compute_optimisation": checkpoint_stats,
            "checkpoint_origin_counts": (
                v21["checkpoint_origin"].fillna("checkpointbridge_computed_or_native").value_counts().to_dict()
                if "checkpoint_origin" in v21.columns else {"checkpointbridge_computed_or_native": int(len(v21))}
            ),
            "mechanism_audit": {
                "rows": int(len(audit)),
                "failed_rows": int(len(failed_audits)),
                "new_edge_case_check_present": bool((audit["check"] == "newly_reexposed_bare_peat_is_directly_treatable").any()),
                "scalar_vector_tolerance": 1e-10,
            },
            "integrity": {
                "maximum_reward_reconstruction_error": max_reward_error,
                "draw_pairing_failures": draw_failures,
                "invalid_executed_action_rows": int(len(invalid_executed)),
                "tail_nonzero_action_rows": int(len(tail)),
            },
            "action_counts": aggregate_action_counts(v21),
            "headline_36m_objective_and_targeted_profile_diagnostics": qualitative,
            "hard_checks": hard_checks,
            "hard_failures": failures,
            "not_claimed": protocol["not_claimed"],
            "next_decision": (
                "Analyse the full 20-cell corrected-central result, corrected-central versus completed-v2 changes, the new-exposure "
                "treatment invariant, and the targeted conservative/optimistic diagnostics on the deterministic diagnostic-cell set. "
                "This is the final bare-peat gate: promote v2.1 and proceed to Stage 6B if the mechanism is correct and the qualitative "
                "conclusion is stable; otherwise retain v1 as primary and report v2/v2.1 as sensitivity. Do not retune bare peat again."
            ),
        }
        report["output_files"] = {
            name: file_manifest(args.output_dir / name) for name in OUTPUT_NAMES[:-1]
        }
        atomic_json(report_path, report)
        print(f"status={status}")
        print(f"stage_decision={decision}")
        print(f"output_dir={args.output_dir}")
        if failures:
            raise RuntimeError("Hard gates failed: " + ", ".join(failures))
    except Exception as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(report_path, {
            "status": "FAIL",
            "script_version": SCRIPT_VERSION,
            "core_script_version": CORE_SCRIPT_VERSION,
            "elapsed_seconds": float(time.perf_counter() - started),
            "exception": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        })
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
