#!/usr/bin/env python3
"""Stage 5A scientific-correctness utilities for the PeatSim MBRL project.

This module adds five audits to the v2 scalar simulator / v3-fast planner stack:

1. deterministic, month-by-month scalar-versus-vectorised simulator parity;
2. batched candidate/particle objective parity;
3. paired outer-environment noise across policies;
4. fresh-particle re-evaluation of final CEM candidates; and
5. planner-aligned reward and training-support diagnostics.

It does not alter the ecological action contract or claim that intervention
magnitudes are causal estimates.  The v2 scalar simulator remains the semantic
reference implementation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from peat_sim_fast_cem_v3 import (
    BatchEvaluation,
    FastFrozenLinearModelAdapter,
    VectorizedCategoricalCEMPlanner,
    _curve_value_array,
    _nearest_cholesky,
)
from peat_sim_intervention_simulator_v2 import (
    ActionChoice,
    ActionContract,
    Intervention,
    PeatlandSimulator,
    SimState,
    StepResult,
)

SCRIPT_VERSION = "2026-08-04-peat-sim-stage5a-core-v1"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if dataclasses.is_dataclass(value):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def stable_array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(values.tobytes())
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class ExogenousDraws:
    """Policy-independent standard-normal draws for one cell/seed trajectory."""

    process_standard_normal: np.ndarray
    efficacy_standard_normal: np.ndarray
    process_hash: str
    efficacy_hash: str

    @classmethod
    def generate(
        cls,
        months: int,
        n_state: int,
        seed: int,
    ) -> "ExogenousDraws":
        process_rng = np.random.default_rng(int(seed) + 11_003)
        efficacy_rng = np.random.default_rng(int(seed) + 29_011)
        process = process_rng.standard_normal((int(months), int(n_state)))
        efficacy = efficacy_rng.standard_normal(int(months))
        return cls(
            process_standard_normal=process,
            efficacy_standard_normal=efficacy,
            process_hash=stable_array_hash(process),
            efficacy_hash=stable_array_hash(efficacy),
        )


class ControlledPeatlandSimulator(PeatlandSimulator):
    """Scalar reference simulator with explicit exogenous draws.

    The transition/reward code intentionally mirrors ``PeatlandSimulator.step``.
    The only scientific change is RNG separation: process noise and action
    efficacy are passed explicitly, so one policy cannot shift another policy's
    future environmental noise by consuming a different number of RNG draws.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._controlled_cholesky = _nearest_cholesky(self.residual_covariance)

    def step_controlled(
        self,
        state: SimState,
        choice: ActionChoice,
        forcing: Mapping[str, float],
        process_standard_normal: np.ndarray,
        efficacy_standard_normal: float,
    ) -> tuple[StepResult, dict[str, float | str | None]]:
        next_state = state.clone()
        before_health = self.health_score(next_state)
        valid, invalid_reason, action_cost = self._validate_action(next_state, choice)

        realised_efficacy: float | None = None
        if valid and choice.action_id != 0 and choice.dose > 0.0:
            efficacy_sd = float(self.scenario["intervention_efficacy_sd"])
            realised_efficacy = float(
                np.clip(1.0 + float(efficacy_standard_normal) * efficacy_sd, 0.0, 2.0)
            )
            next_state.interventions.append(
                Intervention(
                    action_id=int(choice.action_id),
                    dose=float(choice.dose),
                    subtype=str(choice.subtype),
                    start_month_index=int(next_state.month_index),
                    efficacy=realised_efficacy,
                    cost=float(action_cost),
                )
            )
            next_state.budget_remaining -= float(action_cost)
            next_state.last_action_month[int(choice.action_id)] = int(next_state.month_index)
        elif not valid:
            next_state.invalid_action_count += 1

        base_prediction = self.predict_base(next_state, forcing)
        action_increment, latent_increment = self._intervention_increments(next_state)

        standard = np.asarray(process_standard_normal, dtype=np.float64).reshape(-1)
        if standard.shape != (len(self.state_names),):
            raise ValueError(
                "process_standard_normal must have shape "
                f"({len(self.state_names)},); got {standard.shape}"
            )
        noise_multiplier = float(self.scenario["process_noise_multiplier"])
        noise_vector = (standard @ self._controlled_cholesky.T) * noise_multiplier
        process_noise = {
            name: float(value) for name, value in zip(self.state_names, noise_vector)
        }

        clipped_targets: list[str] = []
        for target in self.state_names:
            raw = (
                float(base_prediction[target])
                + float(action_increment[target])
                + float(process_noise[target])
            )
            low, high = self.state_bounds[target]
            clipped = float(np.clip(raw, low, high))
            if not math.isclose(clipped, raw, rel_tol=0.0, abs_tol=1e-15):
                clipped_targets.append(target)
            next_state.dynamic[target] = clipped
        next_state.clip_count += len(clipped_targets)

        for name, increment in latent_increment.items():
            next_state.latent[name] = float(
                np.clip(next_state.latent[name] + float(increment), 0.0, 1.0)
            )
        next_state.latent["vegetation_dominance"] = float(
            np.clip(next_state.latent["vegetation_dominance"] + 0.002, 0.0, 1.0)
        )
        for name in [
            "hydrological_recovery",
            "surface_stability",
            "vegetation_establishment",
            "sphagnum_establishment",
            "vascular_diversity",
        ]:
            next_state.latent[name] = float(
                np.clip(next_state.latent[name] * 0.9995, 0.0, 1.0)
            )

        next_state.month_index += 1
        next_state.date = next_state.date + pd.offsets.MonthBegin(1)
        after_health = self.health_score(next_state)

        reward_config = self.contract.reward
        health_change = float(after_health - before_health)
        action_cost_penalty = float(reward_config["action_cost_weight"]) * float(action_cost)
        invalid_penalty = (
            0.0 if valid else float(reward_config["invalid_action_penalty"])
        )
        clipping_penalty = float(reward_config["state_clipping_penalty"]) * len(
            clipped_targets
        )
        reward = health_change - action_cost_penalty - invalid_penalty - clipping_penalty
        next_state.cumulative_reward += float(reward)

        result = StepResult(
            state=next_state,
            reward=float(reward),
            action_valid=bool(valid),
            invalid_reason=invalid_reason,
            action_cost=float(action_cost),
            clipped_targets=clipped_targets,
            base_prediction={key: float(value) for key, value in base_prediction.items()},
            action_increment={key: float(value) for key, value in action_increment.items()},
            process_noise=process_noise,
        )
        components: dict[str, float | str | None] = {
            "health_before": float(before_health),
            "health_after": float(after_health),
            "health_change": health_change,
            "action_cost": float(action_cost),
            "action_cost_penalty": action_cost_penalty,
            "invalid_penalty": invalid_penalty,
            "clipping_penalty": clipping_penalty,
            "reward": float(reward),
            "realised_efficacy": realised_efficacy,
            "invalid_reason": invalid_reason,
        }
        return result, components


@dataclasses.dataclass
class TrainingSupportModel:
    """Empirical robust support diagnostic over the frozen model's 13 inputs."""

    feature_names: list[str]
    median: np.ndarray
    robust_scale: np.ndarray
    covariance_inverse: np.ndarray
    marginal_low: np.ndarray
    marginal_high: np.ndarray
    training_distances: np.ndarray
    thresholds: dict[str, float]
    train_rows: int
    train_end: str
    shrinkage: float

    @staticmethod
    def _feature_frame(
        panel: pd.DataFrame,
        feature_names: Sequence[str],
    ) -> pd.DataFrame:
        values: dict[str, pd.Series] = {}
        for feature in feature_names:
            base = feature[:-2] if feature.endswith("_t") else feature
            if feature in panel.columns:
                source = feature
            elif base in panel.columns:
                source = base
            else:
                raise KeyError(
                    f"Panel cannot construct training-support feature {feature!r}"
                )
            values[feature] = pd.to_numeric(panel[source], errors="coerce")
        return pd.DataFrame(values, index=panel.index)

    @classmethod
    def fit(
        cls,
        panel: pd.DataFrame,
        feature_names: Sequence[str],
        train_end: str = "2022-12-31",
        max_rows: int = 200_000,
        seed: int = 20260804,
        shrinkage: float = 0.10,
    ) -> "TrainingSupportModel":
        frame = panel.copy()
        if "date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            train = frame[frame["date"] <= pd.Timestamp(train_end)].copy()
            if train.empty:
                train = frame.copy()
        else:
            train = frame.copy()
        features = cls._feature_frame(train, feature_names)
        features = features.replace([np.inf, -np.inf], np.nan).dropna()
        if len(features) < max(100, 5 * len(feature_names)):
            raise ValueError(
                "Too few complete training rows for support diagnostics: "
                f"rows={len(features)} features={len(feature_names)}"
            )
        if len(features) > int(max_rows):
            features = features.sample(int(max_rows), random_state=int(seed))

        matrix = features.to_numpy(dtype=np.float64)
        median = np.median(matrix, axis=0)
        mad = np.median(np.abs(matrix - median), axis=0) * 1.4826
        std = np.std(matrix, axis=0, ddof=1)
        robust_scale = np.where(np.isfinite(mad) & (mad > 1e-12), mad, std)
        robust_scale = np.where(
            np.isfinite(robust_scale) & (robust_scale > 1e-12), robust_scale, 1.0
        )
        z = (matrix - median) / robust_scale
        covariance = np.cov(z, rowvar=False, ddof=1)
        diagonal = np.diag(np.diag(covariance))
        alpha = float(np.clip(shrinkage, 0.0, 1.0))
        covariance = (1.0 - alpha) * covariance + alpha * diagonal
        covariance += np.eye(covariance.shape[0]) * 1e-8
        covariance_inverse = np.linalg.pinv(covariance, hermitian=True)
        distances = np.einsum("ni,ij,nj->n", z, covariance_inverse, z)
        distances = np.asarray(distances, dtype=np.float64)
        thresholds = {
            "q95": float(np.quantile(distances, 0.95)),
            "q99": float(np.quantile(distances, 0.99)),
            "q995": float(np.quantile(distances, 0.995)),
            "q999": float(np.quantile(distances, 0.999)),
        }
        marginal_low = np.quantile(matrix, 0.001, axis=0)
        marginal_high = np.quantile(matrix, 0.999, axis=0)
        return cls(
            feature_names=list(feature_names),
            median=median,
            robust_scale=robust_scale,
            covariance_inverse=covariance_inverse,
            marginal_low=marginal_low,
            marginal_high=marginal_high,
            training_distances=np.sort(distances),
            thresholds=thresholds,
            train_rows=int(len(matrix)),
            train_end=str(train_end),
            shrinkage=alpha,
        )

    def score(self, features: Mapping[str, float]) -> dict[str, Any]:
        vector = np.asarray(
            [float(features[name]) for name in self.feature_names], dtype=np.float64
        )
        if not np.isfinite(vector).all():
            raise ValueError("Support feature vector contains non-finite values")
        z = (vector - self.median) / self.robust_scale
        distance = float(z @ self.covariance_inverse @ z)
        rank = int(np.searchsorted(self.training_distances, distance, side="right"))
        percentile = float(rank / max(len(self.training_distances), 1))
        outside = (vector < self.marginal_low) | (vector > self.marginal_high)
        outside_features = [
            self.feature_names[index] for index in np.flatnonzero(outside)
        ]
        return {
            "support_mahalanobis_sq": distance,
            "support_empirical_percentile": percentile,
            "support_outside_q995": bool(distance > self.thresholds["q995"]),
            "support_outside_q999": bool(distance > self.thresholds["q999"]),
            "support_marginal_out_count": int(np.sum(outside)),
            "support_marginal_out_features": outside_features,
            "support_max_abs_robust_z": float(np.max(np.abs(z))),
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "train_rows": self.train_rows,
            "train_end": self.train_end,
            "shrinkage": self.shrinkage,
            "thresholds": self.thresholds,
            "marginal_low": dict(zip(self.feature_names, self.marginal_low.tolist())),
            "marginal_high": dict(zip(self.feature_names, self.marginal_high.tolist())),
            "median": dict(zip(self.feature_names, self.median.tolist())),
            "robust_scale": dict(
                zip(self.feature_names, self.robust_scale.tolist())
            ),
        }


def _invalid_reason_vectorised_reference(
    contract: ActionContract,
    choice: ActionChoice,
    latent: Mapping[str, float],
    static: Mapping[str, float],
    budget: float,
    last_action_month: Mapping[int, int],
    absolute_month: int,
) -> tuple[bool, str | None, float]:
    if choice.action_id == 0 or choice.dose <= 0.0:
        return True, None, 0.0
    spec = contract.action(choice.action_id)
    if not bool(spec.get("enabled", False)):
        return False, "action_disabled_in_first_mbrl_contract", 0.0
    cost = float(spec.get("base_cost", 0.0)) * float(choice.dose)
    if float(budget) + 1e-12 < cost:
        return False, "insufficient_budget", 0.0
    cooldown = int(spec.get("cooldown_months", 0) or 0)
    previous = last_action_month.get(choice.action_id)
    if previous is not None and int(absolute_month) - int(previous) < cooldown:
        return False, "action_cooldown_active", 0.0

    p = spec.get("preconditions", {}) or {}
    if "max_hydrological_recovery" in p and latent[
        "hydrological_recovery"
    ] > float(p["max_hydrological_recovery"]):
        return False, "hydrology_already_recovered", 0.0
    if p.get("minimum_drainage_fraction_or_low_recovery"):
        if float(static["drainage_fraction"]) < 0.003 and latent[
            "hydrological_recovery"
        ] >= 0.65:
            return False, "no_material_drainage_problem", 0.0
    if "max_surface_stability" in p and latent["surface_stability"] > float(
        p["max_surface_stability"]
    ):
        return False, "surface_already_stable", 0.0
    if p.get("minimum_bare_peat_fraction_or_low_stability"):
        if float(static["bare_peat_fraction"]) < 0.0005 and latent[
            "surface_stability"
        ] >= 0.65:
            return False, "no_material_bare_or_unstable_surface", 0.0
    for key, latent_name in [
        ("minimum_surface_stability", "surface_stability"),
        ("minimum_hydrological_recovery", "hydrological_recovery"),
        ("minimum_vegetation_establishment", "vegetation_establishment"),
        ("minimum_vegetation_dominance", "vegetation_dominance"),
    ]:
        if key in p and latent[latent_name] < float(p[key]):
            return False, f"precondition_failed_{latent_name}", 0.0
    if "max_sphagnum_establishment" in p and latent[
        "sphagnum_establishment"
    ] > float(p["max_sphagnum_establishment"]):
        return False, "sphagnum_already_established", 0.0
    return True, None, cost


def _interventions_signature(interventions: Sequence[Intervention]) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            int(item.action_id),
            float(item.dose),
            str(item.subtype),
            int(item.start_month_index),
            float(item.efficacy),
            float(item.cost),
        )
        for item in interventions
    )


def scalar_trace_for_sequence(
    simulator: ControlledPeatlandSimulator,
    initial_state: SimState,
    sequence: np.ndarray,
    choices: Sequence[ActionChoice],
    forcing_sequence: Sequence[Mapping[str, float]],
    decision_interval_months: int,
    process_standard_normal: np.ndarray,
    efficacy_standard_normal: np.ndarray,
) -> list[dict[str, Any]]:
    state = initial_state.clone()
    rows: list[dict[str, Any]] = []
    horizon = len(process_standard_normal)
    for month_cursor in range(horizon):
        if month_cursor % int(decision_interval_months) == 0:
            decision_index = month_cursor // int(decision_interval_months)
            action = (
                choices[int(sequence[decision_index])]
                if decision_index < len(sequence)
                else ActionChoice(0, 0.0)
            )
            efficacy_z = float(efficacy_standard_normal[decision_index])
        else:
            action = ActionChoice(0, 0.0)
            efficacy_z = 0.0
        result, components = simulator.step_controlled(
            state,
            action,
            forcing_sequence[min(month_cursor, len(forcing_sequence) - 1)],
            process_standard_normal[month_cursor],
            efficacy_z,
        )
        state = result.state
        rows.append(
            {
                "month_cursor": month_cursor,
                "month_index": int(state.month_index),
                "date": str(state.date),
                "action": dataclasses.asdict(action),
                "action_valid": bool(result.action_valid),
                "invalid_reason": result.invalid_reason,
                "action_cost": float(result.action_cost),
                "reward": float(result.reward),
                "cumulative_reward": float(state.cumulative_reward),
                "dynamic": dict(state.dynamic),
                "latent": dict(state.latent),
                "budget_remaining": float(state.budget_remaining),
                "invalid_action_count": int(state.invalid_action_count),
                "clip_count": int(state.clip_count),
                "clipped_targets": sorted(result.clipped_targets),
                "last_action_month": dict(state.last_action_month),
                "interventions": _interventions_signature(state.interventions),
                "components": components,
            }
        )
    return rows


def vectorised_trace_for_sequence(
    planner: VectorizedCategoricalCEMPlanner,
    simulator: PeatlandSimulator,
    initial_state: SimState,
    sequence: np.ndarray,
    forcing_sequence: Sequence[Mapping[str, float]],
    scenario: str,
    process_standard_normal: np.ndarray,
    efficacy_standard_normal: np.ndarray,
) -> list[dict[str, Any]]:
    """Trace the v3 vectorised semantics for one sequence and one particle."""

    model = simulator.model
    if not isinstance(model, FastFrozenLinearModelAdapter):
        raise TypeError("Vectorised parity requires FastFrozenLinearModelAdapter")
    sequence = np.asarray(sequence, dtype=np.int64).reshape(-1)
    horizon = len(process_standard_normal)
    if horizon != planner.planning_horizon_months:
        raise ValueError("Parity horizon must equal planner planning_horizon_months")

    n_state = len(simulator.state_names)
    n_latent = len(planner.contract.latent_names)
    max_action_id = max(planner.contract.catalogue) + 1
    dynamic = np.asarray(
        [initial_state.dynamic[name] for name in simulator.state_names], dtype=np.float64
    )[None, None, :]
    latent = np.asarray(
        [initial_state.latent[name] for name in planner.contract.latent_names],
        dtype=np.float64,
    )[None, None, :]
    budget = np.asarray([[float(initial_state.budget_remaining)]], dtype=np.float64)
    last_action = np.full((1, 1, max_action_id), -10_000_000, dtype=np.int64)
    for action_id, month in initial_state.last_action_month.items():
        last_action[..., int(action_id)] = int(month)

    inherited = len(initial_state.interventions)
    slots = inherited + planner.decision_steps
    intervention_id = np.full((1, 1, slots), -1, dtype=np.int16)
    intervention_dose = np.zeros((1, 1, slots), dtype=np.float64)
    intervention_efficacy = np.zeros((1, 1, slots), dtype=np.float64)
    intervention_start = np.full((1, 1, slots), -10_000_000, dtype=np.int64)
    intervention_subtype: list[str] = ["default"] * slots
    intervention_cost = np.zeros(slots, dtype=np.float64)
    for slot, intervention in enumerate(initial_state.interventions):
        intervention_id[..., slot] = int(intervention.action_id)
        intervention_dose[..., slot] = float(intervention.dose)
        intervention_efficacy[..., slot] = float(intervention.efficacy)
        intervention_start[..., slot] = int(intervention.start_month_index)
        intervention_subtype[slot] = str(intervention.subtype)
        intervention_cost[slot] = float(intervention.cost)

    scenario_config = planner.contract.scenario(scenario)
    effect_multiplier = float(scenario_config["effect_multiplier"])
    efficacy_sd = float(scenario_config["intervention_efficacy_sd"])
    noise_multiplier = float(scenario_config["process_noise_multiplier"])
    cholesky = _nearest_cholesky(simulator.residual_covariance)
    dynamic_low = np.asarray(
        [simulator.state_bounds[name][0] for name in simulator.state_names],
        dtype=np.float64,
    )
    dynamic_high = np.asarray(
        [simulator.state_bounds[name][1] for name in simulator.state_names],
        dtype=np.float64,
    )
    state_std = np.asarray(
        [simulator.state_std[name] for name in simulator.state_names],
        dtype=np.float64,
    )
    latent_index = {
        name: index for index, name in enumerate(planner.contract.latent_names)
    }
    reward_config = planner.contract.reward
    cumulative_reward = float(initial_state.cumulative_reward)
    invalid_count = int(initial_state.invalid_action_count)
    clip_total = int(initial_state.clip_count)
    rows: list[dict[str, Any]] = []

    for month_cursor in range(horizon):
        before_health = float(planner._health_batch(dynamic, latent, simulator)[0, 0])
        action_cost = 0.0
        invalid = False
        invalid_reason: str | None = None
        action = ActionChoice(0, 0.0)
        realised_efficacy: float | None = None

        if month_cursor % planner.decision_interval_months == 0:
            decision_index = month_cursor // planner.decision_interval_months
            if decision_index < len(sequence):
                action = planner.choices[int(sequence[decision_index])]
            absolute_month = int(initial_state.month_index + month_cursor)
            valid_mask, cost = planner._validate_choice_mask(
                action.action_id,
                action.dose,
                latent,
                initial_state.static,
                budget,
                last_action,
                absolute_month,
            )
            valid = bool(valid_mask[0, 0])
            expected_valid, invalid_reason, expected_cost = _invalid_reason_vectorised_reference(
                planner.contract,
                action,
                {
                    name: float(latent[0, 0, idx])
                    for idx, name in enumerate(planner.contract.latent_names)
                },
                initial_state.static,
                float(budget[0, 0]),
                {
                    action_id: int(last_action[0, 0, action_id])
                    for action_id in range(max_action_id)
                    if last_action[0, 0, action_id] > -1_000_000
                },
                absolute_month,
            )
            cost_mismatch = valid and not math.isclose(
                float(cost), float(expected_cost), rel_tol=0.0, abs_tol=1e-15
            )
            if valid != expected_valid or cost_mismatch:
                raise AssertionError(f"Vectorised validity helper disagrees with audit mirror: action={action} valid_mask={valid} expected_valid={expected_valid} cost={cost} expected_cost={expected_cost} budget={float(budget[0,0])} absolute_month={absolute_month} latent={latent[0,0].tolist()} static={initial_state.static} last_action={last_action[0,0].tolist()}")
            invalid = not valid
            if valid and action.action_id != 0 and action.dose > 0.0:
                action_cost = float(cost)
                budget[0, 0] -= action_cost
                last_action[..., action.action_id][0, 0] = absolute_month
                slot = inherited + decision_index
                realised_efficacy = float(
                    np.clip(
                        1.0
                        + float(efficacy_standard_normal[decision_index]) * efficacy_sd,
                        0.0,
                        2.0,
                    )
                )
                intervention_id[..., slot] = int(action.action_id)
                intervention_dose[..., slot] = float(action.dose)
                intervention_efficacy[..., slot] = realised_efficacy
                intervention_start[..., slot] = absolute_month
                intervention_subtype[slot] = str(action.subtype)
                intervention_cost[slot] = action_cost
            if invalid:
                invalid_count += 1

        forcing = forcing_sequence[min(month_cursor, len(forcing_sequence) - 1)]
        feature_values = planner._feature_batch(
            model, dynamic, initial_state.static, forcing
        )
        base_prediction = model.predict_numpy(
            feature_values.reshape(1, -1), dynamic.reshape(1, -1)
        ).reshape(dynamic.shape)

        dynamic_increment = np.zeros_like(dynamic)
        latent_increment = np.zeros_like(latent)
        absolute_month = int(initial_state.month_index + month_cursor)
        for slot in range(slots):
            action_id = int(intervention_id[0, 0, slot])
            if action_id < 0:
                continue
            spec = planner.contract.action(action_id)
            ages = np.asarray(
                [[absolute_month - int(intervention_start[0, 0, slot])]],
                dtype=np.float64,
            )
            current = _curve_value_array(ages, spec.get("effect_curve", {}) or {})
            previous = _curve_value_array(
                ages - 1, spec.get("effect_curve", {}) or {}
            )
            delta_curve = np.maximum(0.0, current - previous)
            scale = (
                intervention_dose[..., slot]
                * intervention_efficacy[..., slot]
                * effect_multiplier
                * delta_curve
            )
            for target, peak_sd in (spec.get("peak_effect_sd") or {}).items():
                if target in simulator.state_names:
                    target_index = simulator.state_names.index(target)
                    dynamic_increment[..., target_index] += (
                        float(peak_sd) * state_std[target_index] * scale
                    )
            for latent_name, peak_change in (
                spec.get("latent_peak_changes") or {}
            ).items():
                if latent_name in latent_index:
                    latent_increment[..., latent_index[latent_name]] += (
                        float(peak_change) * scale
                    )

        noise = (
            np.asarray(process_standard_normal[month_cursor], dtype=np.float64)
            @ cholesky.T
        ) * noise_multiplier
        raw_dynamic = base_prediction + dynamic_increment + noise[None, None, :]
        dynamic = np.clip(raw_dynamic, dynamic_low, dynamic_high)
        clipped_mask = np.abs(dynamic - raw_dynamic) > 1e-15
        clipped_targets = [
            simulator.state_names[index]
            for index in np.flatnonzero(clipped_mask[0, 0])
        ]
        clip_total += len(clipped_targets)

        latent = np.clip(latent + latent_increment, 0.0, 1.0)
        latent[..., latent_index["vegetation_dominance"]] = np.clip(
            latent[..., latent_index["vegetation_dominance"]] + 0.002, 0.0, 1.0
        )
        for name in [
            "hydrological_recovery",
            "surface_stability",
            "vegetation_establishment",
            "sphagnum_establishment",
            "vascular_diversity",
        ]:
            latent[..., latent_index[name]] = np.clip(
                latent[..., latent_index[name]] * 0.9995, 0.0, 1.0
            )

        after_health = float(planner._health_batch(dynamic, latent, simulator)[0, 0])
        health_change = after_health - before_health
        action_cost_penalty = float(reward_config["action_cost_weight"]) * action_cost
        invalid_penalty = (
            float(reward_config["invalid_action_penalty"]) if invalid else 0.0
        )
        clipping_penalty = float(reward_config["state_clipping_penalty"]) * len(
            clipped_targets
        )
        reward = health_change - action_cost_penalty - invalid_penalty - clipping_penalty
        cumulative_reward += reward

        intervention_signature: list[tuple[Any, ...]] = []
        for slot in range(slots):
            action_id = int(intervention_id[0, 0, slot])
            if action_id < 0:
                continue
            intervention_signature.append(
                (
                    action_id,
                    float(intervention_dose[0, 0, slot]),
                    intervention_subtype[slot],
                    int(intervention_start[0, 0, slot]),
                    float(intervention_efficacy[0, 0, slot]),
                    float(intervention_cost[slot]),
                )
            )

        rows.append(
            {
                "month_cursor": month_cursor,
                "month_index": int(initial_state.month_index + month_cursor + 1),
                "date": str(
                    initial_state.date + pd.offsets.MonthBegin(month_cursor + 1)
                ),
                "action": dataclasses.asdict(action),
                "action_valid": not invalid,
                "invalid_reason": invalid_reason,
                "action_cost": action_cost,
                "reward": float(reward),
                "cumulative_reward": float(cumulative_reward),
                "dynamic": {
                    name: float(dynamic[0, 0, index])
                    for index, name in enumerate(simulator.state_names)
                },
                "latent": {
                    name: float(latent[0, 0, index])
                    for index, name in enumerate(planner.contract.latent_names)
                },
                "budget_remaining": float(budget[0, 0]),
                "invalid_action_count": invalid_count,
                "clip_count": clip_total,
                "clipped_targets": sorted(clipped_targets),
                "last_action_month": {
                    action_id: int(last_action[0, 0, action_id])
                    for action_id in range(max_action_id)
                    if last_action[0, 0, action_id] > -1_000_000
                },
                "interventions": tuple(intervention_signature),
                "components": {
                    "health_before": before_health,
                    "health_after": after_health,
                    "health_change": health_change,
                    "action_cost": action_cost,
                    "action_cost_penalty": action_cost_penalty,
                    "invalid_penalty": invalid_penalty,
                    "clipping_penalty": clipping_penalty,
                    "reward": float(reward),
                    "realised_efficacy": realised_efficacy,
                    "invalid_reason": invalid_reason,
                },
            }
        )
    return rows


def compare_trace_rows(
    scalar_rows: Sequence[Mapping[str, Any]],
    vector_rows: Sequence[Mapping[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    if len(scalar_rows) != len(vector_rows):
        return {
            "status": "FAIL",
            "max_absolute_difference": float("inf"),
            "worst_field": "row_count",
            "worst_month": None,
            "categorical_mismatch_count": 1,
            "categorical_mismatches": [
                f"row_count scalar={len(scalar_rows)} vector={len(vector_rows)}"
            ],
        }

    numeric_fields = [
        "action_cost",
        "reward",
        "cumulative_reward",
        "budget_remaining",
    ]
    component_fields = [
        "health_before",
        "health_after",
        "health_change",
        "action_cost",
        "action_cost_penalty",
        "invalid_penalty",
        "clipping_penalty",
        "reward",
    ]
    maximum = 0.0
    worst_field: str | None = None
    worst_month: int | None = None
    categorical: list[str] = []

    def compare_numeric(month: int, field: str, left: float, right: float) -> None:
        nonlocal maximum, worst_field, worst_month
        difference = abs(float(left) - float(right))
        if difference > maximum:
            maximum = difference
            worst_field = field
            worst_month = month

    for month, (scalar, vector) in enumerate(zip(scalar_rows, vector_rows)):
        for field in numeric_fields:
            compare_numeric(month, field, scalar[field], vector[field])
        for name in scalar["dynamic"]:
            compare_numeric(
                month,
                f"dynamic.{name}",
                scalar["dynamic"][name],
                vector["dynamic"][name],
            )
        for name in scalar["latent"]:
            compare_numeric(
                month,
                f"latent.{name}",
                scalar["latent"][name],
                vector["latent"][name],
            )
        for field in component_fields:
            compare_numeric(
                month,
                f"components.{field}",
                scalar["components"][field],
                vector["components"][field],
            )
        scalar_eff = scalar["components"].get("realised_efficacy")
        vector_eff = vector["components"].get("realised_efficacy")
        if scalar_eff is not None or vector_eff is not None:
            if scalar_eff is None or vector_eff is None:
                categorical.append(f"month={month}: realised_efficacy None mismatch")
            else:
                compare_numeric(
                    month,
                    "components.realised_efficacy",
                    scalar_eff,
                    vector_eff,
                )

        for field in [
            "month_index",
            "date",
            "action",
            "action_valid",
            "invalid_reason",
            "invalid_action_count",
            "clip_count",
            "clipped_targets",
            "last_action_month",
            "interventions",
        ]:
            if scalar[field] != vector[field]:
                categorical.append(
                    f"month={month} field={field} scalar={scalar[field]!r} "
                    f"vector={vector[field]!r}"
                )

    passed = maximum <= float(tolerance) and not categorical
    return {
        "status": "PASS" if passed else "FAIL",
        "max_absolute_difference": float(maximum),
        "worst_field": worst_field,
        "worst_month": worst_month,
        "categorical_mismatch_count": len(categorical),
        "categorical_mismatches": categorical[:20],
    }


def evaluate_scalar_batch(
    simulator: ControlledPeatlandSimulator,
    initial_state: SimState,
    sequences: np.ndarray,
    choices: Sequence[ActionChoice],
    forcing_sequence: Sequence[Mapping[str, float]],
    decision_interval_months: int,
    process_standard_normal: np.ndarray,
    efficacy_standard_normal: np.ndarray,
    risk_aversion: float,
    use_q10_term: bool,
) -> BatchEvaluation:
    sequences = np.asarray(sequences, dtype=np.int64)
    particles = int(process_standard_normal.shape[0])
    returns = np.zeros((len(sequences), particles), dtype=np.float64)
    valid_fraction = np.zeros(len(sequences), dtype=np.float64)
    discount = float(simulator.contract.reward["discount"])
    terminal_weight = float(simulator.contract.reward["terminal_health_weight"])

    for candidate_index, sequence in enumerate(sequences):
        valid_particles = 0
        for particle in range(particles):
            state = initial_state.clone()
            valid_decisions = 0
            total = 0.0
            for month_cursor in range(len(forcing_sequence)):
                if month_cursor % int(decision_interval_months) == 0:
                    decision_index = month_cursor // int(decision_interval_months)
                    action = choices[int(sequence[decision_index])]
                    efficacy_z = efficacy_standard_normal[particle, decision_index]
                    is_decision = True
                else:
                    action = ActionChoice(0, 0.0)
                    efficacy_z = 0.0
                    is_decision = False
                result, _ = simulator.step_controlled(
                    state,
                    action,
                    forcing_sequence[month_cursor],
                    process_standard_normal[particle, month_cursor],
                    efficacy_z,
                )
                state = result.state
                total += (discount**month_cursor) * float(result.reward)
                if is_decision and result.action_valid:
                    valid_decisions += 1
            total += (
                discount ** len(forcing_sequence)
            ) * terminal_weight * simulator.health_score(state)
            returns[candidate_index, particle] = total
            if valid_decisions > 0:
                valid_particles += 1
        valid_fraction[candidate_index] = valid_particles / max(particles, 1)

    mean = np.mean(returns, axis=1)
    std = (
        np.std(returns, axis=1, ddof=1)
        if particles > 1
        else np.zeros(len(sequences))
    )
    q10 = np.quantile(returns, 0.10, axis=1)
    scores = mean - float(risk_aversion) * std
    if use_q10_term:
        scores = scores + 0.10 * q10
    return BatchEvaluation(
        scores=scores,
        mean_returns=mean,
        std_returns=std,
        q10_returns=q10,
        valid_particle_fraction=valid_fraction,
        simulated_transitions=int(len(sequences) * particles * len(forcing_sequence)),
    )


def compare_batch_evaluations(
    scalar: BatchEvaluation,
    vector: BatchEvaluation,
    tolerance: float,
) -> dict[str, Any]:
    fields = [
        "scores",
        "mean_returns",
        "std_returns",
        "q10_returns",
        "valid_particle_fraction",
    ]
    differences: dict[str, float] = {}
    for field in fields:
        left = np.asarray(getattr(scalar, field), dtype=np.float64)
        right = np.asarray(getattr(vector, field), dtype=np.float64)
        if left.shape != right.shape:
            differences[field] = float("inf")
        else:
            differences[field] = float(np.max(np.abs(left - right)))
    maximum_field = max(differences, key=differences.get)
    maximum = differences[maximum_field]
    passed = bool(np.isfinite(maximum) and maximum <= float(tolerance))
    return {
        "status": "PASS" if passed else "FAIL",
        "max_absolute_difference": maximum,
        "worst_field": maximum_field,
        "field_max_absolute_differences": differences,
        "scalar_simulated_transitions": scalar.simulated_transitions,
        "vector_simulated_transitions": vector.simulated_transitions,
    }


class ReevaluatedCEMPlanner(VectorizedCategoricalCEMPlanner):
    """v3 CEM plus fresh-particle top-candidate re-evaluation."""

    def __init__(
        self,
        *args: Any,
        reevaluation_top_k: int = 12,
        reevaluation_particles: int = 128,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.reevaluation_top_k = max(2, int(reevaluation_top_k))
        self.reevaluation_particles = max(2, int(reevaluation_particles))
        self.total_reevaluation_transitions = 0

    def plan(
        self,
        simulator: PeatlandSimulator,
        state: SimState,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str] = ("low", "central", "high"),
    ) -> tuple[ActionChoice, dict[str, Any]]:
        n_actions = len(self.choices)
        probabilities = self._initial_probabilities()
        pre_best_sequence: np.ndarray | None = None
        pre_best_score = -np.inf
        pre_best_diagnostics: dict[str, float] = {}
        iteration_rows: list[dict[str, Any]] = []
        candidate_pool: dict[tuple[int, ...], float] = {}
        previous_iteration_best: float | None = None
        stable_iterations = 0

        for iteration in range(self.iterations):
            sequences = np.column_stack(
                [
                    self.rng.choice(
                        n_actions, size=self.candidates, p=probabilities[step]
                    )
                    for step in range(self.decision_steps)
                ]
            )
            unique_sequences, inverse = np.unique(sequences, axis=0, return_inverse=True)
            noise_standard_normal = self.rng.standard_normal(
                (
                    self.particles,
                    self.planning_horizon_months,
                    len(simulator.state_names),
                )
            )
            efficacy_standard_normal = self.rng.standard_normal(
                (self.particles, self.decision_steps)
            )
            evaluation = self._evaluate_sequences(
                simulator,
                state,
                unique_sequences,
                forcing_sequence,
                scenarios,
                noise_standard_normal,
                efficacy_standard_normal,
            )
            scores = evaluation.scores[inverse]
            self.total_simulated_transitions += evaluation.simulated_transitions
            self.total_sampled_sequences += len(sequences)
            self.total_unique_sequences += len(unique_sequences)

            for index, sequence in enumerate(unique_sequences):
                key = tuple(map(int, sequence))
                score = float(evaluation.scores[index])
                candidate_pool[key] = max(candidate_pool.get(key, -np.inf), score)

            local_best_index = int(np.argmax(scores))
            local_best_score = float(scores[local_best_index])
            unique_index = int(inverse[local_best_index])
            if local_best_score > pre_best_score:
                pre_best_score = local_best_score
                pre_best_sequence = sequences[local_best_index].copy()
                pre_best_diagnostics = {
                    "mean_return": float(evaluation.mean_returns[unique_index]),
                    "return_std": float(evaluation.std_returns[unique_index]),
                    "q10_return": float(evaluation.q10_returns[unique_index]),
                    "valid_particle_fraction": float(
                        evaluation.valid_particle_fraction[unique_index]
                    ),
                }

            elite_indices = np.argpartition(scores, -self.elites)[-self.elites :]
            elites = sequences[elite_indices]
            updated = np.zeros_like(probabilities)
            for step in range(self.decision_steps):
                counts = np.bincount(
                    elites[:, step], minlength=n_actions
                ).astype(np.float64)
                updated[step] = counts / counts.sum()
            probabilities = (
                self.smoothing * probabilities + (1.0 - self.smoothing) * updated
            )
            probabilities = np.clip(probabilities, 1e-4, 1.0)
            probabilities /= probabilities.sum(axis=1, keepdims=True)

            improvement = (
                np.inf
                if previous_iteration_best is None
                else local_best_score - previous_iteration_best
            )
            first_probability = float(np.max(probabilities[0]))
            converged = (
                iteration + 1 >= self.min_iterations
                and abs(improvement) <= self.early_stop_tolerance
                and first_probability >= self.early_stop_probability
            )
            stable_iterations = stable_iterations + 1 if converged else 0
            stop = stable_iterations >= self.early_stop_patience
            iteration_rows.append(
                {
                    "iteration": iteration,
                    "best_score": local_best_score,
                    "median_score": float(np.median(scores)),
                    "elite_mean_score": float(np.mean(scores[elite_indices])),
                    "sampled_sequences": int(len(sequences)),
                    "unique_sequences": int(len(unique_sequences)),
                    "unique_fraction": float(
                        len(unique_sequences) / max(len(sequences), 1)
                    ),
                    "best_score_improvement": (
                        None if not np.isfinite(improvement) else float(improvement)
                    ),
                    "max_first_action_probability": first_probability,
                    "early_stop_triggered": bool(stop),
                    "first_action_probabilities": {
                        self.choices[index].label: float(probabilities[0, index])
                        for index in range(n_actions)
                    },
                }
            )
            previous_iteration_best = local_best_score
            if stop:
                break

        if pre_best_sequence is None:
            raise RuntimeError("CEM failed to produce a candidate sequence")

        mode_sequence = np.argmax(probabilities, axis=1).astype(np.int64)
        candidate_pool.setdefault(tuple(map(int, pre_best_sequence)), pre_best_score)
        candidate_pool.setdefault(tuple(map(int, mode_sequence)), -np.inf)
        ranked = sorted(candidate_pool.items(), key=lambda item: item[1], reverse=True)
        selected_keys = [key for key, _ in ranked[: self.reevaluation_top_k]]
        for required in [
            tuple(map(int, pre_best_sequence)),
            tuple(map(int, mode_sequence)),
        ]:
            if required not in selected_keys:
                selected_keys.append(required)
        reeval_sequences = np.asarray(selected_keys, dtype=np.int64)

        reeval_noise = self.rng.standard_normal(
            (
                self.reevaluation_particles,
                self.planning_horizon_months,
                len(simulator.state_names),
            )
        )
        reeval_efficacy = self.rng.standard_normal(
            (self.reevaluation_particles, self.decision_steps)
        )
        original_particles = self.particles
        self.particles = self.reevaluation_particles
        try:
            reevaluation = self._evaluate_sequences(
                simulator,
                state,
                reeval_sequences,
                forcing_sequence,
                scenarios,
                reeval_noise,
                reeval_efficacy,
            )
        finally:
            self.particles = original_particles
        self.total_simulated_transitions += reevaluation.simulated_transitions
        self.total_reevaluation_transitions += reevaluation.simulated_transitions

        final_index = int(np.argmax(reevaluation.scores))
        final_sequence = reeval_sequences[final_index]
        final_score = float(reevaluation.scores[final_index])
        ordering = np.argsort(reevaluation.scores)[::-1]
        second_score = (
            float(reevaluation.scores[ordering[1]]) if len(ordering) > 1 else None
        )
        candidate_rows: list[dict[str, Any]] = []
        for index, sequence in enumerate(reeval_sequences):
            standard_error = float(
                reevaluation.std_returns[index]
                / math.sqrt(max(self.reevaluation_particles, 1))
            )
            candidate_rows.append(
                {
                    "rank": int(np.where(ordering == index)[0][0]) + 1,
                    "sequence_indices": list(map(int, sequence)),
                    "sequence_labels": [
                        self.choices[int(choice_index)].label
                        for choice_index in sequence
                    ],
                    "score": float(reevaluation.scores[index]),
                    "mean_return": float(reevaluation.mean_returns[index]),
                    "return_std": float(reevaluation.std_returns[index]),
                    "return_standard_error": standard_error,
                    "mean_return_ci95_low": float(
                        reevaluation.mean_returns[index] - 1.96 * standard_error
                    ),
                    "mean_return_ci95_high": float(
                        reevaluation.mean_returns[index] + 1.96 * standard_error
                    ),
                    "q10_return": float(reevaluation.q10_returns[index]),
                    "valid_particle_fraction": float(
                        reevaluation.valid_particle_fraction[index]
                    ),
                }
            )

        self._warm_probabilities = probabilities.copy()
        pre_action = self.choices[int(pre_best_sequence[0])]
        final_action = self.choices[int(final_sequence[0])]
        mode_action = self.choices[int(mode_sequence[0])]
        return final_action, {
            "chosen_action": dataclasses.asdict(final_action),
            "best_score": final_score,
            "best_sequence": [
                dataclasses.asdict(self.choices[int(index)])
                for index in final_sequence
            ],
            "best_return_diagnostics": {
                "mean_return": float(reevaluation.mean_returns[final_index]),
                "return_std": float(reevaluation.std_returns[final_index]),
                "q10_return": float(reevaluation.q10_returns[final_index]),
                "valid_particle_fraction": float(
                    reevaluation.valid_particle_fraction[final_index]
                ),
            },
            "iterations": iteration_rows,
            "iterations_used": len(iteration_rows),
            "pre_reevaluation_action": dataclasses.asdict(pre_action),
            "pre_reevaluation_sequence": [
                dataclasses.asdict(self.choices[int(index)])
                for index in pre_best_sequence
            ],
            "pre_reevaluation_score": float(pre_best_score),
            "pre_reevaluation_diagnostics": pre_best_diagnostics,
            "post_reevaluation_action": dataclasses.asdict(final_action),
            "final_categorical_mode_action": dataclasses.asdict(mode_action),
            "final_categorical_mode_sequence": [
                dataclasses.asdict(self.choices[int(index)])
                for index in mode_sequence
            ],
            "reevaluation_changed_first_action": pre_action != final_action,
            "post_reevaluation_agrees_with_mode": final_action == mode_action,
            "pre_reevaluation_agrees_with_mode": pre_action == mode_action,
            "reevaluation_top_k_requested": self.reevaluation_top_k,
            "reevaluation_candidate_count": len(reeval_sequences),
            "reevaluation_particles": self.reevaluation_particles,
            "reevaluation_score_margin_to_second": (
                None if second_score is None else final_score - second_score
            ),
            "reevaluation_candidates": sorted(
                candidate_rows, key=lambda row: row["rank"]
            ),
            "choice_catalogue": [
                dataclasses.asdict(choice) for choice in self.choices
            ],
            "warm_start_enabled": self.warm_start,
            "common_random_numbers": True,
            "deduplication_enabled": True,
            "use_q10_term": self.use_q10_term,
            "total_simulated_transitions": self.total_simulated_transitions,
            "total_reevaluation_transitions": self.total_reevaluation_transitions,
            "total_sampled_sequences": self.total_sampled_sequences,
            "total_unique_sequences": self.total_unique_sequences,
        }


def sequence_label(sequence: Sequence[int], choices: Sequence[ActionChoice]) -> str:
    return "|".join(choices[int(index)].label for index in sequence)


def build_parity_sequences(
    planner: VectorizedCategoricalCEMPlanner,
    count: int,
    seed: int,
) -> np.ndarray:
    n_actions = len(planner.choices)
    steps = planner.decision_steps
    templates: list[np.ndarray] = [
        np.zeros(steps, dtype=np.int64),
    ]
    for index in range(1, n_actions):
        templates.append(np.full(steps, index, dtype=np.int64))
    if n_actions > 1:
        templates.append(np.arange(steps, dtype=np.int64) % n_actions)
        templates.append(np.arange(steps - 1, -1, -1, dtype=np.int64) % n_actions)
    rng = np.random.default_rng(int(seed))
    while len(templates) < int(count):
        templates.append(rng.integers(0, n_actions, size=steps, dtype=np.int64))
    return np.asarray(templates[: int(count)], dtype=np.int64)


def build_inherited_state(
    simulator: ControlledPeatlandSimulator,
    initial_state: SimState,
    climatology: Mapping[int, Mapping[str, float]],
    choices: Sequence[ActionChoice],
    seed: int,
    months: int = 12,
    decision_interval_months: int = 6,
) -> SimState:
    from run_peat_sim_first_mbrl_v2 import make_forcing_sequence

    state = initial_state.clone()
    draws = ExogenousDraws.generate(months, len(simulator.state_names), seed)
    forcing_sequence = make_forcing_sequence(state, months, climatology)
    nonzero = [choice for choice in choices if choice.action_id != 0]
    action_cursor = 0
    for month in range(months):
        action = ActionChoice(0, 0.0)
        if month % int(decision_interval_months) == 0 and nonzero:
            for _ in range(len(nonzero)):
                candidate = nonzero[action_cursor % len(nonzero)]
                action_cursor += 1
                valid, _, _ = simulator._validate_action(state, candidate)
                if valid:
                    action = candidate
                    break
        result, _ = simulator.step_controlled(
            state,
            action,
            forcing_sequence[month],
            draws.process_standard_normal[month],
            draws.efficacy_standard_normal[month],
        )
        state = result.state
    return state


def parity_summary_from_details(details: pd.DataFrame, tolerance: float) -> dict[str, Any]:
    if details.empty:
        return {
            "status": "FAIL",
            "reason": "no_parity_rows",
            "tolerance": tolerance,
        }
    failures = details[details["status"] != "PASS"]
    return {
        "status": "PASS" if failures.empty else "FAIL",
        "tolerance": float(tolerance),
        "rows": int(len(details)),
        "trajectory_rows": int((details["parity_type"] == "trajectory").sum()),
        "batch_rows": int((details["parity_type"] == "batch_objective").sum()),
        "failures": int(len(failures)),
        "maximum_absolute_difference": float(
            pd.to_numeric(details["max_absolute_difference"], errors="coerce").max()
        ),
        "categorical_mismatch_count": int(
            pd.to_numeric(
                details.get("categorical_mismatch_count", 0), errors="coerce"
            )
            .fillna(0)
            .sum()
        ),
        "failed_examples": failures.head(20).to_dict("records"),
    }


def planner_decision_row(
    diagnostics: Mapping[str, Any],
    *,
    cell_id: str,
    scenario: str,
    seed: int,
    month_index: int,
    date: pd.Timestamp,
) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "scenario": scenario,
        "seed": int(seed),
        "month_index": int(month_index),
        "date": str(date),
        "chosen_action_id": diagnostics["post_reevaluation_action"]["action_id"],
        "chosen_dose": diagnostics["post_reevaluation_action"]["dose"],
        "pre_reevaluation_action_id": diagnostics["pre_reevaluation_action"][
            "action_id"
        ],
        "pre_reevaluation_dose": diagnostics["pre_reevaluation_action"]["dose"],
        "mode_action_id": diagnostics["final_categorical_mode_action"]["action_id"],
        "mode_dose": diagnostics["final_categorical_mode_action"]["dose"],
        "reevaluation_changed_first_action": diagnostics[
            "reevaluation_changed_first_action"
        ],
        "post_reevaluation_agrees_with_mode": diagnostics[
            "post_reevaluation_agrees_with_mode"
        ],
        "pre_reevaluation_agrees_with_mode": diagnostics[
            "pre_reevaluation_agrees_with_mode"
        ],
        "pre_reevaluation_score": diagnostics["pre_reevaluation_score"],
        "post_reevaluation_score": diagnostics["best_score"],
        "reevaluation_score_margin_to_second": diagnostics[
            "reevaluation_score_margin_to_second"
        ],
        "reevaluation_particles": diagnostics["reevaluation_particles"],
        "reevaluation_candidate_count": diagnostics[
            "reevaluation_candidate_count"
        ],
        "iterations_used": diagnostics["iterations_used"],
        "pre_reevaluation_sequence_json": json.dumps(
            _json_safe(diagnostics["pre_reevaluation_sequence"]), sort_keys=True
        ),
        "post_reevaluation_sequence_json": json.dumps(
            _json_safe(diagnostics["best_sequence"]), sort_keys=True
        ),
        "mode_sequence_json": json.dumps(
            _json_safe(diagnostics["final_categorical_mode_sequence"]),
            sort_keys=True,
        ),
        "reevaluation_candidates_json": json.dumps(
            _json_safe(diagnostics["reevaluation_candidates"]), sort_keys=True
        ),
        "iterations_json": json.dumps(
            _json_safe(diagnostics["iterations"]), sort_keys=True
        ),
        "total_simulated_transitions": diagnostics[
            "total_simulated_transitions"
        ],
        "total_reevaluation_transitions": diagnostics[
            "total_reevaluation_transitions"
        ],
    }


def summarise_paired_results(
    summaries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    frame = pd.DataFrame(summaries)
    if frame.empty:
        return []
    rows: list[dict[str, Any]] = []
    group_columns = ["policy", "scenario"]
    for keys, group in frame.groupby(group_columns, dropna=False):
        policy, scenario = keys
        rows.append(
            {
                "policy": policy,
                "scenario": scenario,
                "runs": int(len(group)),
                "mean_cumulative_reward": float(group["cumulative_reward"].mean()),
                "sd_cumulative_reward": float(group["cumulative_reward"].std(ddof=1))
                if len(group) > 1
                else 0.0,
                "mean_planner_aligned_objective": float(
                    group["planner_aligned_objective"].mean()
                ),
                "sd_planner_aligned_objective": float(
                    group["planner_aligned_objective"].std(ddof=1)
                )
                if len(group) > 1
                else 0.0,
                "mean_discounted_health_change": float(
                    group["discounted_health_change"].mean()
                ),
                "mean_discounted_action_cost_penalty": float(
                    group["discounted_action_cost_penalty"].mean()
                ),
                "mean_discounted_invalid_penalty": float(
                    group["discounted_invalid_penalty"].mean()
                ),
                "mean_discounted_clipping_penalty": float(
                    group["discounted_clipping_penalty"].mean()
                ),
                "mean_terminal_health_contribution": float(
                    group["terminal_health_contribution"].mean()
                ),
                "mean_terminal_health": float(group["terminal_health"].mean()),
                "mean_budget_remaining": float(group["budget_remaining"].mean()),
                "mean_intervention_count": float(
                    group["intervention_count"].mean()
                ),
                "mean_clip_fraction": float(group["clip_fraction"].mean()),
                "mean_outside_q995_fraction": float(
                    group["outside_q995_fraction"].mean()
                ),
                "mean_max_support_percentile": float(
                    group["max_support_percentile"].mean()
                ),
            }
        )
    return rows


def paired_policy_differences(
    summaries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    frame = pd.DataFrame(summaries)
    if frame.empty or "mpc_cem" not in set(frame["policy"]):
        return []
    id_columns = ["cell_id", "scenario", "seed"]
    metrics = [
        "cumulative_reward",
        "planner_aligned_objective",
        "terminal_health",
        "budget_remaining",
        "outside_q995_fraction",
    ]
    rows: list[dict[str, Any]] = []
    mpc = frame[frame["policy"] == "mpc_cem"].set_index(id_columns)
    for baseline in sorted(set(frame["policy"]) - {"mpc_cem"}):
        base = frame[frame["policy"] == baseline].set_index(id_columns)
        joined = mpc[metrics].join(base[metrics], lsuffix="_mpc", rsuffix="_base")
        for scenario, group in joined.reset_index().groupby("scenario"):
            row: dict[str, Any] = {
                "baseline": baseline,
                "scenario": scenario,
                "paired_runs": int(len(group)),
            }
            for metric in metrics:
                difference = group[f"{metric}_mpc"] - group[f"{metric}_base"]
                row[f"mean_difference_{metric}"] = float(difference.mean())
                row[f"median_difference_{metric}"] = float(difference.median())
                row[f"win_rate_{metric}"] = float((difference > 0).mean())
            rows.append(row)
    return rows
