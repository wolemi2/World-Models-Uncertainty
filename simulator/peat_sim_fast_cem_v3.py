#!/usr/bin/env python3
"""Fast exact-affine model adapter and vectorised CEM planner for PeatSim.

This module deliberately keeps the scientific contract and scalar simulator from
``peat_sim_intervention_simulator_v2.py``.  It replaces only the expensive inner
planning path:

* collapses the frozen fitted linear world model into an exactly equivalent
  NumPy affine map after validating it against the original object;
* evaluates all CEM candidates and uncertainty particles in batched arrays;
* uses common random numbers for lower-variance candidate comparisons;
* deduplicates sampled action sequences within each CEM iteration;
* warm-starts each receding-horizon solve from the previous solution; and
* supports auditable convergence-based early stopping.

The scalar v2 simulator remains the source of truth for action semantics,
preconditions, rewards and the actually executed environment trajectory.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from peat_sim_intervention_simulator_v2 import (
    ActionChoice,
    ActionContract,
    FrozenModelAdapter,
    PeatlandSimulator,
    SimState,
)

SCRIPT_VERSION = "2026-08-03-peat-sim-fast-cem-v3"


def _as_2d(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional array; got {array.shape}")
    return array


def _predictive_object(bundle: Any) -> Any:
    """Return the fitted object that owns imputer/scalers/estimator."""
    if all(hasattr(bundle, name) for name in ("imputer", "x_scaler", "estimator", "y_scaler")):
        return bundle
    if isinstance(bundle, Mapping):
        preferred = [
            "model",
            "estimator",
            "regressor",
            "ridge",
            "ols",
            "pipeline",
            "model_pipeline",
            "predictor",
            "final_model",
        ]
        for key in preferred:
            candidate = bundle.get(key)
            if candidate is not None and all(
                hasattr(candidate, name)
                for name in ("imputer", "x_scaler", "estimator", "y_scaler")
            ):
                return candidate
        candidates = [
            value
            for value in bundle.values()
            if all(
                hasattr(value, name)
                for name in ("imputer", "x_scaler", "estimator", "y_scaler")
            )
        ]
        if len(candidates) == 1:
            return candidates[0]
    raise TypeError(
        "The frozen bundle does not expose the fitted imputer/x_scaler/estimator/"
        "y_scaler contract needed for the exact affine fast path."
    )


class FastFrozenLinearModelAdapter(FrozenModelAdapter):
    """FrozenModelAdapter with a validated exact NumPy affine prediction path."""

    def __init__(self, model_path: Path, report_path: Path | None = None) -> None:
        super().__init__(model_path, report_path)
        fitted = _predictive_object(self.bundle)

        estimator = fitted.estimator
        if estimator is None or not hasattr(estimator, "coef_"):
            raise TypeError("Frozen linear estimator is missing fitted coefficients")

        coef = np.asarray(estimator.coef_, dtype=np.float64)
        if coef.ndim == 1:
            coef = coef[None, :]
        intercept = np.asarray(estimator.intercept_, dtype=np.float64).reshape(-1)

        n_features = len(self.feature_names)
        n_targets = len(self.target_names)
        if coef.shape != (n_targets, n_features):
            raise ValueError(
                f"Unexpected estimator coefficient shape {coef.shape}; expected "
                f"({n_targets}, {n_features})"
            )
        if intercept.shape != (n_targets,):
            raise ValueError(
                f"Unexpected estimator intercept shape {intercept.shape}; expected "
                f"({n_targets},)"
            )

        x_mean = np.asarray(
            getattr(fitted.x_scaler, "mean_", np.zeros(n_features)), dtype=np.float64
        ).reshape(-1)
        x_scale = np.asarray(
            getattr(fitted.x_scaler, "scale_", np.ones(n_features)), dtype=np.float64
        ).reshape(-1)
        y_mean = np.asarray(
            getattr(fitted.y_scaler, "mean_", np.zeros(n_targets)), dtype=np.float64
        ).reshape(-1)
        y_scale = np.asarray(
            getattr(fitted.y_scaler, "scale_", np.ones(n_targets)), dtype=np.float64
        ).reshape(-1)

        if x_mean.shape != (n_features,) or x_scale.shape != (n_features,):
            raise ValueError("Frozen x_scaler dimensions do not match feature_names")
        if y_mean.shape != (n_targets,) or y_scale.shape != (n_targets,):
            raise ValueError("Frozen y_scaler dimensions do not match target_names")
        if np.any(~np.isfinite(x_scale)) or np.any(x_scale == 0.0):
            raise ValueError("Frozen x_scaler contains invalid scales")
        if np.any(~np.isfinite(y_scale)) or np.any(y_scale == 0.0):
            raise ValueError("Frozen y_scaler contains invalid scales")

        statistics = np.asarray(
            getattr(fitted.imputer, "statistics_", np.zeros(n_features)), dtype=np.float64
        ).reshape(-1)
        if statistics.shape != (n_features,):
            raise ValueError("Frozen imputer statistics do not match feature_names")

        # y = (((x - x_mean) / x_scale) @ coef.T + intercept) * y_scale + y_mean
        self.affine_weight = (coef / x_scale[None, :]) * y_scale[:, None]
        self.affine_bias = (
            intercept - np.sum(coef * x_mean[None, :] / x_scale[None, :], axis=1)
        ) * y_scale + y_mean
        self.imputer_statistics = statistics
        self.formulation = str(getattr(fitted, "formulation", "direct"))
        if self.formulation not in {"direct", "delta"}:
            raise ValueError(f"Unsupported frozen formulation {self.formulation!r}")

        self.fast_path_validated = False
        self.fast_path_max_abs_error: float | None = None
        self.fast_path_validation_rows = 0

    def _numpy_features(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise KeyError(f"Frozen-model input is missing features: {missing}")
        values = frame[self.feature_names].to_numpy(dtype=np.float64, copy=True)
        if np.isnan(values).any():
            rows, columns = np.where(np.isnan(values))
            values[rows, columns] = self.imputer_statistics[columns]
        if not np.isfinite(values).all():
            raise ValueError("Frozen-model input contains non-finite values")
        return values

    def predict_numpy(
        self,
        features: np.ndarray,
        state_t: np.ndarray | None = None,
    ) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.feature_names):
            raise ValueError(
                f"features must have shape (n, {len(self.feature_names)}); got {values.shape}"
            )
        if np.isnan(values).any():
            values = values.copy()
            rows, columns = np.where(np.isnan(values))
            values[rows, columns] = self.imputer_statistics[columns]
        predictions = values @ self.affine_weight.T + self.affine_bias
        if self.formulation == "delta":
            if state_t is None:
                raise ValueError("state_t is required for a delta frozen model")
            current = np.asarray(state_t, dtype=np.float64)
            if current.shape != predictions.shape:
                raise ValueError(
                    f"state_t shape {current.shape} does not match predictions {predictions.shape}"
                )
            predictions = predictions + current
        if not np.isfinite(predictions).all():
            raise ValueError("Fast frozen model produced non-finite predictions")
        return predictions

    def predict_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        values = self._numpy_features(frame)
        state_t = None
        if self.formulation == "delta":
            columns = [f"{name}_t" for name in self.target_names]
            state_t = frame[columns].to_numpy(dtype=np.float64)
        return self.predict_numpy(values, state_t)

    def predict_one(self, features: Mapping[str, float]) -> dict[str, float]:
        values = np.asarray(
            [[float(features.get(name, self.imputer_statistics[index])) for index, name in enumerate(self.feature_names)]],
            dtype=np.float64,
        )
        state_t = None
        if self.formulation == "delta":
            state_t = np.asarray(
                [[float(features[f"{name}_t"]) for name in self.target_names]],
                dtype=np.float64,
            )
        prediction = self.predict_numpy(values, state_t)[0]
        return {name: float(value) for name, value in zip(self.target_names, prediction)}

    def validate_fast_path(
        self,
        frame: pd.DataFrame,
        rows: int = 4096,
        seed: int = 20260803,
        tolerance: float = 1e-10,
    ) -> dict[str, Any]:
        required = [*self.feature_names]
        missing = [name for name in required if name not in frame.columns]
        if missing:
            raise KeyError(f"Cannot validate fast model; missing columns: {missing}")
        sample_size = min(max(1, int(rows)), len(frame))
        sample = frame.sample(sample_size, random_state=int(seed)).copy()

        # Explicit base-class call invokes the original serialized predictor.
        slow = FrozenModelAdapter.predict_matrix(self, sample)
        fast = self.predict_matrix(sample)
        difference = np.abs(slow - fast)
        maximum = float(np.max(difference))
        mean = float(np.mean(difference))
        passed = bool(np.isfinite(maximum) and maximum <= float(tolerance))
        self.fast_path_validated = passed
        self.fast_path_max_abs_error = maximum
        self.fast_path_validation_rows = sample_size
        result = {
            "status": "PASS" if passed else "FAIL",
            "rows": sample_size,
            "absolute_tolerance": float(tolerance),
            "maximum_absolute_error": maximum,
            "mean_absolute_error": mean,
            "formulation": self.formulation,
            "weight_shape": list(self.affine_weight.shape),
        }
        if not passed:
            raise RuntimeError(
                "Exact affine fast-path validation failed: "
                f"max_abs_error={maximum:.3e} > tolerance={tolerance:.3e}"
            )
        return result

    def manifest(self) -> dict[str, Any]:
        manifest = super().manifest()
        manifest["fast_affine"] = {
            "script_version": SCRIPT_VERSION,
            "formulation": self.formulation,
            "weight_shape": list(self.affine_weight.shape),
            "validated": self.fast_path_validated,
            "validation_rows": self.fast_path_validation_rows,
            "maximum_absolute_error": self.fast_path_max_abs_error,
        }
        return manifest


def _curve_value_array(age: np.ndarray, curve: Mapping[str, Any]) -> np.ndarray:
    age_values = np.asarray(age, dtype=np.float64)
    delay = int(curve.get("delay_months", 0) or 0)
    rise = max(float(curve.get("rise_months", 1) or 1), 1e-6)
    plateau = curve.get("plateau_months")
    decay = curve.get("decay_months")
    effective = age_values - delay + 1.0
    growth = np.where(age_values < delay, 0.0, 1.0 - np.exp(-effective / rise))
    if plateau is not None and decay is not None:
        after = age_values > int(plateau)
        growth = np.where(
            after,
            growth * np.exp(-(age_values - int(plateau)) / max(float(decay), 1e-6)),
            growth,
        )
    return np.clip(growth, 0.0, 1.0)


def _nearest_cholesky(covariance: np.ndarray) -> np.ndarray:
    matrix = np.asarray(covariance, dtype=np.float64)
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    clipped = np.clip(eigenvalues, 1e-12, None)
    positive = (eigenvectors * clipped) @ eigenvectors.T
    positive = 0.5 * (positive + positive.T)
    jitter = 1e-12
    for _ in range(8):
        try:
            return np.linalg.cholesky(positive + np.eye(positive.shape[0]) * jitter)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("Could not factorise residual covariance")


@dataclasses.dataclass
class BatchEvaluation:
    scores: np.ndarray
    mean_returns: np.ndarray
    std_returns: np.ndarray
    q10_returns: np.ndarray
    valid_particle_fraction: np.ndarray
    simulated_transitions: int


class VectorizedCategoricalCEMPlanner:
    """Batched risk-sensitive categorical CEM with warm starts and early stopping."""

    def __init__(
        self,
        contract: ActionContract,
        planning_horizon_months: int = 18,
        decision_interval_months: int = 6,
        candidates: int = 128,
        elites: int = 16,
        iterations: int = 3,
        particles: int = 9,
        risk_aversion: float = 0.35,
        smoothing: float = 0.25,
        seed: int = 20260803,
        min_iterations: int = 2,
        early_stop_tolerance: float = 1e-4,
        early_stop_probability: float = 0.95,
        early_stop_patience: int = 1,
        warm_start: bool = True,
        use_q10_term: bool = True,
    ) -> None:
        if candidates <= elites:
            raise ValueError("CEM candidates must exceed elites")
        if min_iterations < 1 or min_iterations > iterations:
            raise ValueError("min_iterations must be in [1, iterations]")
        self.contract = contract
        self.choices = contract.enabled_choices(include_scenario_only=False)
        self.planning_horizon_months = int(planning_horizon_months)
        self.decision_interval_months = int(decision_interval_months)
        self.decision_steps = int(math.ceil(planning_horizon_months / decision_interval_months))
        self.candidates = int(candidates)
        self.elites = int(elites)
        self.iterations = int(iterations)
        self.particles = int(particles)
        self.risk_aversion = float(risk_aversion)
        self.smoothing = float(smoothing)
        self.rng = np.random.default_rng(seed)
        self.min_iterations = int(min_iterations)
        self.early_stop_tolerance = float(early_stop_tolerance)
        self.early_stop_probability = float(early_stop_probability)
        self.early_stop_patience = int(early_stop_patience)
        self.warm_start = bool(warm_start)
        self.use_q10_term = bool(use_q10_term)
        self._warm_probabilities: np.ndarray | None = None
        self.total_simulated_transitions = 0
        self.total_sampled_sequences = 0
        self.total_unique_sequences = 0

    def _initial_probabilities(self) -> np.ndarray:
        n_actions = len(self.choices)
        if self.warm_start and self._warm_probabilities is not None:
            probabilities = self._warm_probabilities.copy()
            probabilities[:-1] = probabilities[1:]
            probabilities[-1] = 1.0 / n_actions
            probabilities = np.clip(probabilities, 1e-4, 1.0)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            return probabilities
        return np.full((self.decision_steps, n_actions), 1.0 / n_actions, dtype=np.float64)

    @staticmethod
    def _health_batch(
        dynamic: np.ndarray,
        latent: np.ndarray,
        simulator: PeatlandSimulator,
    ) -> np.ndarray:
        weights = simulator.contract.reward["state_change_weights"]
        total = np.zeros(dynamic.shape[:-1], dtype=np.float64)
        for target in ("ndvi", "ndwi"):
            index = simulator.state_names.index(target)
            low, high = simulator.state_bounds[target]
            normalised = np.clip((dynamic[..., index] - low) / max(high - low, 1e-9), 0.0, 1.0)
            total += float(weights.get(target, 0.0)) * normalised
        for latent_index, name in enumerate(simulator.contract.latent_names):
            total += float(weights.get(name, 0.0)) * latent[..., latent_index]
        return total

    @staticmethod
    def _scenario_arrays(
        contract: ActionContract,
        scenario_names: Sequence[str],
        particles: int,
    ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        if not scenario_names:
            raise ValueError("At least one planner scenario is required")
        assigned = [str(scenario_names[index % len(scenario_names)]) for index in range(particles)]
        configs = [contract.scenario(name) for name in assigned]
        effect = np.asarray([config["effect_multiplier"] for config in configs], dtype=np.float64)
        efficacy_sd = np.asarray([config["intervention_efficacy_sd"] for config in configs], dtype=np.float64)
        noise = np.asarray([config["process_noise_multiplier"] for config in configs], dtype=np.float64)
        return assigned, effect, efficacy_sd, noise

    def _feature_batch(
        self,
        model: FastFrozenLinearModelAdapter,
        dynamic: np.ndarray,
        static: Mapping[str, float],
        forcing: Mapping[str, float],
    ) -> np.ndarray:
        n_candidates, particles, _ = dynamic.shape
        features = np.empty((n_candidates, particles, len(model.feature_names)), dtype=np.float64)
        state_lookup = {name: index for index, name in enumerate(model.target_names)}
        for feature_index, feature in enumerate(model.feature_names):
            base = feature[:-2] if feature.endswith("_t") else feature
            if base in state_lookup:
                features[..., feature_index] = dynamic[..., state_lookup[base]]
            elif base in forcing:
                features[..., feature_index] = float(forcing[base])
            elif feature in static:
                features[..., feature_index] = float(static[feature])
            elif base in static:
                features[..., feature_index] = float(static[base])
            else:
                features[..., feature_index] = model.imputer_statistics[feature_index]
        return features

    def _validate_choice_mask(
        self,
        action_id: int,
        dose: float,
        latent: np.ndarray,
        static: Mapping[str, float],
        budget: np.ndarray,
        last_action_month: np.ndarray,
        absolute_month: int,
    ) -> tuple[np.ndarray, float]:
        shape = budget.shape
        if action_id == 0 or dose <= 0.0:
            return np.ones(shape, dtype=bool), 0.0
        spec = self.contract.action(action_id)
        if not bool(spec.get("enabled", False)):
            return np.zeros(shape, dtype=bool), 0.0
        cost = float(spec.get("base_cost", 0.0)) * float(dose)
        valid = budget + 1e-12 >= cost
        cooldown = int(spec.get("cooldown_months", 0) or 0)
        previous = last_action_month[..., action_id]
        valid &= (previous < -1_000_000) | ((absolute_month - previous) >= cooldown)

        latent_index = {name: index for index, name in enumerate(self.contract.latent_names)}
        p = spec.get("preconditions", {}) or {}
        if "max_hydrological_recovery" in p:
            valid &= latent[..., latent_index["hydrological_recovery"]] <= float(p["max_hydrological_recovery"])
        if p.get("minimum_drainage_fraction_or_low_recovery"):
            if float(static["drainage_fraction"]) < 0.003:
                valid &= latent[..., latent_index["hydrological_recovery"]] < 0.65
        if "max_surface_stability" in p:
            valid &= latent[..., latent_index["surface_stability"]] <= float(p["max_surface_stability"])
        if p.get("minimum_bare_peat_fraction_or_low_stability"):
            if float(static["bare_peat_fraction"]) < 0.0005:
                valid &= latent[..., latent_index["surface_stability"]] < 0.65
        for key, latent_name in [
            ("minimum_surface_stability", "surface_stability"),
            ("minimum_hydrological_recovery", "hydrological_recovery"),
            ("minimum_vegetation_establishment", "vegetation_establishment"),
            ("minimum_vegetation_dominance", "vegetation_dominance"),
        ]:
            if key in p:
                valid &= latent[..., latent_index[latent_name]] >= float(p[key])
        if "max_sphagnum_establishment" in p:
            valid &= latent[..., latent_index["sphagnum_establishment"]] <= float(p["max_sphagnum_establishment"])
        return valid, cost

    def _evaluate_sequences(
        self,
        simulator: PeatlandSimulator,
        initial_state: SimState,
        sequences: np.ndarray,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str],
        noise_standard_normal: np.ndarray,
        efficacy_standard_normal: np.ndarray,
    ) -> BatchEvaluation:
        model = simulator.model
        if not isinstance(model, FastFrozenLinearModelAdapter):
            raise TypeError("Vectorized planner requires FastFrozenLinearModelAdapter")

        sequence_array = np.asarray(sequences, dtype=np.int64)
        if sequence_array.ndim != 2 or sequence_array.shape[1] != self.decision_steps:
            raise ValueError(
                f"sequences must have shape (n, {self.decision_steps}); got {sequence_array.shape}"
            )
        n_candidates = sequence_array.shape[0]
        particles = self.particles
        n_state = len(simulator.state_names)
        n_latent = len(self.contract.latent_names)
        max_action_id = max(self.contract.catalogue) + 1

        _, effect_multiplier, efficacy_sd, noise_multiplier = self._scenario_arrays(
            self.contract, scenarios, particles
        )

        dynamic0 = np.asarray([initial_state.dynamic[name] for name in simulator.state_names], dtype=np.float64)
        latent0 = np.asarray([initial_state.latent[name] for name in self.contract.latent_names], dtype=np.float64)
        dynamic = np.broadcast_to(dynamic0, (n_candidates, particles, n_state)).copy()
        latent = np.broadcast_to(latent0, (n_candidates, particles, n_latent)).copy()
        budget = np.full((n_candidates, particles), float(initial_state.budget_remaining), dtype=np.float64)
        last_action = np.full((n_candidates, particles, max_action_id), -10_000_000, dtype=np.int64)
        for action_id, month in initial_state.last_action_month.items():
            if 0 <= int(action_id) < max_action_id:
                last_action[..., int(action_id)] = int(month)

        inherited = len(initial_state.interventions)
        slots = inherited + self.decision_steps
        intervention_id = np.full((n_candidates, particles, slots), -1, dtype=np.int16)
        intervention_dose = np.zeros((n_candidates, particles, slots), dtype=np.float64)
        intervention_efficacy = np.zeros((n_candidates, particles, slots), dtype=np.float64)
        intervention_start = np.full((n_candidates, particles, slots), -10_000_000, dtype=np.int64)
        for slot, intervention in enumerate(initial_state.interventions):
            intervention_id[..., slot] = int(intervention.action_id)
            intervention_dose[..., slot] = float(intervention.dose)
            intervention_efficacy[..., slot] = float(intervention.efficacy)
            intervention_start[..., slot] = int(intervention.start_month_index)

        cholesky = _nearest_cholesky(simulator.residual_covariance)
        base_noise = np.einsum("phs,ts->pht", noise_standard_normal, cholesky)
        base_noise *= noise_multiplier[:, None, None]

        reward_config = self.contract.reward
        discount = float(reward_config["discount"])
        cumulative = np.zeros((n_candidates, particles), dtype=np.float64)
        valid_decisions = np.zeros((n_candidates, particles), dtype=np.int32)
        simulated_transitions = 0

        dynamic_low = np.asarray([simulator.state_bounds[name][0] for name in simulator.state_names])
        dynamic_high = np.asarray([simulator.state_bounds[name][1] for name in simulator.state_names])
        latent_index = {name: index for index, name in enumerate(self.contract.latent_names)}
        state_std = np.asarray([simulator.state_std[name] for name in simulator.state_names], dtype=np.float64)

        for month_cursor in range(self.planning_horizon_months):
            before_health = self._health_batch(dynamic, latent, simulator)
            action_cost = np.zeros((n_candidates, particles), dtype=np.float64)
            invalid = np.zeros((n_candidates, particles), dtype=bool)

            if month_cursor % self.decision_interval_months == 0:
                decision_index = month_cursor // self.decision_interval_months
                if decision_index < self.decision_steps:
                    selected = sequence_array[:, decision_index]
                    absolute_month = int(initial_state.month_index + month_cursor)
                    for choice_index, choice in enumerate(self.choices):
                        candidate_mask = selected == choice_index
                        if not np.any(candidate_mask):
                            continue
                        candidate_particle_mask = np.broadcast_to(
                            candidate_mask[:, None], (n_candidates, particles)
                        )
                        valid, cost = self._validate_choice_mask(
                            choice.action_id,
                            choice.dose,
                            latent,
                            initial_state.static,
                            budget,
                            last_action,
                            absolute_month,
                        )
                        selected_valid = candidate_particle_mask & valid
                        selected_invalid = candidate_particle_mask & ~valid
                        invalid |= selected_invalid
                        if choice.action_id != 0 and choice.dose > 0.0:
                            action_cost[selected_valid] = cost
                            budget[selected_valid] -= cost
                            last_action[..., choice.action_id][selected_valid] = absolute_month
                            slot = inherited + decision_index
                            efficacy = np.clip(
                                1.0 + efficacy_standard_normal[:, decision_index] * efficacy_sd,
                                0.0,
                                2.0,
                            )
                            efficacy_matrix = np.broadcast_to(
                                efficacy[None, :], (n_candidates, particles)
                            )
                            intervention_id[..., slot][selected_valid] = int(choice.action_id)
                            intervention_dose[..., slot][selected_valid] = float(choice.dose)
                            intervention_efficacy[..., slot][selected_valid] = efficacy_matrix[selected_valid]
                            intervention_start[..., slot][selected_valid] = absolute_month
                            valid_decisions[selected_valid] += 1
                        else:
                            valid_decisions[selected_valid] += 1

            forcing = forcing_sequence[min(month_cursor, len(forcing_sequence) - 1)]
            feature_values = self._feature_batch(model, dynamic, initial_state.static, forcing)
            flat_features = feature_values.reshape(-1, feature_values.shape[-1])
            flat_state = dynamic.reshape(-1, dynamic.shape[-1])
            base_prediction = model.predict_numpy(flat_features, flat_state).reshape(dynamic.shape)

            dynamic_increment = np.zeros_like(dynamic)
            latent_increment = np.zeros_like(latent)
            absolute_month = int(initial_state.month_index + month_cursor)
            for slot in range(slots):
                slot_ids = intervention_id[..., slot]
                active_any = slot_ids >= 0
                if not np.any(active_any):
                    continue
                ages = absolute_month - intervention_start[..., slot]
                for action_id in self.contract.catalogue:
                    if action_id == 0:
                        continue
                    mask = slot_ids == int(action_id)
                    if not np.any(mask):
                        continue
                    spec = self.contract.action(int(action_id))
                    curve = spec.get("effect_curve", {}) or {}
                    current = _curve_value_array(ages, curve)
                    previous = _curve_value_array(ages - 1, curve)
                    delta_curve = np.maximum(0.0, current - previous)
                    scale = (
                        intervention_dose[..., slot]
                        * intervention_efficacy[..., slot]
                        * effect_multiplier[None, :]
                        * delta_curve
                    )
                    scale = np.where(mask, scale, 0.0)
                    for target, peak_sd in (spec.get("peak_effect_sd") or {}).items():
                        if target in simulator.state_names:
                            target_index = simulator.state_names.index(target)
                            dynamic_increment[..., target_index] += (
                                float(peak_sd) * state_std[target_index] * scale
                            )
                    for latent_name, peak_change in (spec.get("latent_peak_changes") or {}).items():
                        if latent_name in latent_index:
                            latent_increment[..., latent_index[latent_name]] += float(peak_change) * scale

            raw_dynamic = (
                base_prediction
                + dynamic_increment
                + base_noise[:, month_cursor, :][None, :, :]
            )
            dynamic = np.clip(raw_dynamic, dynamic_low, dynamic_high)
            clip_count = np.sum(np.abs(dynamic - raw_dynamic) > 1e-15, axis=-1)

            latent = np.clip(latent + latent_increment, 0.0, 1.0)
            latent[..., latent_index["vegetation_dominance"]] = np.clip(
                latent[..., latent_index["vegetation_dominance"]] + 0.002,
                0.0,
                1.0,
            )
            for name in [
                "hydrological_recovery",
                "surface_stability",
                "vegetation_establishment",
                "sphagnum_establishment",
                "vascular_diversity",
            ]:
                if name in latent_index:
                    latent[..., latent_index[name]] = np.clip(
                        latent[..., latent_index[name]] * 0.9995,
                        0.0,
                        1.0,
                    )

            after_health = self._health_batch(dynamic, latent, simulator)
            reward = after_health - before_health
            reward -= float(reward_config["action_cost_weight"]) * action_cost
            reward -= float(reward_config["invalid_action_penalty"]) * invalid.astype(np.float64)
            reward -= float(reward_config["state_clipping_penalty"]) * clip_count
            cumulative += (discount**month_cursor) * reward
            simulated_transitions += n_candidates * particles

        terminal = self._health_batch(dynamic, latent, simulator)
        cumulative += (
            discount**self.planning_horizon_months
        ) * float(reward_config["terminal_health_weight"]) * terminal

        mean = np.mean(cumulative, axis=1)
        std = np.std(cumulative, axis=1, ddof=1) if particles > 1 else np.zeros(n_candidates)
        q10 = np.quantile(cumulative, 0.10, axis=1)
        scores = mean - self.risk_aversion * std
        if self.use_q10_term:
            scores = scores + 0.10 * q10
        return BatchEvaluation(
            scores=scores,
            mean_returns=mean,
            std_returns=std,
            q10_returns=q10,
            valid_particle_fraction=np.mean(valid_decisions > 0, axis=1),
            simulated_transitions=simulated_transitions,
        )

    def plan(
        self,
        simulator: PeatlandSimulator,
        state: SimState,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str] = ("low", "central", "high"),
    ) -> tuple[ActionChoice, dict[str, Any]]:
        n_actions = len(self.choices)
        probabilities = self._initial_probabilities()
        best_sequence: np.ndarray | None = None
        best_score = -np.inf
        best_diagnostics: dict[str, float] = {}
        iteration_rows: list[dict[str, Any]] = []
        previous_iteration_best: float | None = None
        stable_iterations = 0

        # Common random numbers are regenerated once per CEM iteration and reused
        # for every candidate in that iteration.
        for iteration in range(self.iterations):
            sequences = np.column_stack(
                [
                    self.rng.choice(n_actions, size=self.candidates, p=probabilities[step])
                    for step in range(self.decision_steps)
                ]
            )
            unique_sequences, inverse = np.unique(sequences, axis=0, return_inverse=True)
            noise_standard_normal = self.rng.standard_normal(
                (self.particles, self.planning_horizon_months, len(simulator.state_names))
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

            local_best_index = int(np.argmax(scores))
            local_best_score = float(scores[local_best_index])
            unique_index = int(inverse[local_best_index])
            if local_best_score > best_score:
                best_score = local_best_score
                best_sequence = sequences[local_best_index].copy()
                best_diagnostics = {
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
                counts = np.bincount(elites[:, step], minlength=n_actions).astype(np.float64)
                updated[step] = counts / counts.sum()
            probabilities = self.smoothing * probabilities + (1.0 - self.smoothing) * updated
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
                    "unique_fraction": float(len(unique_sequences) / max(len(sequences), 1)),
                    "best_score_improvement": float(improvement),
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

        if best_sequence is None:
            raise RuntimeError("CEM failed to produce a candidate sequence")
        self._warm_probabilities = probabilities.copy()
        first = self.choices[int(best_sequence[0])]
        return first, {
            "chosen_action": dataclasses.asdict(first),
            "best_score": best_score,
            "best_return_diagnostics": best_diagnostics,
            "best_sequence": [
                dataclasses.asdict(self.choices[int(index)]) for index in best_sequence
            ],
            "iterations": iteration_rows,
            "iterations_used": len(iteration_rows),
            "choice_catalogue": [dataclasses.asdict(choice) for choice in self.choices],
            "warm_start_enabled": self.warm_start,
            "common_random_numbers": True,
            "deduplication_enabled": True,
            "use_q10_term": self.use_q10_term,
            "total_simulated_transitions": self.total_simulated_transitions,
            "total_sampled_sequences": self.total_sampled_sequences,
            "total_unique_sequences": self.total_unique_sequences,
        }
