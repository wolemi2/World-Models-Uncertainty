#!/usr/bin/env python3
"""Dynamic bare-peat mechanism for the PeatSim Stage 5B-v2.1 experiment.

This module is deliberately additive. It imports the passed Stage 5A/5B stack
and introduces one simulator-only state, ``simulated_bare_peat_fraction``.
The frozen observational model continues to receive the original static
``bare_peat_fraction`` feature because it was trained on baseline mapping, not
on an observed monthly bare-peat target.

The new state:
* is initialised from baseline ``bare_peat_fraction``;
* is reduced by action 2 through a bounded delayed saturating mechanism;
* can re-expose slowly in structurally vulnerable states;
* gates repeat stabilisation and Sphagnum suitability;
* is reported but is not added to the reward; and
* is implemented in matched scalar and vectorised planner paths.

All numerical values are engineering-prior sensitivity parameters, not causal
restoration-effect estimates.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from peat_sim_fast_cem_v3 import (
    BatchEvaluation,
    FastFrozenLinearModelAdapter,
    _curve_value_array,
    _nearest_cholesky,
)
from peat_sim_intervention_simulator_v2 import (
    ActionChoice,
    ActionContract,
    Intervention,
    SimState,
    StepResult,
    make_initial_state,
)
from peat_sim_stage5a_core_v1 import ControlledPeatlandSimulator
from peat_sim_stage5a1_exhaustive_core_v1 import ExhaustiveSequenceEvaluator

SCRIPT_VERSION = "2026-08-08-peat-sim-stage5b-dynamic-bare-peat-core-v2.1-checkpointbridge"
BARE_PEAT_KEY = "simulated_bare_peat_fraction"


@dataclasses.dataclass(frozen=True)
class BarePeatProfile:
    name: str
    stabilisation_action_id: int
    stabilisation_delay_months: int
    stabilisation_rise_months: float
    stabilisation_max_fraction_of_exposure_at_action_removed: float
    monthly_reexposure_rate: float
    maximum_monthly_reexposure: float
    reexposure_surface_stability_weight: float
    reexposure_vegetation_establishment_weight: float
    reexposure_hydrological_recovery_weight: float
    slope_reference_degrees: float
    maximum_slope_multiplier: float
    drainage_reference_fraction: float
    maximum_drainage_multiplier: float
    minimum_material_bare_peat_fraction: float
    sphagnum_action_id: int
    sphagnum_max_dynamic_bare_peat_fraction: float

    @classmethod
    def from_mapping(cls, name: str, value: Mapping[str, Any]) -> "BarePeatProfile":
        profile = cls(name=str(name), **{key: value[key] for key in value})
        profile.validate()
        return profile

    def validate(self) -> None:
        if self.stabilisation_action_id != 2:
            raise ValueError("Stage 5B-v2.1 must isolate the existing action 2 mechanism")
        if self.sphagnum_action_id != 3:
            raise ValueError("Stage 5B-v2.1 expects the existing action 3 Sphagnum gate")
        if self.stabilisation_delay_months < 0 or self.stabilisation_rise_months <= 0:
            raise ValueError("Invalid stabilisation response timing")
        if not 0.0 <= self.stabilisation_max_fraction_of_exposure_at_action_removed <= 1.0:
            raise ValueError("Maximum stabilisation removal must lie in [0,1]")
        if self.monthly_reexposure_rate < 0 or self.maximum_monthly_reexposure < 0:
            raise ValueError("Re-exposure parameters must be non-negative")
        weights = (
            self.reexposure_surface_stability_weight,
            self.reexposure_vegetation_establishment_weight,
            self.reexposure_hydrological_recovery_weight,
        )
        if any(value < 0 for value in weights) or not math.isclose(sum(weights), 1.0, abs_tol=1e-12):
            raise ValueError("Re-exposure vulnerability weights must be non-negative and sum to one")
        if self.slope_reference_degrees <= 0 or self.drainage_reference_fraction <= 0:
            raise ValueError("Terrain reference scales must be positive")
        if not 0.0 <= self.minimum_material_bare_peat_fraction <= 1.0:
            raise ValueError("Material bare-peat threshold must lie in [0,1]")
        if not 0.0 <= self.sphagnum_max_dynamic_bare_peat_fraction <= 1.0:
            raise ValueError("Sphagnum bare-peat threshold must lie in [0,1]")

    def manifest(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_profiles(path: Path) -> tuple[dict[str, BarePeatProfile], dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    profiles = {
        str(name): BarePeatProfile.from_mapping(str(name), value)
        for name, value in raw["profiles"].items()
    }
    if raw.get("primary_profile") not in profiles:
        raise ValueError("Mechanism config primary_profile is absent from profiles")
    return profiles, raw


def initialise_dynamic_bare_peat(state: SimState) -> SimState:
    state = state.clone()
    baseline = float(np.clip(float(state.static["bare_peat_fraction"]), 0.0, 1.0))
    state.latent[BARE_PEAT_KEY] = baseline
    return state


def make_dynamic_initial_state(row: Mapping[str, Any], budget: float = 1.0) -> SimState:
    return initialise_dynamic_bare_peat(make_initial_state(row, budget=budget))


def dynamic_bare_peat(state: SimState) -> float:
    if BARE_PEAT_KEY not in state.latent:
        raise KeyError(f"State lacks required {BARE_PEAT_KEY!r}")
    return float(state.latent[BARE_PEAT_KEY])


def _progress(age_months: int | np.ndarray, delay: int, rise: float) -> float | np.ndarray:
    age = np.asarray(age_months, dtype=np.float64)
    effective = np.maximum(age - float(delay) + 1.0, 0.0)
    result = np.where(age < delay, 0.0, 1.0 - np.exp(-effective / float(rise)))
    result = np.clip(result, 0.0, 1.0)
    if np.ndim(age_months) == 0:
        return float(result)
    return result


def _profile_delta_scalar(
    profile: BarePeatProfile,
    state_before: SimState,
    state_after: SimState,
    absolute_month: int,
) -> tuple[float, float, float]:
    """Return action reduction, re-exposure and next bare-peat fraction."""
    before = dynamic_bare_peat(state_before)
    scenario_multiplier = float(getattr(state_after, "_scenario_effect_multiplier", 1.0))

    # v2.1 correction: each stabilisation intervention is allowed to remove a
    # bounded fraction of the exposed bare peat that existed when that action
    # began.  This lets newly re-exposed peat be treated even when mapped b0=0,
    # while preserving a finite treatment capacity for each intervention.
    requested_reduction = 0.0
    for intervention in state_after.interventions:
        if int(intervention.action_id) != int(profile.stabilisation_action_id):
            continue
        if not hasattr(intervention, "bare_peat_at_action_start"):
            raise RuntimeError(
                "Stabilisation intervention lacks bare_peat_at_action_start; "
                "refuse silent fallback to static baseline in Stage 5B-v2.1"
            )
        reference_exposure = float(
            np.clip(getattr(intervention, "bare_peat_at_action_start"), 0.0, 1.0)
        )
        age = int(absolute_month - int(intervention.start_month_index))
        current = float(_progress(age, profile.stabilisation_delay_months, profile.stabilisation_rise_months))
        previous = float(_progress(age - 1, profile.stabilisation_delay_months, profile.stabilisation_rise_months))
        requested_reduction += (
            reference_exposure
            * float(profile.stabilisation_max_fraction_of_exposure_at_action_removed)
            * float(intervention.dose)
            * float(intervention.efficacy)
            * scenario_multiplier
            * max(0.0, current - previous)
        )
    action_reduction = min(before, max(0.0, requested_reduction))

    latent = state_after.latent
    vulnerability = (
        profile.reexposure_surface_stability_weight
        * (1.0 - float(np.clip(latent["surface_stability"], 0.0, 1.0)))
        + profile.reexposure_vegetation_establishment_weight
        * (1.0 - float(np.clip(latent["vegetation_establishment"], 0.0, 1.0)))
        + profile.reexposure_hydrological_recovery_weight
        * (1.0 - float(np.clip(latent["hydrological_recovery"], 0.0, 1.0)))
    )
    slope_multiplier = 1.0 + profile.maximum_slope_multiplier * min(
        1.0, max(0.0, float(state_after.static["slope_deg"])) / profile.slope_reference_degrees
    )
    drainage_multiplier = 1.0 + profile.maximum_drainage_multiplier * min(
        1.0,
        max(0.0, float(state_after.static["drainage_fraction"]))
        / profile.drainage_reference_fraction,
    )
    post_reduction = max(0.0, before - action_reduction)
    reexposure = min(
        float(profile.maximum_monthly_reexposure),
        max(0.0, 1.0 - post_reduction)
        * float(profile.monthly_reexposure_rate)
        * float(np.clip(vulnerability, 0.0, 1.0))
        * slope_multiplier
        * drainage_multiplier,
    )
    after = float(np.clip(post_reduction + reexposure, 0.0, 1.0))
    return float(action_reduction), float(reexposure), after


class DynamicBarePeatControlledSimulator(ControlledPeatlandSimulator):
    """Controlled scalar simulator with explicit dynamic bare peat."""

    def __init__(self, *args: Any, bare_peat_profile: BarePeatProfile, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.bare_peat_profile = bare_peat_profile

    def clone(self, seed: int | None = None, scenario: str | None = None) -> "DynamicBarePeatControlledSimulator":
        return DynamicBarePeatControlledSimulator(
            model=self.model,
            contract=self.contract,
            state_std=self.state_std,
            state_bounds=self.state_bounds,
            residual_covariance=self.residual_covariance,
            scenario=scenario or self.scenario_name,
            seed=int(seed if seed is not None else self.rng.integers(0, 2**31 - 1)),
            bare_peat_profile=self.bare_peat_profile,
        )

    def _validate_action(self, state: SimState, choice: ActionChoice) -> tuple[bool, str | None, float]:
        if choice.action_id == 0 or choice.dose <= 0:
            return True, None, 0.0
        spec = self.contract.action(choice.action_id)
        if not bool(spec.get("enabled", False)):
            return False, "action_disabled_in_first_mbrl_contract", 0.0
        cost = float(spec.get("base_cost", 0.0)) * float(choice.dose)
        if state.budget_remaining + 1e-12 < cost:
            return False, "insufficient_budget", 0.0
        cooldown = int(spec.get("cooldown_months", 0) or 0)
        previous = state.last_action_month.get(choice.action_id)
        if previous is not None and state.month_index - previous < cooldown:
            return False, "action_cooldown_active", 0.0

        p = spec.get("preconditions", {}) or {}
        latent = state.latent
        static = state.static
        bare = dynamic_bare_peat(state)
        if "max_hydrological_recovery" in p and latent["hydrological_recovery"] > float(p["max_hydrological_recovery"]):
            return False, "hydrology_already_recovered", 0.0
        if p.get("minimum_drainage_fraction_or_low_recovery"):
            if static["drainage_fraction"] < 0.003 and latent["hydrological_recovery"] >= 0.65:
                return False, "no_material_drainage_problem", 0.0
        if "max_surface_stability" in p and latent["surface_stability"] > float(p["max_surface_stability"]):
            return False, "surface_already_stable", 0.0
        if p.get("minimum_bare_peat_fraction_or_low_stability"):
            if bare < self.bare_peat_profile.minimum_material_bare_peat_fraction and latent["surface_stability"] >= 0.65:
                return False, "no_material_dynamic_bare_or_unstable_surface", 0.0
        for key, latent_name in [
            ("minimum_surface_stability", "surface_stability"),
            ("minimum_hydrological_recovery", "hydrological_recovery"),
            ("minimum_vegetation_establishment", "vegetation_establishment"),
            ("minimum_vegetation_dominance", "vegetation_dominance"),
        ]:
            if key in p and latent[latent_name] < float(p[key]):
                return False, f"precondition_failed_{latent_name}", 0.0
        if "max_sphagnum_establishment" in p and latent["sphagnum_establishment"] > float(p["max_sphagnum_establishment"]):
            return False, "sphagnum_already_established", 0.0
        if int(choice.action_id) == int(self.bare_peat_profile.sphagnum_action_id):
            if bare > self.bare_peat_profile.sphagnum_max_dynamic_bare_peat_fraction:
                return False, "dynamic_bare_peat_above_sphagnum_threshold", 0.0
        return True, None, cost

    def step_controlled(
        self,
        state: SimState,
        choice: ActionChoice,
        forcing: Mapping[str, float],
        process_standard_normal: np.ndarray,
        efficacy_standard_normal: float,
    ) -> tuple[StepResult, dict[str, float | str | None]]:
        if BARE_PEAT_KEY not in state.latent:
            state = initialise_dynamic_bare_peat(state)
        before_bare = dynamic_bare_peat(state)
        absolute_month = int(state.month_index)
        intervention_count_before = len(state.interventions)
        result, components = super().step_controlled(
            state,
            choice,
            forcing,
            process_standard_normal,
            efficacy_standard_normal,
        )
        # Attach the action-start exposure to any newly accepted stabilisation
        # intervention. SimState/Intervention are deepcopy-cloned, so this
        # provenance travels with the intervention through future replans.
        for intervention in result.state.interventions[intervention_count_before:]:
            if int(intervention.action_id) == int(self.bare_peat_profile.stabilisation_action_id):
                setattr(intervention, "bare_peat_at_action_start", float(before_bare))
        # The transition helper reads the outer scenario multiplier from a
        # temporary attribute to keep the state dataclass unchanged.
        setattr(result.state, "_scenario_effect_multiplier", float(self.scenario["effect_multiplier"]))
        reduction, reexposure, after_bare = _profile_delta_scalar(
            self.bare_peat_profile,
            state,
            result.state,
            absolute_month,
        )
        if hasattr(result.state, "_scenario_effect_multiplier"):
            delattr(result.state, "_scenario_effect_multiplier")
        result.state.latent[BARE_PEAT_KEY] = after_bare
        components = dict(components)
        components.update(
            {
                "bare_peat_before": before_bare,
                "bare_peat_action_reduction": reduction,
                "bare_peat_reexposure": reexposure,
                "bare_peat_after": after_bare,
            }
        )
        return result, components


class DynamicBarePeatExhaustiveEvaluator(ExhaustiveSequenceEvaluator):
    """Exact exhaustive planner with vectorised dynamic bare-peat state."""

    def _validate_choice_mask_dynamic(
        self,
        action_id: int,
        dose: float,
        latent: np.ndarray,
        bare: np.ndarray,
        static: Mapping[str, float],
        budget: np.ndarray,
        last_action_month: np.ndarray,
        absolute_month: int,
        profile: BarePeatProfile,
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
        if p.get("minimum_drainage_fraction_or_low_recovery") and float(static["drainage_fraction"]) < 0.003:
            valid &= latent[..., latent_index["hydrological_recovery"]] < 0.65
        if "max_surface_stability" in p:
            valid &= latent[..., latent_index["surface_stability"]] <= float(p["max_surface_stability"])
        if p.get("minimum_bare_peat_fraction_or_low_stability"):
            material = bare >= float(profile.minimum_material_bare_peat_fraction)
            unstable = latent[..., latent_index["surface_stability"]] < 0.65
            valid &= material | unstable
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
        if int(action_id) == int(profile.sphagnum_action_id):
            valid &= bare <= float(profile.sphagnum_max_dynamic_bare_peat_fraction)
        return valid, cost

    def _evaluate_sequences(
        self,
        simulator: DynamicBarePeatControlledSimulator,
        initial_state: SimState,
        sequences: np.ndarray,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str],
        noise_standard_normal: np.ndarray,
        efficacy_standard_normal: np.ndarray,
    ) -> BatchEvaluation:
        evaluation, _ = self._simulate_sequences(
            simulator,
            initial_state,
            sequences,
            forcing_sequence,
            scenarios,
            noise_standard_normal,
            efficacy_standard_normal,
            capture_trace=False,
        )
        return evaluation

    def _simulate_sequences(
        self,
        simulator: DynamicBarePeatControlledSimulator,
        initial_state: SimState,
        sequences: np.ndarray,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str],
        noise_standard_normal: np.ndarray,
        efficacy_standard_normal: np.ndarray,
        capture_trace: bool,
    ) -> tuple[BatchEvaluation, list[dict[str, Any]]]:
        model = simulator.model
        if not isinstance(model, FastFrozenLinearModelAdapter):
            raise TypeError("Vectorized planner requires FastFrozenLinearModelAdapter")
        if not isinstance(simulator, DynamicBarePeatControlledSimulator):
            raise TypeError("Dynamic bare-peat evaluator requires DynamicBarePeatControlledSimulator")
        profile = simulator.bare_peat_profile
        if BARE_PEAT_KEY not in initial_state.latent:
            initial_state = initialise_dynamic_bare_peat(initial_state)

        sequence_array = np.asarray(sequences, dtype=np.int64)
        if sequence_array.ndim != 2 or sequence_array.shape[1] != self.decision_steps:
            raise ValueError(f"sequences must have shape (n, {self.decision_steps}); got {sequence_array.shape}")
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
        bare = np.full((n_candidates, particles), dynamic_bare_peat(initial_state), dtype=np.float64)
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
        intervention_bare_reference = np.zeros((n_candidates, particles, slots), dtype=np.float64)
        for slot, intervention in enumerate(initial_state.interventions):
            intervention_id[..., slot] = int(intervention.action_id)
            intervention_dose[..., slot] = float(intervention.dose)
            intervention_efficacy[..., slot] = float(intervention.efficacy)
            intervention_start[..., slot] = int(intervention.start_month_index)
            if int(intervention.action_id) == int(profile.stabilisation_action_id):
                if not hasattr(intervention, "bare_peat_at_action_start"):
                    raise RuntimeError(
                        "Inherited stabilisation intervention lacks bare_peat_at_action_start"
                    )
                intervention_bare_reference[..., slot] = float(
                    np.clip(getattr(intervention, "bare_peat_at_action_start"), 0.0, 1.0)
                )

        process = np.asarray(noise_standard_normal, dtype=np.float64)
        efficacy_draws = np.asarray(efficacy_standard_normal, dtype=np.float64)
        expected_process = (particles, self.planning_horizon_months, n_state)
        expected_efficacy = (particles, self.decision_steps)
        if process.shape != expected_process or efficacy_draws.shape != expected_efficacy:
            raise ValueError(
                f"Unexpected common-draw shapes process={process.shape} efficacy={efficacy_draws.shape}; "
                f"expected {expected_process} and {expected_efficacy}"
            )
        cholesky = _nearest_cholesky(simulator.residual_covariance)
        base_noise = np.einsum("phs,ts->pht", process, cholesky)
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
        trace: list[dict[str, Any]] = []

        for month_cursor in range(self.planning_horizon_months):
            before_health = self._health_batch(dynamic, latent, simulator)
            bare_before = bare.copy()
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
                        candidate_particle_mask = np.broadcast_to(candidate_mask[:, None], (n_candidates, particles))
                        valid, cost = self._validate_choice_mask_dynamic(
                            choice.action_id,
                            choice.dose,
                            latent,
                            bare,
                            initial_state.static,
                            budget,
                            last_action,
                            absolute_month,
                            profile,
                        )
                        selected_valid = candidate_particle_mask & valid
                        selected_invalid = candidate_particle_mask & ~valid
                        invalid |= selected_invalid
                        if choice.action_id != 0 and choice.dose > 0.0:
                            action_cost[selected_valid] = cost
                            budget[selected_valid] -= cost
                            last_action[..., choice.action_id][selected_valid] = absolute_month
                            slot = inherited + decision_index
                            realised = np.clip(
                                1.0 + efficacy_draws[:, decision_index] * efficacy_sd,
                                0.0,
                                2.0,
                            )
                            realised_matrix = np.broadcast_to(realised[None, :], (n_candidates, particles))
                            intervention_id[..., slot][selected_valid] = int(choice.action_id)
                            intervention_dose[..., slot][selected_valid] = float(choice.dose)
                            intervention_efficacy[..., slot][selected_valid] = realised_matrix[selected_valid]
                            intervention_start[..., slot][selected_valid] = absolute_month
                            if int(choice.action_id) == int(profile.stabilisation_action_id):
                                intervention_bare_reference[..., slot][selected_valid] = bare[selected_valid]
                            valid_decisions[selected_valid] += 1
                        else:
                            valid_decisions[selected_valid] += 1

            forcing = forcing_sequence[min(month_cursor, len(forcing_sequence) - 1)]
            # Frozen model still receives initial_state.static, including baseline
            # bare_peat_fraction. Dynamic b_t is intentionally not substituted.
            feature_values = self._feature_batch(model, dynamic, initial_state.static, forcing)
            flat_features = feature_values.reshape(-1, feature_values.shape[-1])
            flat_state = dynamic.reshape(-1, dynamic.shape[-1])
            base_prediction = model.predict_numpy(flat_features, flat_state).reshape(dynamic.shape)

            dynamic_increment = np.zeros_like(dynamic)
            latent_increment = np.zeros_like(latent)
            bare_requested_reduction = np.zeros_like(bare)
            absolute_month = int(initial_state.month_index + month_cursor)
            for slot in range(slots):
                slot_ids = intervention_id[..., slot]
                if not np.any(slot_ids >= 0):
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
                            dynamic_increment[..., target_index] += float(peak_sd) * state_std[target_index] * scale
                    for latent_name, peak_change in (spec.get("latent_peak_changes") or {}).items():
                        if latent_name in latent_index:
                            latent_increment[..., latent_index[latent_name]] += float(peak_change) * scale
                    if int(action_id) == int(profile.stabilisation_action_id):
                        current_b = _progress(ages, profile.stabilisation_delay_months, profile.stabilisation_rise_months)
                        previous_b = _progress(ages - 1, profile.stabilisation_delay_months, profile.stabilisation_rise_months)
                        b_scale = (
                            intervention_bare_reference[..., slot]
                            * float(profile.stabilisation_max_fraction_of_exposure_at_action_removed)
                            * intervention_dose[..., slot]
                            * intervention_efficacy[..., slot]
                            * effect_multiplier[None, :]
                            * np.maximum(0.0, current_b - previous_b)
                        )
                        bare_requested_reduction += np.where(mask, b_scale, 0.0)

            raw_dynamic = base_prediction + dynamic_increment + base_noise[:, month_cursor, :][None, :, :]
            dynamic = np.clip(raw_dynamic, dynamic_low, dynamic_high)
            clip_count = np.sum(np.abs(dynamic - raw_dynamic) > 1e-15, axis=-1)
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
                if name in latent_index:
                    latent[..., latent_index[name]] = np.clip(
                        latent[..., latent_index[name]] * 0.9995, 0.0, 1.0
                    )

            action_reduction = np.minimum(
                bare,
                np.maximum(0.0, bare_requested_reduction),
            )
            post_reduction = np.maximum(0.0, bare - action_reduction)
            vulnerability = (
                profile.reexposure_surface_stability_weight
                * (1.0 - latent[..., latent_index["surface_stability"]])
                + profile.reexposure_vegetation_establishment_weight
                * (1.0 - latent[..., latent_index["vegetation_establishment"]])
                + profile.reexposure_hydrological_recovery_weight
                * (1.0 - latent[..., latent_index["hydrological_recovery"]])
            )
            slope_multiplier = 1.0 + profile.maximum_slope_multiplier * min(
                1.0, max(0.0, float(initial_state.static["slope_deg"])) / profile.slope_reference_degrees
            )
            drainage_multiplier = 1.0 + profile.maximum_drainage_multiplier * min(
                1.0,
                max(0.0, float(initial_state.static["drainage_fraction"]))
                / profile.drainage_reference_fraction,
            )
            reexposure = np.minimum(
                float(profile.maximum_monthly_reexposure),
                np.maximum(0.0, 1.0 - post_reduction)
                * float(profile.monthly_reexposure_rate)
                * np.clip(vulnerability, 0.0, 1.0)
                * slope_multiplier
                * drainage_multiplier,
            )
            bare = np.clip(post_reduction + reexposure, 0.0, 1.0)

            after_health = self._health_batch(dynamic, latent, simulator)
            reward = after_health - before_health
            reward -= float(reward_config["action_cost_weight"]) * action_cost
            reward -= float(reward_config["invalid_action_penalty"]) * invalid.astype(np.float64)
            reward -= float(reward_config["state_clipping_penalty"]) * clip_count
            cumulative += (discount**month_cursor) * reward
            simulated_transitions += n_candidates * particles

            if capture_trace:
                trace.append(
                    {
                        "month_cursor": int(month_cursor),
                        "dynamic": dynamic.copy(),
                        "latent": latent.copy(),
                        "bare_before": bare_before.copy(),
                        "bare_action_reduction": action_reduction.copy(),
                        "bare_reexposure": reexposure.copy(),
                        "bare_after": bare.copy(),
                        "budget": budget.copy(),
                        "reward": reward.copy(),
                        "discounted_cumulative": cumulative.copy(),
                        "invalid": invalid.copy(),
                    }
                )

        terminal = self._health_batch(dynamic, latent, simulator)
        cumulative += (discount**self.planning_horizon_months) * float(
            reward_config["terminal_health_weight"]
        ) * terminal
        mean = np.mean(cumulative, axis=1)
        std = np.std(cumulative, axis=1, ddof=1) if particles > 1 else np.zeros(n_candidates)
        q10 = np.quantile(cumulative, 0.10, axis=1)
        scores = mean - self.risk_aversion * std
        if self.use_q10_term:
            scores = scores + 0.10 * q10
        return (
            BatchEvaluation(
                scores=scores,
                mean_returns=mean,
                std_returns=std,
                q10_returns=q10,
                valid_particle_fraction=np.mean(valid_decisions > 0, axis=1),
                simulated_transitions=simulated_transitions,
            ),
            trace,
        )

    def trace_sequence(
        self,
        simulator: DynamicBarePeatControlledSimulator,
        initial_state: SimState,
        sequence: Sequence[int],
        forcing_sequence: Sequence[Mapping[str, float]],
        scenario: str,
    ) -> tuple[BatchEvaluation, list[dict[str, Any]]]:
        if self.particles != 1:
            raise ValueError("trace_sequence requires an evaluator with particles=1")
        process = np.zeros((1, self.planning_horizon_months, len(simulator.state_names)))
        efficacy = np.zeros((1, self.decision_steps))
        return self._simulate_sequences(
            simulator,
            initial_state,
            np.asarray([sequence], dtype=np.int64),
            forcing_sequence,
            [scenario],
            process,
            efficacy,
            capture_trace=True,
        )
