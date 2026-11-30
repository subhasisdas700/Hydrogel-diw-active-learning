"""Shared feature schema and inference for active learning and validation."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

COMPOSITION_COLUMNS = ["Alginate_wt%", "PVA_wt%", "Gelatin_wt%", "Glycerol_wt%"]
DERIVED_COLUMNS = ["Total_polymer_wt%", "Polymer_over_Glycerol"]
RHEOLOGY_COLUMNS = ["τy (Pa)", "τyd (Pa)", "n", "K", "G' at LVR", "G'' at LVR", "Loss Factor"]
COMPOSITION_FEATURES = COMPOSITION_COLUMNS + DERIVED_COLUMNS
FEATURE_COLUMNS = COMPOSITION_FEATURES + RHEOLOGY_COLUMNS
PREDICTED_PRESSURE = "Predicted_ΔP_used (MPa)"
HB_PRESSURE = "Estimated_ΔP_HB (MPa)"


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["Total_polymer_wt%"] = result[COMPOSITION_COLUMNS[:3]].sum(axis=1)
    result["Polymer_over_Glycerol"] = result["Total_polymer_wt%"] / result["Glycerol_wt%"]
    result["Water_wt%"] = 100.0 - result[COMPOSITION_COLUMNS].sum(axis=1)
    return result


def hb_pressure(frame: pd.DataFrame, geometry: dict) -> np.ndarray:
    """Approximate HB nozzle pressure in MPa; blank when filament height is unknown."""
    if geometry["line_height_mm"] is None:
        return np.full(len(frame), np.nan)
    radius = geometry["nozzle_radius_mm"] * 1e-3
    length = geometry["nozzle_length_mm"] * 1e-3
    area = geometry["line_width_mm"] * geometry["line_height_mm"] * 1e-6
    flow = geometry["print_speed_mm_s"] * 1e-3 * area
    gamma_app = 4.0 * flow / (np.pi * radius ** 3)
    n = frame["n"].to_numpy(dtype=float)
    gamma_wall = (3.0 * n + 1.0) / (4.0 * n) * gamma_app
    tau_wall = frame["τy (Pa)"].to_numpy() + frame["K"].to_numpy() * gamma_wall ** n
    return 2.0 * length / radius * tau_wall / 1e6


def _check_features(model, expected: list[str], name: str, require_names: bool = False) -> None:
    if getattr(model, "n_features_in_", None) != len(expected):
        raise ValueError(f"{name} has an incompatible feature count; use a current active-learning snapshot.")
    names = getattr(model, "feature_names_in_", None)
    if (names is None and require_names) or (names is not None and list(names) != expected):
        raise ValueError(f"{name} has an incompatible feature order; use a current active-learning snapshot.")


def validate_model_bundle(models: dict) -> None:
    required = {"gpr", "scaler", "rheology_models", "pressure_model", "measured", "config"}
    if not isinstance(models, dict) or not required.issubset(models):
        raise ValueError("Incomplete model bundle; use the snapshot referenced by an active-learning run.")
    _check_features(models["scaler"], FEATURE_COLUMNS, "Scaler", require_names=True)
    _check_features(models["gpr"], FEATURE_COLUMNS, "Score GP")
    rheology = models["rheology_models"]
    if not isinstance(rheology, dict) or not set(RHEOLOGY_COLUMNS).issubset(rheology):
        raise ValueError("Model bundle is missing required rheology regressors.")
    for name in RHEOLOGY_COLUMNS:
        _check_features(rheology[name], COMPOSITION_FEATURES, f"Rheology model {name!r}", require_names=True)
    if models["pressure_model"] is not None:
        _check_features(models["pressure_model"], FEATURE_COLUMNS, "Applied-pressure GP")
    measured = models["measured"]
    if not isinstance(measured, pd.DataFrame) or measured.empty or not set(FEATURE_COLUMNS).issubset(measured):
        raise ValueError("Model bundle must contain its measured training features.")
    if not np.isfinite(measured[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Model bundle contains nonfinite training features.")
    geometry_keys = {"line_height_mm", "nozzle_radius_mm", "nozzle_length_mm", "line_width_mm", "print_speed_mm_s"}
    if not isinstance(models["config"], dict) or not geometry_keys.issubset(models["config"].get("geometry", {})):
        raise ValueError("Model bundle is missing the saved printing geometry.")


def load_run_models(run: str | Path) -> tuple[dict, dict]:
    """Follow the run's committed model pointer, never legacy files or file mtimes."""
    run = Path(run).resolve()
    state_path = run / "run_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing {state_path}; start an active-learning run first or select it with --run.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError("Unsupported run_state.json schema; expected schema_version 1.")
    current = state.get("current_model")
    completed = state.get("completed_iteration")
    pending = state.get("pending_iteration")
    if not isinstance(current, str) or not current:
        raise ValueError("run_state.json must identify current_model.")
    if type(completed) is not int or completed < 0 or (pending is not None and (type(pending) is not int or pending != completed + 1)):
        raise ValueError("run_state.json contains invalid iteration numbers.")
    model_path = (run / current).resolve()
    if Path(current).is_absolute() or not model_path.is_relative_to(run) or model_path.suffix != ".joblib":
        raise ValueError("current_model must reference a .joblib snapshot inside the selected run.")
    if not model_path.is_file():
        raise FileNotFoundError(f"Current model snapshot is missing: {model_path}. Restore this snapshot or rerun training; legacy models are not used.")
    models = joblib.load(model_path)
    validate_model_bundle(models)
    return models, state


def predict_formulations(frame: pd.DataFrame, models: dict, batch_size: int = 2000) -> pd.DataFrame:
    """Recompute all predictions from composition using one saved model bundle.

    Cached predictions and supplied rheology are deliberately ignored. This is
    the composition-only forecast used to select new experimental formulations.
    """
    missing = [name for name in COMPOSITION_COLUMNS if name not in frame]
    if missing:
        raise ValueError(f"Missing composition columns: {missing}")
    composition = frame[COMPOSITION_COLUMNS].astype(float).copy().reset_index(drop=True)
    if not np.isfinite(composition.to_numpy()).all():
        raise ValueError("Candidate compositions must be finite numeric weight percentages.")
    if (composition < 0).any().any() or (composition["Glycerol_wt%"] <= 0).any():
        raise ValueError("Candidate compositions must be nonnegative, with positive glycerol.")
    if (composition.sum(axis=1) > 100.0 + 1e-9).any():
        raise ValueError("Candidate component percentages exceed 100%.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Prediction batch_size must be a positive integer.")
    result = add_derived(composition)
    if result.empty:
        for name in RHEOLOGY_COLUMNS + ["Predicted_Score", "Predicted_Std", HB_PRESSURE, PREDICTED_PRESSURE, "P_used_over_HB_ratio"]:
            result[name] = pd.Series(dtype=float)
        return result
    for name in RHEOLOGY_COLUMNS:
        result[name] = models["rheology_models"][name].predict(result[COMPOSITION_FEATURES])
    if not np.isfinite(result[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Rheology predictions contain nonfinite features; check the saved regressors.")
    scaled = models["scaler"].transform(result[FEATURE_COLUMNS])
    means, deviations, pressures = [], [], []
    for start in range(0, len(result), batch_size):
        batch = scaled[start:start + batch_size]
        mean, deviation = models["gpr"].predict(batch, return_std=True)
        means.append(mean)
        deviations.append(deviation)
        if models["pressure_model"] is not None:
            pressures.append(models["pressure_model"].predict(batch))
    result["Predicted_Score"] = np.concatenate(means)
    result["Predicted_Std"] = np.concatenate(deviations)
    if not np.isfinite(result[["Predicted_Score", "Predicted_Std"]].to_numpy()).all() or (result["Predicted_Std"] < 0).any():
        raise ValueError("Score GP returned invalid predictions or uncertainty.")
    result[PREDICTED_PRESSURE] = np.concatenate(pressures) if pressures else np.nan
    if pressures and not np.isfinite(result[PREDICTED_PRESSURE]).all():
        raise ValueError("Applied-pressure GP returned nonfinite predictions.")
    result[HB_PRESSURE] = hb_pressure(result, models["config"]["geometry"])
    result["P_used_over_HB_ratio"] = result[PREDICTED_PRESSURE] / result[HB_PRESSURE].replace(0, np.nan)
    return result
