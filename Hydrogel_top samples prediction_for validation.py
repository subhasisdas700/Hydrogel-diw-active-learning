"""Select validation formulations by mean using the current active-learning run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from hydrogel_prediction import (
    COMPOSITION_COLUMNS, FEATURE_COLUMNS, PREDICTED_PRESSURE,
    load_run_models, predict_formulations,
)

TOP_N_BY_MEAN = 50
LOCAL_PERTURB_SAMPLES = 1000
LOCAL_PERTURB_SCALE = [0.15, 0.4, 0.5, 0.4]
FINAL_K = 5
PRESSURE_MAX_MPA = 5.0
TOTAL_POLYMER_MIN = 5.0
TOTAL_POLYMER_MAX = 30.0
RANDOM_SEED = 42


def load_candidates(run: Path, state: dict, source: str | Path | None = None) -> tuple[pd.DataFrame, Path]:
    if source is None:
        # A stopped/completed run has no new pool; rescore the last pool with
        # current_model, excluding formulations already in the measured data.
        iteration = state["pending_iteration"] or state["completed_iteration"]
        source = run / f"iteration_{iteration:02d}" / f"candidate_pool_iteration_{iteration:02d}.csv"
    path = Path(source).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Candidate pool not found: {path}. Supply a composition CSV with --candidates.")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError(f"Candidate pool is empty: {path}")
    return frame, path


def score_candidates(frame: pd.DataFrame, models: dict) -> pd.DataFrame:
    result = predict_formulations(frame, models)
    measured = models["measured"]
    # Use distance to actual measured training points, not distance to the mean.
    training = models["scaler"].transform(measured[FEATURE_COLUMNS])
    distances = []
    for start in range(0, len(result), 2000):
        scaled = models["scaler"].transform(result.iloc[start:start + 2000][FEATURE_COLUMNS])
        distances.append(cdist(scaled, training).min(axis=1))
    result["min_std_dist_to_train"] = np.concatenate(distances) if distances else np.array([], dtype=float)
    outside_bounds = ((result[COMPOSITION_COLUMNS] < measured[COMPOSITION_COLUMNS].min()) |
                      (result[COMPOSITION_COLUMNS] > measured[COMPOSITION_COLUMNS].max())).any(axis=1)
    result["is_ood"] = (result["min_std_dist_to_train"] > 3.0) | outside_bounds
    tolerance = models["config"].get("composition_match_atol", 1e-6)
    already_measured = np.zeros(len(result), dtype=bool)
    for composition in measured[COMPOSITION_COLUMNS].to_numpy(dtype=float):
        already_measured |= np.isclose(result[COMPOSITION_COLUMNS].to_numpy(), composition, atol=tolerance, rtol=0).all(axis=1)
    result["already_measured"] = already_measured
    result["pressure_screened"] = models["pressure_model"] is not None
    return result


def filter_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    keep = (~frame["is_ood"] & ~frame["already_measured"] &
            frame["Total_polymer_wt%"].between(TOTAL_POLYMER_MIN, TOTAL_POLYMER_MAX))
    # Unknown applied pressure stays blank and is explicitly marked unscreened.
    keep &= ~frame["pressure_screened"] | frame[PREDICTED_PRESSURE].between(0.0, PRESSURE_MAX_MPA)
    return frame.loc[keep].copy()


def select_candidates(candidates: pd.DataFrame, models: dict, *, top_n: int = TOP_N_BY_MEAN,
                      local_samples: int = LOCAL_PERTURB_SAMPLES, final_k: int = FINAL_K,
                      seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    if top_n < 1 or final_k < 1 or local_samples < 0 or seed < 0:
        raise ValueError("top_n and final_k must be positive; local_samples and seed must be nonnegative.")
    pool = score_candidates(candidates, models)
    pool["candidate_source"] = "pool"
    eligible = filter_candidates(pool).drop_duplicates(COMPOSITION_COLUMNS)
    if eligible.empty:
        raise ValueError("No unmeasured candidates satisfy the distribution, polymer, and available pressure filters.")
    top_initial = eligible.sort_values("Predicted_Score", ascending=False, kind="stable").head(top_n)
    lower = models["measured"][COMPOSITION_COLUMNS].min().to_numpy(dtype=float)
    upper = models["measured"][COMPOSITION_COLUMNS].max().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    refined = []
    if local_samples:
        for composition in top_initial[COMPOSITION_COLUMNS].to_numpy(dtype=float):
            points = np.clip(composition + rng.normal(0.0, LOCAL_PERTURB_SCALE, (local_samples, 4)), lower, upper)
            local = pd.DataFrame(points, columns=COMPOSITION_COLUMNS)
            local = local.loc[(local.sum(axis=1) <= 100.0) & (local["Glycerol_wt%"] > 0)].drop_duplicates()
            if local.empty:
                continue
            local = filter_candidates(score_candidates(local, models))
            if local.empty:
                continue
            local["candidate_source"] = "local"
            refined.append(local.sort_values("Predicted_Score", ascending=False, kind="stable").head(1))
    combined = pd.concat([top_initial, *refined], ignore_index=True)
    # Both sources carry freshly computed mean and standard deviation columns.
    combined["final_mu"] = combined["Predicted_Score"]
    final = (combined.sort_values("final_mu", ascending=False, kind="stable")
             .drop_duplicates(COMPOSITION_COLUMNS).head(final_k).reset_index(drop=True))
    return final, pool


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="al_run", help="Active-learning run containing run_state.json (default: al_run).")
    parser.add_argument("--candidates", help="Optional composition CSV; cached predictions are always recomputed.")
    parser.add_argument("--output", help="Output directory; defaults to validation_after_iteration_NN inside the run.")
    parser.add_argument("--top-n", type=int, default=TOP_N_BY_MEAN)
    parser.add_argument("--local-samples", type=int, default=LOCAL_PERTURB_SAMPLES, help="Perturbations per seed; use 0 to disable refinement.")
    parser.add_argument("--final-k", type=int, default=FINAL_K)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--require-pressure", action="store_true", help="Fail if the current bundle has no applied-pressure model.")
    args = parser.parse_args(argv)
    try:
        run = Path(args.run).resolve()
        models, state = load_run_models(run)
        if args.require_pressure and models["pressure_model"] is None:
            raise ValueError("The current bundle has no applied-pressure model; at least eight measured pressures are needed to train one.")
        candidates, source = load_candidates(run, state, args.candidates)
        model_path = run / state["current_model"]
        metadata = {
            "current_model": state["current_model"], "model_sha256": sha256(model_path),
            "completed_iteration": state["completed_iteration"],
            "candidate_source": str(source), "candidate_source_sha256": sha256(source),
            "feature_columns": FEATURE_COLUMNS, "geometry": models["config"]["geometry"],
            "top_n": args.top_n, "local_samples": args.local_samples, "final_k": args.final_k, "seed": args.seed,
            "pressure_screened": models["pressure_model"] is not None,
            "require_pressure": args.require_pressure, "pressure_max_mpa": PRESSURE_MAX_MPA,
            "total_polymer_bounds": [TOTAL_POLYMER_MIN, TOTAL_POLYMER_MAX],
            "max_std_distance_to_measured": 3.0,
            "selection": "Current composition-only GP mean, after identical pool and local filters; measured formulations excluded.",
        }
        final, pool = select_candidates(candidates, models, top_n=args.top_n, local_samples=args.local_samples,
                                        final_k=args.final_k, seed=args.seed)
        output = Path(args.output).resolve() if args.output else run / f"validation_after_iteration_{state['completed_iteration']:02d}"
        output.mkdir(parents=True, exist_ok=True)
        pool.sort_values("Predicted_Score", ascending=False, kind="stable").head(1000).to_csv(
            output / "top_1000_candidates_by_predicted_score_recomputed.csv", index=False, encoding="utf-8-sig")
        final.to_csv(output / "top_by_mu_candidates_fixed.csv", index=False, encoding="utf-8-sig")
        final.to_excel(output / "top_by_mu_candidates_fixed.xlsx", index=False, engine="openpyxl")
        metadata["selected_count"] = len(final)
        (output / "validation_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Model: {model_path}")
        if models["pressure_model"] is None:
            print("Applied-pressure predictions are unavailable; pressure screening was skipped (pressure_screened=False).")
        print(f"Saved {len(final)} validation candidates to {output}")
        print(final[COMPOSITION_COLUMNS + ["final_mu", "Predicted_Std", PREDICTED_PRESSURE, "pressure_screened"]].to_string(index=False))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
