import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hydrogel_common import (
    COMPOSITION_COLUMNS, load_bundle, predict_candidates, read_table, save_json,
)


def new_compositions(frame, measured):
    values = frame[COMPOSITION_COLUMNS].astype(float).copy()
    keys = values.round(10).apply(tuple, axis=1)
    observed = set(measured[COMPOSITION_COLUMNS].round(10).apply(tuple, axis=1))
    return values.loc[~keys.duplicated() & ~keys.isin(observed)].reset_index(drop=True)


def ranked(frame):
    return frame.sort_values(
        ["Adjusted_Score", "Confidence"], ascending=False, kind="stable"
    ).reset_index(drop=True)


def maximin_indices(frame, bounds, count):
    lower = np.array([bounds[c][0] for c in COMPOSITION_COLUMNS], dtype=float)
    upper = np.array([bounds[c][1] for c in COMPOSITION_COLUMNS], dtype=float)
    if np.any(upper <= lower):
        raise ValueError("Composition bounds must have positive widths.")
    z = (frame[COMPOSITION_COLUMNS].to_numpy(dtype=float) - lower) / (upper - lower)
    chosen = [0]
    distances = np.linalg.norm(z - z[0], axis=1)
    distances[0] = -np.inf
    while len(chosen) < count:
        index = int(np.argmax(distances))
        chosen.append(index)
        distances = np.minimum(distances, np.linalg.norm(z - z[index], axis=1))
        distances[chosen] = -np.inf
    return chosen


def select_candidates(model_path, candidate_path, output, final_k=None):
    bundle = load_bundle(model_path)
    config = bundle["config"]
    count = config["final_k"] if final_k is None else final_k
    shortlist_size = config["diversity_pool"]
    if count < 1 or shortlist_size < count:
        raise ValueError("final_k must be positive and no larger than diversity_pool.")
    if config["top_seeds"] < 1 or config["local_samples"] < 1:
        raise ValueError("top_seeds and local_samples must be positive.")
    scales = np.asarray(config["local_scales"], dtype=float)
    if scales.shape != (4,) or not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("local_scales must contain four finite nonnegative values.")

    out = Path(output)
    if (out / "final_selected_candidates.csv").exists():
        raise FileExistsError(f"{out} already contains a final selection; use a new --out directory.")
    out.mkdir(parents=True, exist_ok=True)
    initial = new_compositions(read_table(candidate_path), bundle["measured"])
    if initial.empty:
        raise ValueError("The candidate file contains no new distinct compositions.")
    scored = predict_candidates(initial, bundle, feasibility=True)
    feasible = ranked(scored.loc[scored["Feasible"]].copy())
    feasible["Source"] = "initial_pool"
    feasible.to_csv(out / "selection_initial_feasible.csv", index=False)
    if feasible.empty:
        raise ValueError("No initial candidates pass all pressure, bounds and OOD checks.")

    seeds = feasible.head(config["top_seeds"])
    bounds = config["composition_bounds"]
    lower = np.array([bounds[c][0] for c in COMPOSITION_COLUMNS], dtype=float)
    upper = np.array([bounds[c][1] for c in COMPOSITION_COLUMNS], dtype=float)
    rng = np.random.default_rng(config["seed"])
    local = np.concatenate([
        np.clip(
            point + rng.normal(0.0, scales, size=(config["local_samples"], 4)),
            lower, upper,
        )
        for point in seeds[COMPOSITION_COLUMNS].to_numpy(dtype=float)
    ])
    local = new_compositions(
        pd.DataFrame(local, columns=COMPOSITION_COLUMNS), bundle["measured"]
    )
    if local.empty:
        refined = feasible.iloc[0:0].copy()
    else:
        local_scores = predict_candidates(local, bundle, feasibility=True)
        refined = ranked(local_scores.loc[local_scores["Feasible"]].copy())
        refined["Source"] = "local_refinement"
    refined.to_csv(out / "local_refinement_feasible.csv", index=False)

    combined = ranked(pd.concat([feasible, refined], ignore_index=True))
    keys = combined[COMPOSITION_COLUMNS].round(10).apply(tuple, axis=1)
    combined = combined.loc[~keys.duplicated()].reset_index(drop=True)
    shortlist = combined.head(shortlist_size).copy()
    if len(shortlist) < count:
        raise ValueError(
            f"Only {len(shortlist)} distinct feasible candidates remain; "
            f"{count} were requested. No constraints were relaxed."
        )
    shortlist.to_csv(out / "selection_shortlist.csv", index=False)
    selected = shortlist.iloc[maximin_indices(shortlist, bounds, count)].copy()
    selected = selected.reset_index(drop=True)
    selected.insert(0, "Candidate_ID", [f"V{i + 1}" for i in range(len(selected))])
    selected.insert(1, "Selection_Rank", np.arange(1, len(selected) + 1))
    selected.to_csv(out / "final_selected_candidates.csv", index=False)
    save_json(out / "selection_summary.json", {
        "model": str(model_path),
        "candidate_input": str(candidate_path),
        "initial_distinct_unmeasured": len(initial),
        "initial_feasible": len(feasible),
        "local_seeds": len(seeds),
        "local_distinct_unmeasured": len(local),
        "local_feasible": len(refined),
        "combined_feasible": len(combined),
        "shortlist_size": len(shortlist),
        "final_k": count,
        "ranking": "Adjusted_Score descending; Confidence breaks ties.",
        "diversity": "Greedy maximin within the ranked shortlist, starting with the highest adjusted score; composition distances use the configured component ranges.",
        "checks": "Initial and local candidates use the same model, pressure, bounds and all three OOD criteria.",
        "selected": selected.to_dict(orient="records"),
    })
    print(selected[["Candidate_ID", *COMPOSITION_COLUMNS, "Adjusted_Score"]].to_string(index=False))
    print(f"Saved {out / 'final_selected_candidates.csv'}")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Refine feasible candidates and select a diverse validation set.")
    parser.add_argument("--model", default="final_results/models/final_model.joblib")
    parser.add_argument("--candidates", default="final_results/candidate_pool_predictions.csv")
    parser.add_argument("--out", default="final_results")
    parser.add_argument("--final-k", type=int)
    args = parser.parse_args()
    select_candidates(args.model, args.candidates, args.out, args.final_k)


if __name__ == "__main__":
    main()
