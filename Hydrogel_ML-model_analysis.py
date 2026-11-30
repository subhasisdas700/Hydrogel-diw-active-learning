import argparse
from copy import deepcopy
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from hydrogel_common import (
    COMPOSITION_COLUMNS, FEATURE_COLUMNS, SCORE, fit_bundle, load_bundle,
    load_config, metrics, predict_candidates, read_measured, save_bundle, save_json,
)


def training_analysis(bundle, output):
    measured = bundle["measured"]
    scaled = pd.DataFrame(bundle["scaler"].transform(measured[FEATURE_COLUMNS]),
                          columns=FEATURE_COLUMNS)
    target = measured[SCORE].to_numpy()
    mean, std = bundle["gpr"].predict(scaled.to_numpy(), return_std=True)
    parity = measured[["Sample-ID", SCORE]].copy()
    parity["Training_Predicted_Score"] = mean
    parity["Conditional_GP_Std"] = std
    parity.to_csv(output / "training_parity.csv", index=False)
    full_metrics = metrics(target, mean, std)
    reduced = clone(bundle["gpr"])
    reduced.fit(scaled.iloc[:, :6], target)
    reduced_mean, reduced_std = reduced.predict(scaled.iloc[:, :6], return_std=True)
    pd.DataFrame([
        {"Model": "Composition_and_rheology", **full_metrics},
        {"Model": "Composition_only", **metrics(target, reduced_mean, reduced_std)},
    ]).to_csv(output / "training_model_comparison.csv", index=False)
    measured[FEATURE_COLUMNS + [SCORE]].corr().to_csv(output / "measured_correlations.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.1))
    points = ax.scatter(target, mean, c=std, cmap="viridis", edgecolors="black", linewidths=0.4)
    limits = [min(0.0, float(mean.min())), max(1.0, float(mean.max()))]
    ax.plot(limits, limits, "k--", linewidth=1)
    ax.set(xlabel="Measured score", ylabel="Training prediction", xlim=limits, ylim=limits)
    fig.colorbar(points, ax=ax, label="Conditional GP standard deviation")
    fig.tight_layout()
    fig.savefig(output / "training_parity.png", dpi=300)
    plt.close(fig)
    return scaled, target, full_metrics


def model_explanations(bundle, pool, scaled, target, output, shap_module):
    config = bundle["config"]
    forest = RandomForestRegressor(n_estimators=config["rf_trees"],
                                   random_state=config["seed"], n_jobs=-1)
    forest.fit(scaled, target)
    result = permutation_importance(forest, scaled, target, scoring="r2",
                                    n_repeats=config["perm_repeats"],
                                    random_state=config["seed"], n_jobs=1)
    importance = pd.DataFrame({"Feature": FEATURE_COLUMNS,
                               "Importance_Mean": result.importances_mean,
                               "Importance_STD": result.importances_std})
    importance.sort_values("Importance_Mean", ascending=False).to_csv(
        output / "permutation_importance_measured.csv", index=False)
    pd.DataFrame(result.importances.T, columns=FEATURE_COLUMNS).to_csv(
        output / "permutation_importance_repeats.csv", index=False)
    ordered = importance.sort_values("Importance_Mean")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(ordered["Feature"], ordered["Importance_Mean"],
            xerr=ordered["Importance_STD"], color="slateblue")
    ax.set_xlabel("Permutation importance: decrease in training R²")
    fig.tight_layout()
    fig.savefig(output / "permutation_importance_measured.png", dpi=300)
    plt.close(fig)
    if shap_module is None:
        return {"performed": False, "reason": "--skip-shap was explicitly selected"}
    rng = np.random.default_rng(config["seed"])
    train_indices = rng.choice(len(pool), min(config["shap_train_size"], len(pool)), replace=False)
    explain_indices = rng.choice(len(pool), min(config["shap_explain_size"], len(pool)), replace=False)
    surrogate_x = pd.DataFrame(bundle["scaler"].transform(pool.iloc[train_indices][FEATURE_COLUMNS]),
                               columns=FEATURE_COLUMNS)
    surrogate_y = pool.iloc[train_indices]["Predicted_Score"].to_numpy()
    surrogate = RandomForestRegressor(n_estimators=config["rf_trees"],
                                      random_state=config["seed"], n_jobs=-1)
    surrogate.fit(surrogate_x, surrogate_y)
    explain_raw = pool.iloc[explain_indices][FEATURE_COLUMNS].reset_index(drop=True)
    explain_x = pd.DataFrame(bundle["scaler"].transform(explain_raw), columns=FEATURE_COLUMNS)
    explainer = shap_module.TreeExplainer(surrogate, feature_perturbation="tree_path_dependent")
    values = np.asarray(explainer.shap_values(explain_x))
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.shape != explain_x.shape:
        raise ValueError(f"Unexpected SHAP shape {values.shape}; expected {explain_x.shape}.")
    ids = pool.iloc[explain_indices]["Candidate_ID"].to_numpy()
    for name, frame in [("shap_values", pd.DataFrame(values, columns=FEATURE_COLUMNS)),
                        ("shap_feature_values", explain_raw), ("shap_scaled_features", explain_x)]:
        frame = frame.copy()
        frame.insert(0, "Candidate_ID", ids)
        frame.to_csv(output / f"{name}.csv", index=False)
    pd.DataFrame({"Feature": FEATURE_COLUMNS, "Mean_Absolute_SHAP": np.abs(values).mean(axis=0)})\
        .sort_values("Mean_Absolute_SHAP", ascending=False).to_csv(
            output / "shap_mean_absolute.csv", index=False)
    shap_module.summary_plot(values, explain_raw, show=False, max_display=len(FEATURE_COLUMNS))
    plt.tight_layout()
    plt.savefig(output / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()
    return {"performed": True, "training_candidates": len(train_indices),
            "explained_candidates": len(explain_indices),
            "target": "GP predicted mean on virtual candidates",
            "feature_perturbation": "tree_path_dependent",
            "expected_value": float(np.asarray(explainer.expected_value).reshape(-1)[0]),
            "surrogate_training_agreement": metrics(surrogate_y, surrogate.predict(surrogate_x))}


def main():
    parser = argparse.ArgumentParser(description="Final hydrogel screening and model interpretation.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", help="Measured CSV/XLSX; first 25 rows are the initial design.")
    source.add_argument("--model", help="Completed AL model bundle; reuse its fitted models and scaler.")
    parser.add_argument("--config", help="Configuration JSON for a fit from measured data.")
    parser.add_argument("--line-height-mm", type=float, help="Actual nominal deposited filament height.")
    parser.add_argument("--out", default="final_results")
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} is not empty; use a new --out directory to keep separate runs.")
    if args.model and args.config:
        parser.error("A saved model uses its own configuration; omit --config.")
    bundle = deepcopy(load_bundle(args.model)) if args.model else None
    config = deepcopy(bundle["config"]) if bundle is not None else load_config(args.config)
    if args.line_height_mm is not None:
        config["line_height_mm"] = args.line_height_mm
    height = config.get("line_height_mm")
    if height is None or not np.isfinite(height) or height <= 0:
        parser.error("Set the actual positive line_height_mm in the configuration or use --line-height-mm.")
    shap_module = None
    if not args.skip_shap:
        try:
            import shap as shap_module
        except ImportError as error:
            parser.error(f"SHAP is required. Install requirements.txt or explicitly use --skip-shap. {error}")
    measured = bundle["measured"] if bundle is not None else read_measured(args.data or "Input data file-1.1.csv")
    expected = config["initial_count"] + config["batch_size"] * config["cycles"]
    if len(measured) != expected:
        parser.error(f"Final analysis requires {expected} measured formulations; found {len(measured)}.")
    if bundle is None:
        bundle = fit_bundle(measured, config)
    else:
        bundle["config"] = config
    output.mkdir(parents=True, exist_ok=True)
    save_bundle(output / "models" / "final_model.joblib", bundle)
    measured.to_csv(output / "measured_data_cleaned.csv", index=False)
    rng = np.random.default_rng(config["seed"])
    bounds = np.array([config["composition_bounds"][name] for name in COMPOSITION_COLUMNS])
    compositions = pd.DataFrame(rng.uniform(bounds[:, 0], bounds[:, 1],
                                            size=(config["candidate_pool_size"], 4)),
                                columns=COMPOSITION_COLUMNS)
    pool = predict_candidates(compositions, bundle, feasibility=True)
    pool.insert(0, "Candidate_ID", [f"C{i + 1:06d}" for i in range(len(pool))])
    pool.to_csv(output / "candidate_pool_predictions.csv", index=False)
    pool.sort_values("Predicted_Score", ascending=False).head(1000).to_csv(
        output / "top_1000_candidates_by_predicted_score.csv", index=False)
    feasible = pool.loc[pool["Feasible"]].sort_values(
        ["Adjusted_Score", "Confidence"], ascending=False, kind="stable")
    feasible.head(1000).to_csv(output / "top_1000_feasible_by_adjusted_score.csv", index=False)
    scaled, target, fit_metrics = training_analysis(bundle, output)
    explanation = model_explanations(bundle, pool, scaled, target, output, shap_module)
    save_json(output / "analysis_summary.json", {
        "model_id": bundle["model_id"], "effective_config": config,
        "measured_formulations": len(measured), "candidate_count": len(pool),
        "feasible_count": len(feasible), "training_metrics": fit_metrics,
        "metric_scope": "Training fit; neither parity nor model comparison is held-out validation.",
        "top_1000_by_predicted_score": "Unfiltered inspection list; feasibility is recorded per row.",
        "top_1000_feasible_by_adjusted_score": "Feasible candidates ranked by adjusted score, then confidence.",
        "permutation_importance": "R² decrease on measured training data; SD across permutation repeats.",
        "shap": explanation,
        "uncertainty": "Conditional GP standard deviation; RF uncertainty is not propagated.",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                     "shap": getattr(shap_module, "__version__", None)},
    })
    print(f"Saved {len(pool)} candidates; {len(feasible)} pass all feasibility checks: {output}")
    print("Reported model-comparison and parity metrics are training metrics.")
    if not len(feasible):
        print("No feasible candidates: inspect the saved pressure/OOD results; thresholds were not relaxed.")


if __name__ == "__main__":
    main()
