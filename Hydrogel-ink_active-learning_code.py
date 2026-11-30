import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from hydrogel_common import (
    ID, SCORE, COMPOSITION_COLUMNS, RHEOLOGY_COLUMNS, FEATURE_COLUMNS,
    expected_improvement, fit_bundle, load_bundle, load_config, metrics,
    predict_candidates, read_measured, save_bundle, save_json,
)


def propose(bundle, iteration, directory):
    config, measured = bundle["config"], bundle["measured"]
    low = measured[COMPOSITION_COLUMNS].min().to_numpy()
    high = measured[COMPOSITION_COLUMNS].max().to_numpy()
    if np.array_equal(low, high):
        raise ValueError("The observed composition bounds contain no new formulations.")
    rng = np.random.default_rng(config["seed"] + iteration - 1)
    occupied = {tuple(np.round(row, 10)) for row in measured[COMPOSITION_COLUMNS].to_numpy()}
    compositions = []
    for _ in range(100):
        draws = rng.uniform(low, high, size=(config["al_pool_size"] - len(compositions), 4))
        for row in draws:
            key = tuple(np.round(row, 10))
            if key not in occupied:
                compositions.append(row)
                occupied.add(key)
        if len(compositions) == config["al_pool_size"]:
            break
    if len(compositions) != config["al_pool_size"]:
        raise ValueError("Unable to generate enough distinct AL candidates.")
    pool = predict_candidates(pd.DataFrame(compositions, columns=COMPOSITION_COLUMNS), bundle, feasibility=False)
    pool["EI_Score"] = expected_improvement(pool["Predicted_Score"], pool["Predicted_Std"],
                                           measured[SCORE].max(), config["ei_xi"])
    chosen = pool.sort_values("EI_Score", ascending=False, kind="stable").head(config["batch_size"]).copy()
    ids, number = set(measured[ID]), len(measured) + 1
    new_ids = []
    while len(new_ids) < len(chosen):
        name = f"S{number}"
        number += 1
        if name not in ids:
            new_ids.append(name)
            ids.add(name)
    chosen.insert(0, ID, new_ids)
    directory.mkdir(parents=True, exist_ok=False)
    pool.to_csv(directory / "candidate_pool.csv", index=False, encoding="utf-8-sig")
    chosen.to_csv(directory / "proposed_candidates.csv", index=False, encoding="utf-8-sig")
    template = chosen[[ID] + COMPOSITION_COLUMNS].copy()
    for column in RHEOLOGY_COLUMNS + [SCORE]:
        template[column] = np.nan
    template.to_csv(directory / "measurements_to_fill.csv", index=False, encoding="utf-8-sig")
    save_json(directory / "proposal_summary.json", {
        "iteration": iteration, "model_id": bundle["model_id"], "pool_size": len(pool),
        "candidate_seed": config["seed"] + iteration - 1,
        "selection": "Top-two raw EI by default; pressure and OOD flags do not filter AL acquisition.",
        "rheology": "RF estimates, not experimental observations.",
        "composition_bounds": {c: [float(a), float(b)] for c, a, b in zip(COMPOSITION_COLUMNS, low, high)},
    })


def save_fit(directory, bundle, iteration):
    name = f"models/model_after_iteration_{iteration:02d}.joblib"
    save_bundle(directory / name, bundle)
    measured = bundle["measured"]
    mu, std = bundle["gpr"].predict(bundle["scaler"].transform(measured[FEATURE_COLUMNS]), return_std=True)
    measured.to_csv(directory / f"measured_after_iteration_{iteration:02d}.csv", index=False, encoding="utf-8-sig")
    save_json(directory / f"training_metrics_iteration_{iteration:02d}.json", {
        "iteration": iteration, "scope": "In-sample fit to the accumulated measured formulations.",
        "metrics": metrics(measured[SCORE], mu, std, bundle["config"]["gp_alpha"]),
        "model_id": bundle["model_id"], "fit_warnings": bundle["fit_warnings"],
    })
    return name


def start(data, run, config):
    if run.exists():
        raise FileExistsError(f"{run} already exists without a usable state file. Choose a new run directory.")
    measured = read_measured(data)
    if len(measured) != config["initial_count"]:
        raise ValueError(f"Start AL with exactly {config['initial_count']} measured initial formulations.")
    run.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="hydrogel_start_", dir=run.parent))
    try:
        bundle = fit_bundle(measured, config)
        model = save_fit(stage, bundle, 0)
        propose(bundle, 1, stage / "iteration_01")
        save_json(stage / "state.json", {"completed_iteration": 0, "pending_iteration": 1, "model": model})
        stage.replace(run)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def update(source, run, separate_batch=False, config_path=None):
    state = json.loads((run / "state.json").read_text(encoding="utf-8"))
    iteration = state["pending_iteration"]
    if iteration is None:
        raise ValueError("All configured AL cycles are complete; use the final-analysis script.")
    old = load_bundle(run / state["model"])
    config, previous = old["config"], old["measured"]
    if config_path and load_config(config_path) != config:
        raise ValueError("The configuration of an existing AL run cannot be changed.")
    incoming = read_measured(source)
    if separate_batch:
        new = incoming
    else:
        if len(incoming) != len(previous) + config["batch_size"] or not set(previous[ID]).issubset(set(incoming[ID])):
            raise ValueError("The cumulative input must contain the unchanged previous rows plus exactly one new batch.")
        prior_rows = incoming.set_index(ID).loc[previous[ID]].reset_index()
        columns = FEATURE_COLUMNS + [SCORE]
        if not np.allclose(prior_rows[columns].to_numpy(), previous[columns].to_numpy(), rtol=1e-10, atol=1e-12):
            raise ValueError("Previously measured values have changed; existing AL history is preserved.")
        new = incoming.loc[~incoming[ID].isin(previous[ID])].copy()
    proposal_dir = run / f"iteration_{iteration:02d}"
    chosen = pd.read_csv(proposal_dir / "proposed_candidates.csv", encoding="utf-8-sig")
    chosen[ID] = chosen[ID].astype(str)
    if len(new) != len(chosen) or set(new[ID]) != set(chosen[ID]) or set(new[ID]) & set(previous[ID]):
        raise ValueError("New measured Sample-IDs must exactly match the pending proposed batch.")
    new = new.set_index(ID).loc[chosen[ID]].reset_index()
    if not np.allclose(new[COMPOSITION_COLUMNS], chosen[COMPOSITION_COLUMNS], rtol=0, atol=config["composition_match_atol"]):
        raise ValueError("Measured compositions do not match the pending proposal within composition_match_atol.")
    conditional_mu, conditional_std = old["gpr"].predict(old["scaler"].transform(new[FEATURE_COLUMNS]), return_std=True)
    report = new[[ID, SCORE]].rename(columns={SCORE: "Observed_Score"}).copy()
    report["Proposal_Predicted_Score"] = chosen["Predicted_Score"].to_numpy()
    report["Proposal_Predicted_Std"] = chosen["Predicted_Std"].to_numpy()
    report["Prior_GP_Measured_Rheology_Score"] = conditional_mu
    report["Prior_GP_Measured_Rheology_Std"] = conditional_std
    batch_metrics = {
        "iteration": iteration,
        "proposal_time": metrics(new[SCORE], chosen["Predicted_Score"], chosen["Predicted_Std"], config["gp_alpha"]),
        "prior_gp_with_measured_rheology": metrics(new[SCORE], conditional_mu, conditional_std, config["gp_alpha"]),
        "scope": "Both predictions precede refitting. Batch R2 is omitted for fewer than three samples.",
        "intervals": "Nominal conditional Gaussian bands include configured GP alpha; RF input uncertainty is not propagated.",
    }
    augmented = pd.concat([previous, new], ignore_index=True)
    fitted = fit_bundle(augmented, config, scaler=old["scaler"])
    stage = Path(tempfile.mkdtemp(prefix="hydrogel_update_", dir=run.parent))
    backup = run.with_name(run.name + ".previous")
    try:
        if backup.exists():
            raise FileExistsError(f"Preserve or move the existing recovery directory: {backup}")
        shutil.copytree(run, stage, dirs_exist_ok=True)
        report.to_csv(stage / f"iteration_{iteration:02d}" / "prediction_vs_measurement.csv", index=False, encoding="utf-8-sig")
        save_json(stage / f"iteration_{iteration:02d}" / "new_batch_metrics.json", batch_metrics)
        model = save_fit(stage, fitted, iteration)
        pending = iteration + 1 if iteration < config["cycles"] else None
        if pending is not None:
            propose(fitted, pending, stage / f"iteration_{pending:02d}")
        save_json(stage / "state.json", {"completed_iteration": iteration, "pending_iteration": pending, "model": model})
        run.replace(backup)
        try:
            stage.replace(run)
        except OSError:
            backup.replace(run)
            raise
        shutil.rmtree(backup)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description="Start or update measured-data active learning.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data", default="Input data file-1.1.csv", help="Initial or cumulative measured data.")
    inputs.add_argument("--measurements", help="Only the pending batch, with its proposed Sample-IDs.")
    parser.add_argument("--run-dir", default="al_run")
    parser.add_argument("--config")
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    if (run / "state.json").exists():
        update(args.measurements or args.data, run, args.measurements is not None, args.config)
    else:
        if args.measurements:
            raise ValueError("Start with --data containing the initial measured design.")
        start(args.data, run, load_config(args.config))
    state = json.loads((run / "state.json").read_text(encoding="utf-8"))
    print(f"Completed cycles: {state['completed_iteration']}")
    if state["pending_iteration"] is not None:
        print(f"Measure the proposed batch in {run / ('iteration_%02d' % state['pending_iteration'])}")
    else:
        print(f"Final model: {run / state['model']}")


if __name__ == "__main__":
    main()
