# Hydrogel-diw-active-learning
Python codes for rheology-informed active learning of multicomponent hydrogel inks for direct ink writing (DIW), including printability prediction and formulation screening.

## Run training and validation

Use Python 3.10 or newer with `numpy`, `pandas`, `scipy`, `scikit-learn`,
`joblib`, and `openpyxl`. Use the same dependency versions for training and
loading saved models. Keep `hydrogel_prediction.py` alongside both scripts;
it defines their shared feature order and composition-to-prediction pipeline.

Start or update the active-learning run with your measured input file:

```bash
python Hydrogel-ink_active-learning_code.py run --data "Input data file-1.1.xlsx" --output al_run
```

Select the best predicted formulations for experimental validation:

```bash
python "Hydrogel_top samples prediction_for validation.py" --run al_run
```

Validation reads `al_run/run_state.json` and loads exactly its `current_model`
joblib bundle, including the score GP, original fitted scaler, rheology
regressors, optional applied-pressure GP, measured training data, and geometry.
It does not load the old `final_results/models/*.pkl` files or select models by
modification time. Missing or incompatible current artifacts produce an error.

By default, validation uses the pending iteration's candidate CSV. After a run
is completed or stopped with `--no-propose`, it uses the last iteration's pool
and recomputes it with the final fitted model. To supply a different pool:

```bash
python "Hydrogel_top samples prediction_for validation.py" --run al_run --candidates formulations.csv --output validation_results
```

The CSV must contain `Alginate_wt%`, `PVA_wt%`, `Gelatin_wt%`, and
`Glycerol_wt%`. All predictions, rheology estimates, derived features, and
uncertainties are recomputed from composition, even if cached columns exist.
The saved scaler is never refitted. This command selects new formulations;
the training script's `update` command evaluates actual batch measurements.

## Selection and outputs

The pool and locally refined points use the same prediction and filtering
steps. Selection ranks by raw GP mean, keeps total polymer between 5 and
30 wt%, stays within measured composition bounds, and requires a standardized
distance of at most 3 from a measured training point. Already measured
formulations and duplicate compositions are excluded. Local perturbations use
the measured bounds and a reproducible random seed.

When an applied-pressure model exists, predictions outside 0–5 MPa are excluded.
When it is unavailable, applied pressure stays blank and outputs explicitly
record `pressure_screened=False`; no heuristic pressure is substituted. Add
`--require-pressure` to fail instead of proceeding without pressure screening.
HB pressure uses the saved geometry and stays blank if filament height is
unspecified. HB estimates do not substitute for applied-pressure predictions.

Results default to `al_run/validation_after_iteration_NN/`, where `NN` is the
completed iteration used to fit the model:

- `top_by_mu_candidates_fixed.csv` and `.xlsx`: selected formulations, current
  predicted means, GP standard deviations, pressures, and screening flags.
- `top_1000_candidates_by_predicted_score_recomputed.csv`: rescored pool for inspection.
- `validation_metadata.json`: exact model path and SHA-256, input CSV and hash,
  feature order, geometry, selection settings, and pressure-screening status.

Use `--top-n`, `--local-samples`, `--final-k`, and `--seed` to control selection.
`--local-samples 0` disables local refinement. Repeating validation in the same
output directory replaces its validation reports; use `--output` to preserve
different selection runs. GP standard deviation is conditional on predicted
rheology and does not include rheology-model uncertainty.

## Regression checks

```bash
python -m unittest discover -s tests -v
```

The tests train and update a temporary run using synthetic measurements, then
exercise current-model selection, cached-value replacement, feature checks,
pressure handling, refinement, ranking, and CSV/Excel exports. They do not
establish accuracy on experimental hydrogel data.
