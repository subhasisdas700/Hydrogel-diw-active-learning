"""Regression tests using synthetic measurements and real fitted sklearn models."""
import contextlib
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hydrogel_prediction import (
    COMPOSITION_COLUMNS, COMPOSITION_FEATURES, FEATURE_COLUMNS, RHEOLOGY_COLUMNS,
    HB_PRESSURE, PREDICTED_PRESSURE, load_run_models, predict_formulations, validate_model_bundle,
)


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


training = load_script("training", "Hydrogel-ink_active-learning_code.py")
validation = load_script("validation", "Hydrogel_top samples prediction_for validation.py")


def observations(composition):
    frame = composition[COMPOSITION_COLUMNS].copy().reset_index(drop=True)
    total = frame[COMPOSITION_COLUMNS[:3]].sum(axis=1)
    glycerol = frame["Glycerol_wt%"]
    frame["Sample-ID"] = composition["Sample-ID"].to_numpy() if "Sample-ID" in composition else [f"S{i + 1}" for i in range(len(frame))]
    frame["τy (Pa)"] = 40 + total * 2 - glycerol
    frame["τyd (Pa)"] = frame["τy (Pa)"] * 0.8
    frame["n"] = 0.3 + total * 0.005
    frame["K"] = 10 + total
    frame["G' at LVR"] = 1000 + total * 10 + glycerol * 5
    frame["G'' at LVR"] = 300 + total * 5
    frame["Loss Factor"] = frame["G'' at LVR"] / frame["G' at LVR"]
    frame["Enhanced_Score"] = 0.2 + 0.01 * total + 0.05 * glycerol
    frame["ΔP_used (MPa)"] = 0.5 + total * 0.03
    return frame


class PredictionPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        config = training.default_config()
        config.update(initial_count=12, rf_trees=10, optimizer_restarts=0, pool_size=64)
        config["geometry"]["line_height_mm"] = 0.48
        points = np.random.default_rng(17).uniform([1, 4, 6, 2], [3, 8, 10, 6], (12, 4))
        initial = observations(pd.DataFrame(points, columns=COMPOSITION_COLUMNS))
        source = cls.folder / "initial.csv"
        initial.to_csv(source, index=False)
        cls.initial_run = training.start_run(source, cls.folder / "initial_run", config)
        cls.completed_run = cls.folder / "completed_run"
        shutil.copytree(cls.initial_run, cls.completed_run)
        proposal = joblib.load(cls.completed_run / "iteration_01" / "proposal_snapshot.joblib")["selected"]
        batch = cls.folder / "batch.csv"
        observations(proposal).to_csv(batch, index=False)
        training.update_run(cls.completed_run, batch, no_propose=True)
        cls.current_models, cls.current_state = load_run_models(cls.completed_run)
        cls.candidates, _ = validation.load_candidates(cls.completed_run, cls.current_state)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_current_state_wins_over_old_and_unreferenced_models(self):
        joblib.dump({"outdated": True}, self.completed_run / "models" / "model_after_iteration_99.joblib")
        (self.completed_run / "final_gpr.pkl").write_bytes(b"obsolete")
        models, state = load_run_models(self.completed_run)
        self.assertEqual(state["current_model"], "models/model_after_iteration_01.joblib")
        self.assertEqual(len(models["measured"]), 14)
        self.assertEqual(models["scaler"].n_samples_seen_, 12)
        self.assertEqual(len(models["gpr"].X_train_), 14)

    def test_missing_current_snapshot_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "run_state.json").write_text(json.dumps(self.current_state))
            joblib.dump(self.current_models, run / "final_gpr.pkl")
            with self.assertRaisesRegex(FileNotFoundError, "Current model snapshot is missing"):
                load_run_models(run)

    def test_rejects_incompatible_feature_order_and_missing_rheology(self):
        models = deepcopy(self.current_models)
        models["scaler"].feature_names_in_ = models["scaler"].feature_names_in_[::-1]
        with self.assertRaisesRegex(ValueError, "feature order"):
            validate_model_bundle(models)
        models = deepcopy(self.current_models)
        del models["rheology_models"]["τy (Pa)"]
        with self.assertRaisesRegex(ValueError, "missing required rheology"):
            validate_model_bundle(models)

    def test_predictions_ignore_cached_values_and_match_saved_estimators(self):
        stale = self.candidates.iloc[:6].copy()
        stale["Predicted_Score"] = 999
        stale["Predicted_Std"] = 999
        stale[RHEOLOGY_COLUMNS] = -999
        stale["Total_polymer_wt%"] = -999
        stale["Polymer_over_Glycerol"] = -999
        models = self.current_models
        scaler_before = models["scaler"].mean_.copy()
        result = predict_formulations(stale, models, batch_size=2)
        features = stale[COMPOSITION_COLUMNS].copy()
        features["Total_polymer_wt%"] = features[COMPOSITION_COLUMNS[:3]].sum(axis=1)
        features["Polymer_over_Glycerol"] = features["Total_polymer_wt%"] / features["Glycerol_wt%"]
        for column in RHEOLOGY_COLUMNS:
            features[column] = models["rheology_models"][column].predict(features[COMPOSITION_FEATURES])
        scaled = models["scaler"].transform(features[FEATURE_COLUMNS])
        mean, std = models["gpr"].predict(scaled, return_std=True)
        np.testing.assert_allclose(result["Predicted_Score"], mean)
        np.testing.assert_allclose(result["Predicted_Std"], std)
        np.testing.assert_allclose(result[PREDICTED_PRESSURE], models["pressure_model"].predict(scaled))
        np.testing.assert_array_equal(models["scaler"].mean_, scaler_before)
        self.assertEqual(models["scaler"].n_samples_seen_, 12)

    def test_initial_proposal_and_validation_share_predictions(self):
        models, state = load_run_models(self.initial_run)
        pool, _ = validation.load_candidates(self.initial_run, state)
        rescored = predict_formulations(pool, models)
        np.testing.assert_allclose(rescored["Predicted_Score"], pool["Predicted_Score"])
        np.testing.assert_allclose(rescored["Predicted_Std"], pool["Predicted_Std"])
        np.testing.assert_allclose(rescored[PREDICTED_PRESSURE], pool[PREDICTED_PRESSURE])

    def test_unknown_pressure_and_geometry_remain_blank(self):
        models = deepcopy(self.current_models)
        models["pressure_model"] = None
        models["config"]["geometry"]["line_height_mm"] = None
        result = validation.score_candidates(self.candidates, models)
        self.assertTrue(result[[PREDICTED_PRESSURE, HB_PRESSURE, "P_used_over_HB_ratio"]].isna().all().all())
        self.assertFalse(result["pressure_screened"].any())
        self.assertGreater(len(validation.filter_candidates(result)), 0)

    def test_hb_pressure_uses_saved_geometry(self):
        models = deepcopy(self.current_models)
        before = predict_formulations(self.candidates.iloc[:3], models)
        models["config"]["geometry"]["nozzle_length_mm"] *= 2
        after = predict_formulations(self.candidates.iloc[:3], models)
        np.testing.assert_allclose(after[HB_PRESSURE], 2 * before[HB_PRESSURE])
        np.testing.assert_allclose(after[PREDICTED_PRESSURE], before[PREDICTED_PRESSURE])

    def test_failed_rheology_prediction_is_not_silently_imputed(self):
        models = deepcopy(self.current_models)
        with patch.object(models["rheology_models"]["τy (Pa)"], "predict", side_effect=RuntimeError("broken rheology model")):
            with self.assertRaisesRegex(RuntimeError, "broken rheology model"):
                predict_formulations(self.candidates, models)

    def test_invalid_compositions_fail_clearly(self):
        for value in [0, -1, np.nan, np.inf, 101]:
            with self.subTest(glycerol=value):
                bad = self.candidates.iloc[:1].copy()
                bad["Glycerol_wt%"] = value
                with self.assertRaises(ValueError):
                    predict_formulations(bad, self.current_models)
        with self.assertRaisesRegex(ValueError, "Missing composition columns"):
            predict_formulations(pd.DataFrame({"Alginate_wt%": [1]}), self.current_models)

    def test_final_ranking_keeps_pool_scores_and_filters_local_points(self):
        def scored(start, means, pressures, ood):
            result = self.candidates.iloc[start:start + len(means)].copy().reset_index(drop=True)
            result["Predicted_Score"] = means
            result["Predicted_Std"] = 0.1
            result[PREDICTED_PRESSURE] = pressures
            result["pressure_screened"] = True
            result["is_ood"] = ood
            result["already_measured"] = False
            return result
        pool = scored(0, [0.95, 0.8], [1, 1], [False, False])
        local1 = scored(2, [0.99, 0.98, 0.7], [9, 1, 1], [False, True, False])
        local2 = scored(5, [0.97, 0.6], [-1, 1], [False, False])
        with patch.object(validation, "score_candidates", side_effect=[pool, local1, local2]):
            final, _ = validation.select_candidates(self.candidates, self.current_models, top_n=2, local_samples=3, final_k=4)
        np.testing.assert_allclose(final["final_mu"], [0.95, 0.8, 0.7, 0.6])
        self.assertEqual(final["candidate_source"].tolist(), ["pool", "pool", "local", "local"])
        self.assertTrue(final["Predicted_Std"].notna().all())
        self.assertTrue(final[PREDICTED_PRESSURE].between(0, 5).all())

    def test_real_refinement_is_reproducible_and_rescores_every_final_row(self):
        options = dict(top_n=3, local_samples=12, final_k=5, seed=11)
        final, _ = validation.select_candidates(self.candidates, self.current_models, **options)
        again, _ = validation.select_candidates(self.candidates, self.current_models, **options)
        pd.testing.assert_frame_equal(final, again)
        expected = predict_formulations(final, self.current_models)
        np.testing.assert_allclose(final["final_mu"], expected["Predicted_Score"])
        np.testing.assert_allclose(final["Predicted_Std"], expected["Predicted_Std"])
        np.testing.assert_allclose(final[PREDICTED_PRESSURE], expected[PREDICTED_PRESSURE])
        self.assertFalse(final["is_ood"].any())
        self.assertFalse(final["already_measured"].any())
        self.assertFalse(final.duplicated(COMPOSITION_COLUMNS).any())

    def test_only_measured_candidates_fail_instead_of_selecting_training_rows(self):
        with self.assertRaisesRegex(ValueError, "No unmeasured candidates"):
            validation.select_candidates(self.current_models["measured"], self.current_models)

    def test_missing_pending_pool_does_not_silently_use_older_pool(self):
        state = {**self.current_state, "pending_iteration": 2}
        with self.assertRaisesRegex(FileNotFoundError, "candidate_pool_iteration_02"):
            validation.load_candidates(self.completed_run, state)

    def test_cli_completed_run_from_another_directory_writes_current_provenance(self):
        output = self.folder / "validation_output"
        command = [sys.executable, str(ROOT / "Hydrogel_top samples prediction_for validation.py"),
                   "--run", str(self.completed_run), "--output", str(output),
                   "--top-n", "3", "--local-samples", "5", "--final-k", "3", "--require-pressure"]
        result = subprocess.run(command, cwd=self.folder, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        metadata = json.loads((output / "validation_metadata.json").read_text())
        self.assertEqual(metadata["current_model"], self.current_state["current_model"])
        self.assertEqual(metadata["model_sha256"], validation.sha256(self.completed_run / self.current_state["current_model"]))
        self.assertTrue(metadata["pressure_screened"])
        final = pd.read_csv(output / "top_by_mu_candidates_fixed.csv")
        excel = pd.read_excel(output / "top_by_mu_candidates_fixed.xlsx")
        self.assertEqual(len(final), 3)
        np.testing.assert_allclose(final["final_mu"], excel["final_mu"])
        expected = predict_formulations(final, self.current_models)
        np.testing.assert_allclose(final["final_mu"], expected["Predicted_Score"])

    def test_require_pressure_fails_when_model_unavailable(self):
        models = deepcopy(self.current_models)
        models["pressure_model"] = None
        error = io.StringIO()
        with patch.object(validation, "load_run_models", return_value=(models, self.current_state)), contextlib.redirect_stderr(error):
            status = validation.main(["--run", str(self.completed_run), "--require-pressure"])
        self.assertEqual(status, 2)
        self.assertIn("no applied-pressure model", error.getvalue())


if __name__ == "__main__":
    unittest.main()
