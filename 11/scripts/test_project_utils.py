"""Run with uv run --project 11/assignment python3 11/scripts/test_project_utils.py."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

matplotlib.use("Agg")
LECTURE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LECTURE / "assignment"))
import project_utils as utils  # noqa: E402


class ProjectHelpers(unittest.TestCase):
    def setUp(self):
        scratch = LECTURE.parent / "scratch"
        scratch.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_model_spec_keeps_only_final_regressor_settings_and_input_order(self):
        path = self.root / "spec.csv"
        forest = RandomForestRegressor(n_estimators=3, min_samples_leaf=2, n_jobs=1, random_state=217)
        pipeline = make_pipeline(StandardScaler(), forest)
        inputs = pd.DataFrame({"wind": [3, 1, 2, 4], "air": [5, 4, 3, 4]})
        pipeline.fit(inputs, [4, 3, 4, 5])
        utils.save_model_spec(path, pipeline, inputs.columns)
        table = pd.read_csv(path)
        self.assertEqual(list(table), ["estimator_module", "estimator_class", "parameters_json",
                                       "feature_columns", "random_state"])
        self.assertEqual(len(table), 1)
        row = table.iloc[0]
        self.assertEqual(row.estimator_module, "sklearn.ensemble")
        self.assertEqual(row.estimator_class, "RandomForestRegressor")
        self.assertEqual(json.loads(row.parameters_json), forest.get_params(deep=False))
        self.assertEqual(row.feature_columns, "wind|air")
        self.assertEqual(row.random_state, 217)

        restored, columns = utils.load_model_spec(path)
        self.assertIs(type(restored), RandomForestRegressor)
        self.assertEqual(restored.get_params(), forest.get_params())
        self.assertEqual(columns, ["wind", "air"])
        check_is_fitted(forest)
        with self.assertRaises(NotFittedError):
            check_is_fitted(restored)

    def test_project_seed_is_separate_from_regressor_settings(self):
        for model in (LinearRegression(n_jobs=1, fit_intercept=False), Ridge(alpha=0.1, random_state=42)):
            with self.subTest(model=model):
                path = self.root / f"{type(model).__name__}.csv"
                utils.save_model_spec(path, model, ["01"])
                row = pd.read_csv(path).iloc[0]
                self.assertEqual(row.estimator_module, "sklearn.linear_model")
                self.assertEqual(row.random_state, 217)
                self.assertEqual(json.loads(row.parameters_json), model.get_params(deep=False))
                restored, columns = utils.load_model_spec(path)
                self.assertIs(type(restored), type(model))
                self.assertEqual(restored.get_params(), model.get_params())
                self.assertEqual(columns, ["01"])

    def test_model_spec_accepts_the_implementation_module_and_case_variants(self):
        path = self.root / "spec.csv"
        utils.save_model_spec(path, Ridge(random_state=217), ["air"])
        table = pd.read_csv(path)
        table["estimator_module"] = Ridge.__module__.upper()
        table["estimator_class"] = "RIDGE"
        table.to_csv(path, index=False)
        restored, _ = utils.load_model_spec(path)
        self.assertIs(type(restored), Ridge)

    def test_save_rejects_unsupported_models_settings_and_features(self):
        path = self.root / "spec.csv"
        for model, columns, message in [
            (LogisticRegression(), ["air"], "regressor"),
            (RandomForestRegressor(random_state=object()), ["air"], "JSON"),
            (Ridge(), "air", "feature_columns"),
            (Ridge(), ["air|wind"], "feature_columns"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                utils.save_model_spec(path, model, columns)
        self.assertFalse(path.exists())

    def test_load_rejects_invalid_specs(self):
        path = self.root / "spec.csv"
        utils.save_model_spec(path, Ridge(random_state=217), ["air"])
        valid = pd.read_csv(path)
        for table, message in [
            (valid.iloc[:0], "one row"),
            (pd.concat([valid, valid]), "one row"),
            (valid.drop(columns="random_state"), "random_state"),
            (valid.assign(random_state=42), "random_state"),
            (valid.assign(estimator_module="untrusted_module"), "regressor"),
            (valid.assign(estimator_module="sklearn.ensemble"), "regressor"),
            (valid.assign(estimator_class="LogisticRegression"), "regressor"),
            (valid.assign(parameters_json="dict(alpha=5)"), "JSON"),
            (valid.assign(parameters_json="[]"), "JSON object"),
            (valid.assign(parameters_json='{"unknown": 1}'), "unknown"),
            (valid.assign(feature_columns="air||wind"), "feature_columns"),
            (valid.assign(feature_columns="air|air"), "feature_columns"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                table.to_csv(path, index=False)
                utils.load_model_spec(path)

    def test_metrics_table_keeps_both_forecasts_and_split_order(self):
        may = self.root / "may.csv"
        june = self.root / "june.csv"
        may.write_text("model,n, MAE,mae ,rmse,r2\nRule,8,1.5,1.50,2,0.3\nFit,8,1,1,1.2,0.7\n")
        june.write_text("model;mae;rmse;r2;n\nFit;3,1;4;0,1;7\nRule;2;3;0,4;7\n")
        rows = utils.metrics_table(may, june).splitlines()
        self.assertEqual(rows[2:], [
            "| Validation | Rule | 1.500 | 2.000 | 0.300 | 8 |",
            "| Validation | Fit | 1.000 | 1.200 | 0.700 | 8 |",
            "| Test | Fit | 3.100 | 4.000 | 0.100 | 7 |",
            "| Test | Rule | 2.000 | 3.000 | 0.400 | 7 |",
        ])
        may.write_text(may.read_text().replace("1.50,", "1.70,"))
        with self.assertRaisesRegex(ValueError, "conflicting copies of mae"):
            utils.metrics_table(may, june)

    def test_readability_reports_each_problem_and_continues(self):
        empty = self.root / "empty.csv"
        empty.touch()
        broken = self.root / "broken.png"
        broken.write_bytes(b"invalid image")
        good = self.root / "saved.csv"
        good.write_text("anything\n42\n")
        result = utils.check_files([self.root / "missing.csv", empty, broken, good])
        self.assertEqual(result["status"].str.split().str[0].tolist(),
                         ["Missing", "Empty", "Unreadable", "Readable"])

    def test_preview_reads_figures_relative_to_report_without_editing_it(self):
        fig, axes = utils.figure_grid(1, 1)
        self.addCleanup(utils.plt.close, fig)
        axes[0].plot([0, 1], [2, 5])
        utils.label_panel(axes[0], "Week", "Day", "Trips")
        image = self.root / "plot.png"
        fig.savefig(image)
        report = self.root / "report.md"
        text = "# My report\n\n![Weekly counts](plot.png)\n\nMy conclusion."
        report.write_text(text)
        with patch.object(utils, "display") as display:
            utils.preview_report(report)
        self.assertEqual([call.args[0].data for call in display.call_args_list],
                         ["# My report", image.read_bytes(), "My conclusion."])
        self.assertEqual(report.read_text(), text)


if __name__ == "__main__":
    unittest.main()
