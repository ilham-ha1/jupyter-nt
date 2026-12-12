"""Checks for evaluation boundaries and edge cases that can silently spoil ML exercises."""

from pathlib import Path
import contextlib
import io
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from practice import (check_answer, cluster_metrics, binary_metrics, regression_metrics,
                      load_weather, split_weather, weather_cv_splits)


class BoundaryTests(unittest.TestCase):
    def test_weather_dates_do_not_cross_partitions(self):
        data = load_weather()
        train, validation, test = split_weather(data)
        self.assertEqual([len(train), len(validation), len(test)], [753, 249, 252])
        for left, right in [(train, validation), (validation, test)]:
            self.assertTrue(set(left.date).isdisjoint(right.date))
            self.assertGreaterEqual((right.date.min() - left.date.max()).days, 2)
        self.assertEqual(set(train.groupby("date").size()), {3})
        self.assertEqual(set(validation.groupby("date").size()), {3})
        self.assertEqual(set(test.groupby("date").size()), {3})

    def test_cv_indices_are_positions_and_keep_dates_together(self):
        train, _, _ = split_weather(load_weather())
        dates = train.date.reset_index(drop=True)
        for fit, evaluate in weather_cv_splits(dates):
            self.assertTrue(set(fit).isdisjoint(evaluate))
            self.assertLess(int(max(evaluate)), len(train))
            self.assertGreaterEqual((dates.iloc[evaluate].min() - dates.iloc[fit].max()).days, 2)
            fit_counts = dates.iloc[fit].value_counts()
            evaluation_counts = dates.iloc[evaluate].value_counts()
            self.assertTrue((fit_counts == 3).all())
            self.assertTrue((evaluation_counts == 3).all())

    def test_weather_rows_are_consecutive_complete_dates(self):
        data = load_weather()
        dates = data.date.drop_duplicates().sort_values()
        self.assertTrue((dates.diff().dropna() == pd.Timedelta(days=1)).all())
        self.assertFalse(data.duplicated(["date", "station"]).any())


class MetricTests(unittest.TestCase):
    def test_silhouette_reports_undefined_cases(self):
        features = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
        noise = cluster_metrics(features, np.array([-1, -1, -1, -1]))
        self.assertEqual(noise["assigned_fraction"], 0)
        self.assertTrue(np.isnan(noise["silhouette_without_noise"]))
        one_cluster = cluster_metrics(features, np.array([0, 0, 0, 0]))
        self.assertEqual(one_cluster["clusters"], 1)
        self.assertTrue(np.isnan(one_cluster["silhouette_without_noise"]))

    def test_majority_predictions_expose_zero_recall(self):
        result = binary_metrics([0, 0, 0, 1], [0, 0, 0, 0], [0.1, 0.1, 0.1, 0.1])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["precision"], 0)

    def test_regression_units(self):
        result = regression_metrics([1, 3], [3, 5])
        self.assertEqual(result["mae"], 2)
        self.assertEqual(result["mse"], 4)
        self.assertEqual(result["rmse"], 2)

    def test_exercise_checker_does_not_fake_completion(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            check_answer("Unanswered", None, 2)
            check_answer("Answered", np.float64(2.0), 2.0)
        self.assertIn("not answered yet", output.getvalue())
        self.assertIn("correct", output.getvalue())
        with self.assertRaises(AssertionError):
            check_answer("Incorrect", 1, 2)


if __name__ == "__main__":
    unittest.main()
