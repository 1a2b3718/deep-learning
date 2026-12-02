"""Behavior tests for feature isolation, alignment, and scoring."""
import unittest

import numpy as np
import pandas as pd

from evaluation import evaluate
from features import KEYS, RAW_FEATURES, build_features


class PipelineTests(unittest.TestCase):
    def fixture(self):
        df = pd.DataFrame({col: [0., 0., 0., 0.] for col in RAW_FEATURES})
        df["platform"] = ["A"] * 4
        df["flight"] = ["F1", "F1", "F1", "F2"]
        df["segment"] = [0, 0, 1, 0]
        df["t"] = [0., .2, 1.4, 0.]
        df["v_up"] = [1., 3., 100., 200.]
        df["power"] = [10., 10., 10., 20.]
        return df

    def test_target_exclusion_and_segment_isolation(self):
        df = self.fixture()
        features = build_features(df)
        self.assertFalse(set(KEYS + ["power"]) & set(features.columns))
        np.testing.assert_allclose(features.v_up_mean5, [1., 2., 100., 200.])
        np.testing.assert_allclose(features.v_up_rate, [0., 10., 0., 0.])
        df["power"] = [-999.] * len(df)
        pd.testing.assert_frame_equal(features, build_features(df))

    def test_row_order_and_future_independence(self):
        df = self.fixture()
        expected = build_features(df)
        shuffled = df.iloc[[2, 0, 3, 1]]
        pd.testing.assert_frame_equal(build_features(shuffled), expected.iloc[[2, 0, 3, 1]].reset_index(drop=True))
        changed = df.copy()
        changed.loc[1, "v_up"] = 999.
        pd.testing.assert_series_equal(build_features(changed).iloc[0], expected.iloc[0])
        pd.testing.assert_frame_equal(build_features(df.drop(columns="power")), expected)

    def test_macro_scoring_and_energy_gap(self):
        df = self.fixture()
        summary, flights = evaluate(df, [10., 10., 10., 0.])
        self.assertAlmostEqual(summary["flight_macro_mae_w"], 10.)
        self.assertAlmostEqual(summary["row_mae_w"], 5.)
        energy = flights.set_index("flight").loc["F1", "actual_energy_j"]
        self.assertAlmostEqual(energy, 2.)


if __name__ == "__main__":
    unittest.main()
