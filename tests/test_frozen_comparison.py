"""Synthetic checks for the CHROM-only adapter and diagnostic conditions."""

import unittest

import numpy as np
from scipy.signal import butter, sosfiltfilt, windows

from evaluation.waveform_metrics import _waveform_metrics
from pipeline.stage_07b_chrom import candidate_fields, extract, parameters
from evaluation.alignment import Evaluation, FITTED, LAG_ONLY, NOMINAL, REVERSED, best_lag, lag_grid


class ChromTests(unittest.TestCase):
    def test_projection_hann_weight_and_gap_match_independent_comparator(self):
        fps = 30.
        time = np.arange(321) / fps
        a = np.sin(2 * np.pi * 1.13 * time)
        b = np.sin(2 * np.pi * 1.71 * time + .8)
        rgb = 130 + a[:, None] * [1.1, 2.7, .4] + b[:, None] * [2., .1, 1.5]
        rgb[153:159] = np.nan
        expected, weight = np.zeros(len(time)), np.zeros(len(time))
        length = 48
        hann = windows.hann(length)
        sos = butter(3, (.7, 3.5), btype="bandpass", fs=fps, output="sos")
        starts = []
        for first, last in ((0, 153), (159, len(rgb))):
            for start in range(first, last - length + 1, length // 2):
                segment = slice(start, start + length)
                block = rgb[segment]
                r, g, b = (block / block.mean(axis=0)).T
                x = sosfiltfilt(sos, 3 * r - 2 * g, padlen=21)
                y = sosfiltfilt(sos, 1.5 * r + g - 1.5 * b, padlen=21)
                expected[segment] += hann * (x - x.std() / y.std() * y)
                weight[segment] += hann
                starts.append(start)
        expected[weight == 0] = np.nan
        actual = extract(rgb, fps)
        np.testing.assert_array_equal(actual["start"], starts)
        np.testing.assert_array_equal(actual["admission_weight"], weight)
        np.testing.assert_allclose(actual["admission_overlap_added"], expected, rtol=0., atol=1e-13)
        fields = candidate_fields(actual, length)
        self.assertEqual(fields["count"].max(), 2)
        self.assertTrue(np.isnan(fields["filtered"][153:159]).all())
        self.assertTrue(np.isnan(fields["filtered"][[0, 159, -1]]).all())

    def test_flat_short_or_missing_input_has_no_candidate_support(self):
        for rgb in (np.ones((250, 3)), np.ones((12, 3)), np.full((250, 3), np.nan)):
            with self.subTest(shape=rgb.shape):
                fields = candidate_fields(extract(rgb, 30.), parameters(30.)[0])
                self.assertFalse(np.isfinite(fields["filtered"]).any())
                self.assertFalse(fields["count"].any())


class AlignmentTests(unittest.TestCase):
    def test_fitted_matches_frozen_and_the_other_conditions_keep_their_constraints(self):
        fps = 30.
        time = np.arange(540) / fps
        lag = 4 / fps

        def shape(seconds):
            return np.sin(2 * np.pi * 1.2 * seconds) + .35 * np.sin(2 * np.pi * 2.17 * seconds + .2)

        segments = [(time[12:-12], shape(time[12:-12]))]
        prediction = -shape(time + lag)
        prediction[140:160] = np.nan
        native = np.ones(len(time), dtype=bool)
        scoring = Evaluation(time, fps, lag_grid(time, segments, fps))
        details = {}
        results = scoring.score(prediction, native, details=details)
        frozen, _, _ = _waveform_metrics(time, np.column_stack((prediction, np.full((len(time), 3), np.nan))),
                                         segments, fps, "A")
        for condition in (NOMINAL, FITTED):
            expected = next(row for row in frozen if row["method"] == "A" and row["alignment"] == condition)
            for key in ("lag_samples", "reference_polarity", "pearson_r", "standardized_mae", "valid_samples"):
                self.assertEqual(results[condition][key], expected[key])
        self.assertEqual((results[FITTED]["lag_samples"], results[FITTED]["reference_polarity"]), (4, -1))
        self.assertEqual((results[REVERSED]["lag_samples"], results[REVERSED]["reference_polarity"]), (0, -1))
        self.assertAlmostEqual(results[REVERSED]["pearson_r"], -results[NOMINAL]["pearson_r"])
        self.assertEqual(results[LAG_ONLY]["reference_polarity"], 1)
        self.assertEqual(results[LAG_ONLY]["valid_samples"], results[FITTED]["valid_samples"])
        np.testing.assert_array_equal(details[f"{NOMINAL}__support"], details[f"{REVERSED}__support"])

    def test_ties_and_negative_signed_objective(self):
        shifts = np.array([-2, -1, 0, 1, 2])
        curve = np.array([.6, -.8, .6, -.8, .5])
        self.assertEqual(shifts[best_lag(shifts, curve, allow_reversal=True)], -1)
        self.assertEqual(shifts[best_lag(shifts, curve, allow_reversal=False)], 0)
        self.assertEqual(shifts[best_lag(shifts, -np.abs(curve), allow_reversal=False)], 2)


if __name__ == "__main__":
    unittest.main()
