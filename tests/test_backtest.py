import unittest

from backtest import compare_windows, select_window_then_test, walk_forward_moving_average


class BacktestTests(unittest.TestCase):
    def test_walk_forward_produces_aligned_predictions(self):
        result = walk_forward_moving_average([1, 2, 3, 4, 5], window=2)
        self.assertEqual(result["indices"], [2, 3, 4])
        self.assertEqual(len(result["actual"]), len(result["predicted"]))

    def test_invalid_windows_and_non_finite_series_are_rejected(self):
        with self.assertRaises(ValueError):
            walk_forward_moving_average([1, 2, float("nan"), 4], window=2)
        with self.assertRaises(ValueError):
            walk_forward_moving_average([1, 2, 3], window=True)
        with self.assertRaises(ValueError):
            compare_windows([1, 2, 3, 4], [])
        with self.assertRaises(ValueError):
            compare_windows([1, 2, 3, 4], [2, 2])

    def test_window_comparison_sorted_by_mae(self):
        rows = compare_windows([1, 2, 3, 4, 5, 6], [1, 2, 3])
        self.assertLessEqual(rows[0]["mae"], rows[-1]["mae"])

    def test_window_selection_uses_earlier_segment_and_later_holdout(self):
        values = [float(i) for i in range(1, 31)]
        result = select_window_then_test(values, [2, 3, 4], selection_fraction=0.7)
        self.assertEqual(result["selection_split_index"], 21)
        self.assertEqual(result["holdout"]["indices"], list(range(21, 30)))
        self.assertIn(result["selected_window"], [2, 3, 4])
        self.assertEqual(len(result["holdout"]["actual"]), 9)

    def test_selection_rejects_short_series_and_invalid_fraction(self):
        with self.assertRaises(ValueError):
            select_window_then_test([1, 2, 3], [2])
        with self.assertRaises(ValueError):
            select_window_then_test(list(range(20)), [2], selection_fraction=1.0)


if __name__ == "__main__":
    unittest.main()
