import unittest

from backtest import compare_windows, walk_forward_moving_average, select_window_on_training, evaluate_holdout


class BacktestTests(unittest.TestCase):
    def test_walk_forward_produces_aligned_predictions(self):
        result = walk_forward_moving_average([1, 2, 3, 4, 5], window=2)
        self.assertEqual(result["indices"], [2, 3, 4])
        self.assertEqual(len(result["actual"]), len(result["predicted"]))

    def test_invalid_backtest_windows_and_values_rejected(self):
        with self.assertRaises(ValueError):
            walk_forward_moving_average([1, 2, 3, 4], window=True)
        with self.assertRaises(ValueError):
            walk_forward_moving_average([1, 2, 3, 4], window=1, min_train=0)
        with self.assertRaises(ValueError):
            compare_windows([1, 2, 3, 4], [1, 1])
        with self.assertRaises(ValueError):
            compare_windows([1, float("nan"), 3, 4], [1])


    def test_window_selection_uses_training_only_and_holdout_has_naive_baseline(self):
        train = [10, 11, 10, 12, 11, 12, 11, 13]
        selection = select_window_on_training(train, [2, 3, 4])
        result = evaluate_holdout(train, [13, 14, 12, 15], window=selection["selected_window"])
        self.assertEqual(result["evaluation"], "rolling_origin_holdout")
        self.assertEqual(result["train_count"], len(train))
        self.assertEqual(result["holdout_count"], 4)
        self.assertEqual(len(result["naive_predicted"]), 4)
        self.assertIsNotNone(result["skill_vs_naive"])

    def test_holdout_values_do_not_enter_window_selection(self):
        train = [1, 2, 1, 2, 1, 2]
        selected = select_window_on_training(train, [1, 2, 3])["selected_window"]
        _ = evaluate_holdout(train, [1000, -1000, 1000], window=selected)
        self.assertEqual(selected, select_window_on_training(train, [1, 2, 3])["selected_window"])

    def test_holdout_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_holdout([1, 2], [3], window=3)
        with self.assertRaises(ValueError):
            evaluate_holdout([1, 2, 3], [float("nan")], window=2)

    def test_window_comparison_sorted_by_mae(self):
        rows = compare_windows([1, 2, 3, 4, 5, 6], [1, 2, 3])
        self.assertLessEqual(rows[0]["mae"], rows[-1]["mae"])


if __name__ == "__main__":
    unittest.main()

    def test_holdout_rejects_empty_evaluation_window(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            evaluate_holdout([1, 2, 3], [], window=2)

    def test_holdout_evaluation_does_not_mutate_training_input(self):
        train = [2, 4, 3, 5]
        original = list(train)
        evaluate_holdout(train, [6, 7], window=2)
        self.assertEqual(train, original)
