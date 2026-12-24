from __future__ import annotations

from math import isfinite

from predictive_intelligence_platform import mae, moving_average_forecast


def walk_forward_moving_average(
    values: list[float],
    *,
    window: int,
    min_train: int | None = None,
) -> dict:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be an integer >= 1")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) for value in values):
        raise ValueError("values must contain only finite numbers")
    if min_train is not None and (isinstance(min_train, bool) or not isinstance(min_train, int) or min_train < 1):
        raise ValueError("min_train must be an integer >= 1")
    min_train = window if min_train is None else max(min_train, window)
    if len(values) <= min_train:
        raise ValueError("series is too short for backtest")

    actual: list[float] = []
    predicted: list[float] = []
    indices: list[int] = []

    for i in range(min_train, len(values)):
        history = values[:i]
        prediction = moving_average_forecast(history, window)
        indices.append(i)
        actual.append(float(values[i]))
        predicted.append(float(prediction))

    return {
        "indices": indices,
        "actual": actual,
        "predicted": predicted,
        "mae": mae(actual, predicted),
        "window": window,
    }


def compare_windows(values: list[float], windows: list[int]) -> list[dict]:
    if not windows:
        raise ValueError("windows must not be empty")
    if any(isinstance(window, bool) or not isinstance(window, int) or window < 1 for window in windows):
        raise ValueError("every window must be an integer >= 1")
    if len(windows) != len(set(windows)):
        raise ValueError("windows must be unique")
    results = [
        walk_forward_moving_average(values, window=window)
        for window in windows
    ]
    return sorted(results, key=lambda row: (row["mae"], row["window"]))



def select_window_then_test(
    values: list[float],
    windows: list[int],
    *,
    selection_fraction: float = 0.7,
) -> dict:
    """Select a moving-average window on an earlier segment and score once on a later holdout.

    The holdout segment is never used to choose the window. Predictions remain
    one-step-ahead and may use observations available before each prediction.
    """
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) for value in values):
        raise ValueError("values must contain only finite numbers")
    if not windows or any(isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in windows):
        raise ValueError("windows must be non-empty positive integers")
    if len(windows) != len(set(windows)):
        raise ValueError("windows must be unique")
    if isinstance(selection_fraction, bool) or not isinstance(selection_fraction, (int, float)) or not isfinite(selection_fraction) or not 0.5 <= selection_fraction < 1:
        raise ValueError("selection_fraction must be in [0.5, 1)")
    split = int(len(values) * selection_fraction)
    largest_window = max(windows)
    if split <= largest_window or len(values) - split < 1:
        raise ValueError("series is too short for selection and holdout")

    selection = compare_windows(values[:split], windows)
    chosen = selection[0]["window"]
    actual: list[float] = []
    predicted: list[float] = []
    indices: list[int] = []
    for index in range(split, len(values)):
        history = values[:index]
        predicted.append(float(moving_average_forecast(history, chosen)))
        actual.append(float(values[index]))
        indices.append(index)
    return {
        "selected_window": chosen,
        "selection_mae": selection[0]["mae"],
        "holdout": {
            "indices": indices,
            "actual": actual,
            "predicted": predicted,
            "mae": mae(actual, predicted),
        },
        "selection_split_index": split,
        "candidate_windows": list(windows),
    }
