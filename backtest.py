from __future__ import annotations
from predictive_intelligence_platform import _finite_series, _positive_int, mae, moving_average_forecast

def walk_forward_moving_average(values: list[float], *, window: int, min_train: int | None = None) -> dict:
    data = _finite_series(values)
    _positive_int(window, "window")
    if min_train is not None:
        _positive_int(min_train, "min_train")
    min_train = window if min_train is None else max(min_train, window)
    if len(data) <= min_train:
        raise ValueError("series is too short for backtest")
    actual, predicted, indices = [], [], []
    for i in range(min_train, len(data)):
        prediction = moving_average_forecast(data[:i], window)
        indices.append(i)
        actual.append(data[i])
        predicted.append(float(prediction))
    return {"indices": indices, "actual": actual, "predicted": predicted,
            "mae": mae(actual, predicted), "window": window}

def compare_windows(values: list[float], windows: list[int]) -> list[dict]:
    _finite_series(values)
    if not isinstance(windows, list) or not windows:
        raise ValueError("windows must be a non-empty list")
    for window in windows:
        _positive_int(window, "window")
    if len(set(windows)) != len(windows):
        raise ValueError("windows must be unique")
    results = [walk_forward_moving_average(values, window=window) for window in windows]
    return sorted(results, key=lambda row: (row["mae"], row["window"]))


def select_window_on_training(train: list[float], windows: list[int]) -> dict:
    """Choose a moving-average window using training history only."""
    data = _finite_series(train, "train")
    candidates = compare_windows(data, windows)
    return {"selected_window": candidates[0]["window"], "training_scores": candidates}


def evaluate_holdout(train: list[float], holdout: list[float], *, window: int) -> dict:
    """Rolling-origin holdout evaluation; each forecast sees only past values."""
    history = _finite_series(train, "train")
    future = _finite_series(holdout, "holdout")
    _positive_int(window, "window")
    if len(history) < window:
        raise ValueError("training history must be at least window length")
    actual, predicted, naive = [], [], []
    for value in future:
        predicted.append(float(moving_average_forecast(history, window)))
        naive.append(float(history[-1]))
        actual.append(value)
        history.append(value)
    model_mae = mae(actual, predicted)
    naive_mae = mae(actual, naive)
    skill = None if naive_mae == 0 else 1.0 - model_mae / naive_mae
    return {"actual": actual, "predicted": predicted, "naive_predicted": naive,
            "mae": model_mae, "naive_mae": naive_mae, "skill_vs_naive": skill,
            "window": window, "train_count": len(train), "holdout_count": len(future),
            "evaluation": "rolling_origin_holdout"}


def select_window_on_training(train: list[float], windows: list[int]) -> dict:
    """Choose a moving-average window using training history only."""
    data = _finite_series(train, "train")
    candidates = compare_windows(data, windows)
    return {"selected_window": candidates[0]["window"], "training_scores": candidates}


def evaluate_holdout(train: list[float], holdout: list[float], *, window: int) -> dict:
    """Rolling-origin holdout evaluation; each forecast sees only past values."""
    history = _finite_series(train, "train")
    future = _finite_series(holdout, "holdout")
    _positive_int(window, "window")
    if len(history) < window:
        raise ValueError("training history must be at least window length")
    actual, predicted, naive = [], [], []
    for value in future:
        predicted.append(float(moving_average_forecast(history, window)))
        naive.append(float(history[-1]))
        actual.append(value)
        history.append(value)
    model_mae = mae(actual, predicted)
    naive_mae = mae(actual, naive)
    skill = None if naive_mae == 0 else 1.0 - model_mae / naive_mae
    return {"actual": actual, "predicted": predicted, "naive_predicted": naive,
            "mae": model_mae, "naive_mae": naive_mae, "skill_vs_naive": skill,
            "window": window, "train_count": len(train), "holdout_count": len(future),
            "evaluation": "rolling_origin_holdout"}
