# Backtest protocol

## Current baseline

The toolkit implements simple moving-average and exponential-smoothing forecasts. These are transparent baselines, not a trained predictive model.

## Rolling-origin evaluation

- Select the moving-average window using training history only (select_window_on_training).
- Evaluate on a separate holdout sequence (evaluate_holdout).
- At each holdout step, predict from prior observations only, then append the observed value for the next forecast.
- Compare against a last-observation naive baseline and report MAE and skill relative to that baseline.
- Do not tune the window on the holdout or report the holdout as an independent validation set if it was used for selection.

No external real-world dataset, model training, or deployment is included in this baseline suite. Any generated examples must be labeled synthetic and must not be presented as operational forecasting evidence.
