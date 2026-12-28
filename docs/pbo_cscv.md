# Probability of backtest overfitting (PBO) and CSCV

Run scripts/calculate_pbo.py against a completed walk-forward comparison
report. The tool averages the predeclared seeds within each validation fold,
then forms a candidate-model by chronological-validation-fold performance
matrix. It requires at least two candidate models, four even-count
non-overlapping validation folds, complete fold/seed coverage, and finite
values for the selected metric.

Example:

```bash
python scripts/calculate_pbo.py   --walk-forward-report experiments/eurusd-wf-001/walk_forward_report.json   --metric sharpe_ratio   --direction higher   --output experiments/eurusd-wf-001/pbo-sharpe.json
```

CSCV evaluates every unique half/half split of the supplied validation blocks.
For each split it selects the best in-sample candidate and measures that
candidate's out-of-sample rank. PBO is the fraction of splits where the
selected candidate ranks at or below the median out of sample. Use
--direction lower for metrics such as drawdown, where smaller values are
better.

This is a supplementary selection-instability diagnostic, not a profitability
forecast and not a substitute for purged walk-forward validation, realistic
costs, multiple seeds, or a final locked test. It only uses the walk-forward
validation report and explicitly rejects reports marked as having used the
locked test. Results are meaningful only if the candidate set and validation
blocks were predeclared and comparable. It does not replace cross-pair or
real-market validation.
