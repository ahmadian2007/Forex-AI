# Walk-forward validation

The `forex_ai.walk_forward` module plans expanding- or rolling-window folds
from a UTC-indexed development dataset. It uses unique timestamps as the unit
of partitioning, keeps tied quote events together, and supports a purge gap
between each training window and its validation window.

Example:

```python
folds = build_walk_forward_folds(
    development_quotes,
    initial_train_size=100_000,
    validation_size=20_000,
    step_size=20_000,
    purge_bars=500,
    expanding=True,
)
```

Sizes and purge gaps count unique timestamp groups, not raw rows. For each
fold, train a fresh model only on `fold.train`, then evaluate the frozen
candidate on `fold.validation` with the same execution assumptions used for
other algorithms. Repeat across multiple predeclared seeds. Do not reuse a
replay buffer across folds, and do not use the locked final-test partition in
fold construction, tuning, or model selection.

`aggregate_fold_metrics` summarizes common finite numeric metrics across
folds; it does not pool equity curves or imply statistical independence.
`write_walk_forward_report` writes an immutable comparison artifact tied to
the development dataset checksum and explicitly records that locked test was
not used. This module plans and reports folds; model training orchestration
and cross-seed statistical analysis remain caller responsibilities.
