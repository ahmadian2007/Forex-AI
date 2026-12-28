# Deterministic model evaluation

Use `forex_ai.evaluation_runner.evaluate_sb3_model` to evaluate any
Stable-Baselines3-compatible policy (including DQN and QR-DQN) on a full,
chronological validation partition. Both algorithms use the same evaluator;
construct each environment from the exact same quote partition and execution
cost settings to make comparisons meaningful.

The evaluator requires:

- A frozen model artifact whose SHA-256 is recorded.
- A deterministic full-partition environment (`random_start=False`,
  `episode_length=None`).
- Explicit partition identity (`validation` or `test`).
- An empty output directory to prevent accidental overwrite.
- Explicit `allow_locked_test=True` before evaluating the locked test set.

It records the complete equity curve, action counts, environment metadata,
model hash, episode completion flags, and shared performance metrics in
`evaluation.json`.

This first evaluator is intentionally single-episode and single-partition.
Walk-forward fold orchestration, multiple seeds, deal-level profit factor,
and model selection reports remain future work. Do not select models using
locked-test results. Ensure the source simulator's costs are realistic before
interpreting the output; the current simulator is not a broker emulator.


The shared SB3 evaluator also derives closed-trade PnL from simulator open/close events, tracks turnover, exposure and holding duration, and records total commission. Infinite profit factor (positive gross profit with no recorded losses) is represented as a null numeric value plus a `profit_factor_status=unbounded_no_losses` marker, keeping JSON standards-compliant. A run with no closed trades is explicitly marked `no_closed_trades`.
