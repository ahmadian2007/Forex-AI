# Validation-only execution-cost stress testing

Use `scripts/stress_test_sb3.py` to evaluate one frozen DQN, QR-DQN, or PPO
artifact across wider-spread, higher-commission, and greater-slippage
scenarios. The script requires a verified validation partition and matching
training/evaluation parent-dataset lineage. It does not load the locked test.

Example (uses the built-in base, moderate, and severe scenarios):

```bash
python scripts/stress_test_sb3.py \
  --algorithm DQN \
  --model experiments/EURUSD-dqn-001/dqn_final.zip \
  --run-metadata experiments/EURUSD-dqn-001/run_metadata.json \
  --data data/datasets/EURUSD/validation.parquet \
  --manifest data/datasets/EURUSD/validation.parquet.manifest.json \
  --output-dir experiments/EURUSD-dqn-001/cost-stress
```

To provide custom scenarios, repeat `--scenario` with
`name:spread_multiplier:commission_multiplier:slippage_multiplier`, for
example `--scenario wider:2:1.5:2`.

All scenarios use the same frozen model and chronological validation quotes;
only execution-cost assumptions change. Scenario reports retain model and
dataset hashes, cost assumptions, equity curves, and baseline comparisons.
The base scenario uses the configured costs. Multipliers below one are not
accepted, so this workflow is a conservative stress test rather than a way to
make historical performance look better.

This does not replace broker calibration. Swap/rollover, account-currency
conversion, margin, stop-out, liquidity, partial fills, market impact, and
broker-specific execution constraints are not yet fully represented by the
Python simulator. Do not interpret these scenarios as live-performance
estimates or use them to select on the locked test.


If the configured base commission or slippage is zero, a multiplier alone cannot create a cost shock. Custom scenarios may append absolute commission and slippage additions using `name:spread_multiplier:commission_multiplier:slippage_multiplier:commission_add_quote_per_unit_per_side:slippage_add_price`. Each scenario also writes the transformed validation quotes and a manifest linked to the original validation partition; evaluation hashes refer to the transformed data actually replayed.
