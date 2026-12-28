# Frozen SB3 policy export to ONNX

The ONNX exporter supports deterministic discrete-action policies from DQN,
QR-DQN and PPO. It accepts a frozen model trained from a manifest-marked train
partition, collects parity vectors only from the validation partition, exports
a batch-1 float32 observation to int64 action graph, runs ONNX checker and
ONNX Runtime inference, and requires exact action equality with Python across
all saved validation vectors.

Example:

```bash
python scripts/export_sb3_onnx.py   --algorithm DQN   --model experiments/EURUSD-dqn-001/dqn_final.zip   --run-metadata experiments/EURUSD-dqn-001/run_metadata.json   --validation-data data/datasets/EURUSD/validation.parquet   --validation-manifest data/datasets/EURUSD/validation.parquet.manifest.json   --output-dir experiments/EURUSD-dqn-001/onnx
```

The export manifest records model, train/validation data, source code,
observation schema, action mapping, ONNX operators, dependency versions, and
parity-vector checksums. Python/ONNX parity is necessary but not sufficient
for MT5 deployment. The manifest deliberately marks MQL5 parity as not run.
Before any Strategy Tester inference, the graph must be loaded and evaluated
in the target MT5 build with the exact observation vector and action outputs
compared against the Python reference. Unsupported ONNX operators, shape
differences, float precision changes, or action mismatches block use. The
locked final test is never used for export vectors or parity tuning.
