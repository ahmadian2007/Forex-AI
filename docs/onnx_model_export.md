# Frozen SB3 policy export and MT5 ONNX runtime parity

## Python export

The exporter supports deterministic discrete-action policies from DQN,
QR-DQN and PPO. It accepts a frozen model trained from a manifest-marked train
partition, collects parity vectors only from the validation partition, exports
a batch-1 float32 observation to int64 action graph, runs ONNX checker and
ONNX Runtime inference, and requires exact action equality with Python across
all saved validation vectors.

Install the optional dependencies:

```bash
pip install -r requirements-onnx.txt
```

Export a model:

```bash
python scripts/export_sb3_onnx.py \
  --algorithm DQN \
  --model experiments/EURUSD-dqn-001/dqn_final.zip \
  --run-metadata experiments/EURUSD-dqn-001/run_metadata.json \
  --validation-data data/datasets/EURUSD/validation.parquet \
  --validation-manifest data/datasets/EURUSD/validation.parquet.manifest.json \
  --output-dir experiments/EURUSD-dqn-001/onnx
```

The export directory contains the ONNX graph, immutable export manifest,
NumPy parity vectors, a CSV of golden observations/actions for MT5, and a
MetaTrader script input preset. The manifest records model, train/validation
data, source code, observation schema, action mapping, ONNX operators,
dependency versions, and Python/ONNX parity results. The locked test is not
used for export vectors or parity tuning.

## MQL5 runtime parity

The non-trading MQL5 script at
mt5/Scripts/ForexAI_ONNXParityTest.mq5 runs the frozen ONNX graph against
the golden validation vectors. It checks tensor names and shapes, hashes
the actual model and vector files with SHA-256, runs ONNX inference on CPU,
and writes a machine-readable result. It does not submit orders or generate
market observations; it validates the target MT5 ONNX runtime only.

Prepare the target terminal data folder on Windows:

```powershell
python scripts/prepare_mt5_onnx_parity.py --export-dir experiments/EURUSD-dqn-001/onnx --terminal-data-dir "[MT5_DATA_FOLDER]" --run-id eurusd-dqn-onnx-001
```

This copies the model and golden-vector CSV into MQL5/Files/ForexAI/ and
writes a run-specific input preset under MQL5/Presets/. Compile the MQL5
script in MetaEditor, open it from Navigator, load the generated preset, and
run it. The result is written to MQL5/Files/ForexAI/parity_result.csv.

Verify the result against the actual copied files and preparation manifest:

```powershell
python scripts/verify_mt5_onnx_parity.py \
  --export-dir experiments/EURUSD-dqn-001/onnx \
  --result-csv "[MT5_DATA_FOLDER]/MQL5/Files/ForexAI/parity_result.csv" \
  --model-file "[MT5_DATA_FOLDER]/MQL5/Files/ForexAI/policy.onnx" \
  --vectors-file "[MT5_DATA_FOLDER]/MQL5/Files/ForexAI/parity_vectors.csv" \
  --preparation-manifest experiments/EURUSD-dqn-001/onnx/mt5_parity_preparation_eurusd-dqn-onnx-001.json \
  --output experiments/EURUSD-dqn-001/onnx/mt5_parity_verification.json
```

The Python verifier checks the MQL5-reported hashes, re-hashes the copied
files, verifies vector count, zero mismatches, tensor names, observation
dimension, terminal build and run identity, then writes a separate immutable
verification report. Remove a previous parity_result.csv before preparing a
new run; preparation refuses to reuse stale results or overwrite existing
terminal model/vector files.

## Deployment boundary

Python/ONNX parity and MQL5 ONNX-runtime parity are separate gates. Passing the
MQL5 script proves only that the target terminal can execute the exported
network and return the same actions for the supplied golden observations. It
does not prove that an EA constructs the same observation vector from live
or historical market data. The market-to-observation implementation and its
feature-level parity tests must be completed before ONNX inference is connected
to a trading EA. The MQL5 script has not yet been compiled or run on the
WMMARKETS terminal; no MT5 deployment or live trading is approved.
