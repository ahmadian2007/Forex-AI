# Frozen SB3 policy export and MT5 runtime parity

Install optional dependencies:

```bash
pip install -r requirements-onnx.txt
```

Export a frozen model using a train-only run manifest and validation partition:

```bash
python scripts/export_sb3_onnx.py --algorithm DQN --model experiments/run/dqn_final.zip --run-metadata experiments/run/run_metadata.json --validation-data data/EURUSD/validation.parquet --validation-manifest data/EURUSD/validation.parquet.manifest.json --output-dir exports/EURUSD-dqn
```

Supported algorithms are DQN, QR-DQN and PPO. The exporter checks model and dataset hashes, requires matching train/validation parent lineage, verifies the observation schema, and replays the deterministic policy on a reproducible validation-only rollout. It exports a static batch-1 graph with float32 input `observation` and int64 output `action`, then requires exact Python-versus-ONNX action equality for every parity vector.

Each export contains:
- `policy.onnx`: frozen deterministic action graph.
- `export_manifest.json`: hashes, versions, ONNX opset/operators, tensor names/shapes/dtypes, observation schema, action mapping, and parity status.
- `parity_vectors.npz`: NumPy validation vectors and expected Python actions.
- `parity_vectors.csv`: CSV suitable for the MQL5 runtime parity script.

## MQL5 runtime parity test

On Windows, prepare the terminal data folder and a script preset with the verified files and hashes:

```powershell
python scripts/prepare_mt5_onnx_parity.py --export-dir exports/EURUSD-dqn --terminal-data-dir "[MT5_DATA_FOLDER]" --run-id eurusd-dqn-onnx-001
```

This copies the model and CSV vectors to `MQL5/Files/ForexAI/` and creates a preset in `MQL5/Presets/`. Compile and run `mt5/Scripts/ForexAI_ONNXParityTest.mq5` from MetaEditor/Navigator, loading that preset. The script checks tensor names, configures batch-1 input/output shapes, runs every declared vector on CPU, and writes a machine-readable `parity_result.csv` without submitting orders.

After the run, verify the result against the actual copied files:

```powershell
python scripts/verify_mt5_onnx_parity.py --export-dir exports/EURUSD-dqn --result-csv "[MT5_DATA_FOLDER]\\MQL5\\Files\\ForexAI\\parity_result.csv" --model-file "[MT5_DATA_FOLDER]\\MQL5\\Files\\ForexAI\\policy.onnx" --vectors-file "[MT5_DATA_FOLDER]\\MQL5\\Files\\ForexAI\\parity_vectors.csv" --preparation-manifest exports/EURUSD-dqn/mt5_parity_preparation_eurusd-dqn-onnx-001.json --output exports/EURUSD-dqn/mt5_parity_verification.json
```

MQL5's official API loads ONNX files relative to `MQL5/Files`, sets tensor shapes before inference, and runs the graph with `OnnxRun`:
- [OnnxCreate](https://www.mql5.com/en/docs/onnx/onnxcreate)
- [OnnxSetInputShape](https://www.mql5.com/en/docs/onnx/onnxsetinputshape)
- [OnnxSetOutputShape](https://www.mql5.com/en/docs/onnx/onnxsetoutputshape)
- [OnnxRun](https://www.mql5.com/en/docs/onnx/onnxrun)
- [MQL5 ONNX runtime and operator restrictions](https://www.mql5.com/en/docs/onnx/onnx_mql5)

**Current gate:** Python/ONNX parity is covered by CI for DQN, QR-DQN and PPO. The MQL5 parity script is implemented but has not been compiled or run in the target MetaEditor/terminal build. The current Strategy Tester bridge remains the baseline EA and does not yet generate the Python observation vector or call this ONNX model. Passing the script only verifies ONNX runtime action parity for supplied vectors; it does not verify tick-feature generation, order execution, or trading performance. No MT5 inference or live trading is approved until all of those separate gates pass.

## Preparing and verifying an MT5 parity run

The preparation command copies only the hash-verified model and vector CSV into
the selected terminal data folder and writes a uniquely named .set preset.
It does not launch MetaTrader or run the script:

```powershell
python scripts/prepare_mt5_onnx_parity.py --export-dir exports/EURUSD-dqn --terminal-data-dir "[MT5 terminal data folder]" --run-id eurusd-dqn-parity-001
```

Compile mt5/Scripts/ForexAI_ONNXParityTest.mq5 in the target MetaEditor
build, open the script's Inputs, and load the generated preset from
MQL5/Presets/ForexAI_ONNXParityTest-eurusd-dqn-parity-001.set. Run the script
from Navigator. It verifies the ONNX and CSV SHA-256 values before loading the
model, checks the CSV header and observation dimension, and records the actual
terminal build and exact action-match counts in
MQL5/Files/ForexAI/parity_result.csv.

After copying that result CSV to a known path, verify it against the original
export and the exact files present in the terminal:

```powershell
python scripts/verify_mt5_onnx_parity.py --export-dir exports/EURUSD-dqn --result-csv "[path to parity_result.csv]" --model-file "[MT5 data folder]/MQL5/Files/ForexAI/policy.onnx" --vectors-file "[MT5 data folder]/MQL5/Files/ForexAI/parity_vectors.csv" --output exports/EURUSD-dqn/mt5_parity_verified.json --preparation-manifest exports/EURUSD-dqn/mt5_parity_preparation_eurusd-dqn-parity-001.json
```

The Python verifier independently hashes the copied files and rejects an
incorrect run ID, terminal build, tensor contract, vector count, action
mismatch, error status, or preparation/export lineage mismatch. The MQL5
parity script is non-trading. A pass validates only the ONNX runtime for the
supplied observations; the EA still needs exact live-tick feature generation
and order/accounting parity before Strategy Tester inference.