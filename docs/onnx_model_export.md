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

Copy `policy.onnx` and `parity_vectors.csv` into the terminal data folder under `MQL5/Files/ForexAI/`. Compile and run `mt5/Scripts/ForexAI_ONNXParityTest.mq5` from MetaEditor/Navigator. Set `InpObservationDim` to the second dimension in `export_manifest.json` (it is `2 * lookback + 4` for observation schema v1). The script loads the ONNX file, configures batch-1 input/output shapes, and checks that MQL5 returns exactly the same integer action for every supplied validation vector. It does not submit orders.

MQL5's official API loads ONNX files relative to `MQL5/Files`, sets tensor shapes before inference, and runs the graph with `OnnxRun`:
- [OnnxCreate](https://www.mql5.com/en/docs/onnx/onnxcreate)
- [OnnxSetInputShape](https://www.mql5.com/en/docs/onnx/onnxsetinputshape)
- [OnnxSetOutputShape](https://www.mql5.com/en/docs/onnx/onnxsetoutputshape)
- [OnnxRun](https://www.mql5.com/en/docs/onnx/onnxrun)
- [MQL5 ONNX runtime and operator restrictions](https://www.mql5.com/en/docs/onnx/onnx_mql5)

**Current gate:** Python/ONNX parity is covered by CI for DQN, QR-DQN and PPO. The MQL5 parity script is implemented but has not been compiled or run in the target MetaEditor/terminal build. The current Strategy Tester bridge remains the baseline EA and does not yet generate the Python observation vector or call this ONNX model. Passing the script only verifies ONNX runtime action parity for supplied vectors; it does not verify tick-feature generation, order execution, or trading performance. No MT5 inference or live trading is approved until all of those separate gates pass.
