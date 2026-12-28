"""Frozen SB3 deterministic-action ONNX export with Python parity checks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ACTION_MAPPING = {
    0: "hold_current_position",
    1: "target_long",
    2: "target_short",
    3: "target_flat",
}


def collect_validation_observations(model: Any, env: Any, *, max_vectors: int = 256, seed: int = 0) -> np.ndarray:
    """Collect deterministic model-rollout observations from validation only."""
    if not isinstance(max_vectors, int) or max_vectors <= 0:
        raise ValueError("max_vectors must be a positive integer")
    observation, _ = env.reset(seed=seed)
    vectors: list[np.ndarray] = []
    terminated = truncated = False
    while not (terminated or truncated) and len(vectors) < max_vectors:
        vectors.append(np.asarray(observation, dtype=np.float32).copy())
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, _ = env.step(int(np.asarray(action).reshape(-1)[0]))
    if not vectors:
        raise ValueError("validation environment produced no observations")
    result = np.stack(vectors).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("validation observations contain non-finite values")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_sb3_policy_onnx(
    model: Any, model_artifact_path: str | Path, run_metadata_path: str | Path,
    validation_observations: np.ndarray, validation_dataset_path: str | Path,
    validation_manifest_path: str | Path, output_dir: str | Path, *,
    algorithm: str, opset_version: int = 14, source_commit: str | None = None,
) -> Path:
    """Export a static batch-1 deterministic discrete-action graph and verify parity."""
    try:
        import onnx
        import onnxruntime as ort
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("ONNX export requires optional onnx and onnxruntime dependencies") from exc
    from .data import load_quotes, verify_dataset_manifest, sha256_file
    from .gym_env import GymnasiumQuoteTradingEnv
    from .simulator import OBSERVATION_FEATURE_ORDER, OBSERVATION_SCHEMA_VERSION
    import stable_baselines3
    try:
        import sb3_contrib
        sb3_contrib_version = getattr(sb3_contrib, "__version__", "unknown")
    except ImportError:
        sb3_contrib_version = None

    artifact = Path(model_artifact_path)
    metadata_path = Path(run_metadata_path)
    if not artifact.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("model artifact and run_metadata.json are required")
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    model_sha = _sha256(artifact)
    if metadata.get("algorithm") != algorithm or metadata.get("model_sha256") != model_sha:
        raise ValueError("model algorithm/checksum does not match training metadata")
    recorded_environment = metadata.get("environment") or {}
    if recorded_environment.get("observation_schema_version") != OBSERVATION_SCHEMA_VERSION:
        raise ValueError("model observation schema version does not match the current Forex-AI contract")
    if recorded_environment.get("observation_feature_order") != list(OBSERVATION_FEATURE_ORDER):
        raise ValueError("model observation feature order does not match the current Forex-AI contract")
    train_manifest = metadata.get("dataset_manifest") or {}
    validation_manifest = verify_dataset_manifest(validation_dataset_path, validation_manifest_path)
    validation_extra = validation_manifest.get("extra_metadata") or {}
    if train_manifest.get("partition") != "train":
        raise ValueError("ONNX export requires a model trained from a train partition")
    if validation_extra.get("partition") != "validation" or validation_extra.get("final_test_locked") is not False:
        raise ValueError("ONNX parity vectors may be collected only from validation data")
    parent_sha = train_manifest.get("parent_dataset_sha256")
    if not isinstance(parent_sha, str) or parent_sha != validation_extra.get("parent_dataset_sha256"):
        raise ValueError("training and validation partitions do not share the same parent dataset")
    if validation_manifest.get("instrument") != train_manifest.get("instrument"):
        raise ValueError("training and validation instruments do not match")

    vectors = np.asarray(validation_observations, dtype=np.float32)
    observation_shape = tuple(getattr(model.observation_space, "shape", ()) or ())
    if len(observation_shape) != 1 or vectors.ndim != 2 or vectors.shape[1:] != observation_shape:
        raise ValueError("ONNX export currently supports flat Box observations with matching shape")
    if vectors.shape[0] < 1 or not np.isfinite(vectors).all():
        raise ValueError("at least one finite validation observation is required")
    recorded_environment = metadata["environment"]
    validation_env = GymnasiumQuoteTradingEnv(
        load_quotes(validation_dataset_path),
        initial_balance=float(recorded_environment["initial_balance"]),
        units=float(recorded_environment["units"]),
        lookback=int(recorded_environment["lookback"]),
        commission_quote_per_unit_per_side=float(recorded_environment["commission_quote_per_unit_per_side"]),
        slippage_price=float(recorded_environment["slippage_price"]),
        random_start=False,
        episode_length=None,
    )
    try:
        reproducible_vectors = collect_validation_observations(
            model, validation_env, max_vectors=len(vectors), seed=0,
        )
    finally:
        validation_env.close()
    if not np.array_equal(vectors, reproducible_vectors):
        raise ValueError("parity vectors are not the reproducible deterministic rollout from the supplied validation dataset")
    action_space = model.action_space
    if not hasattr(action_space, "n") or int(action_space.n) != 4:
        raise ValueError("ONNX export requires the four-action Forex-AI discrete action space")
    if algorithm not in {"DQN", "QRDQN", "PPO"}:
        raise ValueError("unsupported SB3 algorithm")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("ONNX export output_dir must be empty")
    onnx_path = destination / "policy.onnx"

    class DeterministicActionModule(nn.Module):
        def __init__(self, policy: Any):
            super().__init__()
            self.policy = policy
        def forward(self, observation):
            action = self.policy._predict(observation, deterministic=True)
            return action.reshape(-1).to(dtype=torch.int64)

    policy = model.policy
    policy.set_training_mode(False)
    wrapper = DeterministicActionModule(policy).eval()
    dummy = torch.from_numpy(vectors[:1].copy())
    torch.onnx.export(
        wrapper, dummy, str(onnx_path), input_names=["observation"],
        output_names=["action"], opset_version=int(opset_version),
        do_constant_folding=True, dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    if input_name != "observation" or output_name != "action":
        raise RuntimeError("ONNX input/output names differ from the MQL5 inference contract")

    expected_actions: list[int] = []
    onnx_actions: list[int] = []
    for vector in vectors:
        expected, _ = model.predict(vector, deterministic=True)
        expected_action = int(np.asarray(expected).reshape(-1)[0])
        actual = session.run([output_name], {input_name: vector.reshape(1, -1)})[0]
        actual_action = int(np.asarray(actual).reshape(-1)[0])
        expected_actions.append(expected_action)
        onnx_actions.append(actual_action)
    if expected_actions != onnx_actions:
        mismatch = next(i for i, pair in enumerate(zip(expected_actions, onnx_actions)) if pair[0] != pair[1])
        raise RuntimeError(f"Python/ONNX action parity failed at validation vector {mismatch}")

    vectors_path = destination / "parity_vectors.npz"
    np.savez_compressed(vectors_path, observations=vectors, expected_actions=np.asarray(expected_actions, dtype=np.int64))
    csv_vectors_path = destination / "parity_vectors.csv"
    with csv_vectors_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\\n")
        writer.writerow(["expected_action"] + [f"observation_{index}" for index in range(vectors.shape[1])])
        for vector, action in zip(vectors, expected_actions):
            writer.writerow([action] + [format(float(value), ".9g") for value in vector])
    mt5_set_path = destination / "mt5_parity_inputs.set"
    mt5_set_path.write_text(
        f"InpRunId=onnx-parity\\n"
        f"InpModelFile=ForexAI\\\\policy.onnx\\n"
        f"InpVectorsFile=ForexAI\\\\parity_vectors.csv\\n"
        f"InpExpectedModelSha256={_sha256(onnx_path)}\\n"
        f"InpExpectedVectorsSha256={_sha256(csv_vectors_path)}\\n"
        f"InpExpectedVectorCount={len(vectors)}\\n"
        f"InpObservationDim={vectors.shape[1]}\\n",
        encoding="utf-8",
    )
    graph_ops = sorted({node.op_type for node in onnx_model.graph.node})
    manifest = {
        "schema_version": 1, "algorithm": algorithm,
        "model_artifact": artifact.name, "model_sha256": model_sha,
        "training_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "training_dataset_sha256": train_manifest.get("data_sha256"),
        "training_manifest_sha256": train_manifest.get("manifest_sha256"),
        "validation_dataset_sha256": validation_manifest["sha256"],
        "validation_manifest_sha256": sha256_file(validation_manifest_path),
        "parent_dataset_sha256": parent_sha, "instrument": validation_manifest["instrument"],
        "source_commit": source_commit or metadata.get("code_revision"),
        "onnx_file": onnx_path.name, "onnx_sha256": _sha256(onnx_path),
        "onnx_opset": int(opset_version), "onnx_graph_operators": graph_ops,
        "input": {"name": input_name, "dtype": "float32", "shape": [1, int(vectors.shape[1])]},
        "output": {"name": output_name, "dtype": "int64", "shape": [1]},
        "input_name": input_name, "output_name": output_name,
        "input_shape": [1, int(vectors.shape[1])], "output_shape": [1],
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "observation_feature_order": list(OBSERVATION_FEATURE_ORDER),
        "action_mapping": {str(key): value for key, value in ACTION_MAPPING.items()},
        "parity_vectors_file": vectors_path.name, "parity_vectors_sha256": _sha256(vectors_path),
        "mql5_parity_vectors_csv": csv_vectors_path.name, "mql5_parity_vectors_csv_sha256": _sha256(csv_vectors_path),
        "mt5_parity_set_file": mt5_set_path.name, "mt5_parity_set_sha256": _sha256(mt5_set_path),
        "python_onnx_parity": {"status": "passed", "vector_count": int(len(vectors)), "mismatch_count": 0, "validation_rollout_seed": 0},
        "mql5_parity": {"status": "not_run", "required_before_tester_inference": True},
        "locked_test_used": False,
        "versions": {"torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
                     "sb3_contrib": sb3_contrib_version, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
    }
    manifest_path = destination / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest_path
