"""Export a frozen DQN, QR-DQN or PPO policy to ONNX with validation parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from forex_ai.data import load_quotes, verify_dataset_manifest
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.training import validate_observation_schema
from forex_ai.onnx_export import collect_validation_observations, export_sb3_policy_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["DQN", "QRDQN", "PPO"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-metadata", required=True)
    parser.add_argument("--validation-data", required=True)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-vectors", type=int, default=256)
    parser.add_argument("--opset", type=int, default=14)
    args = parser.parse_args()

    manifest = verify_dataset_manifest(args.validation_data, args.validation_manifest)
    extra = manifest.get("extra_metadata") or {}
    if extra.get("partition") != "validation" or extra.get("final_test_locked") is not False:
        raise ValueError("ONNX parity vectors may be collected only from validation data")
    metadata = json.loads(Path(args.run_metadata).read_text(encoding="utf-8"))
    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    env_cfg = config_data["environment"]
    environment = {
        "initial_balance": float(env_cfg["initial_balance"]),
        "units": float(env_cfg["units"]),
        "lookback": int(env_cfg["lookback"]),
        "commission_quote_per_unit_per_side": float(env_cfg.get("commission_quote_per_unit_per_side", 0.0)),
        "slippage_price": float(env_cfg.get("slippage_price", 0.0)),
    }
    for key, value in environment.items():
        if (metadata.get("environment") or {}).get(key) != value:
            raise ValueError(f"validation environment {key} differs from training metadata")
    quotes = load_quotes(args.validation_data)
    env = GymnasiumQuoteTradingEnv(quotes, **environment, random_start=False, episode_length=None)
    validate_observation_schema(metadata.get("environment") or {}, env)
    if args.algorithm == "DQN":
        from stable_baselines3 import DQN as Algorithm
    elif args.algorithm == "QRDQN":
        from sb3_contrib import QRDQN as Algorithm
    else:
        from stable_baselines3 import PPO as Algorithm
    try:
        model_path = Path(args.model)
        model = Algorithm.load(str(model_path), env=env, device=str(config_data["agent"].get("device", "auto")))
        vectors = collect_validation_observations(model, env, max_vectors=args.max_vectors)
        manifest_path = export_sb3_policy_onnx(
            model, model_path, args.run_metadata, vectors,
            args.validation_data, args.validation_manifest, args.output_dir,
            algorithm=args.algorithm, opset_version=args.opset,
            source_commit=metadata.get("code_revision"),
        )
    finally:
        env.close()
    print(json.dumps({"export_manifest": str(manifest_path), "validation_dataset_sha256": manifest["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
