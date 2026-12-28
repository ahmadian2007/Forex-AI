"""Run validation-only spread, commission and slippage stress tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from forex_ai.cost_stress import evaluate_sb3_cost_stress
from forex_ai.data import load_quotes, sha256_file, verify_dataset_manifest
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.training import validate_observation_schema


def parse_scenario(value: str) -> dict:
    parts = value.split(":")
    if len(parts) not in (4, 5, 6):
        raise argparse.ArgumentTypeError(
            "scenario must be name:spread_multiplier:commission_multiplier:slippage_multiplier"
            "[:commission_add_quote_per_unit_per_side[:slippage_add_price]]"
        )
    try:
        return {
            "name": parts[0],
            "spread_multiplier": float(parts[1]),
            "commission_multiplier": float(parts[2]),
            "slippage_multiplier": float(parts[3]),
            "commission_add_quote_per_unit_per_side": float(parts[4]) if len(parts) >= 5 else 0.0,
            "slippage_add_price": float(parts[5]) if len(parts) == 6 else 0.0,
        }
    except ValueError as exc:
        raise argparse.ArgumentTypeError("scenario multipliers must be numeric") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["DQN", "QRDQN", "PPO"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-metadata", required=True)
    parser.add_argument("--data", required=True, help="Validation partition only")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scenario", action="append", type=parse_scenario, dest="scenarios")
    args = parser.parse_args()

    manifest = verify_dataset_manifest(args.data, args.manifest)
    extra = manifest.get("extra_metadata") or {}
    if extra.get("partition") != "validation" or extra.get("final_test_locked") is not False:
        raise ValueError("cost stress evaluation accepts only the manifest-marked validation partition")
    metadata_bytes = Path(args.run_metadata).read_bytes()
    metadata = json.loads(metadata_bytes)
    model_path = Path(args.model)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if metadata.get("algorithm") != args.algorithm or metadata.get("model_sha256") != model_sha:
        raise ValueError("model algorithm or checksum does not match training metadata")
    train_manifest = metadata.get("dataset_manifest") or {}
    if train_manifest.get("partition") != "train" or not train_manifest.get("data_sha256"):
        raise ValueError("model metadata must identify a checksummed train-only source partition")
    parent_sha = train_manifest.get("parent_dataset_sha256")
    if not isinstance(parent_sha, str) or len(parent_sha) != 64:
        raise ValueError("training metadata is missing its parent dataset checksum")
    if parent_sha != extra.get("parent_dataset_sha256"):
        raise ValueError("training and validation partitions do not share the same parent dataset")
    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    instrument = config_data["data"]["instrument"]
    if manifest.get("instrument") != instrument or train_manifest.get("instrument") != instrument:
        raise ValueError("training/evaluation instrument does not match config")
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
            raise ValueError(f"cost stress environment {key} differs from training metadata")
    quotes = load_quotes(args.data)
    base_env = GymnasiumQuoteTradingEnv(
        quotes, **environment, random_start=False, episode_length=None,
    )
    if args.algorithm == "DQN":
        from stable_baselines3 import DQN as Algorithm
    elif args.algorithm == "QRDQN":
        from sb3_contrib import QRDQN as Algorithm
    else:
        from stable_baselines3 import PPO as Algorithm
    try:
        model = Algorithm.load(str(model_path), env=base_env, device=str(config_data["agent"].get("device", "auto")))
    finally:
        base_env.close()
    scenarios = args.scenarios or [
        {"name": "base", "spread_multiplier": 1.0, "commission_multiplier": 1.0, "slippage_multiplier": 1.0},
        {"name": "moderate", "spread_multiplier": 1.5, "commission_multiplier": 1.5, "slippage_multiplier": 1.5},
        {"name": "severe", "spread_multiplier": 2.0, "commission_multiplier": 2.0, "slippage_multiplier": 2.0},
    ]
    report = evaluate_sb3_cost_stress(
        model, model_path, quotes, environment, scenarios, args.output_dir,
        algorithm=args.algorithm,
        provenance={
            "validation_dataset_sha256": manifest["sha256"],
            "validation_manifest_sha256": sha256_file(args.manifest),
            "training_dataset_sha256": train_manifest["data_sha256"],
            "training_manifest_sha256": train_manifest.get("manifest_sha256"),
            "training_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            "parent_dataset_sha256": extra["parent_dataset_sha256"],
        },
        dataset_path=args.data,
        dataset_manifest_path=args.manifest,
    )
    print(json.dumps({"report": str(report), "model_sha256": model_sha,
                      "validation_dataset_sha256": manifest["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
