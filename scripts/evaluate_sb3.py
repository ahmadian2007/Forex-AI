"""Evaluate a frozen DQN, QR-DQN, or PPO model on a verified partition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from forex_ai.data import load_quotes, verify_dataset_manifest
from forex_ai.evaluation_runner import evaluate_sb3_model
from forex_ai.gym_env import GymnasiumQuoteTradingEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["DQN", "QRDQN", "PPO"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-metadata", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--partition", choices=["validation", "test"], required=True)
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--periods-per-year", type=float)
    args = parser.parse_args()

    manifest = verify_dataset_manifest(args.data, args.manifest)
    metadata_path, model_path = Path(args.run_metadata), Path(args.model)
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if metadata.get("model_sha256") != model_sha:
        raise ValueError("model checksum does not match training run metadata")
    if metadata.get("algorithm") != args.algorithm:
        raise ValueError("requested algorithm does not match model metadata")
    train_manifest = metadata.get("dataset_manifest") or {}
    partition_meta = manifest.get("extra_metadata") or {}
    if train_manifest.get("partition") != "train":
        raise ValueError("model metadata must identify a train-only source partition")
    if partition_meta.get("partition") != args.partition:
        raise ValueError("requested partition does not match evaluation dataset manifest")
    if args.partition == "test":
        if partition_meta.get("final_test_locked") is not True or not args.confirm_final_test:
            raise ValueError("locked test requires final_test_locked metadata and --confirm-final-test")
    elif partition_meta.get("final_test_locked") is not False:
        raise ValueError("validation manifest is missing expected partition metadata")
    parent_sha = train_manifest.get("parent_dataset_sha256")
    if not isinstance(parent_sha, str) or parent_sha != partition_meta.get("parent_dataset_sha256"):
        raise ValueError("training and evaluation partitions do not share the same parent dataset")
    if train_manifest.get("data_sha256") is None:
        raise ValueError("training metadata is missing its source dataset checksum")

    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    instrument = config_data["data"]["instrument"]
    if manifest.get("instrument") != instrument or train_manifest.get("instrument") != instrument:
        raise ValueError("training/evaluation instrument does not match config")
    env_cfg = config_data["environment"]
    expected = {
        "initial_balance": float(env_cfg["initial_balance"]),
        "units": float(env_cfg["units"]),
        "lookback": int(env_cfg["lookback"]),
        "commission_quote_per_unit_per_side": float(env_cfg.get("commission_quote_per_unit_per_side", 0.0)),
        "slippage_price": float(env_cfg.get("slippage_price", 0.0)),
    }
    recorded = metadata.get("environment") or {}
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise ValueError(f"evaluation environment {key} differs from training metadata")

    quotes = load_quotes(args.data)
    env = GymnasiumQuoteTradingEnv(
        quotes,
        initial_balance=expected["initial_balance"],
        units=expected["units"],
        lookback=expected["lookback"],
        commission_quote_per_unit_per_side=expected["commission_quote_per_unit_per_side"],
        slippage_price=expected["slippage_price"],
        random_start=False,
        episode_length=None,
    )
    device = str(config_data["agent"].get("device", "auto"))
    if args.algorithm == "DQN":
        from stable_baselines3 import DQN as Algorithm
    elif args.algorithm == "QRDQN":
        from sb3_contrib import QRDQN as Algorithm
    else:
        from stable_baselines3 import PPO as Algorithm
    model = Algorithm.load(str(model_path), env=env, device=device)

    output_dir = Path(args.output_dir)
    report_path = evaluate_sb3_model(
        model, model_path, env, output_dir,
        algorithm=args.algorithm, partition=args.partition,
        periods_per_year=args.periods_per_year,
        allow_locked_test=bool(args.confirm_final_test),
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update({
        "instrument": instrument,
        "training_dataset_sha256": train_manifest["data_sha256"],
        "training_manifest_sha256": train_manifest.get("manifest_sha256"),
        "evaluation_dataset_sha256": manifest["sha256"],
        "evaluation_manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "training_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "environment_assumptions": expected,
        "locked_test_authorized": bool(args.partition == "test" and args.confirm_final_test),
    })
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"evaluation": str(report_path), "model_sha256": model_sha,
                      "partition": args.partition, "algorithm": args.algorithm}, indent=2))


if __name__ == "__main__":
    main()
