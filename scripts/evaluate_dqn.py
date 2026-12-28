"""Evaluate a trained DQN on a verified validation or locked-test partition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import DQN

from forex_ai.data import load_quotes, verify_dataset_manifest
from forex_ai.evaluation import (
    BuyAndHoldPolicy,
    NoTradePolicy,
    RandomPolicy,
    evaluate_policy,
)
from forex_ai.gym_env import GymnasiumQuoteTradingEnv


class DeterministicDQNPolicy:
    def __init__(self, model: DQN) -> None:
        self.model = model

    def __call__(self, observation: np.ndarray) -> int:
        action, _ = self.model.predict(observation, deterministic=True)
        return int(np.asarray(action).item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Saved DQN .zip checkpoint")
    parser.add_argument("--run-metadata", required=True, help="Training run_metadata.json")
    parser.add_argument("--data", required=True, help="validation.parquet or test.parquet")
    parser.add_argument("--manifest", required=True, help="Matching partition manifest")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--partition", choices=["validation", "test"], required=True)
    parser.add_argument(
        "--confirm-final-test", action="store_true",
        help="Required before evaluating the locked final test partition.",
    )
    args = parser.parse_args()

    manifest = verify_dataset_manifest(args.data, args.manifest)
    metadata = json.loads(Path(args.run_metadata).read_text(encoding="utf-8"))
    training_manifest = metadata.get("dataset_manifest") or {}
    extra = manifest.get("extra_metadata") or {}
    model_file = Path(args.model)
    actual_model_sha256 = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if metadata.get("model_sha256") != actual_model_sha256:
        raise ValueError("model checkpoint checksum does not match training run metadata")
    if training_manifest.get("partition") != "train":
        raise ValueError("model metadata does not identify a train-only source partition")
    if extra.get("partition") != args.partition:
        raise ValueError("requested partition does not match the dataset manifest")
    if args.partition == "test" and (
        extra.get("final_test_locked") is not True or not args.confirm_final_test
    ):
        raise ValueError("locked test requires final_test_locked metadata and --confirm-final-test")
    if args.partition == "validation" and extra.get("final_test_locked") is not False:
        raise ValueError("validation manifest is missing expected partition metadata")
    parent_sha = training_manifest.get("parent_dataset_sha256")
    if not isinstance(parent_sha, str) or len(parent_sha) != 64:
        raise ValueError("training run metadata is missing its parent dataset checksum")
    if parent_sha != extra.get("parent_dataset_sha256"):
        raise ValueError("training and evaluation partitions do not share the same parent dataset")
    if training_manifest.get("data_sha256") is None:
        raise ValueError("training run metadata is missing its dataset checksum")

    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    instrument = config_data["data"]["instrument"]
    if training_manifest.get("instrument") != instrument:
        raise ValueError("training dataset instrument does not match config")
    training_environment = metadata.get("environment") or {}
    expected_environment = {
        "initial_balance": float(config_data["environment"]["initial_balance"]),
        "units": float(config_data["environment"]["units"]),
        "lookback": int(config_data["environment"]["lookback"]),
        "commission_quote_per_unit_per_side": float(
            config_data["environment"].get("commission_quote_per_unit_per_side", 0.0)
        ),
        "slippage_price": float(config_data["environment"].get("slippage_price", 0.0)),
    }
    for key, expected in expected_environment.items():
        if training_environment.get(key) != expected:
            raise ValueError(f"evaluation config {key} differs from the training environment")
    if manifest.get("instrument") != instrument:
        raise ValueError("evaluation dataset instrument does not match config")
    quotes = load_quotes(args.data)
    env_cfg = config_data["environment"]
    env = GymnasiumQuoteTradingEnv(
        quotes,
        initial_balance=float(env_cfg["initial_balance"]),
        units=float(env_cfg["units"]),
        lookback=int(env_cfg["lookback"]),
        commission_quote_per_unit_per_side=float(
            env_cfg.get("commission_quote_per_unit_per_side", 0.0)
        ),
        slippage_price=float(env_cfg.get("slippage_price", 0.0)),
        random_start=False,
        episode_length=None,
    )
    model = DQN.load(args.model, env=env, device=str(config_data["agent"].get("device", "auto")))
    metrics = evaluate_policy(env, DeterministicDQNPolicy(model))

    def make_baseline_env() -> GymnasiumQuoteTradingEnv:
        return GymnasiumQuoteTradingEnv(
            quotes,
            initial_balance=float(env_cfg["initial_balance"]),
            units=float(env_cfg["units"]),
            lookback=int(env_cfg["lookback"]),
            commission_quote_per_unit_per_side=float(
                env_cfg.get("commission_quote_per_unit_per_side", 0.0)
            ),
            slippage_price=float(env_cfg.get("slippage_price", 0.0)),
            random_start=False,
            episode_length=None,
        )

    baseline_metrics = {
        "no_trade": evaluate_policy(make_baseline_env(), NoTradePolicy()),
        "buy_and_hold": evaluate_policy(make_baseline_env(), BuyAndHoldPolicy()),
        "random_seed_42": evaluate_policy(make_baseline_env(), RandomPolicy(seed=42)),
    }

    def compact_metrics(values: dict) -> dict:
        return {
            key: value for key, value in values.items()
            if key not in {"equity_curve", "closed_trade_pnls"}
        }

    output = Path(args.output)
    if output.exists():
        raise FileExistsError("refusing to overwrite evaluation results")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "algorithm": "DQN",
        "partition": args.partition,
        "instrument": instrument,
        "model_path": str(model_file),
        "model_sha256": actual_model_sha256,
        "evaluation_dataset_sha256": manifest["sha256"],
        "evaluation_manifest": str(args.manifest),
        "training_dataset_sha256": training_manifest["data_sha256"],
        "metrics": compact_metrics(metrics),
        "baselines": {
            name: compact_metrics(values)
            for name, values in baseline_metrics.items()
        },
        "evaluation_cost_assumptions": {
            "initial_balance_quote_currency": float(env_cfg["initial_balance"]),
            "units": float(env_cfg["units"]),
            "commission_quote_per_unit_per_side": float(
                env_cfg.get("commission_quote_per_unit_per_side", 0.0)
            ),
            "slippage_price": float(env_cfg.get("slippage_price", 0.0)),
            "execution": "next available quote; bid/ask sides",
        },
    }
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "results": str(output),
        "metrics": compact_metrics(metrics),
        "baselines": {
            name: compact_metrics(values)
            for name, values in baseline_metrics.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
