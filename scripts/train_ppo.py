"""Train PPO on a verified train-only Parquet partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from forex_ai.data import load_quotes, verify_dataset_manifest
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.ppo_training import PPOConfig, train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_manifest = verify_dataset_manifest(args.train_data, args.manifest)
    split_metadata = data_manifest.get("extra_metadata") or {}
    if split_metadata.get("partition") != "train" or split_metadata.get("final_test_locked") is not False:
        raise ValueError("PPO accepts only a manifest-marked training partition")
    parent_sha = split_metadata.get("parent_dataset_sha256")
    if not isinstance(parent_sha, str) or len(parent_sha) != 64:
        raise ValueError("training partition manifest must identify its parent dataset checksum")
    instrument = config_data["data"]["instrument"]
    if data_manifest.get("instrument") != instrument:
        raise ValueError("config instrument does not match training dataset")

    quotes = load_quotes(args.train_data)
    env_cfg, agent_cfg = config_data["environment"], config_data["agent"]
    seed = int(agent_cfg.get("seed", config_data["project"]["seed"]))
    env = GymnasiumQuoteTradingEnv(
        quotes,
        initial_balance=float(env_cfg["initial_balance"]),
        units=float(env_cfg["units"]),
        lookback=int(env_cfg["lookback"]),
        commission_quote_per_unit_per_side=float(env_cfg.get("commission_quote_per_unit_per_side", 0.0)),
        slippage_price=float(env_cfg.get("slippage_price", 0.0)),
        random_start=bool(env_cfg.get("random_start", True)),
        episode_length=int(env_cfg["episode_length"]) if env_cfg.get("episode_length") is not None else None,
        seed=seed,
    )
    ppo_config = PPOConfig(
        total_timesteps=int(agent_cfg["total_timesteps"]),
        learning_rate=float(agent_cfg["learning_rate"]),
        n_steps=int(agent_cfg.get("n_steps", 512)),
        batch_size=int(agent_cfg.get("batch_size", 64)),
        n_epochs=int(agent_cfg.get("n_epochs", 10)),
        gamma=float(agent_cfg["gamma"]),
        gae_lambda=float(agent_cfg.get("gae_lambda", 0.95)),
        clip_range=float(agent_cfg.get("clip_range", 0.2)),
        ent_coef=float(agent_cfg.get("ent_coef", 0.0)),
        vf_coef=float(agent_cfg.get("vf_coef", 0.5)),
        max_grad_norm=float(agent_cfg.get("max_grad_norm", 0.5)),
        seed=seed,
        device=str(agent_cfg.get("device", "auto")),
        checkpoint_frequency=int(config_data["tracking"]["checkpoint_frequency"]),
    )
    model_path = train_ppo(env, args.output_dir, config=ppo_config, dataset_manifest_path=args.manifest)
    print(json.dumps({
        "model": str(model_path), "algorithm": "PPO", "instrument": instrument,
        "training_partition_sha256": data_manifest["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
