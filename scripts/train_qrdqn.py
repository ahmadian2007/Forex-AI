"""Train QR-DQN on a verified train-only Parquet partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from forex_ai.data import load_quotes, verify_dataset_manifest
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.qrdqn_training import QRDQNConfig, train_qrdqn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", required=True, help="train.parquet from split_dataset.py")
    parser.add_argument("--manifest", required=True, help="Matching train manifest")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--resume-replay-buffer")
    parser.add_argument("--resume-metadata")
    args = parser.parse_args()

    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_manifest = verify_dataset_manifest(args.train_data, args.manifest)
    split_metadata = data_manifest.get("extra_metadata") or {}
    if split_metadata.get("partition") != "train":
        raise ValueError("QR-DQN accepts only a manifest-marked training partition")
    if split_metadata.get("final_test_locked") is not False:
        raise ValueError("training manifest is missing the expected split metadata")
    parent_sha = split_metadata.get("parent_dataset_sha256")
    if not isinstance(parent_sha, str) or len(parent_sha) != 64:
        raise ValueError("training partition manifest must identify its parent dataset checksum")

    instrument = config_data["data"]["instrument"]
    if data_manifest.get("instrument") != instrument:
        raise ValueError(
            f"config instrument {instrument} does not match dataset {data_manifest.get('instrument')}"
        )

    quotes = load_quotes(args.train_data)
    env_cfg = config_data["environment"]
    agent_cfg = config_data["agent"]
    seed = int(agent_cfg.get("seed", config_data["project"]["seed"]))
    env = GymnasiumQuoteTradingEnv(
        quotes,
        initial_balance=float(env_cfg["initial_balance"]),
        units=float(env_cfg["units"]),
        lookback=int(env_cfg["lookback"]),
        commission_quote_per_unit_per_side=float(
            env_cfg.get("commission_quote_per_unit_per_side", 0.0)
        ),
        slippage_price=float(env_cfg.get("slippage_price", 0.0)),
        random_start=bool(env_cfg.get("random_start", True)),
        episode_length=(
            int(env_cfg["episode_length"])
            if env_cfg.get("episode_length") is not None else None
        ),
        seed=seed,
    )
    qrdqn_config = QRDQNConfig(
        total_timesteps=int(agent_cfg["total_timesteps"]),
        learning_rate=float(agent_cfg["learning_rate"]),
        buffer_size=int(agent_cfg["buffer_size"]),
        learning_starts=int(agent_cfg["learning_starts"]),
        batch_size=int(agent_cfg["batch_size"]),
        gamma=float(agent_cfg["gamma"]),
        train_freq=int(agent_cfg["train_frequency"]),
        gradient_steps=int(agent_cfg["gradient_steps"]),
        target_update_interval=int(agent_cfg["target_update_interval"]),
        exploration_fraction=float(agent_cfg["exploration_fraction"]),
        exploration_initial_eps=float(agent_cfg.get("exploration_initial_eps", 1.0)),
        exploration_final_eps=float(agent_cfg["exploration_final_eps"]),
        n_quantiles=int(agent_cfg.get("n_quantiles", 50)),
        seed=seed,
        device=str(agent_cfg.get("device", "auto")),
        checkpoint_frequency=int(config_data["tracking"]["checkpoint_frequency"]),
    )
    model_path = train_qrdqn(
        env,
        args.output_dir,
        config=qrdqn_config,
        dataset_manifest_path=args.manifest,
        resume_checkpoint=args.resume_checkpoint,
        resume_replay_buffer=args.resume_replay_buffer,
        resume_metadata_path=args.resume_metadata,
    )
    print(json.dumps({
        "model": str(model_path),
        "output_dir": str(Path(args.output_dir)),
        "algorithm": "QRDQN",
        "instrument": instrument,
        "training_partition_sha256": data_manifest["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
