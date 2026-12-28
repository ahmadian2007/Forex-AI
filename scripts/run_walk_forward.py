"""Run identical purged walk-forward folds for DQN, QR-DQN and PPO."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import yaml

from forex_ai.ppo_training import PPOConfig, train_ppo
from forex_ai.qrdqn_training import QRDQNConfig, train_qrdqn
from forex_ai.training import DQNConfig, train_dqn
from forex_ai.walk_forward_runner import SB3ModelPipeline, run_sb3_walk_forward


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--validation-data", required=True)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--algorithms", nargs="+", choices=["DQN", "QRDQN", "PPO"], default=["DQN", "QRDQN", "PPO"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--initial-train-size", type=int, required=True, help="Unique availability-time groups")
    parser.add_argument("--validation-size", type=int, required=True, help="Unique availability-time groups")
    parser.add_argument("--step-size", type=int)
    parser.add_argument("--purge-bars", type=int, default=0)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--rolling", action="store_true", help="Use a fixed-size rolling train window")
    parser.add_argument("--periods-per-year", type=float)
    args = parser.parse_args()

    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    agent, env_cfg = config_data["agent"], config_data["environment"]
    device = str(agent.get("device", "auto"))
    checkpoint_frequency = int(config_data["tracking"]["checkpoint_frequency"])
    common = {
        "total_timesteps": int(agent["total_timesteps"]),
        "learning_rate": float(agent["learning_rate"]),
        "batch_size": int(agent["batch_size"]),
        "gamma": float(agent["gamma"]),
        "seed": int(agent.get("seed", config_data["project"]["seed"])),
        "device": device,
        "checkpoint_frequency": checkpoint_frequency,
    }
    pipelines = {}
    if "DQN" in args.algorithms:
        pipelines["DQN"] = SB3ModelPipeline(
            trainer=train_dqn,
            loader=lambda path, env: __import__("stable_baselines3").DQN.load(str(path), env=env, device=device),
            config_factory=lambda seed: DQNConfig(
                **common,
                buffer_size=int(agent["buffer_size"]),
                learning_starts=int(agent["learning_starts"]),
                train_freq=int(agent["train_frequency"]),
                gradient_steps=int(agent["gradient_steps"]),
                target_update_interval=int(agent["target_update_interval"]),
                exploration_fraction=float(agent["exploration_fraction"]),
                exploration_final_eps=float(agent["exploration_final_eps"]),
            ),
        )
    if "QRDQN" in args.algorithms:
        pipelines["QRDQN"] = SB3ModelPipeline(
            trainer=train_qrdqn,
            loader=lambda path, env: __import__("sb3_contrib").QRDQN.load(str(path), env=env, device=device),
            config_factory=lambda seed: QRDQNConfig(
                **common,
                buffer_size=int(agent["buffer_size"]),
                learning_starts=int(agent["learning_starts"]),
                train_freq=int(agent["train_frequency"]),
                gradient_steps=int(agent["gradient_steps"]),
                target_update_interval=int(agent["target_update_interval"]),
                exploration_fraction=float(agent["exploration_fraction"]),
                exploration_final_eps=float(agent["exploration_final_eps"]),
                n_quantiles=int(agent.get("n_quantiles", 50)),
            ),
        )
    if "PPO" in args.algorithms:
        pipelines["PPO"] = SB3ModelPipeline(
            trainer=train_ppo,
            loader=lambda path, env: __import__("stable_baselines3").PPO.load(str(path), env=env, device=device),
            config_factory=lambda seed: PPOConfig(
                **common,
                n_steps=int(agent.get("n_steps", 512)),
                n_epochs=int(agent.get("n_epochs", 10)),
                gae_lambda=float(agent.get("gae_lambda", 0.95)),
                clip_range=float(agent.get("clip_range", 0.2)),
                ent_coef=float(agent.get("ent_coef", 0.0)),
                vf_coef=float(agent.get("vf_coef", 0.5)),
                max_grad_norm=float(agent.get("max_grad_norm", 0.5)),
            ),
        )

    def seeded_factory(factory):
        return lambda seed: replace(factory(seed), seed=seed)

    pipelines = {
        name: SB3ModelPipeline(
            trainer=pipeline.trainer,
            loader=pipeline.loader,
            config_factory=seeded_factory(pipeline.config_factory),
        )
        for name, pipeline in pipelines.items()
    }
    environment = {
        "initial_balance": float(env_cfg["initial_balance"]),
        "units": float(env_cfg["units"]),
        "lookback": int(env_cfg["lookback"]),
        "commission_quote_per_unit_per_side": float(env_cfg.get("commission_quote_per_unit_per_side", 0.0)),
        "slippage_price": float(env_cfg.get("slippage_price", 0.0)),
        "episode_length": int(env_cfg["episode_length"]),
    }
    report = run_sb3_walk_forward(
        train_data_path=args.train_data,
        train_manifest_path=args.train_manifest,
        validation_data_path=args.validation_data,
        validation_manifest_path=args.validation_manifest,
        output_dir=args.output_dir,
        experiment_id=args.experiment_id,
        pipelines=pipelines,
        environment=environment,
        seeds=tuple(args.seeds),
        initial_train_size=args.initial_train_size,
        validation_size=args.validation_size,
        step_size=args.step_size,
        purge_bars=args.purge_bars,
        expanding=not args.rolling,
        max_folds=args.max_folds,
        periods_per_year=args.periods_per_year,
        experiment_metadata={
            "config_file": Path(args.config).name,
            "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
            "config": config_data,
        },
    )
    print(json.dumps({"report": str(report), "algorithms": args.algorithms,
                      "seeds": args.seeds}, indent=2))


if __name__ == "__main__":
    main()
