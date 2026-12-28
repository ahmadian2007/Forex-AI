"""MT5 Strategy Tester run preparation and transition-artifact ingestion.

This module never submits live orders. It prepares isolated tester run folders
and validates telemetry exported by the MQL5 test Expert Advisor.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import subprocess
import shutil
import sys
from typing import Any

SCHEMA_VERSION = 1
DEAL_COLUMNS = (
    "run_id", "deal_ticket", "order_ticket", "position_id", "symbol",
    "time_msc", "deal_type", "deal_entry", "deal_reason", "magic",
    "volume", "price", "commission", "swap", "profit", "fee",
)
_TIMEFRAME_SECONDS = {
    "M1": 60, "M2": 120, "M3": 180, "M4": 240, "M5": 300,
    "M6": 360, "M10": 600, "M12": 720, "M15": 900, "M20": 1200,
    "M30": 1800, "H1": 3600, "H2": 7200, "H3": 10800,
    "H4": 14400, "H6": 21600, "H8": 28800, "H12": 43200,
    "D1": 86400, "W1": 604800, "MN1": 2592000,
}
TRANSITION_COLUMNS = (
    "schema_version", "run_id", "episode_id", "step_id",
    "event_time_unix", "bid", "ask", "bar_open_unix",
    "obs_close_return_1bar", "obs_spread_fraction", "obs_position_state", "obs_equity_return", "action",
    "position_type", "position_volume", "balance", "equity",
    "reward_account", "trade_retcode", "deal_ticket",
)
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_SYMBOL = re.compile(r"^[A-Za-z0-9_.@-]{1,32}$")
_LEVERAGE = re.compile(r"^1:(?:[1-9][0-9]{0,4})$")
_TIMEFRAME = re.compile(r"^(M1|M2|M3|M4|M5|M6|M10|M12|M15|M20|M30|H1|H2|H3|H4|H6|H8|H12|D1|W1|MN1)$")


class MT5TesterError(ValueError):
    """Invalid tester configuration or telemetry artifact."""


@dataclass(frozen=True)
class MT5TesterConfig:
    run_id: str
    symbol: str
    timeframe: str
    start_date: str
    end_date: str
    deposit: float = 10_000.0
    currency: str = "USD"
    leverage: str = "1:100"
    expert: str = "ForexAI\\ForexAI_TesterBridge"
    model: int = 4  # MT5: every tick based on real ticks
    lots: float = 0.01
    magic: int = 62026001

    def validate(self) -> None:
        if not _RUN_ID.fullmatch(self.run_id):
            raise MT5TesterError("run_id must be 1-80 safe filename characters")
        if not _SYMBOL.fullmatch(self.symbol):
            raise MT5TesterError("symbol contains unsupported characters")
        if not _TIMEFRAME.fullmatch(self.timeframe):
            raise MT5TesterError("unsupported MT5 timeframe")
        try:
            start, end = date.fromisoformat(self.start_date), date.fromisoformat(self.end_date)
        except (TypeError, ValueError) as exc:
            raise MT5TesterError("start_date and end_date must use YYYY-MM-DD") from exc
        if end <= start:
            raise MT5TesterError("end_date must be later than start_date")
        if not math.isfinite(self.deposit) or self.deposit <= 0:
            raise MT5TesterError("deposit must be finite and positive")
        if not math.isfinite(self.lots) or self.lots <= 0:
            raise MT5TesterError("lots must be finite and positive")
        if not isinstance(self.magic, int) or self.magic <= 0 or self.magic > 2**64 - 1:
            raise MT5TesterError("magic must be a positive unsigned 64-bit integer")
        if not re.fullmatch(r"[A-Z]{3}", self.currency):
            raise MT5TesterError("currency must be a three-letter uppercase code")
        if not _LEVERAGE.fullmatch(self.leverage):
            raise MT5TesterError("leverage must have the form 1:N")
        if self.model != 4:
            raise MT5TesterError("the initial bridge requires MT5 real-tick model (4)")
        if not self.expert or any(c in self.expert for c in "\r\n[]"):
            raise MT5TesterError("invalid Expert path")


def _git_revision() -> str | None:
    revision = os.environ.get("FOREX_AI_GIT_SHA") or os.environ.get("GITHUB_SHA")
    if revision:
        return revision
    repository_root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository_root,
            check=True, capture_output=True, text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_event(path: Path, event: str, **fields: Any) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def prepare_tester_run(config: MT5TesterConfig, output_root: str | Path) -> Path:
    """Create a new immutable run directory and an MT5 terminal .ini template."""
    config.validate()
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / config.run_id
    try:
        run_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise MT5TesterError(f"run directory already exists: {run_dir}") from exc

    manifest = {
        "manifest_schema_version": SCHEMA_VERSION,
        "run_id": config.run_id,
        "status": "prepared",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": _git_revision(),
        "ea_source_sha256": (
            sha256_file(Path(__file__).resolve().parents[2] / "mt5/Experts/ForexAI/ForexAI_TesterBridge.mq5")
            if (Path(__file__).resolve().parents[2] / "mt5/Experts/ForexAI/ForexAI_TesterBridge.mq5").is_file()
            else None
        ),
        "config": asdict(config),
        "artifacts": {},
        "notes": [
            "No terminal run is implied by preparation.",
            "Set InpRunId in the EA inputs to exactly match this run_id.",
            "The EA writes under the terminal/test-agent MQL5/Files/ForexAI directory.",
            "Copy transitions, deals, and completion files from the tester agent sandbox before ingestion.",
        ],
    }
    _json_write(run_dir / "manifest.json", manifest)
    ini = [
        "[Common]",
        "ShutdownTerminal=1",
        "",
        "[Tester]",
        f"Expert={config.expert}",
        f"Symbol={config.symbol}",
        f"Period={config.timeframe}",
        f"Model={config.model}",
        f"FromDate={config.start_date.replace('-', '.')}",
        f"ToDate={config.end_date.replace('-', '.')}",
        f"Deposit={config.deposit:.2f}",
        f"Currency={config.currency}",
        f"Leverage={config.leverage}",
        "ExecutionMode=0",
        "Optimization=0",
        "UseCloud=0",
        "Visual=0",
        "ForwardMode=0",
        f"ExpertParameters={config.run_id}.set",
        f"Report=ForexAI_{config.run_id}",
        "ReplaceReport=1",
        "",
    ]
    (run_dir / "tester.ini").write_text("\n".join(ini), encoding="utf-8")
    (run_dir / "expert_inputs.set").write_text(
        f"InpRunId={config.run_id}\n"
        f"InpLots={config.lots:.8f}\n"
        f"InpMagic={config.magic}\n",
        encoding="ascii",
    )
    _append_event(run_dir / "events.jsonl", "run_prepared",
                  run_id=config.run_id, config_sha256=sha256_file(run_dir / "manifest.json"),
                  tester_ini_sha256=sha256_file(run_dir / "tester.ini"),
                  expert_inputs_sha256=sha256_file(run_dir / "expert_inputs.set"),
                  source_revision=manifest["source_revision"],
                  ea_source_sha256=manifest["ea_source_sha256"])
    return run_dir


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_terminal(
    terminal_path: str | Path,
    run_dir: str | Path,
    tester_profile_dir: str | Path,
    *,
    timeout_seconds: float = 3600,
) -> int:
    """Install this run's immutable .set inputs, launch MT5, and record its exit."""
    if sys.platform != "win32":
        raise MT5TesterError("MT5 terminal automation requires Windows")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise MT5TesterError("timeout_seconds must be finite and positive")
    terminal = Path(terminal_path)
    folder = Path(run_dir)
    ini = folder / "tester.ini"
    source_set = folder / "expert_inputs.set"
    if not terminal.is_file():
        raise MT5TesterError(f"MT5 terminal executable not found: {terminal}")
    if not ini.is_file() or not source_set.is_file():
        raise MT5TesterError("tester.ini or expert_inputs.set is missing from the run directory")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["run_id"]
    profile = Path(tester_profile_dir)
    profile.mkdir(parents=True, exist_ok=True)
    installed_set = profile / f"{run_id}.set"
    if installed_set.exists():
        raise MT5TesterError(f"refusing to overwrite existing tester input file: {installed_set}")
    shutil.copy2(source_set, installed_set)
    _append_event(folder / "events.jsonl", "tester_inputs_installed",
                  installed_path=str(installed_set), sha256=sha256_file(installed_set))

    try:
        process = subprocess.Popen([str(terminal), f"/config:{ini}"], cwd=str(terminal.parent))
    except OSError as exc:
        manifest["status"] = "terminal_launch_failed"
        _json_write(folder / "manifest.json", manifest)
        _append_event(folder / "events.jsonl", "terminal_launch_failed",
                      error_type=type(exc).__name__, error=str(exc))
        raise MT5TesterError("failed to launch MT5 terminal") from exc
    manifest["status"] = "terminal_running"
    _json_write(folder / "manifest.json", manifest)
    _append_event(folder / "events.jsonl", "terminal_launched",
                  pid=process.pid, terminal=str(terminal), timeout_seconds=timeout_seconds)
    try:
        return_code = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        manifest["status"] = "terminal_timed_out"
        _json_write(folder / "manifest.json", manifest)
        _append_event(folder / "events.jsonl", "terminal_timed_out",
                      pid=process.pid, timeout_seconds=timeout_seconds)
        raise MT5TesterError("MT5 terminal did not exit before the configured timeout") from exc
    manifest["status"] = "terminal_exited" if return_code == 0 else "terminal_failed"
    _json_write(folder / "manifest.json", manifest)
    _append_event(folder / "events.jsonl", "terminal_exited",
                  pid=process.pid, return_code=return_code)
    if return_code != 0:
        raise MT5TesterError(f"MT5 terminal exited with return code {return_code}")
    return return_code


def ingest_transition_file(source: str | Path, run_dir: str | Path) -> dict[str, Any]:
    """Validate EA TSV telemetry and write a durable ingestion summary."""
    source_path, folder = Path(source), Path(run_dir)
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise MT5TesterError(f"missing run manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = manifest.get("run_id")
    if not run_id:
        raise MT5TesterError("manifest has no run_id")
    if not source_path.is_file():
        raise MT5TesterError(f"transition artifact not found: {source_path}")

    rows: list[dict[str, Any]] = []
    with source_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames or ()) != TRANSITION_COLUMNS:
            raise MT5TesterError("transition header does not match schema v1")
        previous_time = -1
        for expected_step, raw in enumerate(reader):
            try:
                row = {
                    "schema_version": int(raw["schema_version"]),
                    "run_id": raw["run_id"],
                    "episode_id": int(raw["episode_id"]),
                    "step_id": int(raw["step_id"]),
                    "event_time_unix": int(raw["event_time_unix"]),
                    "bid": float(raw["bid"]),
                    "ask": float(raw["ask"]),
                    "bar_open_unix": int(raw["bar_open_unix"]),
                    "obs_close_return_1bar": float(raw["obs_close_return_1bar"]),
                    "obs_spread_fraction": float(raw["obs_spread_fraction"]),
                    "obs_position_state": int(raw["obs_position_state"]),
                    "obs_equity_return": float(raw["obs_equity_return"]),
                    "action": int(raw["action"]),
                    "position_type": int(raw["position_type"]),
                    "position_volume": float(raw["position_volume"]),
                    "balance": float(raw["balance"]),
                    "equity": float(raw["equity"]),
                    "reward_account": float(raw["reward_account"]),
                    "trade_retcode": int(raw["trade_retcode"]),
                    "deal_ticket": int(raw["deal_ticket"]),
                }
            except (TypeError, ValueError, KeyError) as exc:
                raise MT5TesterError(f"invalid numeric field at row {expected_step + 2}") from exc
            if row["schema_version"] != SCHEMA_VERSION:
                raise MT5TesterError(f"unsupported schema version at row {expected_step + 2}")
            if row["run_id"] != run_id:
                raise MT5TesterError(f"run_id mismatch at row {expected_step + 2}")
            if row["episode_id"] < 0 or row["step_id"] != expected_step:
                raise MT5TesterError(f"non-sequential episode/step at row {expected_step + 2}")
            if row["event_time_unix"] < previous_time:
                raise MT5TesterError(f"event time moved backwards at row {expected_step + 2}")
            previous_time = row["event_time_unix"]
            if row["action"] not in (0, 1, 3):
                raise MT5TesterError(f"invalid action at row {expected_step + 2}")
            if row["position_type"] not in (-1, 0, 1):
                raise MT5TesterError(f"invalid position type at row {expected_step + 2}")
            numeric = ("bid", "ask", "obs_close_return_1bar", "obs_spread_fraction",
                       "obs_equity_return", "position_volume", "balance", "equity", "reward_account")
            if not all(math.isfinite(row[key]) for key in numeric):
                raise MT5TesterError(f"non-finite value at row {expected_step + 2}")
            if row["bid"] <= 0 or row["ask"] < row["bid"]:
                raise MT5TesterError(f"invalid bid/ask at row {expected_step + 2}")
            if row["obs_spread_fraction"] < 0 or row["obs_position_state"] not in (-1, 0, 1):
                raise MT5TesterError(f"invalid observation state at row {expected_step + 2}")
            if row["position_volume"] < 0 or row["balance"] < 0 or row["equity"] < 0:
                raise MT5TesterError(f"negative account/position value at row {expected_step + 2}")
            rows.append(row)

    if not rows:
        raise MT5TesterError("transition artifact contains no decision rows")
    copied = folder / "transitions.tsv"
    if source_path.resolve() != copied.resolve():
        copied.write_bytes(source_path.read_bytes())
    summary = {
        "summary_schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "status": "ingested",
        "transition_count": len(rows),
        "first_event_time_unix": rows[0]["event_time_unix"],
        "last_event_time_unix": rows[-1]["event_time_unix"],
        "final_balance": rows[-1]["balance"],
        "final_equity": rows[-1]["equity"],
        "net_equity_change": rows[-1]["equity"] - float(manifest["config"]["deposit"]),
        "reward_sum": sum(row["reward_account"] for row in rows),
        "actions": {str(action): sum(row["action"] == action for row in rows) for action in (0, 1, 3)},
        "transition_sha256": sha256_file(copied),
    }
    _json_write(folder / "ingestion_summary.json", summary)
    manifest["status"] = "ingested"
    manifest["artifacts"]["transitions.tsv"] = summary["transition_sha256"]
    _json_write(manifest_path, manifest)
    _append_event(folder / "events.jsonl", "transitions_ingested",
                  run_id=run_id, transition_count=len(rows),
                  transition_sha256=summary["transition_sha256"])
    return summary
