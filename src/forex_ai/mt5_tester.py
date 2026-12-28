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
    expected_server: str = "WMMarkets-Demo"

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
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", self.expected_server):
            raise MT5TesterError("expected_server must be a non-empty MT5 server name")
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




def _validate_broker_volume(lots: float, symbol_spec: dict[str, Any]) -> None:
    """Fail closed unless lots obey the captured MT5 symbol volume grid."""
    required = ("point", "trade_contract_size", "trade_tick_size",
                "trade_tick_value", "trade_tick_value_profit", "trade_tick_value_loss",
                "volume_min", "volume_max", "volume_step")
    for field in required:
        value = symbol_spec.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise MT5TesterError(f"broker symbol profile has invalid or missing {field}")
    minimum = float(symbol_spec["volume_min"])
    maximum = float(symbol_spec["volume_max"])
    step = float(symbol_spec["volume_step"])
    if maximum < minimum:
        raise MT5TesterError("broker symbol profile volume_max is below volume_min")
    tolerance = max(1e-10, step * 1e-8)
    if lots < minimum - tolerance or lots > maximum + tolerance:
        raise MT5TesterError(
            f"requested lots {lots} are outside broker volume limits [{minimum}, {maximum}]"
        )
    step_count = (lots - minimum) / step
    if not math.isclose(step_count, round(step_count), rel_tol=0.0, abs_tol=1e-8):
        raise MT5TesterError(
            f"requested lots {lots} do not align with broker volume_step {step} from minimum {minimum}"
        )

def prepare_tester_run(
    config: MT5TesterConfig, output_root: str | Path,
    *, broker_profile_path: str | Path | None = None,
) -> Path:
    """Create a new immutable run directory and an MT5 terminal .ini template."""
    config.validate()
    profile_data = None
    profile_bytes = None
    if broker_profile_path is not None:
        profile_file = Path(broker_profile_path)
        if not profile_file.is_file():
            raise MT5TesterError(f"broker profile does not exist: {profile_file}")
        profile_bytes = profile_file.read_bytes()
        try:
            profile_data = json.loads(profile_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MT5TesterError("broker profile is not valid JSON") from exc
        account = profile_data.get("account") or {}
        symbol_spec = profile_data.get("symbol_spec") or {}
        expected_leverage = int(config.leverage.split(":")[1])
        if profile_data.get("schema_version") != 1:
            raise MT5TesterError("unsupported broker profile schema")
        if profile_data.get("symbol") != config.symbol or symbol_spec.get("name") != config.symbol:
            raise MT5TesterError("broker profile symbol does not match the exact configured symbol")
        if account.get("server") != config.expected_server:
            raise MT5TesterError("broker profile server does not match expected_server")
        if account.get("currency") != config.currency:
            raise MT5TesterError("broker profile currency does not match tester currency")
        if account.get("leverage") != expected_leverage:
            raise MT5TesterError("broker profile leverage does not match tester leverage")
        if account.get("trade_mode") != 0:
            raise MT5TesterError("broker profile must identify a demo account")
        _validate_broker_volume(config.lots, symbol_spec)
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
        "broker_profile": (
            None if profile_data is None else {
                "file_name": "broker_profile.json",
                "sha256": hashlib.sha256(profile_bytes).hexdigest(),
                "captured_at_utc": profile_data.get("captured_at_utc"),
                "account": profile_data.get("account"),
                "symbol_spec": profile_data.get("symbol_spec"),
                "terminal": profile_data.get("terminal"),
            }
        ),
        "artifacts": (
            {"broker_profile.json": hashlib.sha256(profile_bytes).hexdigest()}
            if profile_bytes is not None else {}
        ),
        "notes": [
            "No terminal run is implied by preparation.",
            "Set InpRunId in the EA inputs to exactly match this run_id.",
            "The EA writes under the terminal/test-agent MQL5/Files/ForexAI directory.",
            "Copy transitions, deals, and completion files from the tester agent sandbox before ingestion.",
        ],
    }
    _json_write(run_dir / "manifest.json", manifest)
    if profile_bytes is not None:
        (run_dir / "broker_profile.json").write_bytes(profile_bytes)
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
        f"InpExpectedSymbol={config.symbol}\\n",
        f"InpLots={config.lots:.8f}\n"
        f"InpMagic={config.magic}\n"
        f"InpExpectedServer={config.expected_server}\n"
        f"InpExpectedSymbol={config.symbol}\n"
        f"InpExpectedCurrency={config.currency}\n"
        f"InpExpectedLeverage={int(config.leverage.split(':')[1])}\n"
        f"InpExpectedDeposit={config.deposit:.2f}\n"
        "InpRequireDemo=true\n",
        encoding="ascii",
    )
    manifest["artifacts"]["tester.ini"] = sha256_file(run_dir / "tester.ini")
    manifest["artifacts"]["expert_inputs.set"] = sha256_file(run_dir / "expert_inputs.set")
    _json_write(run_dir / "manifest.json", manifest)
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
    artifacts = manifest.get("artifacts") or {}
    for artifact_name, artifact_path in (("tester.ini", ini), ("expert_inputs.set", source_set)):
        expected_sha = artifacts.get(artifact_name)
        if not expected_sha or sha256_file(artifact_path) != expected_sha:
            raise MT5TesterError(f"prepared MT5 input checksum is missing or changed: {artifact_name}")
    run_id = manifest["run_id"]
    broker_profile = manifest.get("broker_profile")
    profile_file = folder / "broker_profile.json"
    if not broker_profile or not profile_file.is_file():
        raise MT5TesterError("a freshly captured broker profile is required before launching the Strategy Tester")
    if sha256_file(profile_file) != broker_profile.get("sha256"):
        raise MT5TesterError("broker profile checksum does not match the run manifest")
    try:
        profile_data = json.loads(profile_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MT5TesterError("run broker profile is not valid JSON") from exc
    account = profile_data.get("account") or {}
    symbol_spec = profile_data.get("symbol_spec") or {}
    config = manifest.get("config") or {}
    if profile_data.get("symbol") != config.get("symbol") or symbol_spec.get("name") != config.get("symbol"):
        raise MT5TesterError("broker profile exact symbol does not match tester configuration")
    if account.get("server") != config.get("expected_server"):
        raise MT5TesterError("broker profile server does not match tester configuration")
    if account.get("currency") != config.get("currency"):
        raise MT5TesterError("broker profile currency does not match tester configuration")
    if account.get("leverage") != int(str(config.get("leverage", "")).split(":")[-1]):
        raise MT5TesterError("broker profile leverage does not match tester configuration")
    if account.get("trade_mode") != 0:
        raise MT5TesterError("tester launch is restricted to the verified demo account profile")
    _validate_broker_volume(float(config.get("lots", 0.0)), symbol_spec)
    terminal_profile = profile_data.get("terminal") or {}
    if terminal_profile.get("connected") is not True or not isinstance(terminal_profile.get("build"), int):
        raise MT5TesterError("broker profile lacks connected terminal/build evidence")
    captured = datetime.fromisoformat(profile_data["captured_at_utc"])
    if captured.tzinfo is None:
        raise MT5TesterError("broker profile capture timestamp must be timezone-aware")
    age_seconds = (datetime.now(timezone.utc) - captured.astimezone(timezone.utc)).total_seconds()
    if age_seconds < -300:
        raise MT5TesterError("broker profile capture timestamp is invalid or in the future")
    if age_seconds > 86400:
        raise MT5TesterError("broker profile is older than 24 hours; recapture before launching")
    profile = Path(tester_profile_dir)
    data_folder = profile.parents[2]
    compiled_ea = data_folder / "MQL5" / "Experts" / "ForexAI" / "ForexAI_TesterBridge.ex5"
    if not compiled_ea.is_file():
        raise MT5TesterError(f"compiled EA not found in this terminal data folder: {compiled_ea}")
    compiled_ea_sha256 = sha256_file(compiled_ea)
    manifest["compiled_ea"] = {
        "path": str(compiled_ea), "sha256": compiled_ea_sha256,
        "terminal_build": terminal_profile["build"],
    }
    _json_write(folder / "manifest.json", manifest)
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



class _ReportTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text_parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.text_parts.append(data.strip())



def _decode_tester_report(data: bytes) -> str:
    """Decode MT5 HTML reports with UTF-8 or Unicode BOM/endianness variants."""
    candidates = ("utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252")
    for encoding in candidates:
        try:
            decoded = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "<html" in decoded[:8192].lower():
            return decoded
    raise MT5TesterError("tester report is not recognizable HTML in a supported text encoding")


def verify_tester_completion(
    run_dir: str | Path, report_path: str | Path, completion_path: str | Path,
) -> dict[str, Any]:
    """Require successful terminal exit, EA OnTester marker, and readable HTML report."""
    folder = Path(run_dir)
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise MT5TesterError("run manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "terminal_exited":
        raise MT5TesterError("terminal must exit successfully before completion verification")
    marker_file, report_file = Path(completion_path), Path(report_path)
    if not marker_file.is_file() or marker_file.stat().st_size == 0:
        raise MT5TesterError("EA completion marker is missing or empty")
    if not report_file.is_file() or report_file.stat().st_size == 0:
        raise MT5TesterError("MT5 Strategy Tester report is missing or empty")
    try:
        marker = json.loads(marker_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MT5TesterError("EA completion marker is not valid JSON") from exc
    config = manifest.get("config") or {}
    if marker.get("schema_version") != SCHEMA_VERSION or marker.get("status") != "tester_completed":
        raise MT5TesterError("EA completion marker does not confirm supported tester completion")
    if marker.get("run_id") != manifest.get("run_id"):
        raise MT5TesterError("EA completion marker run_id does not match manifest")
    if marker.get("symbol") != config.get("symbol"):
        raise MT5TesterError("EA completion symbol does not match requested symbol")
    if marker.get("server") != config.get("expected_server"):
        raise MT5TesterError("EA completion server does not match expected_server")
    if marker.get("currency") != config.get("currency"):
        raise MT5TesterError("EA completion currency does not match tester currency")
    if marker.get("leverage") != int(config.get("leverage", "1:0").split(":")[1]):
        raise MT5TesterError("EA completion leverage does not match tester leverage")
    if marker.get("trade_mode") != 0:
        raise MT5TesterError("EA completion does not confirm a demo account")
    if not isinstance(marker.get("initial_deposit"), (int, float)) or not math.isclose(
        float(marker["initial_deposit"]), float(config.get("deposit", 0)),
        rel_tol=1e-8, abs_tol=0.01,
    ):
        raise MT5TesterError("EA completion initial deposit does not match tester config")
    if marker.get("period_seconds") != _TIMEFRAME_SECONDS.get(config.get("timeframe")):
        raise MT5TesterError("EA completion timeframe does not match requested timeframe")
    for field in ("steps", "deals_logged", "tester_deals", "first_tick_time", "last_tick_time"):
        if not isinstance(marker.get(field), int) or marker[field] < 0:
            raise MT5TesterError(f"EA completion marker has invalid {field}")
    if marker["steps"] <= 0 or marker["first_tick_time"] <= 0 or marker["last_tick_time"] < marker["first_tick_time"]:
        raise MT5TesterError("EA completion marker has inconsistent step/tick counts")
    if marker["deals_logged"] != marker["tester_deals"]:
        raise MT5TesterError("EA deal ledger count differs from MT5 STAT_DEALS")
    if not isinstance(marker.get("tester_profit"), (int, float)) or not math.isfinite(marker["tester_profit"]):
        raise MT5TesterError("EA completion marker has invalid tester_profit")

    report_bytes = report_file.read_bytes()
    report_text = _decode_tester_report(report_bytes)
    parser = _ReportTextParser()
    try:
        parser.feed(report_text)
        parser.close()
    except Exception as exc:
        raise MT5TesterError("tester report could not be parsed as HTML") from exc
    if len(" ".join(parser.text_parts)) < 20:
        raise MT5TesterError("tester report contains no readable report text")

    marker_copy, report_copy = folder / "completion_marker.json", folder / "tester_report.htm"
    if marker_copy.exists() or report_copy.exists() or (folder / "tester_completion.json").exists():
        raise FileExistsError("tester completion artifacts already exist; refusing to overwrite")
    if marker_file.resolve() != marker_copy.resolve():
        shutil.copy2(marker_file, marker_copy)
    if report_file.resolve() != report_copy.resolve():
        shutil.copy2(report_file, report_copy)
    result = {
        "schema_version": SCHEMA_VERSION, "run_id": manifest["run_id"],
        "status": "tester_completed", "steps": marker["steps"],
        "deals_logged": marker["deals_logged"], "tester_deals": marker["tester_deals"],
        "first_tick_time": marker["first_tick_time"], "last_tick_time": marker["last_tick_time"],
        "tester_profit": float(marker["tester_profit"]),
        "server": marker["server"], "currency": marker["currency"],
        "leverage": marker["leverage"], "trade_mode": marker["trade_mode"],
        "initial_deposit": float(marker["initial_deposit"]),
        "completion_marker_sha256": sha256_file(marker_copy),
        "report_file_name": report_file.name, "report_sha256": sha256_file(report_copy),
        "report_size_bytes": report_copy.stat().st_size,
    }
    _json_write(folder / "tester_completion.json", result)
    manifest["status"] = "tester_completed"
    manifest["artifacts"]["completion_marker.json"] = result["completion_marker_sha256"]
    manifest["artifacts"]["tester_report.htm"] = result["report_sha256"]
    _json_write(manifest_path, manifest)
    _append_event(folder / "events.jsonl", "tester_completion_verified", **result)
    return result


def ingest_deal_file(source: str | Path, run_dir: str | Path) -> dict[str, Any]:
    """Validate the deal ledger and summarize account-currency cost components."""
    source_path, folder = Path(source), Path(run_dir)
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise MT5TesterError("run manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id, config = manifest.get("run_id"), manifest.get("config") or {}
    if not run_id or not source_path.is_file():
        raise MT5TesterError("run_id or deal ledger is missing")
    rows: list[dict[str, Any]] = []
    tickets: set[int] = set()
    with source_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames or ()) != DEAL_COLUMNS:
            raise MT5TesterError("deal ledger header does not match schema v1")
        for line_number, raw in enumerate(reader, start=2):
            try:
                row = {
                    "run_id": raw["run_id"], "deal_ticket": int(raw["deal_ticket"]),
                    "order_ticket": int(raw["order_ticket"]), "position_id": int(raw["position_id"]),
                    "symbol": raw["symbol"], "time_msc": int(raw["time_msc"]),
                    "deal_type": int(raw["deal_type"]), "deal_entry": int(raw["deal_entry"]),
                    "deal_reason": int(raw["deal_reason"]), "magic": int(raw["magic"]),
                    "volume": float(raw["volume"]), "price": float(raw["price"]),
                    "commission": float(raw["commission"]), "swap": float(raw["swap"]),
                    "profit": float(raw["profit"]), "fee": float(raw["fee"]),
                }
            except (TypeError, ValueError, KeyError) as exc:
                raise MT5TesterError(f"invalid deal field at row {line_number}") from exc
            if row["run_id"] != run_id or row["symbol"] != config.get("symbol"):
                raise MT5TesterError(f"deal run/symbol mismatch at row {line_number}")
            if row["magic"] != config.get("magic", 62026001):
                raise MT5TesterError(f"deal magic mismatch at row {line_number}")
            if min(row["deal_ticket"], row["order_ticket"], row["position_id"], row["time_msc"]) <= 0:
                raise MT5TesterError(f"invalid deal/order/position ticket at row {line_number}")
            if row["deal_ticket"] in tickets:
                raise MT5TesterError(f"duplicate deal ticket at row {line_number}")
            tickets.add(row["deal_ticket"])
            if row["deal_type"] < 0 or row["deal_entry"] not in (0, 1, 2, 3):
                raise MT5TesterError(f"invalid deal classification at row {line_number}")
            numeric = ("volume", "price", "commission", "swap", "profit", "fee")
            if not all(math.isfinite(row[key]) for key in numeric):
                raise MT5TesterError(f"non-finite deal value at row {line_number}")
            if row["volume"] <= 0 or row["price"] <= 0:
                raise MT5TesterError(f"invalid deal volume/price at row {line_number}")
            rows.append(row)

    target = folder / "deals.tsv"
    summary_path = folder / "deal_ingestion_summary.json"
    if summary_path.exists() or (target.exists() and source_path.resolve() != target.resolve()):
        raise FileExistsError("deal ingestion artifacts already exist; refusing to overwrite")
    if source_path.resolve() != target.resolve():
        shutil.copy2(source_path, target)
    totals = {key: float(sum(row[key] for row in rows))
              for key in ("commission", "swap", "profit", "fee")}
    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "status": "deals_ingested",
        "deal_count": len(rows), "deal_tickets": sorted(tickets),
        "account_currency_totals": totals, "net_deal_result_account_currency": sum(totals.values()),
        "deal_ledger_sha256": sha256_file(target),
    }
    _json_write(summary_path, summary)
    manifest["artifacts"]["deals.tsv"] = summary["deal_ledger_sha256"]
    _json_write(manifest_path, manifest)
    _append_event(folder / "events.jsonl", "deals_ingested",
                  run_id=run_id, deal_count=len(rows), deal_ledger_sha256=summary["deal_ledger_sha256"])
    return summary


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
    summary_path = folder / "ingestion_summary.json"
    if summary_path.exists() or (copied.exists() and source_path.resolve() != copied.resolve()):
        raise FileExistsError("transition ingestion artifacts already exist; refusing to overwrite")
    if source_path.resolve() != copied.resolve():
        shutil.copy2(source_path, copied)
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
    _json_write(summary_path, summary)
    manifest["artifacts"]["transitions.tsv"] = summary["transition_sha256"]
    _json_write(manifest_path, manifest)
    _append_event(folder / "events.jsonl", "transitions_ingested",
                  run_id=run_id, transition_count=len(rows),
                  transition_sha256=summary["transition_sha256"])
    return summary


def finalize_tester_run(run_dir: str | Path) -> dict[str, Any]:
    """Mark a tester run train-ingestable only after every artifact reconciles."""
    folder = Path(run_dir)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "tester_completed":
        raise MT5TesterError("tester completion must be verified before finalization")
    required = {
        "transitions.tsv": "ingestion_summary.json",
        "deals.tsv": "deal_ingestion_summary.json",
        "completion_marker.json": "tester_completion.json",
        "tester_report.htm": "tester_completion.json",
    }
    for artifact, summary in required.items():
        path = folder / artifact
        if not path.is_file() or artifact not in manifest.get("artifacts", {}):
            raise MT5TesterError(f"required verified artifact is missing: {artifact}")
        if sha256_file(path) != manifest["artifacts"][artifact]:
            raise MT5TesterError(f"artifact checksum mismatch: {artifact}")
        if not (folder / summary).is_file():
            raise MT5TesterError(f"required artifact summary is missing: {summary}")

    broker_profile = manifest.get("broker_profile")
    if broker_profile is not None:
        profile_file = folder / "broker_profile.json"
        if not profile_file.is_file() or sha256_file(profile_file) != broker_profile.get("sha256"):
            raise MT5TesterError("captured broker profile is missing or has changed")
        if manifest["artifacts"].get("broker_profile.json") != broker_profile.get("sha256"):
            raise MT5TesterError("broker profile artifact checksum is not recorded")
    transition_summary = json.loads((folder / "ingestion_summary.json").read_text(encoding="utf-8"))
    deal_summary = json.loads((folder / "deal_ingestion_summary.json").read_text(encoding="utf-8"))
    completion = json.loads((folder / "tester_completion.json").read_text(encoding="utf-8"))
    if transition_summary.get("transition_count") != completion.get("steps"):
        raise MT5TesterError("transition row count differs from completed EA decision count")
    if deal_summary.get("deal_count") != completion.get("deals_logged"):
        raise MT5TesterError("ingested deal count differs from EA completion marker")
    if deal_summary.get("deal_count") != completion.get("tester_deals"):
        raise MT5TesterError("ingested deal count differs from MT5 STAT_DEALS")
    target = folder / "finalization_summary.json"
    if target.exists():
        raise FileExistsError("finalization summary already exists; refusing to overwrite")
    result = {
        "schema_version": SCHEMA_VERSION, "run_id": manifest["run_id"],
        "status": "artifacts_ingested",
        "transition_count": transition_summary["transition_count"],
        "deal_count": deal_summary["deal_count"],
        "deal_account_currency_totals": deal_summary["account_currency_totals"],
        "net_deal_result_account_currency": deal_summary["net_deal_result_account_currency"],
        "tester_profit": completion["tester_profit"],
        "artifacts": dict(manifest["artifacts"]),
    }
    _json_write(target, result)
    manifest["status"] = "artifacts_ingested"
    _json_write(manifest_path, manifest)
    _append_event(folder / "events.jsonl", "tester_run_finalized", **result)
    return result
