import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from forex_ai.mt5_tester import (
    DEAL_COLUMNS, MT5TesterConfig, MT5TesterError, TRANSITION_COLUMNS,
    ingest_deal_file, ingest_transition_file, prepare_tester_run, run_terminal,
    verify_tester_completion,
)


def config(run_id="poc-001"):
    return MT5TesterConfig(
        run_id=run_id, symbol="EURUSD", timeframe="M1",
        start_date="2024-01-01", end_date="2024-01-05",
    )


def write_log(path, run_id="poc-001", rows=None, columns=TRANSITION_COLUMNS):
    rows = rows if rows is not None else [
        [1, run_id, 0, 0, 1704067200, 1.1, 1.1002, 1704067200, 0.0001, 0.0001818, 0, 0.0, 1, 0, 0.01, 10000, 10000, 0, 10009, 123],
        [1, run_id, 0, 1, 1704067260, 1.1001, 1.1003, 1704067260, -0.0002, 0.0001818, 1, 0.0001, 3, -1, 0, 10001, 10001, 1, 10009, 124],
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(columns)
        writer.writerows(rows)


def test_prepare_creates_manifest_config_and_event_log(tmp_path):
    folder = prepare_tester_run(config(), tmp_path)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "prepared"
    assert manifest["run_id"] == "poc-001"
    assert "[Common]" in (folder / "tester.ini").read_text()
    assert "ShutdownTerminal=1" in (folder / "tester.ini").read_text()
    assert "Model=4" in (folder / "tester.ini").read_text()
    assert "ExpertParameters=poc-001.set" in (folder / "tester.ini").read_text()
    assert "InpRunId=poc-001\n" in (folder / "expert_inputs.set").read_text()
    assert json.loads((folder / "events.jsonl").read_text().splitlines()[0])["event"] == "run_prepared"


def test_prepare_refuses_to_overwrite_run(tmp_path):
    prepare_tester_run(config(), tmp_path)
    with pytest.raises(MT5TesterError, match="already exists"):
        prepare_tester_run(config(), tmp_path)


@pytest.mark.parametrize("kwargs", [
    {"run_id": "../escape"}, {"symbol": "EUR/USD"},
    {"start_date": "2024-01-05", "end_date": "2024-01-05"},
    {"deposit": 0}, {"leverage": "100"}, {"model": 3},
])
def test_config_validation(kwargs):
    values = dict(run_id="poc-002", symbol="EURUSD", timeframe="M1",
                  start_date="2024-01-01", end_date="2024-01-05")
    values.update(kwargs)
    with pytest.raises(MT5TesterError):
        MT5TesterConfig(**values).validate()


def test_ingestion_validates_and_writes_summary(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "poc.tsv"
    write_log(source)
    summary = ingest_transition_file(source, folder)
    assert summary["transition_count"] == 2
    assert summary["actions"] == {"0": 0, "1": 1, "3": 1}
    assert (folder / "transitions.tsv").exists()
    assert json.loads((folder / "manifest.json").read_text())["status"] == "prepared"
    assert json.loads((folder / "events.jsonl").read_text().splitlines()[-1])["event"] == "transitions_ingested"


def test_ingestion_rejects_wrong_run_id(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "wrong.tsv"
    write_log(source, run_id="another-run")
    with pytest.raises(MT5TesterError, match="run_id mismatch"):
        ingest_transition_file(source, folder)


def test_ingestion_rejects_out_of_order_steps(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "bad.tsv"
    rows = [
        [1, "poc-001", 0, 1, 1704067200, 1.1, 1.1002, 1704067200, 0.0001, 0.00018, 0, 0.0, 1, 0, 0.01, 10000, 10000, 0, 0, 0],
    ]
    write_log(source, rows=rows)
    with pytest.raises(MT5TesterError, match="non-sequential"):
        ingest_transition_file(source, folder)


def test_ingestion_rejects_backwards_timestamps(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "bad.tsv"
    rows = [
        [1, "poc-001", 0, 0, 1704067260, 1.1, 1.1002, 1704067200, 0.0001, 0.00018, 0, 0.0, 1, 0, 0.01, 10000, 10000, 0, 0, 0],
        [1, "poc-001", 0, 1, 1704067200, 1.1, 1.1002, 1704067200, 0.0001, 0.00018, 0, 0.0, 1, 0, 0.01, 10000, 10000, 0, 0, 0],
    ]
    write_log(source, rows=rows)
    with pytest.raises(MT5TesterError, match="event time moved backwards"):
        ingest_transition_file(source, folder)


def test_ingestion_rejects_nonfinite_values(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "bad.tsv"
    rows = [[1, "poc-001", 0, 0, 1704067200, 1.1, 1.1002, 1704067200, "nan", 0.00018, 0, 0.0, 1, 0, 0.01, 10000, 10000, 0, 0, 0]]
    write_log(source, rows=rows)
    with pytest.raises(MT5TesterError, match="non-finite"):
        ingest_transition_file(source, folder)


def test_ingestion_rejects_empty_file(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "empty.tsv"
    write_log(source, rows=[])
    with pytest.raises(MT5TesterError, match="no decision rows"):
        ingest_transition_file(source, folder)



def test_run_terminal_installs_inputs_and_records_lifecycle(tmp_path, monkeypatch):
    import forex_ai.mt5_tester as tester

    cfg = config()
    broker = tmp_path / "broker_profile.json"
    broker.write_text(json.dumps({
        "schema_version": 1, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": cfg.symbol,
        "account": {"server": cfg.expected_server, "currency": cfg.currency,
                    "leverage": int(cfg.leverage.split(":")[1]), "trade_mode": 0},
        "symbol_spec": {
            "name": cfg.symbol, "digits": 5, "point": 0.00001,
            "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0,
            "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
        }, "terminal": {"build": 5500, "connected": True},
    }))
    folder = prepare_tester_run(cfg, tmp_path / "runs", broker_profile_path=broker)
    terminal = tmp_path / "terminal64.exe"
    terminal.write_bytes(b"fake terminal")
    profile = tmp_path / "MQL5" / "Profiles" / "Tester"
    ea = tmp_path / "MQL5" / "Experts" / "ForexAI" / "ForexAI_TesterBridge.ex5"
    ea.parent.mkdir(parents=True)
    ea.write_bytes(b"compiled-test-fixture")

    class FakeProcess:
        pid = 12345

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(tester.sys, "platform", "win32")
    monkeypatch.setattr(tester.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    assert run_terminal(terminal, folder, profile) == 0
    assert (profile / "poc-001.set").read_text() == (folder / "expert_inputs.set").read_text()
    events = [json.loads(line)["event"] for line in (folder / "events.jsonl").read_text().splitlines()]
    assert events[-3:] == ["tester_inputs_installed", "terminal_launched", "terminal_exited"]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "terminal_exited"
    assert manifest["compiled_ea"]["terminal_build"] == 5500
    assert len(manifest["compiled_ea"]["sha256"]) == 64


def test_run_terminal_refuses_to_overwrite_tester_inputs(tmp_path, monkeypatch):
    import forex_ai.mt5_tester as tester

    cfg = config()
    broker = tmp_path / "broker_profile.json"
    broker.write_text(json.dumps({
        "schema_version": 1, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": cfg.symbol,
        "account": {"server": cfg.expected_server, "currency": cfg.currency,
                    "leverage": int(cfg.leverage.split(":")[1]), "trade_mode": 0},
        "symbol_spec": {
            "name": cfg.symbol, "digits": 5, "point": 0.00001,
            "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0,
            "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
        }, "terminal": {"build": 5500, "connected": True},
    }))
    folder = prepare_tester_run(cfg, tmp_path / "runs", broker_profile_path=broker)
    terminal = tmp_path / "terminal64.exe"
    terminal.write_bytes(b"fake terminal")
    profile = tmp_path / "MQL5" / "Profiles" / "Tester"
    profile.mkdir(parents=True)
    ea = tmp_path / "MQL5" / "Experts" / "ForexAI" / "ForexAI_TesterBridge.ex5"
    ea.parent.mkdir(parents=True)
    ea.write_bytes(b"compiled-test-fixture")
    (profile / "poc-001.set").write_text("existing")
    monkeypatch.setattr(tester.sys, "platform", "win32")
    with pytest.raises(MT5TesterError, match="refusing to overwrite"):
        run_terminal(terminal, folder, profile)


def test_symbol_suffix_at_is_preserved_in_mt5_config_and_inputs(tmp_path):
    cfg = MT5TesterConfig(
        run_id="suffix-001", symbol="EURUSD@", timeframe="M1",
        start_date="2024-01-01", end_date="2024-01-05",
    )
    folder = prepare_tester_run(cfg, tmp_path)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["config"]["symbol"] == "EURUSD@"
    assert "Symbol=EURUSD@" in (folder / "tester.ini").read_text()
    assert "InpMagic=62026001" in (folder / "expert_inputs.set").read_text()
    assert "InpExpectedSymbol=EURUSD@" in (folder / "expert_inputs.set").read_text()
    assert "InpExpectedSymbol=EURUSD@" in (folder / "expert_inputs.set").read_text()


def write_deals(path, run_id="poc-001", symbol="EURUSD", rows=None, columns=DEAL_COLUMNS):
    rows = rows if rows is not None else [
        [run_id, 101, 201, 301, symbol, 1704067200123, 0, 0, 0, 62026001, 0.01, 1.1001, -0.5, 0.0, 0.0, -0.1],
        [run_id, 102, 202, 301, symbol, 1704067260456, 1, 1, 0, 62026001, 0.01, 1.1003, -0.5, -0.2, 1.5, 0.0],
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(columns)
        writer.writerows(rows)


def test_deal_ingestion_reconciles_commission_swap_profit_and_fee(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "deals.tsv"
    write_deals(source)
    result = ingest_deal_file(source, folder)
    assert result["deal_count"] == 2
    assert result["account_currency_totals"]["commission"] == pytest.approx(-1.0)
    assert result["account_currency_totals"]["swap"] == pytest.approx(-0.2)
    assert result["account_currency_totals"]["profit"] == pytest.approx(1.5)
    assert result["account_currency_totals"]["fee"] == pytest.approx(-0.1)
    assert result["net_deal_result_account_currency"] == pytest.approx(0.2)
    assert (folder / "deals.tsv").exists()


def test_deal_ingestion_rejects_duplicate_tickets_and_wrong_magic(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "duplicate.tsv"
    rows = [
        ["poc-001", 101, 201, 301, "EURUSD", 1704067200123, 0, 0, 0, 62026001, 0.01, 1.1, 0, 0, 0, 0],
        ["poc-001", 101, 202, 301, "EURUSD", 1704067260456, 1, 1, 0, 62026001, 0.01, 1.2, 0, 0, 0, 0],
    ]
    write_deals(source, rows=rows)
    with pytest.raises(MT5TesterError, match="duplicate deal ticket"):
        ingest_deal_file(source, folder)
    rows[1][1] = 102
    rows[1][9] = 7
    write_deals(source, rows=rows)
    with pytest.raises(MT5TesterError, match="magic mismatch"):
        ingest_deal_file(source, folder)


def test_empty_deal_ledger_is_valid_zero_trade_result(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    source = tmp_path / "no-deals.tsv"
    write_deals(source, rows=[])
    result = ingest_deal_file(source, folder)
    assert result["deal_count"] == 0
    assert result["net_deal_result_account_currency"] == 0.0


def _mark_terminal_exited(folder):
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "terminal_exited"
    manifest_path.write_text(json.dumps(manifest))


def test_tester_completion_requires_terminal_exit_marker_and_html_report(tmp_path):
    folder = prepare_tester_run(
        MT5TesterConfig(run_id="complete-001", symbol="EURUSD@", timeframe="M1",
                       start_date="2024-01-01", end_date="2024-01-05"),
        tmp_path / "runs",
    )
    completion = tmp_path / "completion.json"
    completion.write_text(json.dumps({
        "schema_version": 1, "status": "tester_completed",
        "run_id": "complete-001", "symbol": "EURUSD@",
        "period_seconds": 60, "steps": 50, "deals_logged": 2, "tester_deals": 2, "server": "WMMarkets-Demo", "currency": "USD", "leverage": 100, "trade_mode": 0, "initial_deposit": 10000.0,
        "first_tick_time": 1704067200, "last_tick_time": 1704067260,
        "tester_profit": 1.25,
    }))
    report = tmp_path / "tester.htm"
    report.write_text("<html><head><title>Strategy Tester</title></head><body>Net Profit Total Trades Results</body></html>")
    with pytest.raises(MT5TesterError, match="terminal must exit"):
        verify_tester_completion(folder, report, completion)
    _mark_terminal_exited(folder)
    result = verify_tester_completion(folder, report, completion)
    assert result["status"] == "tester_completed"
    assert len(result["report_sha256"]) == 64
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "tester_completed"


def test_tester_completion_rejects_missing_marker_wrong_symbol_and_bad_report(tmp_path):
    folder = prepare_tester_run(config(), tmp_path / "runs")
    _mark_terminal_exited(folder)
    marker = tmp_path / "completion.json"
    marker.write_text(json.dumps({
        "schema_version": 1, "status": "tester_completed",
        "run_id": "poc-001", "symbol": "EURUSD@", "period_seconds": 60,
        "steps": 10, "deals_logged": 0, "tester_deals": 0, "server": "WMMarkets-Demo", "currency": "USD", "leverage": 100, "trade_mode": 0, "initial_deposit": 10000.0, "tester_deals": 0, "first_tick_time": 1704067200,
        "last_tick_time": 1704067260, "tester_profit": 0.0,
    }))
    report = tmp_path / "report.htm"
    report.write_text("<html><body>valid enough tester report text</body></html>")
    with pytest.raises(MT5TesterError, match="symbol does not match"):
        verify_tester_completion(folder, report, marker)
    marker_data = json.loads(marker.read_text())
    marker_data["symbol"] = "EURUSD"
    marker.write_text(json.dumps(marker_data))
    report.write_text("not html")
    with pytest.raises(MT5TesterError, match="recognizable HTML"):
        verify_tester_completion(folder, report, marker)


def test_finalize_requires_all_artifacts_and_reconciles_counts(tmp_path):
    from forex_ai.mt5_tester import finalize_tester_run

    folder = prepare_tester_run(
        MT5TesterConfig(run_id="final-001", symbol="EURUSD", timeframe="M1",
                       start_date="2024-01-01", end_date="2024-01-05"),
        tmp_path / "runs",
    )
    _mark_terminal_exited(folder)
    marker = tmp_path / "completion.json"
    marker.write_text(json.dumps({
        "schema_version": 1, "status": "tester_completed",
        "run_id": "final-001", "symbol": "EURUSD", "period_seconds": 60,
        "steps": 2, "deals_logged": 2, "tester_deals": 2, "server": "WMMarkets-Demo", "currency": "USD", "leverage": 100, "trade_mode": 0, "initial_deposit": 10000.0, "tester_deals": 2,
        "first_tick_time": 1704067200, "last_tick_time": 1704067260,
        "tester_profit": 1.25,
    }))
    report = tmp_path / "tester.htm"
    report.write_text("<html><body>Strategy Tester report with sufficient readable content</body></html>")
    verify_tester_completion(folder, report, marker)
    transitions = tmp_path / "transitions.tsv"
    write_log(transitions, run_id="final-001")
    deals = tmp_path / "deals.tsv"
    write_deals(deals, run_id="final-001")
    ingest_transition_file(transitions, folder)
    ingest_deal_file(deals, folder)
    result = finalize_tester_run(folder)
    assert result["status"] == "artifacts_ingested"
    assert result["transition_count"] == 2
    assert result["deal_count"] == 2
    assert json.loads((folder / "manifest.json").read_text())["status"] == "artifacts_ingested"


def test_finalize_rejects_mismatched_deal_count(tmp_path):
    from forex_ai.mt5_tester import finalize_tester_run

    folder = prepare_tester_run(
        MT5TesterConfig(run_id="final-002", symbol="EURUSD", timeframe="M1",
                       start_date="2024-01-01", end_date="2024-01-05"),
        tmp_path / "runs",
    )
    _mark_terminal_exited(folder)
    marker = tmp_path / "completion.json"
    marker.write_text(json.dumps({
        "schema_version": 1, "status": "tester_completed",
        "run_id": "final-002", "symbol": "EURUSD", "period_seconds": 60,
        "steps": 2, "deals_logged": 1, "tester_deals": 1, "server": "WMMarkets-Demo", "currency": "USD", "leverage": 100, "trade_mode": 0, "initial_deposit": 10000.0, "tester_deals": 1,
        "first_tick_time": 1704067200, "last_tick_time": 1704067260,
        "tester_profit": 0.0,
    }))
    report = tmp_path / "tester.htm"
    report.write_text("<html><body>Strategy Tester report with sufficient readable content</body></html>")
    verify_tester_completion(folder, report, marker)
    transitions = tmp_path / "transitions.tsv"
    write_log(transitions, run_id="final-002")
    deals = tmp_path / "deals.tsv"
    write_deals(deals, run_id="final-002")
    ingest_transition_file(transitions, folder)
    ingest_deal_file(deals, folder)
    with pytest.raises(MT5TesterError, match="deal count differs"):
        finalize_tester_run(folder)


def test_prepare_binds_run_to_sanitized_broker_profile(tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "schema_version": 1, "captured_at_utc": "2026-12-29T00:00:00+00:00",
        "symbol": "EURUSD@", "account": {
            "company": "WMMARKETS", "server": "WMMarkets-Demo",
            "currency": "USD", "leverage": 100, "trade_mode": 0,
        },
        "symbol_spec": {
            "name": "EURUSD@", "digits": 5, "point": 0.00001,
            "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0,
            "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
        },
        "terminal": {}, "privacy": {"account_login_included": False},
    }))
    cfg = MT5TesterConfig(
        run_id="profile-001", symbol="EURUSD@", timeframe="M1",
        start_date="2024-01-01", end_date="2024-01-05",
    )
    folder = prepare_tester_run(cfg, tmp_path / "runs", broker_profile_path=profile)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["broker_profile"]["account"]["server"] == "WMMarkets-Demo"
    assert len(manifest["broker_profile"]["sha256"]) == 64
    assert manifest["artifacts"]["broker_profile.json"] == manifest["broker_profile"]["sha256"]
    assert (folder / "broker_profile.json").exists()
    inputs = (folder / "expert_inputs.set").read_text()
    assert "InpExpectedServer=WMMarkets-Demo" in inputs
    assert "InpExpectedLeverage=100" in inputs
    assert "InpRequireDemo=true" in inputs


@pytest.mark.parametrize("changes, message", [
    ({"server": "Other-Demo"}, "server"),
    ({"currency": "EUR"}, "currency"),
    ({"leverage": 50}, "leverage"),
    ({"trade_mode": 2}, "demo"),
])
def test_prepare_rejects_broker_profile_mismatch(tmp_path, changes, message):
    profile = tmp_path / "profile.json"
    account = {
        "company": "WMMARKETS", "server": "WMMarkets-Demo",
        "currency": "USD", "leverage": 100, "trade_mode": 0,
    }
    account.update(changes)
    profile.write_text(json.dumps({
        "schema_version": 1, "symbol": "EURUSD@",
        "account": account, "symbol_spec": {"name": "EURUSD@"}
    }))
    cfg = MT5TesterConfig(
        run_id="profile-bad", symbol="EURUSD@", timeframe="M1",
        start_date="2024-01-01", end_date="2024-01-05",
    )
    with pytest.raises(MT5TesterError, match=message):
        prepare_tester_run(cfg, tmp_path / "runs", broker_profile_path=profile)


def test_run_terminal_refuses_launch_without_broker_profile_or_compiled_ea(tmp_path, monkeypatch):
    import forex_ai.mt5_tester as tester

    folder = prepare_tester_run(config(), tmp_path / "runs")
    terminal = tmp_path / "terminal64.exe"
    terminal.write_bytes(b"fake terminal")
    profile = tmp_path / "MQL5" / "Profiles" / "Tester"
    monkeypatch.setattr(tester.sys, "platform", "win32")
    with pytest.raises(MT5TesterError, match="broker profile is required"):
        run_terminal(terminal, folder, profile)

    cfg = config("profiled")
    broker = tmp_path / "broker_profile.json"
    broker.write_text(json.dumps({
        "schema_version": 1, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": cfg.symbol,
        "account": {"server": cfg.expected_server, "currency": cfg.currency,
                    "leverage": int(cfg.leverage.split(":")[1]), "trade_mode": 0},
        "symbol_spec": {
            "name": cfg.symbol, "digits": 5, "point": 0.00001,
            "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0,
            "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
        }, "terminal": {"build": 5500, "connected": True},
    }))
    profiled = prepare_tester_run(cfg, tmp_path / "runs", broker_profile_path=broker)
    with pytest.raises(MT5TesterError, match="compiled EA not found"):
        run_terminal(terminal, profiled, profile)


def test_tester_completion_accepts_utf16_html_report(tmp_path):
    folder = prepare_tester_run(
        MT5TesterConfig(run_id="utf16-001", symbol="EURUSD@", timeframe="M1",
                       start_date="2024-01-01", end_date="2024-01-05"),
        tmp_path / "runs",
    )
    _mark_terminal_exited(folder)
    marker = tmp_path / "completion.json"
    marker.write_text(json.dumps({
        "schema_version": 1, "status": "tester_completed",
        "run_id": "utf16-001", "symbol": "EURUSD@", "server": "WMMarkets-Demo", "currency": "USD", "leverage": 100,
        "trade_mode": 0, "initial_deposit": 10000.0, "period_seconds": 60,
        "server": "WMMarkets-Demo", "currency": "USD", "leverage": 100,
        "trade_mode": 0, "initial_deposit": 10000.0,
        "steps": 2, "deals_logged": 0, "tester_deals": 0,
        "first_tick_time": 1704067200, "last_tick_time": 1704067260,
        "tester_profit": 0.0,
    }))
    report = tmp_path / "tester-utf16.htm"
    report.write_bytes("<html><body>Strategy Tester Unicode report content</body></html>".encode("utf-16"))
    result = verify_tester_completion(folder, report, marker)
    assert result["status"] == "tester_completed"
    assert (folder / "tester_report.htm").read_bytes() == report.read_bytes()


def test_prepare_broker_profile_enforces_volume_minimum_and_step(tmp_path):
    profile = tmp_path / "profile-volume.json"
    payload = {
        "schema_version": 1,
        "symbol": "EURUSD@",
        "account": {
            "server": "WMMarkets-Demo", "currency": "USD",
            "leverage": 100, "trade_mode": 0,
        },
        "symbol_spec": {
            "name": "EURUSD@", "point": 0.00001,
            "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0,
            "volume_min": 0.1, "volume_max": 10.0, "volume_step": 0.1,
        },
    }
    profile.write_text(json.dumps(payload))
    cfg = MT5TesterConfig(
        run_id="volume-min", symbol="EURUSD@", timeframe="M1",
        start_date="2024-01-01", end_date="2024-01-05", lots=0.01,
    )
    with pytest.raises(MT5TesterError, match="outside broker volume limits"):
        prepare_tester_run(cfg, tmp_path / "runs-min", broker_profile_path=profile)

    payload["symbol_spec"]["volume_min"] = 0.01
    payload["symbol_spec"]["volume_step"] = 0.01
    profile.write_text(json.dumps(payload))
    cfg = MT5TesterConfig(
        run_id="volume-step", symbol="EURUSD@", timeframe="M1",
        start_date="2024-01-01", end_date="2024-01-05", lots=0.015,
    )
    with pytest.raises(MT5TesterError, match="do not align"):
        prepare_tester_run(cfg, tmp_path / "runs-step", broker_profile_path=profile)


def test_run_terminal_rejects_modified_prepared_inputs(tmp_path, monkeypatch):
    import forex_ai.mt5_tester as tester

    cfg = config("modified-input")
    broker = tmp_path / "broker_profile.json"
    broker.write_text(json.dumps({
        "schema_version": 1, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": cfg.symbol,
        "account": {"server": cfg.expected_server, "currency": cfg.currency,
                    "leverage": int(cfg.leverage.split(":")[1]), "trade_mode": 0},
        "symbol_spec": {
            "name": cfg.symbol, "point": 0.00001,
            "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0,
            "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
        },
        "terminal": {"build": 5500, "connected": True},
    }))
    folder = prepare_tester_run(cfg, tmp_path / "runs", broker_profile_path=broker)
    (folder / "expert_inputs.set").write_text("InpLots=99.0\n")
    terminal = tmp_path / "terminal64.exe"
    terminal.write_bytes(b"fake terminal")
    profile = tmp_path / "MQL5" / "Profiles" / "Tester"
    monkeypatch.setattr(tester.sys, "platform", "win32")
    with pytest.raises(MT5TesterError, match="checksum"):
        run_terminal(terminal, folder, profile)



def test_mql5_bridge_source_keeps_tester_guard_broker_gates_and_deal_ledger():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "mt5" / "Experts" / "ForexAI" / "ForexAI_TesterBridge.mq5"
    )
    source = source_path.read_text(encoding="utf-8")
    required_contracts = (
        "MQLInfoInteger(MQL_TESTER)",
        "ACCOUNT_TRADE_MODE_DEMO",
        "InpExpectedServer",
        "InpExpectedSymbol",
        "InpExpectedCurrency",
        "InpExpectedLeverage",
        "InpExpectedDeposit",
        "OnTradeTransaction",
        "DEAL_COMMISSION",
        "DEAL_SWAP",
        "DEAL_FEE",
        "STAT_DEALS",
        "TesterStatistics(STAT_PROFIT)",
    )
    for contract in required_contracts:
        assert contract in source, f"MQL5 tester bridge is missing required contract: {contract}"
