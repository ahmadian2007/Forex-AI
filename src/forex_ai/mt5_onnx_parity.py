"""Prepare and verify non-trading MQL5 ONNX runtime parity checks."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_export_manifest(export_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    root = Path(export_dir)
    manifest_path = root / "export_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"ONNX export manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("python_onnx_parity", {}).get("status") != "passed":
        raise ValueError("Python/ONNX parity must pass before MQL5 preparation")
    if manifest.get("locked_test_used") is not False:
        raise ValueError("MQL5 parity preparation refuses locked-test-derived exports")
    if manifest.get("mql5_parity", {}).get("status") not in {"not_run", "pending"}:
        raise ValueError("MQL5 parity has already been recorded for this export")
    return root, manifest


def prepare_mt5_onnx_parity(
    export_dir: str | Path,
    terminal_data_dir: str | Path,
    *,
    run_id: str = "onnx-parity",
) -> Path:
    """Copy verified ONNX/vector assets and input preset into an MT5 data folder."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", run_id) or run_id in {".", ".."}:
        raise ValueError("run_id must contain only letters, digits, dot, underscore or hyphen")
    root, manifest = _load_export_manifest(export_dir)
    model_name = manifest.get("onnx_file")
    vectors_name = manifest.get("mql5_parity_vectors_csv")
    set_name = manifest.get("mt5_parity_set_file")
    if not all(isinstance(value, str) and Path(value).name == value for value in (model_name, vectors_name, set_name)):
        raise ValueError("export manifest contains unsafe or missing parity artifact names")

    sources = {
        "policy.onnx": (root / model_name, manifest.get("onnx_sha256")),
        "parity_vectors.csv": (root / vectors_name, manifest.get("mql5_parity_vectors_csv_sha256")),
        "ForexAI_ONNXParityTest.set": (root / set_name, manifest.get("mt5_parity_set_sha256")),
    }
    for name, (source, expected) in sources.items():
        if not source.is_file() or not isinstance(expected, str) or _sha256(source) != expected:
            raise ValueError(f"ONNX parity source artifact missing or checksum mismatch: {name}")

    files_dir = Path(terminal_data_dir) / "MQL5" / "Files" / "ForexAI"
    presets_dir = Path(terminal_data_dir) / "MQL5" / "Presets"
    files_dir.mkdir(parents=True, exist_ok=True)
    presets_dir.mkdir(parents=True, exist_ok=True)
    if (files_dir / "parity_result.csv").exists():
        raise FileExistsError("remove the previous parity_result.csv before preparing a new run")
    output = root / f"mt5_parity_preparation_{run_id}.json"
    if output.exists():
        raise FileExistsError(f"parity preparation manifest already exists: {output}")
    copied = {}
    for name in ("policy.onnx", "parity_vectors.csv"):
        source, expected = sources[name]
        destination = files_dir / name
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite existing terminal parity file: {destination}")
        shutil.copy2(source, destination)
        actual = _sha256(destination)
        if actual != expected:
            raise ValueError(f"copied MT5 parity artifact checksum mismatch: {name}")
        copied[name] = {"path": str(destination), "sha256": actual}

    preset_path = presets_dir / f"ForexAI_ONNXParityTest-{run_id}.set"
    if preset_path.exists():
        raise FileExistsError(f"MT5 parity preset already exists: {preset_path}")
    preset_text = sources["ForexAI_ONNXParityTest.set"][0].read_text(encoding="utf-8")
    if preset_text.count("InpRunId=") != 1:
        raise ValueError("exported MT5 parity preset must contain exactly one InpRunId")
    preset_text = re.sub(r"^InpRunId=.*$", f"InpRunId={run_id}", preset_text, flags=re.MULTILINE)
    preset_path.write_text(preset_text, encoding="utf-8")
    preset_sha = _sha256(preset_path)

    preparation = {
        "schema_version": 1,
        "run_id": run_id,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_export_manifest_sha256": _sha256(root / "export_manifest.json"),
        "model_sha256": manifest["onnx_sha256"],
        "vectors_sha256": manifest["mql5_parity_vectors_csv_sha256"],
        "vector_count": manifest["python_onnx_parity"]["vector_count"],
        "observation_dim": manifest["input_shape"][1],
        "terminal_files": copied,
        "preset": {"path": str(preset_path), "sha256": preset_sha},
        "launch_performed": False,
    }
    preparation["source_preset_sha256"] = sources["ForexAI_ONNXParityTest.set"][1]
    preparation["preset"]["sha256"] = preset_sha
    output.write_text(json.dumps(preparation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def verify_mt5_onnx_parity(
    export_dir: str | Path,
    result_csv: str | Path,
    model_file: str | Path,
    vectors_file: str | Path,
    output_path: str | Path,
    *,
    preparation_manifest_path: str | Path | None = None,
) -> Path:
    """Verify MQL5 result claims against the actual copied model and vector hashes."""
    root, manifest = _load_export_manifest(export_dir)
    result_path = Path(result_csv)
    with result_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError("MQL5 parity result must contain exactly one data row")
    result = rows[0]

    actual_model_sha = _sha256(model_file)
    actual_vectors_sha = _sha256(vectors_file)
    expected_model_sha = manifest["onnx_sha256"]
    expected_vectors_sha = manifest["mql5_parity_vectors_csv_sha256"]
    expected_count = int(manifest["python_onnx_parity"]["vector_count"])
    expected_dim = int(manifest["input_shape"][1])
    if actual_model_sha != expected_model_sha:
        raise ValueError("copied ONNX model checksum does not match export manifest")
    if actual_vectors_sha != expected_vectors_sha:
        raise ValueError("copied parity-vector checksum does not match export manifest")
    if result.get("status") != "passed":
        raise ValueError("MQL5 parity result is not marked passed")
    if result.get("error", ""):
        raise ValueError("MQL5 parity result contains an error message")
    if result.get("model_file") != "ForexAI\\policy.onnx" or result.get("vectors_file") != "ForexAI\\parity_vectors.csv":
        raise ValueError("MQL5 result file paths do not match the prepared parity assets")
    if not result.get("run_id"):
        raise ValueError("MQL5 parity result is missing run_id")
    if str(result.get("model_sha256", "")).lower() != expected_model_sha.lower():
        raise ValueError("MQL5 result model hash does not match the export")
    if str(result.get("vectors_sha256", "")).lower() != expected_vectors_sha.lower():
        raise ValueError("MQL5 result vector hash does not match the export")
    if int(result.get("vector_count", "-1")) != expected_count:
        raise ValueError("MQL5 did not process the expected number of parity vectors")
    if int(result.get("mismatch_count", "-1")) != 0:
        raise ValueError("MQL5 reported action mismatches")
    if int(result.get("observation_dim", "-1")) != expected_dim:
        raise ValueError("MQL5 observation dimension does not match the exported model")
    if result.get("input_name") != manifest["input_name"] or result.get("output_name") != manifest["output_name"]:
        raise ValueError("MQL5 tensor names do not match the ONNX export contract")
    terminal_build = int(result.get("terminal_build", "0"))
    if terminal_build <= 0:
        raise ValueError("MQL5 result is missing a valid terminal build number")
    preparation = None
    if preparation_manifest_path is not None:
        preparation = json.loads(Path(preparation_manifest_path).read_text(encoding="utf-8"))
        if preparation.get("run_id") != result.get("run_id"):
            raise ValueError("MQL5 result run_id does not match its preparation manifest")
        if preparation.get("source_export_manifest_sha256") != _sha256(root / "export_manifest.json"):
            raise ValueError("preparation manifest belongs to a different ONNX export")
        terminal_files = preparation.get("terminal_files") or {}
        if terminal_files.get("policy.onnx", {}).get("sha256") != actual_model_sha:
            raise ValueError("prepared model hash does not match the verified terminal model")
        if terminal_files.get("parity_vectors.csv", {}).get("sha256") != actual_vectors_sha:
            raise ValueError("prepared vector hash does not match the verified terminal vectors")

    target = Path(output_path)
    if target.exists():
        raise FileExistsError("MQL5 parity verification output already exists; refusing to overwrite")
    target.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "status": "passed",
        "run_id": result.get("run_id"),
        "model_sha256": actual_model_sha,
        "vectors_sha256": actual_vectors_sha,
        "vector_count": expected_count,
        "mismatch_count": 0,
        "observation_dim": expected_dim,
        "input_name": result["input_name"],
        "output_name": result["output_name"],
        "terminal_build": terminal_build,
        "mql5_result_csv_sha256": _sha256(result_path),
        "export_manifest_sha256": _sha256(root / "export_manifest.json"),
        "preparation_manifest_sha256": _sha256(preparation_manifest_path) if preparation_manifest_path else None,
        "locked_test_used": False,
    }
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target
