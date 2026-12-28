import csv
import hashlib
import json

import pytest

from forex_ai.mt5_onnx_parity import prepare_mt5_onnx_parity, verify_mt5_onnx_parity


def make_export(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    model = root / "policy.onnx"
    model.write_bytes(b"onnx-model")
    vectors = root / "parity_vectors.csv"
    vectors.write_text("expected_action,observation_0\n1,0.25\n", encoding="utf-8")
    preset = root / "mt5_parity_inputs.set"
    preset.write_text(
        "InpRunId=onnx-parity\n"
        "InpModelFile=ForexAI\\policy.onnx\n"
        "InpVectorsFile=ForexAI\\parity_vectors.csv\n",
        encoding="utf-8",
    )
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "onnx_file": model.name, "onnx_sha256": sha(model),
        "mql5_parity_vectors_csv": vectors.name, "mql5_parity_vectors_csv_sha256": sha(vectors),
        "mt5_parity_set_file": preset.name, "mt5_parity_set_sha256": sha(preset),
        "input_shape": [1, 1], "input_name": "observation", "output_name": "action",
        "python_onnx_parity": {"status": "passed", "vector_count": 1},
        "mql5_parity": {"status": "not_run"}, "locked_test_used": False,
    }
    (root / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, manifest


def test_prepare_mt5_onnx_parity_copies_and_hashes_artifacts(tmp_path):
    root, manifest = make_export(tmp_path)
    terminal = tmp_path / "terminal"
    output = prepare_mt5_onnx_parity(root, terminal, run_id="run-001")
    prep = json.loads(output.read_text())
    assert prep["launch_performed"] is False
    assert prep["model_sha256"] == manifest["onnx_sha256"]
    assert (terminal / "MQL5" / "Files" / "ForexAI" / "policy.onnx").is_file()
    assert (terminal / "MQL5" / "Files" / "ForexAI" / "parity_vectors.csv").is_file()
    preset = terminal / "MQL5" / "Presets" / "ForexAI_ONNXParityTest-run-001.set"
    assert preset.is_file()
    assert "InpRunId=run-001" in preset.read_text()


def test_verify_mt5_onnx_parity_checks_actual_hashes_and_machine_result(tmp_path):
    root, manifest = make_export(tmp_path)
    result = tmp_path / "parity_result.csv"
    with result.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "run_id", "status", "model_file", "model_sha256", "vectors_file", "vectors_sha256",
            "vector_count", "mismatch_count", "terminal_build", "input_name", "output_name",
            "observation_dim", "error",
        ])
        writer.writeheader()
        writer.writerow({
            "run_id": "run-001", "status": "passed",
            "model_file": "ForexAI\\policy.onnx", "model_sha256": manifest["onnx_sha256"].upper(),
            "vectors_file": "ForexAI\\parity_vectors.csv",
            "vectors_sha256": manifest["mql5_parity_vectors_csv_sha256"].upper(),
            "vector_count": 1, "mismatch_count": 0, "terminal_build": 5500,
            "input_name": "observation", "output_name": "action", "observation_dim": 1,
            "error": "",
        })
    terminal = tmp_path / "terminal"
    preparation_path = prepare_mt5_onnx_parity(root, terminal, run_id="run-001")
    output = verify_mt5_onnx_parity(
        root, result, root / "policy.onnx", root / "parity_vectors.csv",
        tmp_path / "verified.json", preparation_manifest_path=preparation_path,
    )
    report = json.loads(output.read_text())
    assert report["status"] == "passed"
    assert report["terminal_build"] == 5500
    assert report["locked_test_used"] is False


def test_verify_mt5_onnx_parity_rejects_wrong_model_file(tmp_path):
    root, manifest = make_export(tmp_path)
    result = tmp_path / "parity_result.csv"
    result.write_text(
        "status,model_sha256,vectors_sha256,vector_count,mismatch_count,terminal_build,input_name,output_name,observation_dim\n"
        f"passed,{manifest['onnx_sha256']},{manifest['mql5_parity_vectors_csv_sha256']},1,0,5500,observation,action,1\n",
        encoding="utf-8",
    )
    wrong = tmp_path / "wrong.onnx"
    wrong.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="model checksum"):
        verify_mt5_onnx_parity(
            root, result, wrong, root / "parity_vectors.csv", tmp_path / "bad.json",
        )


def test_prepare_refuses_stale_terminal_parity_result(tmp_path):
    root, _ = make_export(tmp_path)
    terminal = tmp_path / "terminal"
    stale = terminal / "MQL5" / "Files" / "ForexAI" / "parity_result.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale", encoding="utf-8")
    with pytest.raises(FileExistsError, match="previous parity_result"):
        prepare_mt5_onnx_parity(root, terminal, run_id="run-new")
