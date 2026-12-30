"""CLI unit and smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

from attrition_predictor.cli import main
from attrition_predictor.config import DEFAULT_FEATURE_VALUES


def test_cli_predict_with_json_file(
    tmp_path: Path,
    trained_test_artifacts: tuple[Path, dict],
    capsys,
) -> None:
    model_path, _ = trained_test_artifacts
    payload_file = tmp_path / "employee.json"
    payload_file.write_text(json.dumps(DEFAULT_FEATURE_VALUES), encoding="utf-8")

    exit_code = main(
        [
            "predict",
            "--input-json",
            str(payload_file),
            "--model",
            str(model_path),
            "--top-n",
            "3",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert 0.0 <= parsed["attrition_probability"] <= 1.0
    assert len(parsed["top_factors"]) == 3
