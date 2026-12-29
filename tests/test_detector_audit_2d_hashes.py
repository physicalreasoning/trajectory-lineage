"""Hash and line-ending checks for the frozen 2D detector audit thresholds (no ML deps)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_detector_audit_2d_thresholds_hashes_and_lf() -> None:
    thresholds_path = REPO_ROOT / "results" / "detector_audit_2d" / "thresholds.json"
    data = json.loads(thresholds_path.read_text(encoding="utf-8"))

    config_path_str = data["config_path"]
    assert "\\" not in config_path_str

    config_path = REPO_ROOT / config_path_str
    manifest_path = REPO_ROOT / "results" / "detector_audit_2d" / "manifest_calibration.json"
    scores_path = REPO_ROOT / "results" / "detector_audit_2d" / "scores_calibration.json.gz"

    assert data["config_sha256"] == _sha256(config_path)
    assert data["calibration_manifest_sha256"] == _sha256(manifest_path)
    assert data["calibration_scores_sha256"] == _sha256(scores_path)

    text_files = [thresholds_path, config_path, manifest_path]
    for rel_path, expected in data["code_sha256"].items():
        code_path = REPO_ROOT / rel_path
        assert expected == _sha256(code_path), f"SHA-256 mismatch for {rel_path}"
        text_files.append(code_path)

    for path in text_files:
        assert b"\r" not in path.read_bytes(), f"CR byte found in {path}"
