"""Unit tests for the descriptive 2D filtering analysis (H3.6) on synthetic records."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("PIL")

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "detector_filtering_2d.py"
_SPEC = importlib.util.spec_from_file_location("detector_filtering_2d", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
filtering = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(filtering)


def test_residual_mixture_math() -> None:
    item_losses = {
        "B": {"source": [0.10] * 10, "independent": [0.10] * 20},
        "C": {"source": [0.05] * 10, "independent": [0.10] * 20},
    }
    s_idx = np.arange(10)
    i_idx = np.arange(20)
    res = filtering.residual_mixture(
        item_losses,
        s_idx,
        i_idx,
        np.ones(10, dtype=bool),
        np.ones(20, dtype=bool),
        prevalence=0.10,
    )
    assert abs(res["G"] - 0.05) < 1e-12
    assert abs(res["pi_tau"] - 0.10) < 1e-12
    assert abs(res["D"] - 0.005) < 1e-12


def test_filtering_respects_coverage_floor_and_ties() -> None:
    rng = np.random.default_rng(42)
    n_s, n_i = 50, 450
    item_losses = {
        "B": {"source": np.full(n_s, 0.20), "independent": np.full(n_i, 0.20)},
        "C": {"source": np.full(n_s, 0.10), "independent": np.full(n_i, 0.20)},
    }
    s_idx = np.arange(n_s)
    i_idx = np.arange(n_i)
    # Good detector removes 48/50 sources and 10/450 independent (r_I = 440/450 >= 0.90).
    s_good = np.concatenate([np.full(48, 2.0), np.full(2, 1.0)])  # 2 ties kept!
    i_good = np.concatenate([np.full(10, 2.0), np.full(440, 1.0)])
    # Over-aggressive detector removes 100/450 independent (r_I < 0.90 -> filtered is None).
    s_bad = np.full(n_s, 2.0)
    i_bad = np.concatenate([np.full(100, 2.0), np.full(350, 0.0)])

    out = filtering.evaluate_block_filtering(
        item_losses=item_losses,
        scores_source={"object_track": s_good, "bad_det": s_bad},
        scores_independent={"object_track": i_good, "bad_det": i_bad},
        thresholds_5pct={"object_track": 1.0, "bad_det": 1.0},
        source_indices=s_idx,
        independent_indices=i_idx,
        rng=rng,
        prevalence=0.10,
        random_masks=50,
        min_independent_retention=0.90,
    )
    good = out["detectors"]["object_track"]
    assert good["passes_coverage_floor"] is True
    assert good["r_S"] == 2 / 50
    assert good["r_I"] == 440 / 450
    assert good["filtered"]["D"] < out["unfiltered"]["D"]

    bad = out["detectors"]["bad_det"]
    assert bad["passes_coverage_floor"] is False
    assert bad["filtered"] is None
