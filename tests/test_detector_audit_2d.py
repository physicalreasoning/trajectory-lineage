"""Unit tests for the 2D duplicate-detector audit (uses dev split and synthetic records only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("PIL")

from trajectory_lineage.detector_audit import (  # noqa: E402
    PRIMARY_DETECTORS,
    TRANSFORMS,
    analyze_detector_audit,
    build_split_manifest,
    calibrate_scores,
    check_seed_collisions,
    compute_auroc,
    event_from_dict,
    event_spec_from,
    extract_object_tracks,
    gallery_has_two_complete_tracks,
    holm_adjust,
    object_track_matrix,
    quantile_threshold,
    query_has_joint_pair,
    render_clip_2d,
    sha256_file,
    verify_test_authorization,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dev_config() -> dict:
    return {
        "name": "detector_audit_2d_test",
        "splits": {"calibration": 2026122511, "test": 2026122512, "dev": 2026122513},
        "bootstrap": {"draws": 200, "seed": 2026122520},
        "dev_counts": {
            "gallery_trajectories": 12,
            "positive_queries": 4,
            "hard_negative_queries": 4,
            "easy_negative_queries": 8,
            "background_clips": 6,
        },
        "gallery_trajectories": 500,
        "positive_queries": 200,
        "hard_negative_queries": 200,
        "easy_negative_queries": 600,
        "background_clips": 500,
        "clip_frames": 24,
        "simulated_frames": 27,
        "time_shift_frames": 3,
        "frame_dt": 0.04,
        "image_size": 224,
        "learned_frame_indices": [0, 3, 6, 9, 12, 15, 18, 21],
        "background_top_k": 10,
        "hard_negative_band": {
            "low_fraction": 0.25,
            "high_fraction": 0.50,
            "box_multiplier": 2.5,
        },
        "object_track": {
            "diff_threshold": 20.0,
            "min_area": 40,
            "max_link_dist": 0.16,
            "max_tracks": 3,
            "min_joint_frames": 12,
            "max_shift_frames": 3,
        },
        "operating_points": [0.01, 0.05],
        "copy_gate": {"min_auroc": 0.95, "min_recall_at_5pct": 0.80},
    }


def _synthetic_scores(
    *,
    n_pos: int = 20,
    n_hard: int = 20,
    n_easy: int = 40,
    seed: int = 7,
    dino_copy_strong: bool = True,
    ofs_copy_strong: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    scores: dict = {}
    q_fail: dict = {}
    for t in TRANSFORMS:
        scores[t] = {}
        q_fail[t] = {}
        for role, n in (("positive", n_pos), ("hard", n_hard), ("easy", n_easy)):
            entry = {}
            for det in PRIMARY_DETECTORS:
                if role == "positive":
                    if (
                        det == "dinov2_aligned_norm"
                        and t == "copy_reencode"
                        and not dino_copy_strong
                    ):
                        vals = rng.normal(0.0, 1.0, size=n)
                    elif det == "ofs_3" and t == "copy_reencode" and not ofs_copy_strong:
                        vals = rng.normal(0.0, 1.0, size=n)
                    elif det == "object_track" and t == "appearance":
                        vals = rng.normal(5.0, 0.2, size=n)
                    elif det in ("sscd_aligned_norm", "dinov2_aligned_norm") and t == "appearance":
                        vals = rng.normal(-2.0, 0.5, size=n)
                    elif det == "ofs_3" and t == "appearance":
                        vals = rng.normal(1.0, 0.5, size=n)
                    else:
                        vals = rng.normal(4.0, 0.5, size=n)
                elif role == "hard":
                    vals = rng.normal(1.5 if det == "object_track" else 0.0, 0.5, size=n)
                else:
                    vals = rng.normal(0.0, 0.5, size=n)
                entry[det] = {"score": vals.tolist(), "argbest": [0] * n}
            scores[t][role] = entry
            q_fail[t][role] = 0
    return {
        "scores": scores,
        "extraction_failures": {"gallery_failed": 0, "gallery_total": 50, "queries": q_fail},
    }


def test_seed_collisions_pass_for_audit_seeds() -> None:
    check_seed_collisions(_dev_config(), REPO_ROOT)


def test_seed_collisions_catch_main_experiment_seed() -> None:
    cfg = _dev_config()
    cfg["splits"]["calibration"] = 2026103001  # exposure2d_confirmation.json seed
    with pytest.raises(ValueError, match="collide"):
        check_seed_collisions(cfg, REPO_ROOT)


def test_quantile_threshold_higher_and_tie_rule() -> None:
    # n = 100 -> 1 - 0.05 = 0.95 -> index ceil(99 * 0.95) = 95 (0-based)
    arr = np.arange(100, dtype=np.float64)
    tau = quantile_threshold(arr, 0.05)
    assert tau == 95.0
    # Strict '>' removal means tie at 95.0 is NOT removed -> 4 values above (96,97,98,99)
    assert int((arr > tau).sum()) == 4
    # Non-finite values stay in denominator at bottom floor.
    arr_with_nan = np.concatenate([np.array([np.nan, -np.inf]), np.arange(98, dtype=np.float64)])
    tau2 = quantile_threshold(arr_with_nan, 0.05)
    assert tau2 == 93.0


def test_auroc_with_extraction_failures_lowest_rank() -> None:
    pos = np.array([0.8, 0.9, -np.inf])
    neg = np.array([0.1, 0.2, 0.3])
    # Two positives beat all 3 negatives (6), one failed positive loses to all 3 negatives (0).
    assert compute_auroc(pos, neg) == pytest.approx(6.0 / 9.0)


def test_holm_adjust_step_down() -> None:
    res = holm_adjust({"a": 0.01, "b": 0.024, "c": 0.04}, alpha=0.05)
    # Sorted: a (0.01 <= 0.05/3=0.0167), b (0.024 <= 0.05/2=0.025), c (0.04 <= 0.05/1=0.05)
    assert res == {"a": True, "b": True, "c": True}
    res2 = holm_adjust({"a": 0.02, "b": 0.01, "c": 0.04}, alpha=0.05)
    assert res2 == {"b": True, "a": True, "c": True}
    res3 = holm_adjust({"a": 0.02, "b": 0.03, "c": 0.04}, alpha=0.05)
    assert res3 == {"a": False, "b": False, "c": False}


def test_dev_split_manifest_and_rendering_all_transforms() -> None:
    cfg = _dev_config()
    manifest = build_split_manifest(cfg, "dev")
    assert len(manifest["gallery_states"]) == 12
    assert len(manifest["hard_states"]) == 4
    assert len(manifest["easy_states"]) == 8
    spec = event_spec_from(cfg)
    ev = event_from_dict(manifest["gallery_states"][0], spec)
    base_clip = render_clip_2d(ev, manifest["gallery_appearance_seeds"][0], None, 0, cfg)
    assert base_clip.shape == (24, 224, 224, 3)
    base_tracks = extract_object_tracks(base_clip)
    assert gallery_has_two_complete_tracks(base_tracks)
    assert query_has_joint_pair(base_tracks, min_joint_frames=12)
    for t in TRANSFORMS:
        clip = render_clip_2d(
            ev,
            manifest["query_appearance_seeds"][t]["positive"][0],
            t,
            manifest["query_transform_seeds"][t]["positive"][0],
            cfg,
        )
        assert clip.shape == (24, 224, 224, 3)
        assert clip.dtype == np.uint8


def test_object_track_matrix_invariance_and_failures() -> None:
    cfg = _dev_config()
    manifest = build_split_manifest(cfg, "dev")
    spec = event_spec_from(cfg)
    ev = event_from_dict(manifest["gallery_states"][0], spec)
    g_clip = render_clip_2d(ev, manifest["gallery_appearance_seeds"][0], None, 0, cfg)
    m_clip = render_clip_2d(ev, manifest["gallery_appearance_seeds"][0] + 1, "mirror", 1, cfg)
    t_clip = render_clip_2d(ev, manifest["gallery_appearance_seeds"][0] + 2, "time_shift", 2, cfg)
    g_tr = extract_object_tracks(g_clip)[None]
    m_tr = extract_object_tracks(m_clip)[None]
    t_tr = extract_object_tracks(t_clip)[None]
    failed_tr = np.full((1, 3, 24, 2), np.nan, dtype=np.float32)

    sim_m, fail_m = object_track_matrix(m_tr, g_tr, max_shift=3, min_joint_frames=12, width=224)
    sim_t, fail_t = object_track_matrix(t_tr, g_tr, max_shift=3, min_joint_frames=12, width=224)
    sim_f, fail_f = object_track_matrix(
        failed_tr, g_tr, max_shift=3, min_joint_frames=12, width=224
    )

    assert not fail_m[0] and sim_m[0, 0] > -0.02
    assert not fail_t[0] and sim_t[0, 0] > -0.02
    assert fail_f[0] and not np.isfinite(sim_f[0, 0])


def test_copy_gate_forces_p_one_for_dependent_hypotheses(tmp_path: Path) -> None:
    cfg = _dev_config()
    cfg_path = tmp_path / "cfg.json"
    man_path = tmp_path / "man.json"
    cal_path = tmp_path / "cal.json.gz"
    cfg_path.write_text(json.dumps(cfg))
    man_path.write_text("{}")
    cal_path.write_bytes(b"placeholder")

    cal = _synthetic_scores(seed=1, dino_copy_strong=False, ofs_copy_strong=False)
    test = _synthetic_scores(seed=2, dino_copy_strong=False, ofs_copy_strong=False)
    th = calibrate_scores(
        cal,
        config_path=cfg_path,
        manifest_path=man_path,
        cal_scores_path=cal_path,
        repo_root=REPO_ROOT,
    )
    assert th["copy_gate"]["dinov2_aligned_norm"]["passed"] is False
    assert th["copy_gate"]["ofs_3"]["passed"] is False
    assert th["copy_gate"]["object_track"]["passed"] is True

    res = analyze_detector_audit(cal, test, th, draws=100, seed=2026122520)
    assert res["hypotheses"]["untested_by_copy_gate"]["H3.3"] is True
    assert res["hypotheses"]["untested_by_copy_gate"]["H3.4"] is True
    assert res["hypotheses"]["untested_by_copy_gate"]["H3.5"] is False
    assert res["hypotheses"]["p_values"]["H3.3"] == 1.0
    assert res["hypotheses"]["p_values"]["H3.4"] == 1.0
    assert res["hypotheses"]["p_values"]["H3.5"] < 0.05


def test_test_authorization_gate_refuses_missing_or_unsealed(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.json"
    amend_path = tmp_path / "nov20.md"
    th_path = tmp_path / "thresholds.json"
    cfg_path.write_text("{}")
    amend_path.write_text("amendment")
    th_path.write_text(json.dumps({"config_sha256": sha256_file(cfg_path), "code_sha256": {}}))

    with pytest.raises(PermissionError, match="amendment"):
        verify_test_authorization(
            repo_root=REPO_ROOT,
            config_path=cfg_path,
            amendment_path=None,
            amendment_sha256=None,
            thresholds_path=None,
            thresholds_sha256=None,
            out_path=tmp_path / "SEALED_test" / "scores.json.gz",
        )
    with pytest.raises(PermissionError, match="code_sha256"):
        verify_test_authorization(
            repo_root=REPO_ROOT,
            config_path=cfg_path,
            amendment_path=amend_path,
            amendment_sha256=sha256_file(amend_path),
            thresholds_path=th_path,
            thresholds_sha256=sha256_file(th_path),
            out_path=tmp_path / "SEALED_test" / "scores.json.gz",
        )
    from trajectory_lineage.detector_audit import code_hashes

    # Matching code_sha256 still refuses an unsealed output directory.
    th_path.write_text(
        json.dumps(
            {
                "config_sha256": sha256_file(cfg_path),
                "code_sha256": code_hashes(REPO_ROOT),
            }
        )
    )
    with pytest.raises(PermissionError, match="SEALED_"):
        verify_test_authorization(
            repo_root=REPO_ROOT,
            config_path=cfg_path,
            amendment_path=amend_path,
            amendment_sha256=sha256_file(amend_path),
            thresholds_path=th_path,
            thresholds_sha256=sha256_file(th_path),
            out_path=tmp_path / "unsealed" / "scores.json.gz",
        )
