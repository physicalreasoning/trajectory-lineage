"""Descriptive filtering analysis for Experiment 3 (H3.6) for the statistics reviewer.

Applies frozen 5% false-removal thresholds from ``thresholds.json`` to a 500-query mixture
(50 reused source queries + 450 independent queries, 10% reuse) in each screened 16-channel
block of the main confirmation. Reports results only when independent retention >= 90%,
compared against 1,000 matched random masks and provenance-prioritized removal, with state
distance as reference.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from exposure_experiment import build_block, spec_from  # noqa: E402

from trajectory_lineage.detector_audit import (  # noqa: E402
    PinnedEncoders,
    background_normalized,
    cosine_aligned_matrix,
    describe_clips,
    finite_scores,
    object_track_matrix,
    ofs_matrix,
    render_clip_2d,
    state_distance_matrix,
)
from trajectory_lineage.exposure import block_streams, capacity_schedule, sample_event  # noqa: E402


def residual_mixture(
    item_losses: dict[str, dict[str, Any]],
    source_indices: np.ndarray,
    independent_indices: np.ndarray,
    keep_source: np.ndarray,
    keep_independent: np.ndarray,
    prevalence: float = 0.10,
) -> dict[str, float | None]:
    """Compute retained reuse gap G_tau and residual distortion pi_tau * G_tau."""

    r_s = float(keep_source.mean())
    r_i = float(keep_independent.mean())
    out: dict[str, float | None] = {"r_S": r_s, "r_I": r_i, "coverage": 0.0}
    total_q = len(keep_source) + len(keep_independent)
    out["coverage"] = float((keep_source.sum() + keep_independent.sum()) / total_q)
    if r_i == 0.0:
        out.update({"G": None, "pi_tau": None, "D": None})
        return out
    if r_s == 0.0:
        out.update({"G": None, "pi_tau": 0.0, "D": 0.0})
        return out

    b_s = np.asarray(item_losses["B"]["source"], dtype=np.float64)[source_indices][keep_source]
    c_s = np.asarray(item_losses["C"]["source"], dtype=np.float64)[source_indices][keep_source]
    b_i = np.asarray(item_losses["B"]["independent"], dtype=np.float64)[independent_indices][
        keep_independent
    ]
    c_i = np.asarray(item_losses["C"]["independent"], dtype=np.float64)[independent_indices][
        keep_independent
    ]
    source_gain = float(b_s.mean() - c_s.mean())
    ind_gain = float(b_i.mean() - c_i.mean())
    gap = source_gain - ind_gain
    pi_tau = prevalence * r_s / (prevalence * r_s + (1.0 - prevalence) * r_i)
    out.update({"G": gap, "pi_tau": float(pi_tau), "D": float(pi_tau * gap)})
    return out


def evaluate_block_filtering(
    *,
    item_losses: dict[str, dict[str, Any]],
    scores_source: dict[str, np.ndarray],
    scores_independent: dict[str, np.ndarray],
    thresholds_5pct: dict[str, float],
    source_indices: np.ndarray,
    independent_indices: np.ndarray,
    rng: np.random.Generator,
    prevalence: float = 0.10,
    random_masks: int = 1000,
    min_independent_retention: float = 0.90,
) -> dict[str, Any]:
    """Compare detector filtering, matched random masks, and provenance-first removal."""

    n_s = len(source_indices)
    n_i = len(independent_indices)
    unfiltered = residual_mixture(
        item_losses,
        source_indices,
        independent_indices,
        np.ones(n_s, dtype=bool),
        np.ones(n_i, dtype=bool),
        prevalence=prevalence,
    )
    provenance = residual_mixture(
        item_losses,
        source_indices,
        independent_indices,
        np.zeros(n_s, dtype=bool),
        np.ones(n_i, dtype=bool),
        prevalence=prevalence,
    )
    detectors_out: dict[str, Any] = {}
    for det, tau in thresholds_5pct.items():
        if det not in scores_source or det not in scores_independent:
            continue
        ks = finite_scores(scores_source[det])[source_indices] <= tau
        ki = finite_scores(scores_independent[det])[independent_indices] <= tau
        # Tie rule: scores equal to threshold are kept.
        stats = residual_mixture(
            item_losses, source_indices, independent_indices, ks, ki, prevalence=prevalence
        )
        r_i = float(stats["r_I"] or 0.0)
        n_removed = int((~ks).sum() + (~ki).sum())
        rand_d: list[float] = []
        rand_g: list[float] = []
        for _ in range(random_masks):
            mask = np.ones(n_s + n_i, dtype=bool)
            if n_removed > 0:
                mask[rng.choice(n_s + n_i, size=n_removed, replace=False)] = False
            rm = residual_mixture(
                item_losses,
                source_indices,
                independent_indices,
                mask[:n_s],
                mask[n_s:],
                prevalence=prevalence,
            )
            if rm["D"] is not None:
                rand_d.append(float(rm["D"]))
            if rm["G"] is not None:
                rand_g.append(float(rm["G"]))
        prov_removed_s = min(n_s, n_removed)
        prov_removed_i = max(0, n_removed - prov_removed_s)
        p_ks = np.ones(n_s, dtype=bool)
        p_ki = np.ones(n_i, dtype=bool)
        if prov_removed_s > 0:
            p_ks[:prov_removed_s] = False
        if prov_removed_i > 0:
            p_ki[:prov_removed_i] = False
        prov_matched = residual_mixture(
            item_losses, source_indices, independent_indices, p_ks, p_ki, prevalence=prevalence
        )
        detectors_out[det] = {
            "threshold_5pct": float(tau),
            "passes_coverage_floor": bool(r_i >= min_independent_retention),
            "filtered": stats if r_i >= min_independent_retention else None,
            "r_I": r_i,
            "r_S": float(stats["r_S"] or 0.0),
            "removed_total": n_removed,
            "random_matched_mean_D": float(np.mean(rand_d)) if rand_d else None,
            "random_matched_mean_G": float(np.mean(rand_g)) if rand_g else None,
            "provenance_matched": prov_matched,
        }
    return {
        "unfiltered": unfiltered,
        "provenance_exclusion": provenance,
        "detectors": detectors_out,
    }


def _score_block_state_only(args: tuple) -> dict[str, Any]:
    block_index, main_config, f_config, item_losses, tau_5 = args
    spec = spec_from(main_config)
    streams = block_streams(int(main_config["experiment_seed"]), int(block_index))
    block = build_block(main_config, np.random.default_rng(streams["data"]), spec)
    events = block["events"]
    renders = int(main_config["heldout_renders_per_source"])
    heldout_events = [ev for ev in events["sources"] for _ in range(renders)]
    gallery_events = events["base"] + events["sources"]
    s_mat = state_distance_matrix(heldout_events, gallery_events, 24)
    i_mat = state_distance_matrix(events["independent"], gallery_events, 24)
    rng = np.random.default_rng(int(f_config["seed"]) + int(block_index))
    s_idx = rng.choice(
        len(heldout_events), size=int(f_config["mixture_source_queries"]), replace=False
    )
    i_idx = rng.choice(
        len(events["independent"]),
        size=int(f_config["mixture_independent_queries"]),
        replace=False,
    )
    res = evaluate_block_filtering(
        item_losses=item_losses,
        scores_source={"state_distance": s_mat.max(axis=1)},
        scores_independent={"state_distance": i_mat.max(axis=1)},
        thresholds_5pct={"state_distance": float(tau_5["state_distance"])},
        source_indices=s_idx,
        independent_indices=i_idx,
        rng=rng,
        prevalence=float(f_config["prevalence"]),
        random_masks=int(f_config["random_masks"]),
        min_independent_retention=float(f_config["min_independent_retention"]),
    )
    return {"block_index": int(block_index), **res}


def _score_block_all(
    block_index: int,
    main_config: dict[str, Any],
    audit_config: dict[str, Any],
    f_config: dict[str, Any],
    item_losses: dict[str, dict[str, Any]],
    tau_5: dict[str, float],
    background_desc: dict[str, Any],
    encoders: PinnedEncoders,
) -> dict[str, Any]:
    spec = spec_from(main_config)
    streams = block_streams(int(main_config["experiment_seed"]), int(block_index))
    block = build_block(main_config, np.random.default_rng(streams["data"]), spec)
    events, seeds = block["events"], block["render_seeds"]
    renders = int(main_config["heldout_renders_per_source"])
    heldout_events = [ev for ev in events["sources"] for _ in range(renders)]
    gallery_events = events["base"] + events["sources"]
    gallery_seeds = seeds["base"] + seeds["rerender"]

    rng = np.random.default_rng(int(f_config["seed"]) + int(block_index))
    s_idx = rng.choice(
        len(heldout_events), size=int(f_config["mixture_source_queries"]), replace=False
    )
    i_idx = rng.choice(
        len(events["independent"]),
        size=int(f_config["mixture_independent_queries"]),
        replace=False,
    )

    def render_and_desc(ev_list, s_list, extract_tracks: bool = True):
        clips = np.stack(
            [
                render_clip_2d(ev, int(sd), None, 0, audit_config)
                for ev, sd in zip(ev_list, s_list, strict=True)
            ]
        )
        return describe_clips(clips, audit_config, encoders, extract_tracks=extract_tracks)

    g_desc = render_and_desc(gallery_events, gallery_seeds, extract_tracks=True)
    s_desc = render_and_desc(
        [heldout_events[i] for i in s_idx],
        [seeds["heldout"][i] for i in s_idx],
        extract_tracks=True,
    )
    i_desc = render_and_desc(
        [events["independent"][i] for i in i_idx],
        [seeds["independent"][i] for i in i_idx],
        extract_tracks=True,
    )

    top_k = int(audit_config["background_top_k"])
    max_shift = int(audit_config["object_track"]["max_shift_frames"])
    min_joint = int(audit_config["object_track"]["min_joint_frames"])
    width = int(audit_config["image_size"])

    def score_subset(q_desc, q_events):
        sscd = background_normalized(
            cosine_aligned_matrix(q_desc["sscd"], g_desc["sscd"]),
            cosine_aligned_matrix(q_desc["sscd"], background_desc["sscd"]),
            top_k,
        )
        dino = background_normalized(
            cosine_aligned_matrix(q_desc["dino"], g_desc["dino"]),
            cosine_aligned_matrix(q_desc["dino"], background_desc["dino"]),
            top_k,
        )
        ofs = ofs_matrix(q_desc["ofs"], g_desc["ofs"], k=3)
        trk, _ = object_track_matrix(
            q_desc["tracks"],
            g_desc["tracks"],
            max_shift=max_shift,
            min_joint_frames=min_joint,
            width=width,
        )
        st = state_distance_matrix(q_events, gallery_events, 24)
        return {
            "sscd_aligned_norm": sscd.max(axis=1),
            "dinov2_aligned_norm": dino.max(axis=1),
            "ofs_3": ofs.max(axis=1),
            "object_track": trk.max(axis=1),
            "state_distance": st.max(axis=1),
        }

    s_scores = score_subset(s_desc, [heldout_events[i] for i in s_idx])
    i_scores = score_subset(i_desc, [events["independent"][i] for i in i_idx])
    local_s = np.arange(len(s_idx))
    local_i = np.arange(len(i_idx))
    mapped_losses = {
        arm: {
            "source": np.asarray(item_losses[arm]["source"], dtype=np.float64)[s_idx],
            "independent": np.asarray(item_losses[arm]["independent"], dtype=np.float64)[i_idx],
        }
        for arm in ("B", "C")
    }
    res = evaluate_block_filtering(
        item_losses=mapped_losses,
        scores_source=s_scores,
        scores_independent=i_scores,
        thresholds_5pct=tau_5,
        source_indices=local_s,
        independent_indices=local_i,
        rng=rng,
        prevalence=float(f_config["prevalence"]),
        random_masks=int(f_config["random_masks"]),
        min_independent_retention=float(f_config["min_independent_retention"]),
    )
    return {"block_index": int(block_index), **res}


def summarize_filtering(per_block: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    def boot_ci(values: list[float]) -> list[float] | None:
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        means = arr[rng.integers(0, len(arr), size=(2000, len(arr)))].mean(axis=1)
        return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]

    detectors = list(per_block[0]["detectors"].keys()) if per_block else []
    summary: dict[str, Any] = {}
    for det in detectors:
        passed = [
            b["detectors"][det] for b in per_block if b["detectors"][det]["passes_coverage_floor"]
        ]
        mean_ri = (
            float(np.mean([b["detectors"][det]["r_I"] for b in per_block])) if per_block else 0.0
        )
        ds = [
            float(r["filtered"]["D"])
            for r in passed
            if r["filtered"] and r["filtered"]["D"] is not None
        ]
        gs = [
            float(r["filtered"]["G"])
            for r in passed
            if r["filtered"] and r["filtered"]["G"] is not None
        ]
        r_d = [
            float(r["random_matched_mean_D"])
            for r in passed
            if r["random_matched_mean_D"] is not None
        ]
        summary[det] = {
            "blocks_total": len(per_block),
            "blocks_passing_coverage_floor": len(passed),
            "mean_independent_retention": mean_ri,
            "residual_D_mean": float(np.mean(ds)) if ds else None,
            "residual_D_bootstrap_95": boot_ci(ds),
            "residual_G_mean": float(np.mean(gs)) if gs else None,
            "residual_G_bootstrap_95": boot_ci(gs),
            "random_matched_D_mean": float(np.mean(r_d)) if r_d else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/detector_filtering_2d.json")
    )
    parser.add_argument(
        "--audit-config", type=Path, default=Path("experiments/detector_audit_2d.json")
    )
    parser.add_argument("--state-only", action="store_true")
    parser.add_argument("--max-blocks", type=int, default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    f_config = json.loads(args.config.read_text(encoding="utf-8"))
    main_config = json.loads(Path(f_config["main_config"]).read_text(encoding="utf-8"))
    thresholds_data = json.loads(args.thresholds.read_text(encoding="utf-8"))
    tau_5 = {det: float(vals["0.05"]) for det, vals in thresholds_data["thresholds"].items()}

    export = json.loads(args.records.read_text(encoding="utf-8"))
    runs = export["runs"] if isinstance(export, dict) else export
    schedule = capacity_schedule(main_config)
    eligible = [
        run
        for run in sorted(runs, key=lambda r: int(r["block_index"]))
        if run["status"] == "completed"
        and schedule[int(run["block_index"])] == 16
        and float(run["screen_base_error"]) < float(run["screen_constant_velocity_error"])
    ]
    if args.max_blocks is not None:
        eligible = eligible[: args.max_blocks]

    if args.state_only:
        tasks = [
            (int(r["block_index"]), main_config, f_config, r["item_losses"], tau_5)
            for r in eligible
        ]
        if args.workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                per_block = list(pool.map(_score_block_state_only, tasks))
        else:
            per_block = [_score_block_state_only(t) for t in tasks]
    else:
        import torch

        audit_config = json.loads(args.audit_config.read_text(encoding="utf-8"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoders = PinnedEncoders(device, audit_config["model_pins"])
        bg_rng = np.random.default_rng(np.random.SeedSequence(int(f_config["seed"]) + 1))
        spec = spec_from(main_config)
        bg_events = [
            sample_event(bg_rng, spec) for _ in range(int(audit_config["background_clips"]))
        ]
        bg_seeds = [int(bg_rng.integers(0, 2**31 - 1)) for _ in bg_events]
        bg_clips = np.stack(
            [
                render_clip_2d(ev, sd, None, 0, audit_config)
                for ev, sd in zip(bg_events, bg_seeds, strict=True)
            ]
        )
        bg_desc = describe_clips(bg_clips, audit_config, encoders, extract_tracks=False)
        per_block = [
            _score_block_all(
                int(r["block_index"]),
                main_config,
                audit_config,
                f_config,
                r["item_losses"],
                tau_5,
                bg_desc,
                encoders,
            )
            for r in eligible
        ]

    output = {
        "schema": "exp3_detector_filtering_2d_v1",
        "status": "descriptive",
        "prevalence": float(f_config["prevalence"]),
        "blocks": [b["block_index"] for b in per_block],
        "summary": summarize_filtering(per_block, int(f_config["seed"])),
        "per_block": per_block,
        "seconds": time.perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {args.out} ({len(per_block)} blocks, {output['seconds']:.1f}s)")


if __name__ == "__main__":
    main()
