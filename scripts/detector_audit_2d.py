"""CLI for the registered 2D duplicate-detector audit (Experiment 3, H3.3-H3.5).

Subcommands:
  splits     Generate calibration, test, and dev manifests (states and seeds only).
  extract    Render clips and extract resumable descriptor caches for one split.
  score      Compute per-query detector scores from cached descriptors.
  calibrate  Compute frozen 1% and 5% thresholds and the calibration copy-gate table.
  analyze    Run the paired 10,000-draw family bootstrap and Holm family H3.3-H3.5.

The test split refuses to run in ``extract`` and ``score`` without the filed amendment and its
SHA-256, the frozen thresholds and their SHA-256, a clean git checkout tagged
``exp3-detector-freeze-*``, and an output path inside a ``SEALED_*`` folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trajectory_lineage.detector_audit import (
    ROLES,
    TRANSFORMS,
    PinnedEncoders,
    analyze_detector_audit,
    background_normalized,
    build_split_manifest,
    calibrate_scores,
    check_seed_collisions,
    cosine_aligned_matrix,
    describe_clips,
    event_from_dict,
    event_spec_from,
    exact_matrix,
    gallery_has_two_complete_tracks,
    load_descriptors,
    load_gz_json,
    object_track_matrix,
    ofs_matrix,
    render_clip_2d,
    save_descriptors,
    save_gz_json,
    sha256_file,
    state_distance_matrix,
    verify_test_authorization,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _extract_group(
    *,
    events,
    appearance_seeds: list[int],
    transform: str | None,
    transform_seeds: list[int] | None,
    config: dict[str, Any],
    encoders: PinnedEncoders,
    out_path: Path,
    chunk: int,
    extract_tracks: bool,
) -> None:
    if out_path.exists():
        print(f"  skip existing {out_path.name}", flush=True)
        return
    t_seeds = transform_seeds if transform_seeds is not None else [0] * len(events)
    parts: list[dict[str, np.ndarray]] = []
    for start in range(0, len(events), chunk):
        end = min(len(events), start + chunk)
        clips = np.stack(
            [
                render_clip_2d(
                    events[i], int(appearance_seeds[i]), transform, int(t_seeds[i]), config
                )
                for i in range(start, end)
            ]
        )
        parts.append(describe_clips(clips, config, encoders, extract_tracks=extract_tracks))
    merged = {key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]}
    save_descriptors(out_path, merged)
    print(f"  saved {out_path.name} (n={len(events)})", flush=True)


def cmd_splits(args: argparse.Namespace) -> None:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    check_seed_collisions(config, REPO_ROOT)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, str] = {}
    for split_name in args.splits:
        print(f"building split={split_name}...", flush=True)
        path = args.out_dir / f"manifest_{split_name}.json"
        manifest = build_split_manifest(config, split_name)
        path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        digest = sha256_file(path)
        summary[split_name] = digest
        print(f"wrote {path} SHA-256={digest}", flush=True)
    print(json.dumps(summary, indent=2))


def _resolve_manifest(args: argparse.Namespace) -> Path:
    return args.manifest or (Path("results/detector_audit_2d") / f"manifest_{args.split}.json")


def _maybe_authorize_test(args: argparse.Namespace, out_path: Path) -> dict[str, Any] | None:
    if args.split != "test":
        return None
    return verify_test_authorization(
        repo_root=REPO_ROOT,
        config_path=args.config,
        amendment_path=args.amendment,
        amendment_sha256=args.amendment_sha256,
        thresholds_path=args.thresholds,
        thresholds_sha256=args.thresholds_sha256,
        out_path=out_path,
    )


def cmd_extract(args: argparse.Namespace) -> None:
    auth = _maybe_authorize_test(args, args.cache_dir)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    check_seed_collisions(config, REPO_ROOT)
    manifest_path = _resolve_manifest(args)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = event_spec_from(config)
    device = _device(args.device)
    encoders = PinnedEncoders(device, config["model_pins"])
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(f"extract split={args.split} device={device} cache={args.cache_dir}", flush=True)

    gallery_events = [event_from_dict(s, spec) for s in manifest["gallery_states"]]
    background_events = [event_from_dict(s, spec) for s in manifest["background_states"]]
    positive_events = [gallery_events[i] for i in manifest["positive_sources"]]
    hard_events = [event_from_dict(s, spec) for s in manifest["hard_states"]]
    easy_events = [event_from_dict(s, spec) for s in manifest["easy_states"]]
    role_events = {"positive": positive_events, "hard": hard_events, "easy": easy_events}

    _extract_group(
        events=gallery_events,
        appearance_seeds=manifest["gallery_appearance_seeds"],
        transform=None,
        transform_seeds=None,
        config=config,
        encoders=encoders,
        out_path=args.cache_dir / "gallery.npz",
        chunk=args.chunk,
        extract_tracks=True,
    )
    _extract_group(
        events=background_events,
        appearance_seeds=manifest["background_appearance_seeds"],
        transform=None,
        transform_seeds=None,
        config=config,
        encoders=encoders,
        out_path=args.cache_dir / "background.npz",
        chunk=args.chunk,
        extract_tracks=False,
    )
    for transform in TRANSFORMS:
        for role in ROLES:
            _extract_group(
                events=role_events[role],
                appearance_seeds=manifest["query_appearance_seeds"][transform][role],
                transform=transform,
                transform_seeds=manifest["query_transform_seeds"][transform][role],
                config=config,
                encoders=encoders,
                out_path=args.cache_dir / f"{transform}__{role}.npz",
                chunk=args.chunk,
                extract_tracks=True,
            )
    if auth is not None:
        (args.cache_dir / "authorization.json").write_text(
            json.dumps(auth, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    print(f"extract done in {time.perf_counter() - started:.1f}s", flush=True)


def cmd_score(args: argparse.Namespace) -> None:
    auth = _maybe_authorize_test(args, args.out)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    check_seed_collisions(config, REPO_ROOT)
    manifest_path = _resolve_manifest(args)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = event_spec_from(config)
    frames = int(config["clip_frames"])
    top_k = int(config["background_top_k"])
    max_shift = int(config["object_track"]["max_shift_frames"])
    min_joint = int(config["object_track"]["min_joint_frames"])
    width = int(config["image_size"])
    started = time.perf_counter()

    gallery_events = [event_from_dict(s, spec) for s in manifest["gallery_states"]]
    positive_events = [gallery_events[i] for i in manifest["positive_sources"]]
    hard_events = [event_from_dict(s, spec) for s in manifest["hard_states"]]
    easy_events = [event_from_dict(s, spec) for s in manifest["easy_states"]]
    role_events = {"positive": positive_events, "hard": hard_events, "easy": easy_events}

    gallery = load_descriptors(args.cache_dir / "gallery.npz")
    background = load_descriptors(args.cache_dir / "background.npz")
    gallery_failed = sum(
        not gallery_has_two_complete_tracks(gallery["tracks"][i])
        for i in range(len(gallery_events))
    )

    targets = np.asarray(manifest["positive_sources"], dtype=np.int64)
    scores: dict[str, dict[str, dict[str, Any]]] = {}
    query_failures: dict[str, dict[str, int]] = {}
    items_scored = 0

    for transform in TRANSFORMS:
        scores[transform] = {}
        query_failures[transform] = {}
        for role in ROLES:
            query = load_descriptors(args.cache_dir / f"{transform}__{role}.npz")
            sscd_raw = cosine_aligned_matrix(query["sscd"], gallery["sscd"])
            sscd_bg = cosine_aligned_matrix(query["sscd"], background["sscd"])
            dino_raw = cosine_aligned_matrix(query["dino"], gallery["dino"])
            dino_bg = cosine_aligned_matrix(query["dino"], background["dino"])
            track_mat, track_failed = object_track_matrix(
                query["tracks"],
                gallery["tracks"],
                max_shift=max_shift,
                min_joint_frames=min_joint,
                width=width,
            )
            matrices = {
                "exact_hash": exact_matrix(query["hash"], gallery["hash"]),
                "sscd_aligned_norm": background_normalized(sscd_raw, sscd_bg, top_k),
                "dinov2_aligned_norm": background_normalized(dino_raw, dino_bg, top_k),
                "ofs_3": ofs_matrix(query["ofs"], gallery["ofs"], k=3),
                "object_track": track_mat,
                "state_distance": state_distance_matrix(role_events[role], gallery_events, frames),
            }
            role_entry: dict[str, Any] = {}
            for det, mat in matrices.items():
                best = np.max(mat, axis=1)
                argbest = np.argmax(mat, axis=1)
                rec: dict[str, Any] = {
                    "score": [float(v) if np.isfinite(v) else None for v in best],
                    "argbest": [int(v) for v in argbest],
                }
                if role == "positive":
                    t_scores = mat[np.arange(len(targets)), targets]
                    greater = (mat > t_scores[:, None]).sum(axis=1)
                    ties = (mat == t_scores[:, None]).sum(axis=1) - 1
                    rec["rank"] = [
                        float(1 + g + 0.5 * ti) for g, ti in zip(greater, ties, strict=True)
                    ]
                role_entry[det] = rec
            scores[transform][role] = role_entry
            query_failures[transform][role] = int(track_failed.sum())
            items_scored += len(role_events[role])
            print(f"  scored {transform:13s} {role:8s} n={len(role_events[role])}", flush=True)

    payload: dict[str, Any] = {
        "schema": "exp3_detector_audit_2d_scores_v1",
        "split": args.split,
        "config_sha256": sha256_file(args.config),
        "manifest_sha256": sha256_file(manifest_path),
        "positive_sources": manifest["positive_sources"],
        "items_scored": items_scored,
        "seconds": time.perf_counter() - started,
        "extraction_failures": {
            "gallery_failed": int(gallery_failed),
            "gallery_total": int(len(gallery_events)),
            "queries": query_failures,
        },
        "scores": scores,
    }
    if auth is not None:
        payload["authorization"] = auth
    save_gz_json(args.out, payload)
    print(f"wrote {args.out} SHA-256={sha256_file(args.out)} items={items_scored}", flush=True)


def cmd_calibrate(args: argparse.Namespace) -> None:
    cal_scores = load_gz_json(args.calibration_scores)
    manifest_path = args.manifest or Path("results/detector_audit_2d/manifest_calibration.json")
    result = calibrate_scores(
        cal_scores,
        config_path=args.config,
        manifest_path=manifest_path,
        cal_scores_path=args.calibration_scores,
        repo_root=REPO_ROOT,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {args.out} SHA-256={sha256_file(args.out)}", flush=True)
    print(json.dumps(result["copy_gate"], indent=2))


def cmd_analyze(args: argparse.Namespace) -> None:
    cal_scores = load_gz_json(args.calibration_scores)
    test_scores = load_gz_json(args.test_scores)
    if "authorization" not in test_scores:
        raise PermissionError("refusing to analyze test scores without an authorization record")
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    expected_cal = thresholds.get("calibration_scores_sha256")
    if expected_cal and sha256_file(args.calibration_scores) != expected_cal:
        raise PermissionError("calibration scores SHA-256 does not match thresholds.json")
    result = analyze_detector_audit(
        cal_scores,
        test_scores,
        thresholds,
        draws=args.draws,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {args.out} SHA-256={sha256_file(args.out)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_splits = sub.add_parser("splits")
    p_splits.add_argument("--config", type=Path, default=Path("experiments/detector_audit_2d.json"))
    p_splits.add_argument("--out-dir", type=Path, default=Path("results/detector_audit_2d"))
    p_splits.add_argument("--splits", nargs="+", default=["calibration", "test", "dev"])

    def add_auth_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--amendment", type=Path, default=None)
        p.add_argument("--amendment-sha256", type=str, default=None)
        p.add_argument("--thresholds", type=Path, default=None)
        p.add_argument("--thresholds-sha256", type=str, default=None)

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--config", type=Path, default=Path("experiments/detector_audit_2d.json"))
    p_ext.add_argument("--split", choices=("calibration", "test", "dev"), required=True)
    p_ext.add_argument("--manifest", type=Path, default=None)
    p_ext.add_argument("--cache-dir", type=Path, required=True)
    p_ext.add_argument("--chunk", type=int, default=64)
    p_ext.add_argument("--device", type=str, default=None)
    add_auth_args(p_ext)

    p_score = sub.add_parser("score")
    p_score.add_argument("--config", type=Path, default=Path("experiments/detector_audit_2d.json"))
    p_score.add_argument("--split", choices=("calibration", "test", "dev"), required=True)
    p_score.add_argument("--manifest", type=Path, default=None)
    p_score.add_argument("--cache-dir", type=Path, required=True)
    p_score.add_argument("--out", type=Path, required=True)
    add_auth_args(p_score)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--config", type=Path, default=Path("experiments/detector_audit_2d.json"))
    p_cal.add_argument("--manifest", type=Path, default=None)
    p_cal.add_argument("--calibration-scores", type=Path, required=True)
    p_cal.add_argument("--out", type=Path, required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--calibration-scores", type=Path, required=True)
    p_an.add_argument("--test-scores", type=Path, required=True)
    p_an.add_argument("--thresholds", type=Path, required=True)
    p_an.add_argument("--out", type=Path, required=True)
    p_an.add_argument("--draws", type=int, default=10_000)
    p_an.add_argument("--seed", type=int, default=2026122520)

    args = parser.parse_args()
    if args.command == "splits":
        cmd_splits(args)
    elif args.command == "extract":
        cmd_extract(args)
    elif args.command == "score":
        cmd_score(args)
    elif args.command == "calibrate":
        cmd_calibrate(args)
    elif args.command == "analyze":
        cmd_analyze(args)
    else:
        sys.exit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
