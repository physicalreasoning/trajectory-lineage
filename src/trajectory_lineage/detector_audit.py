"""Core logic for the registered 2D duplicate-detector audit (Experiment 3, H3.3-H3.5).

Implements preregistration core v3.4 section F ("Detector audit"), protocol v3.4 section 3.7,
and the three pre-test rules of amendments/nov20_exp3.md (PR #29):
1. Threshold quantile ``numpy.quantile(scores, 1 - alpha, method="higher")`` on pooled
   calibration ordinary negatives (600 x 8 = 4,800 scores); strict ``>`` removal (ties kept).
2. Paired 10,000-draw family bootstrap (seed 2026122520) resampling complete 8-transform
   families with replacement, recomputing calibration thresholds in every draw.
3. Extraction-failure handling for object-track matching: a failure counts as no match,
   is never removed, and stays in every denominator (recall, false removal, AUROC lowest rank,
   threshold quantiles, and bootstrap draws).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from trajectory_lineage.exposure import (
    Event,
    EventSpec,
    nearest_distances,
    sample_closer_neighbors,
    sample_event,
)
from trajectory_lineage.simulator import render
from trajectory_lineage.simulator2d import InitialState2D, simulate_2d

TRANSFORMS = (
    "copy_reencode",
    "appearance",
    "texture",
    "compression",
    "crop",
    "mirror",
    "time_shift",
    "distractor",
)
ROLES = ("positive", "hard", "easy")
PRIMARY_DETECTORS = (
    "exact_hash",
    "sscd_aligned_norm",
    "dinov2_aligned_norm",
    "ofs_3",
    "object_track",
    "state_distance",
)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NEG_FLOOR = -1e30


# ---------------------------------------------------------------------------
# Hashing, serialization, and safety checks
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_hashes(repo_root: Path) -> dict[str, str]:
    rel_paths = (
        "src/trajectory_lineage/detector_audit.py",
        "src/trajectory_lineage/simulator2d.py",
        "src/trajectory_lineage/simulator.py",
        "src/trajectory_lineage/exposure.py",
        "scripts/detector_audit_2d.py",
    )
    return {rel: sha256_file(repo_root / rel) for rel in rel_paths if (repo_root / rel).exists()}


def check_seed_collisions(config: dict[str, Any], repo_root: Path) -> None:
    """Refuse seeds that collide with any other experiment config or freeze manifest."""

    ours = {
        "calibration": int(config["splits"]["calibration"]),
        "test": int(config["splits"]["test"]),
        "dev": int(config["splits"]["dev"]),
        "bootstrap_seed": int(config["bootstrap"]["seed"]),
    }
    if len(set(ours.values())) != len(ours):
        raise ValueError(f"duplicate seeds inside detector audit config: {ours}")
    used: dict[int, str] = {}

    def collect(obj: Any, source: str) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if "seed" in key.lower():
                    if isinstance(value, int) and not isinstance(value, bool):
                        used[value] = f"{source}:{key}"
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, int) and not isinstance(item, bool):
                                used[item] = f"{source}:{key}"
                else:
                    collect(value, source)
        elif isinstance(obj, list):
            for item in obj:
                collect(item, source)

    for folder in ("experiments", "approvals"):
        base = repo_root / folder
        if not base.exists():
            continue
        for path in sorted(base.glob("*.json")):
            if path.name in ("detector_audit_2d.json", "detector_filtering_2d.json"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            collect(data, f"{folder}/{path.name}")
    collisions = {name: (seed, used[seed]) for name, seed in ours.items() if seed in used}
    if collisions:
        raise ValueError(f"detector audit seeds collide with existing configs: {collisions}")


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root, text=True).strip()


def verify_test_authorization(
    *,
    repo_root: Path,
    config_path: Path,
    amendment_path: Path | None,
    amendment_sha256: str | None,
    thresholds_path: Path | None,
    thresholds_sha256: str | None,
    out_path: Path,
) -> dict[str, Any]:
    """Enforce the preregistered gate before rendering or scoring the test split."""

    if amendment_path is None or not amendment_sha256:
        raise PermissionError("test split requires --amendment and --amendment-sha256")
    if thresholds_path is None or not thresholds_sha256:
        raise PermissionError("test split requires --thresholds and --thresholds-sha256")
    if not amendment_path.exists():
        raise PermissionError(f"amendment file not found: {amendment_path}")
    if not thresholds_path.exists():
        raise PermissionError(f"thresholds file not found: {thresholds_path}")

    actual_amendment = sha256_file(amendment_path)
    if actual_amendment.lower() != amendment_sha256.lower():
        raise PermissionError(
            f"amendment SHA-256 mismatch: expected {amendment_sha256}, got {actual_amendment}"
        )

    actual_thresholds = sha256_file(thresholds_path)
    if actual_thresholds.lower() != thresholds_sha256.lower():
        raise PermissionError(
            f"thresholds SHA-256 mismatch: expected {thresholds_sha256}, got {actual_thresholds}"
        )

    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    actual_config = sha256_file(config_path)
    if thresholds.get("config_sha256") != actual_config:
        raise PermissionError("thresholds config_sha256 does not match current config")
    actual_code = code_hashes(repo_root)
    if thresholds.get("code_sha256") != actual_code:
        raise PermissionError("thresholds code_sha256 does not match current code files")

    resolved = out_path.resolve()
    if not any(part.startswith("SEALED_") for part in resolved.parts):
        raise PermissionError(
            f"test split output must be inside a SEALED_* directory, got {resolved}"
        )

    status = _git(repo_root, "status", "--porcelain")
    if status:
        raise PermissionError("test split requires a clean git checkout")
    tags = [t for t in _git(repo_root, "tag", "--points-at", "HEAD").splitlines() if t]
    freeze_tags = [t for t in tags if t.startswith("exp3-detector-freeze-")]
    if not freeze_tags:
        raise PermissionError(
            f"test split requires HEAD tagged exp3-detector-freeze-*; found tags {tags}"
        )

    return {
        "amendment_path": str(amendment_path),
        "amendment_sha256": actual_amendment,
        "thresholds_path": str(thresholds_path),
        "thresholds_sha256": actual_thresholds,
        "freeze_tag": freeze_tags[0],
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "sealed_out": str(resolved),
    }


# ---------------------------------------------------------------------------
# Event serialization and 2D split generation
# ---------------------------------------------------------------------------


def event_spec_from(config: dict[str, Any]) -> EventSpec:
    return EventSpec(
        observed_frames=8,
        future_frames=int(config["simulated_frames"]) - 8,
        frame_dt=float(config["frame_dt"]),
        image_size=int(config["image_size"]),
        dims=2,
    )


def state_to_dict(state: InitialState2D) -> dict[str, float]:
    return {
        "contact_time": float(state.contact_time),
        "contact_x": float(state.contact_x),
        "contact_y": float(state.contact_y),
        "vx0": float(state.vx0),
        "vy0": float(state.vy0),
        "vx1": float(state.vx1),
        "vy1": float(state.vy1),
        "impact": float(state.impact),
        "radius": float(state.radius),
    }


def event_from_dict(state_dict: dict[str, float], spec: EventSpec) -> Event:
    state = InitialState2D(**{k: float(v) for k, v in state_dict.items()})
    trajectory = simulate_2d(state, frames=spec.frames, dt=spec.frame_dt)
    return Event(state=state, trajectory=trajectory)


def split_counts(config: dict[str, Any], split_name: str) -> dict[str, int]:
    if split_name == "dev":
        return {k: int(v) for k, v in config["dev_counts"].items()}
    return {
        "gallery_trajectories": int(config["gallery_trajectories"]),
        "positive_queries": int(config["positive_queries"]),
        "hard_negative_queries": int(config["hard_negative_queries"]),
        "easy_negative_queries": int(config["easy_negative_queries"]),
        "background_clips": int(config["background_clips"]),
    }


def build_split_manifest(config: dict[str, Any], split_name: str) -> dict[str, Any]:
    """Generate a split manifest containing ONLY states, distances, and seeds."""

    seed = int(config["splits"][split_name])
    counts = split_counts(config, split_name)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    spec = event_spec_from(config)

    gallery = [sample_event(rng, spec) for _ in range(counts["gallery_trajectories"])]
    gallery_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in gallery]
    n_pos = counts["positive_queries"]
    n_hard = counts["hard_negative_queries"]
    n_easy = counts["easy_negative_queries"]
    positive_sources = list(range(n_pos))
    hard_targets = list(range(n_pos, n_pos + n_hard))

    band = config["hard_negative_band"]
    target_events = [gallery[index] for index in hard_targets]
    hard_references: list[float] = []
    for index in hard_targets:
        others = gallery[:index] + gallery[index + 1 :]
        hard_references.append(float(nearest_distances([gallery[index]], others)[0]))
    sampled = sample_closer_neighbors(
        rng,
        target_events,
        spec,
        min_distances=[float(band["low_fraction"]) * r for r in hard_references],
        max_distances=[float(band["high_fraction"]) * r for r in hard_references],
        box_multiplier=float(band["box_multiplier"]),
    )
    hard_events = [neighbor for neighbor, _, _ in sampled]
    hard_distances = [float(distance) for _, distance, _ in sampled]
    hard_box_offsets = [float(box_offset) for _, _, box_offset in sampled]

    easy_events = [sample_event(rng, spec) for _ in range(n_easy)]
    background_events = [sample_event(rng, spec) for _ in range(counts["background_clips"])]
    background_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in background_events]

    query_appearance_seeds: dict[str, dict[str, list[int]]] = {}
    query_transform_seeds: dict[str, dict[str, list[int]]] = {}
    role_lengths = {"positive": n_pos, "hard": n_hard, "easy": n_easy}
    for transform in TRANSFORMS:
        query_appearance_seeds[transform] = {}
        query_transform_seeds[transform] = {}
        for role, length in role_lengths.items():
            if transform == "copy_reencode" and role == "positive":
                a_seeds = [gallery_seeds[idx] for idx in positive_sources]
            elif transform == "copy_reencode" and role == "hard":
                a_seeds = [gallery_seeds[idx] for idx in hard_targets]
            elif transform == "copy_reencode":
                a_seeds = [
                    int(gallery_seeds[int(rng.integers(0, len(gallery_seeds)))])
                    for _ in range(length)
                ]
            else:
                a_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(length)]
            t_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(length)]
            query_appearance_seeds[transform][role] = a_seeds
            query_transform_seeds[transform][role] = t_seeds

    return {
        "schema": "exp3_detector_audit_2d_manifest_v1",
        "split": split_name,
        "seed": seed,
        "counts": counts,
        "spec": {
            "dims": spec.dims,
            "observed_frames": spec.observed_frames,
            "future_frames": spec.future_frames,
            "frame_dt": spec.frame_dt,
            "image_size": spec.image_size,
        },
        "hard_negative_band": band,
        "gallery_states": [state_to_dict(ev.state) for ev in gallery],
        "gallery_appearance_seeds": gallery_seeds,
        "background_states": [state_to_dict(ev.state) for ev in background_events],
        "background_appearance_seeds": background_seeds,
        "positive_sources": positive_sources,
        "hard_targets": hard_targets,
        "hard_states": [state_to_dict(ev.state) for ev in hard_events],
        "hard_distances": hard_distances,
        "hard_references": hard_references,
        "hard_box_offsets": hard_box_offsets,
        "easy_states": [state_to_dict(ev.state) for ev in easy_events],
        "query_appearance_seeds": query_appearance_seeds,
        "query_transform_seeds": query_transform_seeds,
    }


def render_clip_2d(
    event: Event,
    appearance_seed: int,
    transform: str | None,
    transform_seed: int,
    config: dict[str, Any],
) -> np.ndarray:
    """Deterministically render one 2D clip under one registered transformation."""

    size = int(config["image_size"])
    frames = int(config["clip_frames"])
    radius_px = max(2, round(event.state.radius * size))
    pixels = render(
        event.trajectory,
        appearance_seed=appearance_seed,
        size=size,
        radius_pixels=radius_px,
    )
    if transform == "time_shift":
        shift = int(config["time_shift_frames"])
        clip = pixels[shift : shift + frames].copy()
    else:
        clip = pixels[:frames].copy()

    if transform in (None, "appearance", "time_shift"):
        return clip

    rng = np.random.default_rng(transform_seed)
    if transform == "copy_reencode":
        out = np.empty_like(clip)
        for index, frame in enumerate(clip):
            buf = io.BytesIO()
            Image.fromarray(frame).save(buf, format="JPEG", quality=75)
            out[index] = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        return out
    if transform == "texture":
        background = clip[:, :1, :1, :]
        mask = np.all(clip == background, axis=-1)
        texture = rng.integers(120, 256, size=(size, size, 3), dtype=np.uint8)
        clip[mask] = np.broadcast_to(texture, clip.shape)[mask]
        return clip
    if transform == "compression":
        out = np.empty_like(clip)
        for index, frame in enumerate(clip):
            buf = io.BytesIO()
            Image.fromarray(frame).save(buf, format="JPEG", quality=25)
            out[index] = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        return out
    if transform == "crop":
        keep = int(round(size * 0.8))
        start = (size - keep) // 2
        out = np.empty_like(clip)
        for index, frame in enumerate(clip):
            cropped = Image.fromarray(frame[start : start + keep, start : start + keep])
            out[index] = np.asarray(cropped.resize((size, size), Image.BILINEAR))
        return out
    if transform == "mirror":
        return clip[:, :, ::-1].copy()
    if transform == "distractor":
        scale = size / 64.0
        radius = 3.0 * scale
        yy, xx = np.ogrid[:size, :size]
        start_pos = rng.uniform([8 * scale, 8 * scale], [size - 8 * scale, size - 8 * scale])
        velocity = rng.uniform(-1.2, 1.2, size=2) * scale
        color = rng.integers(30, 205, size=3, dtype=np.uint8)
        for index in range(frames):
            center = np.clip(start_pos + velocity * index, radius, size - 1 - radius)
            mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius**2
            clip[index][mask] = color
        return clip
    raise ValueError(f"unknown transform {transform}")


# ---------------------------------------------------------------------------
# Pinned pretrained encoders
# ---------------------------------------------------------------------------


class PinnedEncoders:
    """Loads SSCD, DINOv2 ViT-S/14, and RAFT-small after verifying weight SHA-256."""

    def __init__(self, device: torch.device, model_pins: dict[str, dict[str, str]]) -> None:
        self.device = device
        self.model_pins = model_pins
        self._sscd = None
        self._dino = None
        self._raft = None

    def _verify(self, name: str, path: Path) -> None:
        expected = self.model_pins[name]["sha256"].lower()
        actual = sha256_file(path)
        if actual.lower() != expected:
            raise ValueError(
                f"weight SHA-256 mismatch for {name} ({path}): expected {expected}, got {actual}"
            )

    def sscd(self):
        if self._sscd is None:
            pin = self.model_pins["sscd"]
            path = Path(torch.hub.get_dir()) / "sscd_disc_mixup.torchscript.pt"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(pin["url"], str(path))
            self._verify("sscd", path)
            self._sscd = torch.jit.load(str(path), map_location="cpu").eval().to(self.device)
        return self._sscd

    def dino(self):
        if self._dino is None:
            pin = self.model_pins["dinov2_vits14"]
            ckpt_path = Path(torch.hub.get_dir()) / "checkpoints" / "dinov2_vits14_pretrain.pth"
            if not ckpt_path.exists():
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(pin["url"], str(ckpt_path))
            self._verify("dinov2_vits14", ckpt_path)
            model = torch.hub.load(
                "facebookresearch/dinov2",
                "dinov2_vits14",
                pretrained=False,
                verbose=False,
                trust_repo=True,
                skip_validation=True,
            )
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            self._dino = model.eval().to(self.device)
        return self._dino

    def raft(self):
        if self._raft is None:
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

            pin = self.model_pins["raft_small"]
            weights = Raft_Small_Weights.C_T_V2
            ckpt_name = Path(weights.url).name
            ckpt_path = Path(torch.hub.get_dir()) / "checkpoints" / ckpt_name
            if not ckpt_path.exists():
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(weights.url, str(ckpt_path))
            self._verify("raft_small", ckpt_path)
            model = raft_small(weights=None)
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            self._raft = model.eval().to(self.device)
            _ = pin
        return self._raft


def frame_embeddings(
    encoder, frames: np.ndarray, device: torch.device, batch: int = 128
) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(frames), batch):
            chunk = torch.from_numpy(frames[start : start + batch]).permute(0, 3, 1, 2).float()
            chunk = functional.interpolate(chunk / 255.0, size=224, mode="bilinear")
            chunk = ((chunk - IMAGENET_MEAN) / IMAGENET_STD).to(device)
            emb = encoder(chunk).float()
            outputs.append(functional.normalize(emb, dim=-1).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def ofs_flows(raft, clips: np.ndarray, device: torch.device, batch: int = 64) -> np.ndarray:
    """Unit flow vectors on a 16x16 pooled grid for every consecutive frame pair."""

    frames = clips.shape[1]
    first = clips[:, :-1].reshape(-1, *clips.shape[2:])
    second = clips[:, 1:].reshape(-1, *clips.shape[2:])
    outputs = []
    with torch.no_grad():
        for start in range(0, len(first), batch):
            left = torch.from_numpy(first[start : start + batch]).permute(0, 3, 1, 2).float()
            right = torch.from_numpy(second[start : start + batch]).permute(0, 3, 1, 2).float()
            left = functional.interpolate(left / 127.5 - 1.0, size=128, mode="bilinear")
            right = functional.interpolate(right / 127.5 - 1.0, size=128, mode="bilinear")
            flow = raft(left.to(device), right.to(device))[-1]
            pooled = functional.adaptive_avg_pool2d(flow, 16)
            norm = pooled.norm(dim=1, keepdim=True)
            unit = torch.where(norm > 1e-3, pooled / norm.clamp(min=1e-6), torch.zeros_like(pooled))
            outputs.append(unit.cpu().numpy())
    flows = np.concatenate(outputs).astype(np.float32)
    return flows.reshape(len(clips), frames - 1, 2, 16, 16)


# ---------------------------------------------------------------------------
# Pixel-based object-track extraction & matching
# ---------------------------------------------------------------------------


def _split_merged_component(mask: np.ndarray) -> list[np.ndarray]:
    """Split a merged two-disk foreground component using distance-transform peaks."""

    dist = ndimage.distance_transform_edt(mask)
    ys, xs = np.nonzero(mask)
    if len(xs) < 2:
        return []
    # Find global peak and a second peak separated from it.
    idx1 = int(np.argmax(dist[ys, xs]))
    p1 = np.array([ys[idx1], xs[idx1]], dtype=np.float64)
    r_est = max(4.0, float(dist[ys[idx1], xs[idx1]]))
    d_from_p1 = np.sqrt((ys - p1[0]) ** 2 + (xs - p1[1]) ** 2)
    far = d_from_p1 >= 0.9 * r_est
    if not np.any(far):
        return [np.array([xs.mean(), ys.mean()], dtype=np.float64)]
    far_idx = np.flatnonzero(far)
    idx2 = int(far_idx[int(np.argmax(dist[ys[far_idx], xs[far_idx]]))])
    p2 = np.array([ys[idx2], xs[idx2]], dtype=np.float64)
    d1 = (ys - p1[0]) ** 2 + (xs - p1[1]) ** 2
    d2 = (ys - p2[0]) ** 2 + (xs - p2[1]) ** 2
    grp1 = d1 <= d2
    grp2 = ~grp1
    if grp1.sum() < 15 or grp2.sum() < 15:
        return [np.array([xs.mean(), ys.mean()], dtype=np.float64)]
    return [
        np.array([xs[grp1].mean(), ys[grp1].mean()], dtype=np.float64),
        np.array([xs[grp2].mean(), ys[grp2].mean()], dtype=np.float64),
    ]


def extract_object_tracks(
    clip: np.ndarray,
    *,
    diff_threshold: float = 20.0,
    min_area: int = 40,
    max_link_dist: float = 0.16,
    max_tracks: int = 3,
) -> np.ndarray:
    """Extract up to ``max_tracks`` pixel-based disk-center tracks ``[K, T, 2]`` in [0, 1].

    Uses per-pixel temporal median background subtraction so static random textures cancel out.
    Unseen positions remain ``NaN``.
    """

    frames = np.asarray(clip, dtype=np.float32)
    num_frames, height, width, _ = frames.shape
    # Check if frame borders/corners are uniform (solid background) vs static random texture.
    corners = np.stack(
        (frames[:, 0, 0], frames[:, 0, -1], frames[:, -1, 0], frames[:, -1, -1]),
        axis=1,
    )
    corner_spread = float(np.max(np.std(corners, axis=1)))
    if corner_spread < 12.0:
        background = np.median(corners, axis=1)[:, None, None, :]
        diff = np.linalg.norm(frames - background, axis=-1)
    else:
        background = np.median(frames, axis=0)
        diff = np.linalg.norm(frames - background[None], axis=-1)
    fg = diff > diff_threshold

    per_frame_centers: list[list[np.ndarray]] = []
    areas: list[int] = []
    labeled_frames: list[tuple[np.ndarray, int, np.ndarray]] = []
    for t in range(num_frames):
        labeled, count = ndimage.label(fg[t])
        if count == 0:
            labeled_frames.append((labeled, 0, np.array([], dtype=np.int64)))
            continue
        comp_areas = np.bincount(labeled.ravel())[1:]
        keep = np.flatnonzero(comp_areas >= min_area) + 1
        labeled_frames.append((labeled, count, keep))
        for cid in keep:
            areas.append(int(comp_areas[cid - 1]))

    single_area = float(np.percentile(areas, 35)) if areas else 250.0
    scale = np.array([float(width), float(height)], dtype=np.float64)
    for labeled, _, keep in labeled_frames:
        centers: list[np.ndarray] = []
        for cid in keep:
            mask = labeled == cid
            area = int(mask.sum())
            if area > 1.45 * single_area:
                pts = _split_merged_component(mask)
            else:
                ys, xs = np.nonzero(mask)
                pts = [np.array([xs.mean(), ys.mean()], dtype=np.float64)]
            for pt in pts:
                centers.append(pt / scale)
        per_frame_centers.append(centers)

    # Greedy frame-to-frame Hungarian linking.
    tracks: list[np.ndarray] = []
    last_pos: list[np.ndarray] = []
    last_frame: list[int] = []

    for t, detections in enumerate(per_frame_centers):
        active_indices = [i for i, lf in enumerate(last_frame) if lf == t - 1]
        matched_det: set[int] = set()
        if active_indices and detections:
            cost = np.full((len(active_indices), len(detections)), 1e6, dtype=np.float64)
            for row, tidx in enumerate(active_indices):
                for col, det in enumerate(detections):
                    cost[row, col] = float(np.linalg.norm(last_pos[tidx] - det))
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if cost[r, c] <= max_link_dist:
                    tidx = active_indices[r]
                    tracks[tidx][t] = detections[c]
                    last_pos[tidx] = detections[c]
                    last_frame[tidx] = t
                    matched_det.add(int(c))
        for col, det in enumerate(detections):
            if col in matched_det:
                continue
            arr = np.full((num_frames, 2), np.nan, dtype=np.float32)
            arr[t] = det
            tracks.append(arr)
            last_pos.append(det)
            last_frame.append(t)

    # Keep top max_tracks longest tracks (ties broken by mean x in first visible frame).
    if not tracks:
        return np.full((max_tracks, num_frames, 2), np.nan, dtype=np.float32)
    tracks.sort(key=lambda tr: int(np.isfinite(tr[..., 0]).sum()), reverse=True)
    out = np.full((max_tracks, num_frames, 2), np.nan, dtype=np.float32)
    for idx, tr in enumerate(tracks[:max_tracks]):
        out[idx] = tr
    return out


def gallery_has_two_complete_tracks(tracks: np.ndarray) -> bool:
    """PR #29 section 3: gallery clip passes iff it yields two complete tracks."""

    valid_counts = np.isfinite(tracks[..., 0]).sum(axis=1)
    num_frames = tracks.shape[1]
    return int((valid_counts == num_frames).sum()) >= 2


def query_has_joint_pair(tracks: np.ndarray, min_joint_frames: int = 12) -> bool:
    """PR #29 section 3: query passes iff >= 1 pair of tracks is jointly visible >= 12 frames."""

    visible = np.isfinite(tracks[..., 0])
    k = visible.shape[0]
    for i in range(k):
        for j in range(i + 1, k):
            if int((visible[i] & visible[j]).sum()) >= min_joint_frames:
                return True
    return False


def object_track_matrix(
    query_tracks: np.ndarray,
    gallery_tracks: np.ndarray,
    *,
    max_shift: int = 3,
    min_joint_frames: int = 12,
    width: int = 224,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute max similarity over mirror, shift in [-max_shift, max_shift], and identity perm.

    Returns ``(matrix, query_failed)`` where ``matrix[q, g]`` is negative RMS coordinate error
    (``-inf`` when invalid / failed) and ``query_failed[q]`` is True if query q has no valid pair.
    """

    nq, kq, num_frames, _ = query_tracks.shape
    ng = gallery_tracks.shape[0]
    sim = np.full((nq, ng), -math.inf, dtype=np.float64)

    g_valid = np.array([gallery_has_two_complete_tracks(gallery_tracks[g]) for g in range(ng)])
    g_idx = np.flatnonzero(g_valid)
    g2 = gallery_tracks[g_idx, :2].astype(np.float64)  # [ng_ok, 2, T, 2]

    q_failed = np.zeros(nq, dtype=bool)
    ordered_pairs = [(a, b) for a in range(kq) for b in range(kq) if a != b]
    mirror_offset = (width - 1.0) / width

    for q in range(nq):
        qt = query_tracks[q].astype(np.float64)  # [K, T, 2]
        if not query_has_joint_pair(qt, min_joint_frames):
            q_failed[q] = True
            continue
        if len(g_idx) == 0:
            continue
        q_vis = np.isfinite(qt[..., 0])
        best_row = np.full(len(g_idx), -math.inf, dtype=np.float64)
        for a, b in ordered_pairs:
            joint = q_vis[a] & q_vis[b]
            if int(joint.sum()) < min_joint_frames:
                continue
            pair = np.stack([qt[a], qt[b]], axis=0)  # [2, T, 2]
            for mirror in (False, True):
                if mirror:
                    variant = pair.copy()
                    variant[..., 0] = mirror_offset - variant[..., 0]
                else:
                    variant = pair
                for shift in range(-max_shift, max_shift + 1):
                    if shift >= 0:
                        qv = variant[:, shift:]
                        jm = joint[shift:]
                        gv = g2[:, :, : num_frames - shift]
                    else:
                        qv = variant[:, :shift]
                        jm = joint[:shift]
                        gv = g2[:, :, -shift:]
                    if int(jm.sum()) < min_joint_frames:
                        continue
                    diff = gv[:, :, jm, :] - qv[None, :, jm, :]
                    rms = np.sqrt(np.square(diff).mean(axis=(1, 2, 3)))
                    best_row = np.maximum(best_row, -rms)
        sim[q, g_idx] = best_row

    return sim, q_failed


# ---------------------------------------------------------------------------
# Descriptor extraction & scoring
# ---------------------------------------------------------------------------


def describe_clips(
    clips: np.ndarray,
    config: dict[str, Any],
    encoders: PinnedEncoders,
    *,
    extract_tracks: bool = True,
) -> dict[str, Any]:
    """Compute all descriptors for a batch of uint8 clips ``[N, T, H, W, 3]``."""

    indices = list(config["learned_frame_indices"])
    hashes = np.array(
        [hashlib.sha256(np.ascontiguousarray(clip).tobytes()).hexdigest() for clip in clips],
        dtype="U64",
    )
    frames = clips[:, indices].reshape(-1, *clips.shape[2:])
    sscd = frame_embeddings(encoders.sscd(), frames, encoders.device).reshape(
        len(clips), len(indices), -1
    )
    dino = frame_embeddings(encoders.dino(), frames, encoders.device).reshape(
        len(clips), len(indices), -1
    )
    ofs = ofs_flows(encoders.raft(), clips, encoders.device)
    out: dict[str, Any] = {
        "hash": hashes,
        "sscd": sscd,
        "dino": dino,
        "ofs": ofs,
    }
    if extract_tracks:
        track_cfg = config["object_track"]
        tracks = np.stack(
            [
                extract_object_tracks(
                    clip,
                    diff_threshold=float(track_cfg["diff_threshold"]),
                    min_area=int(track_cfg["min_area"]),
                    max_link_dist=float(track_cfg["max_link_dist"]),
                    max_tracks=int(track_cfg["max_tracks"]),
                )
                for clip in clips
            ]
        )
        out["tracks"] = tracks
    return out


def save_descriptors(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def load_descriptors(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def exact_matrix(query_hashes: np.ndarray, gallery_hashes: np.ndarray) -> np.ndarray:
    g_set = {str(h) for h in gallery_hashes}
    # Use full 1.0/0.0 match matrix so argbest and rank behave cleanly.
    g_list = [str(h) for h in gallery_hashes]
    out = np.zeros((len(query_hashes), len(g_list)), dtype=np.float32)
    for i, qh in enumerate(query_hashes):
        qhs = str(qh)
        if qhs in g_set:
            for j, gh in enumerate(g_list):
                if qhs == gh:
                    out[i, j] = 1.0
    return out


def cosine_aligned_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    q = torch.from_numpy(query).float()
    g = torch.from_numpy(gallery).float()
    return torch.einsum("qtd,gtd->qg", q, g).numpy() / q.shape[1]


def background_normalized(matrix: np.ndarray, bg_matrix: np.ndarray, top_k: int) -> np.ndarray:
    k = min(top_k, bg_matrix.shape[1])
    part = np.partition(bg_matrix, -k, axis=1)[:, -k:]
    return matrix - part.mean(axis=1, keepdims=True)


def ofs_matrix(query: np.ndarray, gallery: np.ndarray, k: int = 3) -> np.ndarray:
    steps = query.shape[1]
    cells = query.shape[3] * query.shape[4]
    q = torch.from_numpy(query).flatten(2).float()
    g = torch.from_numpy(gallery).flatten(2).float()
    per_step = torch.einsum("qtd,gtd->tqg", q, g) / cells
    windows = per_step.unfold(0, k, 1).mean(dim=-1) if steps >= k else per_step.mean(0, True)
    return windows.max(dim=0).values.numpy()


def state_distance_matrix(
    query_events: list[Event], gallery_events: list[Event], frames: int
) -> np.ndarray:
    q_pos = np.stack([ev.trajectory.positions[:frames] for ev in query_events])
    g_pos = np.stack([ev.trajectory.positions[:frames] for ev in gallery_events])
    out = np.empty((len(q_pos), len(g_pos)), dtype=np.float64)
    for i in range(len(q_pos)):
        direct = np.sqrt(np.square(g_pos - q_pos[i][None]).mean(axis=(1, 2, 3)))
        swapped = np.sqrt(np.square(g_pos[:, :, ::-1] - q_pos[i][None]).mean(axis=(1, 2, 3)))
        out[i] = -np.minimum(direct, swapped)
    return out


# ---------------------------------------------------------------------------
# Scoring export, calibration, copy gate, and bootstrap analysis
# ---------------------------------------------------------------------------


def finite_scores(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, NEG_FLOOR)


def quantile_threshold(scores: np.ndarray, alpha: float) -> float:
    """PR #29 section 1: higher-method quantile; strict > removal (ties kept)."""

    return float(np.quantile(finite_scores(scores), 1.0 - alpha, method="higher"))


def compute_auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    pos = finite_scores(positive)
    neg = finite_scores(negative)
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    n_pos = len(pos)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * len(neg)))


def wilson_ci(successes: int, total: int) -> list[float]:
    if total == 0:
        return [math.nan, math.nan]
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + z**2 / total
    center = (p + z**2 / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z**2 / (4.0 * total**2)) / denom
    return [center - half, center + half]


def holm_adjust(p_values: dict[str, float], alpha: float) -> dict[str, bool]:
    """Step-down Holm procedure at familywise level ``alpha``."""

    ordered = sorted(p_values.items(), key=lambda item: item[1])
    m = len(ordered)
    rejected: dict[str, bool] = {}
    stopped = False
    for rank, (name, pval) in enumerate(ordered):
        if not stopped and pval <= alpha / (m - rank):
            rejected[name] = True
        else:
            stopped = True
            rejected[name] = False
    return rejected


def load_gz_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def save_gz_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True)


def calibrate_scores(
    cal_scores: dict[str, Any],
    *,
    config_path: Path,
    manifest_path: Path,
    cal_scores_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Compute frozen thresholds (1%, 5%) and calibration copy-gate decisions."""

    config = json.loads(config_path.read_text(encoding="utf-8"))
    alphas = [float(a) for a in config["operating_points"]]
    gate_cfg = config["copy_gate"]
    thresholds: dict[str, dict[str, float]] = {}
    copy_gate: dict[str, dict[str, Any]] = {}
    extraction_failures: dict[str, Any] = {
        "gallery_failed": int(cal_scores["extraction_failures"]["gallery_failed"]),
        "gallery_total": int(cal_scores["extraction_failures"]["gallery_total"]),
        "queries": cal_scores["extraction_failures"]["queries"],
    }

    for detector in PRIMARY_DETECTORS:
        pooled_easy = np.concatenate(
            [
                np.asarray(cal_scores["scores"][t]["easy"][detector]["score"], dtype=np.float64)
                for t in TRANSFORMS
            ]
        )
        thresholds[detector] = {str(a): quantile_threshold(pooled_easy, a) for a in alphas}
        pos_copy = np.asarray(
            cal_scores["scores"]["copy_reencode"]["positive"][detector]["score"], dtype=np.float64
        )
        easy_copy = np.asarray(
            cal_scores["scores"]["copy_reencode"]["easy"][detector]["score"], dtype=np.float64
        )
        copy_auroc = compute_auroc(pos_copy, easy_copy)
        tau_5 = thresholds[detector]["0.05"]
        copy_recall_5 = float((finite_scores(pos_copy) > tau_5).mean())
        copy_easy_5 = float((finite_scores(easy_copy) > tau_5).mean())
        passed = bool(
            copy_auroc >= float(gate_cfg["min_auroc"])
            and copy_recall_5 >= float(gate_cfg["min_recall_at_5pct"])
        )
        copy_gate[detector] = {
            "copy_auroc": copy_auroc,
            "copy_recall_at_5pct": copy_recall_5,
            "copy_easy_false_removal_at_5pct": copy_easy_5,
            "passed": passed,
        }

    return {
        "schema": "exp3_detector_audit_2d_thresholds_v1",
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "calibration_manifest_sha256": sha256_file(manifest_path),
        "calibration_scores_sha256": sha256_file(cal_scores_path),
        "code_sha256": code_hashes(repo_root),
        "quantile_rule": (
            'numpy.quantile(finite(pooled_calibration_ordinary), 1 - alpha, method="higher"); '
            "strict > removal (ties kept)"
        ),
        "operating_points": alphas,
        "thresholds": thresholds,
        "copy_gate": copy_gate,
        "extraction_failures": extraction_failures,
    }


def analyze_detector_audit(
    cal_scores: dict[str, Any],
    test_scores: dict[str, Any],
    thresholds_data: dict[str, Any],
    *,
    draws: int = 10_000,
    seed: int = 2026122520,
    alpha_holm: float = 0.05,
) -> dict[str, Any]:
    """Run the registered 10,000-draw paired family bootstrap and Holm family H3.3-H3.5."""

    rng = np.random.default_rng(seed)
    n_cal_easy = len(cal_scores["scores"][TRANSFORMS[0]]["easy"]["exact_hash"]["score"])
    n_test = {
        role: len(test_scores["scores"][TRANSFORMS[0]][role]["exact_hash"]["score"])
        for role in ROLES
    }
    cal_easy_idx = rng.integers(0, n_cal_easy, size=(draws, n_cal_easy))
    test_idx = {role: rng.integers(0, n_test[role], size=(draws, n_test[role])) for role in ROLES}

    def get_arr(split: dict, t: str, role: str, det: str) -> np.ndarray:
        return finite_scores(split["scores"][t][role][det]["score"])

    # Compute pooled 1% calibration bootstrap thresholds for each detector.
    boot_tau_1: dict[str, np.ndarray] = {}
    boot_tau_5: dict[str, np.ndarray] = {}
    kth_1 = math.ceil((len(TRANSFORMS) * n_cal_easy - 1) * 0.99)
    kth_5 = math.ceil((len(TRANSFORMS) * n_cal_easy - 1) * 0.95)
    for det in PRIMARY_DETECTORS:
        mat = np.stack([get_arr(cal_scores, t, "easy", det) for t in TRANSFORMS], axis=1)
        taus_1 = np.empty(draws, dtype=np.float64)
        taus_5 = np.empty(draws, dtype=np.float64)
        # Process in chunks to keep memory modest.
        chunk = 500
        for start in range(0, draws, chunk):
            end = min(draws, start + chunk)
            sampled = mat[cal_easy_idx[start:end]].reshape(end - start, -1)
            taus_1[start:end] = np.partition(sampled, kth_1, axis=1)[:, kth_1]
            taus_5[start:end] = np.partition(sampled, kth_5, axis=1)[:, kth_5]
        boot_tau_1[det] = taus_1
        boot_tau_5[det] = taus_5

    def boot_rate(det: str, t: str, role: str, tau_arr: np.ndarray) -> np.ndarray:
        vals = get_arr(test_scores, t, role, det)
        return (vals[test_idx[role]] > tau_arr[:, None]).mean(axis=1)

    def boot_pooled_rate(det: str, role: str, tau_arr: np.ndarray) -> np.ndarray:
        mat = np.stack([get_arr(test_scores, t, role, det) for t in TRANSFORMS], axis=1)
        total = np.zeros(draws, dtype=np.float64)
        chunk = 500
        for start in range(0, draws, chunk):
            end = min(draws, start + chunk)
            sampled = mat[test_idx[role][start:end]].reshape(end - start, -1)
            total[start:end] = (sampled > tau_arr[start:end, None]).mean(axis=1)
        return total

    # Descriptive summary per detector & transform.
    summary: dict[str, Any] = {}
    for det in PRIMARY_DETECTORS:
        gate = bool(thresholds_data["copy_gate"][det]["passed"])
        entry: dict[str, Any] = {
            "copy_gate_passed": gate,
            "thresholds": thresholds_data["thresholds"][det],
            "transforms": {},
        }
        for t in TRANSFORMS:
            t_row: dict[str, Any] = {
                "auroc_vs_ordinary": compute_auroc(
                    get_arr(test_scores, t, "positive", det),
                    get_arr(test_scores, t, "easy", det),
                ),
                "auroc_vs_close": compute_auroc(
                    get_arr(test_scores, t, "positive", det),
                    get_arr(test_scores, t, "hard", det),
                ),
            }
            for alpha_key, boot_tau in (("0.01", boot_tau_1[det]), ("0.05", boot_tau_5[det])):
                tau = float(thresholds_data["thresholds"][det][alpha_key])
                point: dict[str, Any] = {}
                for role in ROLES:
                    arr = get_arr(test_scores, t, role, det)
                    rem = arr > tau
                    br = boot_rate(det, t, role, boot_tau)
                    point[role] = {
                        "rate": float(rem.mean()),
                        "count": int(rem.sum()),
                        "total": int(len(rem)),
                        "wilson_95": wilson_ci(int(rem.sum()), len(rem)),
                        "bootstrap_95": [
                            float(np.quantile(br, 0.025)),
                            float(np.quantile(br, 0.975)),
                        ],
                    }
                ord_rem = get_arr(test_scores, t, "easy", det) > tau
                close_rem = get_arr(test_scores, t, "hard", det) > tau
                pooled_neg = np.concatenate([ord_rem, close_rem])
                point["pooled_false_removal"] = {
                    "rate": float(pooled_neg.mean()),
                    "count": int(pooled_neg.sum()),
                    "total": int(len(pooled_neg)),
                }
                t_row[alpha_key] = point
            entry["transforms"][t] = t_row
        summary[det] = entry

    # Predictions H3.3 to H3.5 (one-sided bootstrap p, equality counts as null side).
    def p_null(is_null: np.ndarray) -> float:
        return float((1 + int(is_null.sum())) / (draws + 1))

    gate_ok = {d: bool(thresholds_data["copy_gate"][d]["passed"]) for d in PRIMARY_DETECTORS}

    sscd_app = boot_rate(
        "sscd_aligned_norm", "appearance", "positive", boot_tau_1["sscd_aligned_norm"]
    )
    dino_app = boot_rate(
        "dinov2_aligned_norm", "appearance", "positive", boot_tau_1["dinov2_aligned_norm"]
    )
    track_app = boot_rate("object_track", "appearance", "positive", boot_tau_1["object_track"])
    ofs_app = boot_rate("ofs_3", "appearance", "positive", boot_tau_1["ofs_3"])
    track_close_pooled = boot_pooled_rate("object_track", "hard", boot_tau_1["object_track"])
    track_ord_pooled = boot_pooled_rate("object_track", "easy", boot_tau_1["object_track"])

    p_h33 = (
        max(p_null(sscd_app >= 0.50), p_null(dino_app >= 0.50))
        if (gate_ok["sscd_aligned_norm"] and gate_ok["dinov2_aligned_norm"])
        else 1.0
    )
    p_h34 = (
        max(p_null(track_app <= 0.80), p_null(track_app <= ofs_app))
        if (gate_ok["object_track"] and gate_ok["ofs_3"])
        else 1.0
    )
    p_h35 = (
        p_null(track_close_pooled <= track_ord_pooled) if gate_ok["object_track"] else 1.0
    )

    p_values = {"H3.3": p_h33, "H3.4": p_h34, "H3.5": p_h35}
    holm_decisions = holm_adjust(p_values, alpha_holm)

    return {
        "schema": "exp3_detector_audit_2d_analysis_v1",
        "bootstrap": {"draws": draws, "seed": seed},
        "alpha_holm_one_sided": alpha_holm,
        "copy_gate": thresholds_data["copy_gate"],
        "detectors": summary,
        "extraction_failures_test": test_scores["extraction_failures"],
        "hypotheses": {
            "p_values": p_values,
            "holm_rejections": holm_decisions,
            "untested_by_copy_gate": {
                "H3.3": not (gate_ok["sscd_aligned_norm"] and gate_ok["dinov2_aligned_norm"]),
                "H3.4": not (gate_ok["object_track"] and gate_ok["ofs_3"]),
                "H3.5": not gate_ok["object_track"],
            },
            "point_estimates": {
                "sscd_appearance_recall_1pct": summary["sscd_aligned_norm"]["transforms"][
                    "appearance"
                ]["0.01"]["positive"]["rate"],
                "dinov2_appearance_recall_1pct": summary["dinov2_aligned_norm"]["transforms"][
                    "appearance"
                ]["0.01"]["positive"]["rate"],
                "object_track_appearance_recall_1pct": summary["object_track"]["transforms"][
                    "appearance"
                ]["0.01"]["positive"]["rate"],
                "ofs_3_appearance_recall_1pct": summary["ofs_3"]["transforms"]["appearance"][
                    "0.01"
                ]["positive"]["rate"],
                "object_track_close_false_removal_pooled_1pct": float(
                    np.mean(
                        [
                            summary["object_track"]["transforms"][t]["0.01"]["hard"]["rate"]
                            for t in TRANSFORMS
                        ]
                    )
                ),
                "object_track_ordinary_false_removal_pooled_1pct": float(
                    np.mean(
                        [
                            summary["object_track"]["transforms"][t]["0.01"]["easy"]["rate"]
                            for t in TRANSFORMS
                        ]
                    )
                ),
            },
        },
    }
