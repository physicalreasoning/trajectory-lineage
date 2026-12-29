# Duplicate-Detector Audit

Responds to Jiankai Sun’s request to “include perceptual and motion-based duplicate detectors as baselines.”

## Question

Do exact, perceptual, and motion-based duplicate detectors recognize evaluation clips that replay a training trajectory under a new rendering, while sparing independent events—including independent events closer to a training trajectory than any other training clip?

Ground truth is provenance from the simulator, never similarity. A thresholded state distance is a privileged *reference*, not a provenance oracle.

## Observation Contract

Detectors compare full 24-frame evaluation clips with full training clips, rendered natively at 224 px from stored states and appearance seeds. This is the curation setting: curators see whole videos. It is not the 64 px, 8-frame prefix the ConvLSTM consumes, so thresholds from this audit do not transfer automatically to the exposure assay; the planned filtering analysis recalibrates on separate calibration blocks with the confirmation gallery (base corpus plus continuation events).

## Protocol (`experiments/detector_benchmark_v4.json`)

Per independently generated split (calibration, test):

- **Gallery:** 500 training trajectories.
- **Positives:** 200 gallery trajectories re-rendered under a transformation.
- **Hard negatives:** 200 independent events closer to a target gallery trajectory than its nearest other gallery trajectory (0.25–0.5×), drawn with the validated closer-neighbor sampler.
- **Easy negatives:** 600 independent events (the same 600 families appear under every transformation).
- **Background:** 500 unrelated clips for VSC-style score normalization.

Transformations: `copy_reencode` (the identical gallery render re-encoded as JPEG q75 — the conventional-copy positive control; its hard negatives use their target’s appearance and its easy negatives a gallery palette, so appearance matching alone cannot pass), appearance, texture, compression (JPEG q25), crop (80%), mirror, time shift (3 frames), distractor.

Detectors: exact hash; SSCD and DINOv2 (pooled, time-aligned, background-normalized); color-invariant silhouettes; centroid tracks with and without mirror and time-offset search; RAFT-small flow with and without search and normalization; state-distance reference.

Query score: maximum similarity over the whole gallery. One threshold per detector and operating point (1%, 5%): the higher-method quantile of pooled calibration easy-negative scores across transformations. This targets the pooled transformation mixture, not each transformation, so per-transformation false removal is always reported.

## Interpretive Gate

A detector’s results support conclusions about trajectory reuse only if it passes the copy control: AUROC versus easy negatives ≥ 0.95 and recall ≥ 0.80 at 5%. The gate applies to motion detectors as well as perceptual ones and is necessary, not sufficient: it certifies re-encoding robustness only. Failing detectors are reported as not functional in this rendering domain. Centroid tracks are additionally validated against simulator positions mapped through each transformation.

## Analyses (`scripts/analyze_detectors.py`, from saved per-query scores)

- Recall and false removal per transformation, with Wilson intervals and counts.
- Family-bootstrap intervals (1,000 draws) that resample calibration easy families jointly across transformations *through threshold estimation*, and test families per role.
- Recall when hard-negative removal is also constrained to the operating rate (threshold = max of easy and hard calibration quantiles).
- The state-distance reference at a zero threshold, separating operating-point effects from genuine inseparability.
- AUROC versus easy and hard negatives, tie-aware median rank, and strict top-1 retrieval.

## History

| Run | Outcome |
|---|---|
| v1 (64 px) | Engineering run; pairwise-band hard negatives were no closer than each query’s nearest gallery item |
| v2 (64 px) | Copy positive control failed: upsampled JPEG blocks dominated SSCD (copy cosine 0.64 vs rerender 0.94); also a 1/64 mirror-mapping offset and untied ranks. Perceptual and RAFT results uninterpretable; preserved as `results/detector_benchmark_v2_failed_control.json` |
| v3 (224 px) | Hard negatives came from the superseded half-range sampler (the fix landed after the process loaded); copy negatives had fresh palettes. Same headline values as v4; preserved as a replication |
| v4 (224 px) | Registered protocol above, from clean commit `fd14187` with provenance in the result |

## OFS-k (published motion-copy detector)

`experiments/detector_benchmark_v4_ofs.json` scores OFS-k (Chen et al., 2024) on the identical v4 clips: RAFT flow for every consecutive frame pair, per-cell cosine between time-aligned flows, maximum over k-frame windows (k = 3 primary; 5 and 10 reported). Adaptations: flow at 128 px pooled to a 16 × 16 grid; natural-motion filtering omitted because the scenes contain no panning or static frames. It fails the copy gate (AUROC 0.57) despite ranking the true source first for 51–67% of copies, and recalls 3.5% of same-trajectory rerenders at 1%.

## 2D Duplicate-Detector Audit (`experiments/detector_audit_2d.json`)

The registered Experiment 3 audit adapts the benchmark to 2D elastic disk collisions (`docs/registration/registration_core_v3.4.pdf`, section F; `protocol_v3.4.md`, section 3.7).

- **Splits**: `calibration` (seed `2026122511`), `test` (seed `2026122512`), and a small `dev` split (seed `2026122513`, tests only). Each calibration and test split has a 500-event gallery, 500 background clips, 200 source trajectories under 8 transformations, 600 ordinary independent events, and 200 close independent events drawn from the 2D arm-D distance band (`[0.25, 0.50]` of nearest other-gallery distance, box multiplier `2.5`). Manifests store states and seeds only.
- **Detectors**: exact hash (`exact_hash`), SSCD (`sscd_aligned_norm`), DINOv2 ViT-S/14 (`dinov2_aligned_norm`), OFS-3 on RAFT-small flow (`ofs_3`, adaptation without natural-motion filtering), pixel-based object-track matching (`object_track`, mirror and ±3-frame shift search with global identity permutation), and privileged state distance (`state_distance`, reference only). Pretrained weight files are pinned by SHA-256 and verified before loading.
- **Thresholds and copy gate**: 1% and 5% false-removal thresholds use `numpy.quantile(scores, 1 - alpha, method="higher")` on pooled calibration ordinary negatives (`600 x 8 = 4,800` scores), with strict `>` removal (ties kept). The copy gate requires AUROC ≥ 0.95 and recall ≥ 0.80 at 5% false removal on calibration `copy_reencode`. Frozen thresholds are saved to `results/detector_audit_2d/thresholds.json` with SHA-256 bindings to the config, calibration manifest, calibration scores, and code files.
- **Test-split guard**: `scripts/detector_audit_2d.py` refuses `--split test` without the filed `amendments/nov20_exp3.md` and its SHA-256, the frozen `thresholds.json` and its SHA-256, a clean checkout tagged `exp3-detector-freeze-*`, and an output path inside a `SEALED_*` folder.
- **Inference and filtering**: `analyze` runs a paired 10,000-draw family bootstrap (seed `2026122520`, re-estimating thresholds in every draw) and one Holm family at familywise one-sided 0.05 for H3.3 to H3.5 (any detector failing the copy gate enters its dependent predictions with `p = 1`). `scripts/detector_filtering_2d.py` implements the descriptive H3.6 filtering analysis (500-query mixture, 10% reuse, frozen 5% threshold, 90% independent-retention floor, 1,000 matched random masks).

## Planned Next

- Faithful reimplementations of published GSSCD/VSSCD and the VSC 2022 temporal matcher; full-resolution OFS-k.
- A deployed curation embedding (InternVideo2 or Cosmos-Embed1).
- Larger independent negative pools for precise 1% claims.
- Filtering analysis on the confirmation populations after unblinding: common masks across arms, retained prevalence `π_τ = π r_S / (π r_S + (1 − π) r_I)`, residual distortion `π_τ G_τ`, component errors, retained event and difficulty coverage, compared with equally sized random removal and provenance-family exclusion.
- DROID multi-view detector validation (real same-event positives).
