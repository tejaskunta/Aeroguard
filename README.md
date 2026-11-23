# AeroGuard — Landmine Detection Research (SafeMine v2)

Research code + models + reports for the SafeMine / AeroGuard landmine-detection
project. YOLOv8s detector + MobileNetV3 two-stage pipeline, trained and evaluated
under a frozen leakage-free split with a strict val-only threshold protocol.

**Scope:** colour (RGB) imagery detects **visible landmine-like objects and surface
indicators only**; buried objects are invisible to the camera. The `lwir` source
names in the corpus are RGB, not thermal.

Manuscript: `paper/main.pdf` (two-stage model + AeroShield system, IEEE journal
format) and `paper/supplement.pdf`. Submission notes:
`reports/AeroShield paper submission strategy.md`.

## Results (frozen v2 test, n=189 images, 253 boxes)

| System | Metric | Value | Source |
|---|---|---|---|
| YOLOv8s (5 seeds) | test mAP50 | **0.976 ± 0.003** | `paper_results/yolo/s_seed*/test.json` |
| Two-stage vs recall-matched single stage (5 seeds, val-only thresholds) | FP/img reduction | **30–54%**, paired CI excludes 0 at 5/5 seeds; recall cost 0–3 of 253 boxes | `paper_results/analysis/twostage_rule_a.md` |
| Same comparison over 20 grouped val/test re-partitions (100 runs) | share of runs with fewer FP/img | **78%** (median reduction 30%; significantly worse in 13%) | `paper_results/analysis/twostage_repartition.md` |
| Base-paper recipe (batch 64) vs tile variant vs detectors, same test split | localisation | whole-image: none (image kappa 0.55); tiles: 59% of each frame flagged for 95.5% of mines; detector boxes cover ~2% of the frame | `paper_results/analysis/base_paper_comparison.md`, `paper_results/tile_baseline/results.md` |
| Selection-free replication (final-epoch detectors, own-crop verifiers, fixed 30 epochs) | FP/img lower | **4/5 seeds** (seed 3 significantly worse: tau=0.01 disables the verifier); re-partitions 84% of runs, 6% significantly worse | `paper_results/analysis/indep_pipelines.md` |
| Same, strict near-duplicate-free subset (117 images) | FP/img lower | 5/5 seeds (CI excludes 0 at 3/5) | `paper_results/analysis/strict_subset_robustness.md` |
| Base-paper recipe (whole-image MNv3, batch 64) vs two-stage | image kappa (5 negatives) | 0.55 vs 0.77 | `paper_results/analysis/base_paper_comparison.md` |
| Recall by mine size (5 seeds pooled) | recall <16 px, B vs C | 0.83 vs 0.72; identical (>=0.97) for all larger bins | `paper_results/analysis/recall_by_size.md` |
| Simulated altitude (shrink 0.75-0.25) | recall per px / FP | recall 0.93 at 16-24 px, 0.55 at 8-12 px; C fewer FP at every scale | `paper_results/analysis/altitude_sim.md` |
| Image degradations (blur, JPEG 30, half exposure, noise) | C vs B FP/img | C lower at 5/5 seeds for every degradation; blur cuts recall to 0.65 | `paper_results/analysis/corruption_robustness.md` |
| Detector re-trained with hard negatives (seeds 0-2) | single-stage FP/img | main split 0.96->0.12, 1.14->0.29, 0.65->0.12; but over 20 re-partitions below the old detector in only 63% of runs and below the old two-stage in 43%; a matched verifier does no better (C fewer FP in 67% of runs vs 73% for the old verifier); random repeats of the same size do not help (seed 0: 1.11 vs 0.96 FP/img) | `paper_results/analysis/{gpu_improvements,hardneg_matched}.md` |
| Mine-free public drone imagery (483 images, frozen thresholds) | FP/img B / C | grass 0.65 / 0.68, soil 0.12 / 0.08 | `paper_results/analysis/empty_ground.md` |
| Verifier + mine-free negatives from half of those sites | grass FP/img on the other half | 0.50 -> 0.44, test recall unchanged | `paper_results/analysis/domain_negatives.md` |
| Strict cross-source split | recall | held-out Jan+May 0.06 (mines 16.5 px vs 65 px in training), only 0.19 when zoomed to training size (appearance, not scale); held-out ds1 0.96; verifier neutral in both | `paper_results/analysis/{gpu_improvements,xsrc_scale}.md` |
| Boundary guard / learned fusion / tiling | see paper Table V | guard halves significant losses (post hoc); fusion beats B not C; tiling helps only very small mines | `paper_results/analysis/{guard_veto,score_fusion,tiled_inference}.md` |
| Grad-CAM in-box enrichment (median) | YOLO vs base-paper MNv3 (batch 64) | 86x vs 1.9x | `paper_results/gradcam/e6_b64/e6_summary.json` |

A single-stage threshold tuned on test labels would match the two-stage pipeline
at 4/5 seeds: the gain is in validation-selected operating points, not ranking
(see the paper, Sec. VI-B).

## Repository map

| Path | Contents |
|---|---|
| `paper/` | **Manuscript** (LaTeX, IEEEtran two-column conference format) + `refs.bib` + build `Makefile` |
| `models/` | **All trained weights** (YOLO 3 seeds, stage-2 3 seeds, original v1) + SHA256 + README + `NOTICE.md` |
| `reports/` | **PDF reports** — per-seed training reports + multi-phase research summary |
| `paper_results/` | Tables (T1–T6 .md/.tex), figures, per-seed eval JSONs, Grad-CAM, visualizations |
| `docs/reports/` | Pre-v2 SafeMine report (historical) |
| `RUN_LOG.md` | Every run + every test-set touch (numbered #1–#18) |
| `DECISIONS.md` | D001–D023 research decisions with rationale |
| `ENVIRONMENT.txt` | Pinned deps, GPU, commit, eval protocol |
| `src/common/` | Shared library: `two_stage_eval.py`, `mnv3_shared.py` |
| `src/training/` | `week3_train_yolov8.py`, `phase5_train_stage2.py` |
| `src/evaluation/` | `phase3_eval.py`, `per_source_report.py`, `label_fix_report.py` |
| `src/pipeline/` | `phase5_build_crops.py`, `phase5_pipeline.py` |
| `src/gradcam/` | `phase6_gradcam.py`, `phase6_e3_paste.py`, `phase6_e5_flags.py`, `phase6_e6_headtohead.py` |
| `src/baseline/` | `phase4_mnv3_baseline.py` |
| `src/analysis/` | `analysis_stats.py`, `dump_raw_stage2.py`, `make_ablation_matrix.py`, `make_leaky_vs_clean.py`, `make_mse_sensitivity.py` |
| `src/reporting/` | `make_tables.py`, `make_report_pdfs.py`, `make_test_vis.py`, `make_master_report.py` |
| `scripts/` | Dataset audit/resplit (`phase1_audit.py`, `phase2_*.py`), export/predict |
| `scripts/inspect/` | Ad-hoc JSON/crop inspection helpers (`dump_*.py`) |
| `tests/` | `pytest` suite (`conftest.py` puts `src/*` on the path) |
| `backend/`, `jetson/` | **Stale Week-1/2 AeroShield snapshot** — do not use |

> **`backend/` and `jetson/` are a frozen snapshot, not this project.** They were
> merged in at `9c1d287` from an early AeroShield state and have not been updated
> since. The real deployment system — FastAPI service with API-key auth,
> PostgreSQL/PostGIS, a RAG copilot, a React mission console, and an 11-module
> TensorRT edge pipeline — lives in the separate repository
> [tejaskunta/AeroShield](https://github.com/tejaskunta/AeroShield).
>
> The two projects are **different things**: AeroGuard (this repo) is the
> detection research paper; AeroShield is the deployment system built on top of
> it. Both serve the **same single-class** model (`Landmine`); AeroShield's
> `jetson/` layer exports this repo's `best.pt` to ONNX, builds a TensorRT engine
> on the Nano, and runs it. The only three-class labelling anywhere is
> `configs/data.yaml.example`, which is an unedited template, and the default
> label list of `MockDetector` (the GPU-less pipeline test double) — **not** the
> deployed detector.

Every script resolves the repo root from `Path(__file__)`, so all commands below
run from the repository root regardless of where the script lives.

## Quick start (inference)

```bash
git clone https://github.com/tejaskunta/Aeroguard.git && cd Aeroguard
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install ultralytics==8.4.117 torch==2.6.0

python -c "
from ultralytics import YOLO
m = YOLO('models/yolo_s_seed0/best.pt')
r = m.predict('path/to/image.jpg', conf=0.02)  # frozen OP conf
print(r[0].boxes)
"
```

Two-stage arm C: run YOLO at the seed's OP conf, crop each box + 20% context to
224×224, score with `models/stage2_s0/best.pt` (sigmoid), keep if score ≥ τ
(0.27 for seed 0; val-chosen). See `src/pipeline/phase5_pipeline.py`.

## Regenerating paper artifacts

```bash
python src/reporting/make_tables.py       # T1–T6 (.md/.tex) + figures/
python src/reporting/make_report_pdfs.py  # reports/*.pdf (reads committed JSON only)
cd paper && make                          # paper/main.pdf
```

Tests (no GPU or dataset needed for the pure-metric cases):

```bash
python -m pytest tests/
```

## Dataset

Not in git (size/licensing). Trained on `landmine_combined_v2`:
train 3907 / valid 181 / test 189 images, 0 true cross-split leaks.
Split manifest sha256: see `paper_results/split_v2/sha256.txt`.
Original sources: Roboflow landmine datasets (ds0, ds1, Jan LWIR, May, …).
Full provenance, licence status, and the manifest-only redistribution policy are
in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

## License

Code, split manifest, tables and figures: **AGPL-3.0** (see `LICENSE`).
The released YOLO checkpoints are derivative works of Ultralytics YOLOv8 and are
also AGPL-3.0; the stage-2 checkpoints are fine-tuned torchvision MobileNetV3-Large.
See [`models/NOTICE.md`](models/NOTICE.md). **No dataset images are redistributed.**

## Protocol (non-negotiable)

1. Thresholds chosen on **val only**; test evaluated once under frozen protocol.
2. Every test touch logged in `RUN_LOG.md`.
3. Every paper number comes from a committed script + JSON.
4. Original dataset / v1 runs never modified.

> The rules above govern *what* is run, not *where* the script lives, so the
> `src/<subpackage>/` layout does not affect the protocol. Scripts were later
> collected under `src/` and `scripts/`; `RUN_LOG.md` entries have been updated
> to the current paths (see the note at the top of that file).
5. Labels fixed only if objectively wrong (2 test boxes; before/after reported).

## History

Full git history (Phase 0 inventory → Phase 6 Grad-CAM → models/PDF release)
is preserved. Tags: `pre-audit-v2`, `phase1-audit-fail`, `phase2-v2-freeze`.

Older v1 report: `safemine_report.pdf` (yolov8m, pre-v2-split — reference only).
