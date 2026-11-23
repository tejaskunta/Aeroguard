# AeroShield paper: submission strategy

For the authors and their supervising teacher. Prepared 20 Nov 2026; updated 22 Nov 2026 after the improvement experiments and a self-review (`paper/main.pdf`, 10 pages, IEEE journal format, plus `paper/supplement.pdf`).

## 1. What the paper now claims

The paper is about the **AeroShield two-stage detect-then-verify model** and the **AeroShield system**, compared against the base paper.

| Claim | Evidence | Where |
|---|---|---|
| A YOLOv8s detector plus a MobileNetV3 crop verifier with a *protection threshold* (confident boxes skip the verifier). The verifier's training negatives include the detector's own false positives. | Five-seed ablations (selection-free pipelines, full re-selection per variant): two-stage beats its matched single-stage at 4/5 seeds; without protection 1/5 (mean 1.41 vs 0.55 FP/img); without hard negatives 2/5 (0.77). | Sec. IV, Table IV |
| The base paper's whole-image recipe, re-trained on the same split at its published batch size 64, gives no location and its saliency is only weakly concentrated on the mine; a tile-level variant must flag 59% of each frame to find 95.5% of mines. | Image κ 0.55 (base) vs 0.73/0.77 (ours) — close at image level, so the claim is localisation. Grad-CAM in-box enrichment 1.90x vs 86x; the resolution caveat and the crop verifier's own 2.13x are stated. | Table II, Fig. 4 |
| With every threshold chosen on validation, the two-stage pipeline cuts false positives per image by **30–54% on all 5 seeds** against a single-stage detector matched to its *validation* recall, at a mean 0.8 (max 1.2) points of recall. | Paired-bootstrap CIs exclude zero on 5/5 seeds; seed-level mean -0.32 FP/img, t-interval [-0.58, -0.06]. | Table III, Fig. 5 |
| The advantage survives re-drawing the val/test split: over 20 grouped, source-stratified re-partitions (100 seed-split runs, full validation-only re-selection each time), two-stage has fewer FP/img in **78%** of runs (CI excludes zero in 69%), median reduction **30%**; it is significantly *worse* in 13% (6 of 13 at seed 2). | `src/analysis/twostage_repartition.py`; checkpoints/verifier early stopping not re-selected. | Sec. VI-B 'Robustness to the split', Supp. Table S6 |
| The result is stated with its limits. | A test-tuned single-stage threshold has *fewer* false positives on 4/5 seeds. The stage-1 rule was revised after a test failure (original rule: 3/5 seeds). Jan supplies most of the reduction (37–95%); without Jan it is small at 2 seeds. The classifier-off control is inadmissible under the recall rule. On a strict near-duplicate-free subset the direction holds on 5/5 seeds, with CIs excluding zero on 3/5. | Sec. VI-B, supplement |
| The gain is fragile, and the paper says where. | It vanishes in both strict cross-source folds and on mine-free public grass imagery (C 0.68 vs B 0.65 FP/img). | Sec. VI-E, Supp. S12-S15 |
| Detector-side hard negatives halve false alarms at a fixed threshold, but at the deployed 0.97 recall their gain is split-dependent. | Main split: single-stage FP/img 0.96->0.12, 1.14->0.29, 0.65->0.12. Over 20 re-partitions: below the old detector in 63% of runs, below the old two-stage pipeline in 43%; the verifier still helps the new detector in 73%. | Sec. VI-E, Supp. Tables S12-S13 |
| Flight-altitude guidance and image-quality limits. | Recall by mine size (all the verifier's misses are <16 px); simulated altitude (16 px -> 4.0 m for a 12 cm mine with AeroShield's camera); blur is the damaging degradation. | Sec. VI-D, Fig. 5, Supp. S10 |
| The system software is tested. | Uplink fault injection: 273 of 15,000 detections lost before the fix, 0 after; geotag budget matches Monte Carlo within 0.3%; 145 onboard + 93 backend tests; laptop CPU timings. No flight or embedded-board test. | Sec. V, VI-F |
| The verifier is integrated into the AeroShield onboard code. | A host replay closely reproduces the evaluated pipeline (TP/FP 244/109 vs 245/111; 89% of boxes matched at 640, 69% at 512×288). The verifier adds 2.5% compute at 640 (4.3% at 512×288). | Sec. V, Table V |

**Comparison with the base paper.** Heuschmid et al., *IEEE Access* 13:91777–91794, 2025, doi:10.1109/ACCESS.2025.3572196.
- **What it is:** a whole-image yes/no MobileNetV3 classifier. It uses 2,700 thermal images of simulated mines and reports 96.14% test accuracy.
- **Where AeroShield goes further:** it localises mines (so they can be geotagged), has a verification stage, uses a leakage-audited split, reports 5 seeds with CIs, and includes a deployed system.
- **Where the base paper is stronger, stated openly in the paper:** thermal sensing can reach shallow buried mines, its capture was controlled, it has a real mine-free zone, and it is peer-reviewed.

## 2. What to finish before submitting

1. **Author block.** In `paper/main.tex`, set `\anonymousfalse` and fill in names and affiliations, unless the venue uses double-blind review. Also fill the TODO author list in `CITATION.cff`.
2. **Venue template.** If the teacher's venue has its own template, only `main.tex` changes. The sections are template-neutral.
3. **Title.** Changed on 22 Nov to "…in UAV Imagery, and When the Verifier Helps", because the paper's own results no longer support an unqualified "reduces false alarms over single-stage". The matched-verifier experiment showed no robust gain on the stronger detector, so the qualified title stays.
4. **Base-paper details.** Spend 15 minutes with the open-access IEEE PDF to confirm the recipe details used in Sec. IV-E: the last-50-layer fine-tune, batch size and augmentation. They currently come from the team's research plan, Appendix A.
5. **AeroShield `jetson/live_detect.py`.** The new `--verifier/--protect/--tau` flags were added to this file, but it also has your own uncommitted changes. It was therefore left **uncommitted**: review it and commit it with your work.
6. **Known gaps.**
   - ~~`threshold_matched.json` has no producing script.~~ Fixed: `src/analysis/leaky_threshold_matched.py` regenerates it.
   - ~~512×288 thresholds not re-selected.~~ Done: re-selection does not recover recall (the loss is in input size), so AeroShield now defaults to 640×640.
   - ~~Removed-leaks list incomplete.~~ Rebuilt: `paper_results/split_v2/removed_leaks_full.csv` (30 rows, with reasons).

### Experiments that would most strengthen the paper (from the independent review, not done today)
1. ~~**Re-partition test.**~~ **Done** (2026-11-21): 78% of 100 runs favour two-stage, median -30% FP/img, 13% significantly worse. See `paper_results/analysis/twostage_repartition.md`. Selection-free replication also **done**: with final-epoch detectors and own-crop verifiers trained for a fixed 30 epochs (no checkpoint chosen on validation), two-stage wins at 4/5 seeds (seed 3 fails, significantly worse) and in 84% of re-partition runs (6% significantly worse). See `paper_results/analysis/indep_pipelines.md`.
2. ~~**Tile-level base-paper baseline.**~~ **Done**: 3x3 overlapping tiles, 3 seeds. It reaches 95.5% mine coverage only by flagging 59% of each frame (detector boxes: ~2%). Also re-ran the whole-image recipe at the paper's true batch size 64: it now recognises 2-3 of 5 mine-free test images (kappa 0.55), so the paper no longer says it 'recognises almost none'; the comparison rests on localisation.
3. ~~**Cheaper false-positive fixes.**~~ **Done** (22 Nov): detector hard negatives (3 seeds), learned score fusion, boundary guard, tiling, mine-free negatives for the verifier. Also done (23 Nov): a verifier matched to the hard-negative detector does no better than the old one (C fewer FP in 67% vs 73% of re-partitions), and a random-repeat control detector does not lower FP (1.11 vs 0.96 FP/img, seed 0), so the gain comes from choosing the detector's own mistakes.
4. ~~**Ablations at 3+ seeds under the revised rule.**~~ **Done**: five seeds, main-text Table IV.
5. ~~**Session-cluster bootstrap and a pin-masking (shortcut) test.**~~ **Done**: Supplement Tables S7 and S8 (session CIs exclude zero at 3/5 seeds; the verifier does not use pins).
6. ~~**Strict cross-source re-split**~~ **Done**: two folds; held-out Jan+May recall 0.06, held-out ds1 0.96; zoom test in `paper_results/analysis/xsrc_scale.md`.

## 3. Where to submit

The teacher has not yet named the journal. The paper is in IEEE two-column format at 10 pages, which fits a 10-page limit.
- **Before submitting anywhere:** check that the journal is indexed in **Scopus** or on the **UGC-CARE** list, to avoid predatory journals.
- **Options worth suggesting if the teacher is open:**
  - **MDPI *Drones*:** UAV-focused, impact factor about 5.2, first decision in about 20 days, CHF 2,600 APC. Ask for a waiver before submitting.
  - **IEEE JSTARS:** fully open access, about US$1,800, keeps the IEEE format.
  - **TMLR:** free; reviews on evidence rather than novelty. Needs its own template and anonymisation.
- **Avoid:**
  - IEEE GRSL: 5-page limit.
  - Journal of Conventional Weapons Destruction: production currently suspended.
- **arXiv (cs.CV):** new authors now need an endorser, so ask a faculty member. All of the options above allow preprints.

## 4. Likely reviewer objections and the answers already in the paper

| Objection | Answer in the paper |
|---|---|
| "Two-stage cascades are not new." | Cited (Viola–Jones, Cascade R-CNN, LUNA16-style FP reduction, Kellenberger 2018). The novelty claimed is the protected verifier, its use in place of the base paper's image classifier, validation-only selection against a recall-matched baseline, and the integrated system. |
| "A tuned single-stage threshold does as well." | Disclosed and quantified (oracle, Fig. 5). The claim is about validation-selected operating points, which is how thresholds are chosen in deployment. |
| "You changed the protocol after seeing results." | Disclosed. The original-protocol results (3/5 seeds better) are in the supplement. The revision removes a documented asymmetry and uses validation data only. |
| "The test set is small (189 images, 5 negatives)." | Stated. Paired bootstrap per seed; image-level metrics are framed as weak, with box-level metrics as primary. |
| "Is there leakage in your own split?" | The audit is described with its blind spot, and the probable missed pair is named. The strict-subset robustness check is reported. |
| "RGB cannot see buried mines; the base paper is thermal." | Stated in the scope note, the limitations, and the base-paper comparison. |
| "No on-device latency or flight test." | Stated plainly. Laptop CPU timings, FLOPs and the host replay are given instead; the Jetson is no longer mentioned. |
| "Your hard-negative single-stage detector beats your two-stage system." | On the main split, yes, and the paper says so; over 20 re-partitions it beats the old two-stage pipeline in only 43% of runs, and the verifier still helps the new detector in 73%. |
| "Simulation says 16 px is fine, but fold A fails at 16.5 px." | Zoom test: tiling the held-out images 4x4 brings mines to training size (66 px) but recall only reaches 0.19-0.21, so the failure is appearance shift, not scale; altitude guidance is limited to mine types seen in training. |

## 5. Cover-letter template

> Dear Editor,
>
> We submit "AeroShield: Two-Stage Detect-then-Verify Landmine Detection from UAV Imagery on a Leakage-Audited Benchmark, with an Edge-Deployable System" for consideration in [JOURNAL].
>
> The paper extends a recent whole-image thermal landmine classifier (Heuschmid et al., IEEE Access 2025) to object-level detection. A YOLOv8s detector is followed by a protected MobileNetV3 crop verifier. On a public drone-imagery corpus whose published split we found to leak and rebuilt, the pipeline reduces false alarms by 30–54% against a recall-matched single-stage detector on all five training seeds, with every threshold chosen on validation data; the advantage holds in 78% of runs over 20 grouped re-partitions of the evaluation images. We integrate the verifier into an onboard drone pipeline with geotagging and a review dashboard. We report the limits of the evidence explicitly.
>
> The work is original, is not under consideration elsewhere, and [has / has not] been posted as a preprint. The images cannot be redistributed because their source licences were not recorded. We release the split manifest, weights and all analysis scripts. AI-assisted tools were used for code review, analysis scripting and language editing; the authors verified all results and take full responsibility for the content. The work was carried out by undergraduate students under the supervision of [ADVISOR NAME, AFFILIATION].
>
> Sincerely, [AUTHORS]

## 6. Reproducing every number

| Output | Script |
|---|---|
| Table III, supplement tables S1–S3 | `src/analysis/twostage_rule_a.py` |
| Supplement table S4 | `src/analysis/strict_subset_robustness.py` |
| Table II | `src/analysis/base_paper_comparison.py` |
| Table V | `src/evaluation/compute_cost.py` and AeroShield `scripts/replay_twostage.py` |
| Fig. 5 | `src/reporting/make_twostage_figure.py` |
| Verifier ONNX export and parity check | `scripts/export_stage2_onnx.py` |
| Both PDFs | `bash paper/build.sh` |
