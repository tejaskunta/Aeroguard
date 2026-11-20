# AeroShield paper: submission strategy

For the authors and their supervising teacher. Prepared 20 Nov 2026 with the rewritten manuscript (`paper/main.pdf`, 8 pages, IEEE journal format, plus `paper/supplement.pdf`).

## 1. What the paper now claims

The paper is about the **AeroShield two-stage detect-then-verify model** and the **AeroShield system**, compared against the base paper.

| Claim | Evidence | Where |
|---|---|---|
| A YOLOv8s detector plus a MobileNetV3 crop verifier with a *protection threshold* (confident boxes skip the verifier). The verifier's training negatives include the detector's own false positives. | Ablations: removing protection makes FP/img about 4.5x worse; removing hard negatives costs 0.056 precision. | Sec. IV, Table IV |
| The base paper's whole-image recipe, re-trained on the same split, barely separates mine-free images from mine images. It also does not look at the mine. | Image κ 0.16 (base) vs 0.77 (ours). Grad-CAM in-box enrichment 1.82x vs 86x. | Table II, Fig. 4 |
| With every threshold chosen on validation, the two-stage pipeline cuts false positives per image by **30–54% on all 5 seeds** against a recall-matched single-stage detector, at about 0.8 points of recall. | Paired-bootstrap CIs exclude zero on 5/5 seeds. | Table III, Fig. 5 |
| The result is stated with its limits. | A test-tuned single-stage threshold would match it on 4/5 seeds. The classifier-off control is inadmissible under the recall rule. On a strict near-duplicate-free subset the direction holds on 5/5 seeds, with CIs excluding zero on 3/5. | Sec. VI-B, supplement |
| The verifier is integrated into the AeroShield onboard code. | A host replay reproduces the evaluated pipeline (TP/FP 244/109 vs 245/111). The verifier adds 2.5% compute at 640 (4.3% at 512×288). | Sec. V, Table V |

**Comparison with the base paper.** Heuschmid et al., *IEEE Access* 13:91777–91794, 2025, doi:10.1109/ACCESS.2025.3572196.
- **What it is:** a whole-image yes/no MobileNetV3 classifier. It uses 2,700 thermal images of simulated mines and reports 96.14% test accuracy.
- **Where AeroShield goes further:** it localises mines (so they can be geotagged), has a verification stage, uses a leakage-audited split, reports 5 seeds with CIs, and includes a deployed system.
- **Where the base paper is stronger, stated openly in the paper:** thermal sensing can reach shallow buried mines, its capture was controlled, it has a real mine-free zone, and it is peer-reviewed.

## 2. What to finish before submitting

1. **Author block.** In `paper/main.tex`, set `\anonymousfalse` and fill in names and affiliations, unless the venue uses double-blind review. Also fill the TODO author list in `CITATION.cff`.
2. **Venue template.** If the teacher's venue has its own template, only `main.tex` changes. The sections are template-neutral.
3. **Host GPU latency (optional, about 5 minutes).** `src/evaluation/twostage_latency.py` refused to run because the GPU was busy (Blender plus another Python process). Close them, then run `.venv/Scripts/python src/evaluation/twostage_latency.py`. Add the numbers only if you want a measured laptop timing next to the FLOPs figure. They are not Jetson numbers and must not be presented as such.
4. **Base-paper details.** Spend 15 minutes with the open-access IEEE PDF to confirm the recipe details used in Sec. IV-E: the last-50-layer fine-tune, batch size and augmentation. They currently come from the team's research plan, Appendix A.
5. **AeroShield `jetson/live_detect.py`.** The new `--verifier/--protect/--tau` flags were added to this file, but it also has your own uncommitted changes. It was therefore left **uncommitted**: review it and commit it with your work.
6. **Known gaps.**
   - `paper_results/leaky_v1/threshold_matched.json` has no producing script committed. The paper calls it descriptive.
   - Thresholds have not been re-selected at the deployed 512×288 resolution, which is why recall falls to 0.933 there.

## 3. Where to submit

The teacher has not yet named the journal. The paper is in IEEE two-column format at 8 pages, which fits a 9–10-page limit.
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
| "No on-device latency or flight test." | Stated plainly. FLOPs and the host replay are given instead, and the old Jetson numbers are labelled as a different model. |

## 5. Cover-letter template

> Dear Editor,
>
> We submit "AeroShield: Two-Stage Detect-then-Verify Landmine Detection from UAV Imagery on a Leakage-Audited Benchmark, with an Edge-Deployable System" for consideration in [JOURNAL].
>
> The paper extends a recent whole-image thermal landmine classifier (Heuschmid et al., IEEE Access 2025) to object-level detection. A YOLOv8s detector is followed by a protected MobileNetV3 crop verifier. On a public drone-imagery corpus whose published split we found to leak and rebuilt, the pipeline reduces false alarms by 30–54% against a recall-matched single-stage detector on all five training seeds, with every threshold chosen on validation data. We integrate the verifier into an onboard drone pipeline with geotagging and a review dashboard. We report the limits of the evidence explicitly.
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
