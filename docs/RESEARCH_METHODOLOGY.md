# Research methodology and reproducibility

This project follows the **research path** for the Saveetha Engineering College
academic submission. The application is Match Me!; Skin AI is its underlying
technical project. Publication status: **Manuscript in preparation**. No conference,
submission, acceptance, DOI, patent or institutional approval is asserted.

## Research question and target

The study compares a fixed numerical colour representation with a lightweight
face-hull CNN for estimating a continuous MST-like teacher score. A separate
software demonstration connects a user-confirmed profile to deterministic colour
and fictional clothing recommendations. These are separate evaluation questions:

1. How well do candidate models reproduce the chosen teacher's pseudo-labels?
2. Does the local application correctly preserve opt-in, provenance, correction,
   privacy and styling constraints?
3. How well does the selected model agree with independent human MST annotations?
   **This third question remains unanswered.**

No aesthetic suitability, ethnicity, identity or clinical outcome is a target.
No race, age or gender annotation is an input or target. Clothing gender preference
is optional user-supplied styling context, not an inferred protected attribute.

## Data and eligibility

Only the FairFace configuration of LITVA-HUB's Monk Skin Tone pseudo-label resource
was used in ML-5/6. Labels are `mst_r5`; `r5_member_sd` is a provisional disagreement
signal, not calibrated confidence. Annotation revision:
`7df39b2cbd16a3f2dbc4c5a0166207e3a9d3c6da`. Source images are
`HuggingFaceM4/FairFace`, configuration `1.25`, actual train shards, revision
`54d573cdb8b5af490ba8da9da2799628f6e5c496`.

The 90,134 metadata rows included 10,117 validation-shard references despite a
train-labelled metadata field. Actual validation-shard references were excluded,
leaving 80,017 train references and 79,892 unique hashes for selection. Source
Parquet rows and image bytes were verified; 10,000 unique images were acquired
without duplicate oversampling. Continuous labels were preserved; derived display
bins were bounded and rounded separately. No darker classes were manufactured by
brightness manipulation. The preparation did not acquire MST-E or FACET for training.

Feature extraction accepted **8,463 / 10,000 (84.63%)** images. Rejections were:

| Failure | Images |
| --- | ---: |
| More than one face | 1,388 |
| Severe underexposure | 55 |
| No face | 37 |
| Blur with failed repeatability | 32 |
| Insufficient skin pixels | 22 |
| Face too small | 3 |
| Total | 1,537 |

These acceptance outcomes are preprocessing observations, not accuracy. Rejected
images remain private local research artifacts; none is reproduced here.

## Representations and preprocessing

`compute_features()` in `src/features.py` is the shared numerical contract:
**L, a, b, hue, chroma, ita, ba_ratio, a_std, b_std**. It converts uint8 BGR pixels
to floating-point CIELAB, retains the existing 10th–95th luminance percentile
screen and computes median colour summaries/variation. ITA and hue use the exact
existing atan2 definitions; b/a has a guarded denominator. Definitions and source
versions were not changed for this submission.

ML-4's `crop_stable_v2` policy uses spatial face/skin landmarks and a repeatability
screen before accepting certain crop blur warnings. Other quality failures remain
failures. There is no fixed colour cutoff used to invent valid skin, and no
illumination normalization was introduced in ML-5/6. Base numerical normalization
is `none`; the ordinal estimator's scaler is fitted only on training features.

The CNN instead consumes a 224×224 RGB spatial face hull, a 5% padded bounding box,
square padding and neutral outside fill (124,116,104), followed by ImageNet
normalization. It uses the same source image and landmarks as extraction. It is
not a nine-feature CNN or proof of pure skin-only segmentation. Facial context,
makeup, camera processing and background/domain cues can produce confounding.
The live opt-in AI service reuses this frozen path; it does not pass a solid colour
patch or numerical feature vector into MobileNet.

Manual mode retains the original strict image-quality path and uses no skin-tone
model. Shared numerical feature definitions remain identical; crop-aware AI/research
quality acceptance should not be conflated with manual-path acceptance.

## Partitions and leakage control

Preparation seed is **61042**. Decoded-pixel exact matching and conservative combined
dHash/pHash similarity connected probable photograph duplicates before splitting.
Groups were stratified by their dominant teacher-score bin. Of 84 historical
filename-overlap candidates, 67 accepted candidates and their connected groups
were restricted to training. The screening does not prove absence of all crop,
encoding or teacher-benchmark overlap. Reliable person identifiers were unavailable.

| Partition | Images | Photograph groups | Bin 1 | Bin 10 |
| --- | ---: | ---: | ---: | ---: |
| Train | 5,944 | 5,939 | 2 | 17 |
| Validation | 1,261 | 1,261 | 1 | 2 |
| Test | 1,258 | 1,257 | 1 | 2 |

**Identity-independent evaluation is not established.** Extreme-bin estimates have
insufficient support. Report all-ten-bin macro metrics transparently instead of
merging classes to hide poor support. No human evaluation results are available.

## Candidate comparison and selection

Feature candidates were XGBoost regression, CatBoost regression, Random Forest
regression and nine ordinal logistic exceedance heads. Two settings and three
weight modes produced 24 numerical candidates. Disagreement/inverse-frequency
weight statistics came from training only; unweighted validation was also reported.

MobileNetV3-Small started from official torchvision ImageNet1K V1 weights and used
a 576→128→1 head with Hardswish/dropout 0.2. Historical training used head-only
training, then limited last-block fine-tuning, SmoothL1 and AdamW, validation-based
patience and saved optimizer/random states. Geometry augmentation was mild;
colour-changing augmentation was excluded. MPS acceleration was used for training;
CPU was used for the common inference comparison. MPS seeding is not a guarantee
of bit-identical reproduction.

Each feature-family winner was chosen by validation MAE, then macro F1 and size.
The cross-family choice used the predeclared validation MAE objective with small
penalties for macro F1, off-by-one disagreement, supported-class recall, lighting
prediction shift and CPU latency. This was **not** test-set optimization or a
claim that macro F1 alone selected MobileNet. The model choice was frozen before
held-out predictions; family winners were subsequently reported on the same
teacher holdout. See [the original ML-6 protocol](../config/PSEUDOLABEL_ML6.md).

## Metrics and efficiency

MAE/RMSE compare bounded predictions with preserved continuous teacher targets.
Rounded agreement uses half-up rounding after clipping to 1–10. Off-by-one is
absolute rounded error ≤1; macro F1 averages the ten bins; balanced accuracy is
mean recall across supported bins. These quantify teacher agreement, not verified
human-labelled skin-tone accuracy or fashion suitability.

[Public aggregate results](research/experimental-results.json) contain only the
allowlisted metrics verified from existing local ML-5/6 reports. No per-image row,
identifier, photograph, feature vector, raw prediction or sensitive local path was
copied. The five-model comparison appears in the root README.

CPU benchmarks used Apple M1, batch one, four threads, ten warmups, 160 timed
predictions and the same 32 validation images. Numerical-model latency begins
with extracted features; CNN latency includes tensor conversion/normalization.
Complete-image analysis is measured separately. Fresh-worker loading does not
flush operating-system caches; RSS includes libraries, not just parameters.
Historical integration timings on artificial pixels are a different workload and
must not replace ML-6 full-image timings in the model-comparison table.

## Reproduction and independent evaluation boundary

Install the existing manifests and obtain permissions before reproducing data
preparation. The source contains the original command entry points:

```sh
# Historical research reproduction only; NOT executed for submission preparation.
python -m src.fairface_pseudolabels --help
python -m src.pseudolabel_experiment --help
python -m src.independent_evaluation --help
```

The detailed phase commands, pinned inputs, weight modes, seeds, dependency
versions, clipping conventions and artifact locations are in
[ML-5 preparation](../config/FAIRFACE_PSEUDOLABELS.md),
[ML-6 protocol](../config/PSEUDOLABEL_ML6.md),
[ML-7 protocol](../config/ML7_EVALUATION_PROTOCOL.md) and
[current integration](ML_INTEGRATION.md). Older phase documents describe historical
application separation; current opt-in integration supersedes that lifecycle note.
A source-only clone cannot reproduce restricted-image experiments from files in Git.

ML-7 freezes the selected model and XGBoost comparator, supports pseudonymous adult
participants, repeated photographs/lighting metadata, independent human annotations,
participant-level estimates and cluster uncertainty. Approval/consent and an actual
human-labelled cohort are still required. The interrupted CPU checkpoint/resume
check used artificial fixtures; it is not a new model-quality experiment.
Previously examined MST-E results are historical and not a fresh selection set.
No retraining, participant recruitment or model selection is part of this submission.
