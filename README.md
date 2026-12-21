# Skin AI

## Current status — experimental academic prototype

The **v0.3.0 local source checkpoint** includes ML-5 acquisition tools, ML-6
architecture experiments, ML-7 independent-evaluation readiness and an application
regression audit. See the [academic demonstration guide](docs/ACADEMIC_DEMO.md)
and [audit results and manual checks](docs/REGRESSION_AUDIT.md). Research models,
datasets, individual metadata, sensitive reports, credentials and feedback are
excluded; no research model is enabled for personal styling.

**Automatic skin tone classification remains experimental. External evaluation accuracy is currently insufficient for dependable consumer-facing classification.** On the historical 18-image MST-E golden/reference assessment, v1 and v2 each classified only 2 images correctly (11.1% accuracy). The cohort is small, rare-class support is inadequate and real-person independence across sources is unverified. Increased image acceptance is not evidence of improved accuracy.

Keep manual profile selection available. No research model is integrated into the production API or frontend, and probabilities are not verified confidence. This is a non-commercial undergraduate academic prototype, not a validated automatic skin-tone product.

This local checkpoint versions source code, documentation, configurations and synthetic tests from ML-1 through ML-4. Both v1 and v2 experiments remain on this computer; restricted images, annotations, extracted training data, model artifacts, sensitive reports, credentials and feedback are deliberately excluded from Git. No remote publication is part of this checkpoint.

Skin AI is the underlying academic technical project for **Match Me!**, a local consumer prototype for personalized colour palettes and fictional fashion/outfit recommendations.

**match me!** — Your colours. Your style. Your match.

Match Me! is a provisional product name pending trademark and domain clearance. No clearance or domain ownership is claimed. The academic project title remains Skin AI; Python packages, datasets, models and technical paths retain their existing names.

The prototype includes FastAPI analysis, React/Vite upload and camera capture, manual MST selection, experimental undertone estimation, optional skin-region visualization, PNG palette export, a fictional catalogue, outfit heuristics and consent-based local feedback. Automatic classification requires an approved trained model; synthetic smoke tests do not establish real skin-tone accuracy.

Run locally from the project root:

```
venv/bin/uvicorn src.api:app --reload
npm --prefix frontend run dev
```

Use separate terminals. Camera access requires localhost or HTTPS. Keep this prototype local pending a separate security/privacy review. Products and INR prices are fictional demonstration data, not live purchase offers. No external shopping or image-processing services are used.

See [ML readiness](ML_READINESS.md), [feedback/privacy evaluation](config/FEEDBACK_EVALUATION.md), [outfit heuristics](config/OUTFIT_RULES.md) and the [manual checklist](tests/MANUAL_TESTING.md).

## Match Me v0.1.0 MVP checkpoint

This functional academic MVP supports **manual skin tone selection**, **experimental undertone estimation**, and **fictional fashion catalogue recommendations** alongside camera/upload, visualization, palette download, outfit generation and optional feedback.

**At the v0.1.0 checkpoint, real ML training, final model evaluation and public deployment remained pending.** Subsequent preliminary academic experiments are documented below; validated automatic classification and public deployment remain pending. Synthetic infrastructure tests are not real skin-tone accuracy. The local Git checkpoint includes source, configuration, synthetic tests, fictional catalogue data and documentation only. Private images, research datasets/metadata, feedback, secrets, dependency directories, generated models and reports are excluded. Local backup source snapshots are retained on disk but excluded from the checkpoint. No remote publication is part of this checkpoint.

Follow `tests/MANUAL_TESTING.md` before treating the MVP as manually verified. This checkpoint does not represent completed trademark/domain clearance, dataset approval or public-deployment review.

## STW inspection (before extraction or training)

Run `venv/bin/python -m src.inspect_dataset --dataset-dir data/stw --output-dir reports/stw_inspection` with a new output directory. The tool refuses to overwrite an existing report directory. It inventories readable files and supplied CSV partitions without extracting model features or training. Reports and dataset contents remain ignored by Git.

The original local STW download is preserved in `../Docs`; `data/stw/splits` is a local symlink to the supplied splits and images are extracted under `data/stw/images`. The supplied archive is named `all_cropped_skin_only_images` internally; do not assume it supplies the full-face images required by MediaPipe. The inspector tests exact/unique-basename mappings and two observed crop filename conventions (`new_tokens_stem.jpg` and `new_tokensstem_face_1.jpg`); these are explicit candidate associations, not independently verified export provenance. Review export documentation before using them for training. Multiple crops can map to one annotation; keep them in the same person/split.

Source: https://github.com/vitorpmh/STW . The repository describes the release as work in progress and directs users to each original dataset licence. Local download alone is not permission for redistribution, commercial use or public deployment. Resolve source-specific permissions and annotation/export provenance before extraction. Skin tone labels are not undertone ground truth. No dataset inspection changes the existing nine-feature preprocessing contract.

## ML-2A segmented STW adapter

See [STW preprocessing and blockers](config/STW_PREPROCESSING.md). Source review corrects the earlier inventory: the local directory mixes 14,205 skin-only exports with 14,278 nonsegmented full-face exports. Filename matches alone are not proof of segmentation. The new adapter excludes full-face variants and requires a provenance-reviewed lossless mask to avoid discarding very dark skin or retaining JPEG-mask artifacts. During ML-2A, no real nine-feature extraction or training was run.

A provisional local manifest and report are under ignored `reports/stw_readiness/`. At the end of ML-2A, feature extraction was blocked by mask/provenance and source-permission gaps, missing validation classes and unreviewed near-duplicate candidates. The later full-face academic experiments used a separately documented eligible subset; segmented-mask requirements still apply to segmented inputs.

## Completed preliminary academic experiment

A local, non-commercial FairFace/STW experiment now has 313 accepted real feature records (196 train / 60 validation / 57 test) and compares Logistic Regression, Random Forest, RBF SVM, XGBoost and CatBoost. Validation selected XGBoost; held-out accuracy was 36.84%, off-by-one accuracy 70.18%. This is limited-class evidence, not reliable ten-class performance: MST-1/10 had no accepted records, minority coverage is sparse and supplied FairFace record IDs do not establish real-person independence.

The ignored local report is `reports/stw_training/academic_fairface_v1/academic_experiment_report.md`; the selected artifact is `models/stw_experiment/academic_fairface_v1/skin_tone_model.joblib`. Experimental prediction requires `--allow-experimental`. Nothing was installed under models/final or integrated into the application. Earlier no-training statuses describe historical phases, superseded by this explicitly scoped academic experiment. See requirements-academic.txt for the added benchmark dependencies.

## ML-4 research outcome

The original academic_fairface_v1 experiment is preserved byte-for-byte. ML-4 used only the 825 FairFace development images for preprocessing/architecture selection, with no reuse of historical test pixels. A crop-aware repeatability gate accepted 791 development images versus 256 under the original gate; original feature definitions and live application behavior remain unchanged. Ordinal classifiers, bounded regression and transparent three-group targets were evaluated separately.

The selected small bounded-regression research bundle is under models/stw_experiment/academic_v2/. A fresh, research-only MST-E evaluation (18 provider golden images plus 19 paired challenging images) did not establish a reliable ten-class improvement. MST-E was never used to train or tune models, as its terms prohibit ML training. Cross-source actual-person overlap is unverified and the external cohort is very small. Do not integrate v2 into production. The ignored detailed report is reports/stw_training/academic_v2/ml4_report.md.

## ML-5 FairFace pseudo-label preparation

The FairFace-only pseudo-label acquisition prepared 10,000 unique, SHA-verified source images and 8,463 successful nine-feature records using the ML-4 crop-aware policy. This phase did not train a research model. Continuous teacher scores and disagreement are preserved; these are pseudo-labels, not human ground truth or calibrated confidence.

The original 90,134-row metadata table includes 10,117 validation-shard references incorrectly labelled as train. Those references were excluded from this train-only acquisition. Rare score bins remain sparse; prior FairFace/STW collection overlap prevents claims of independent evaluation.

See [acquisition scope, licences and resume instructions](config/FAIRFACE_PSEUDOLABELS.md). All images, annotations, per-image manifests, features, caches and reports remain local and Git-ignored. V1/v2 experiments and the live application are preserved. No production model or commercial permission is implied.

## ML-6 academic architecture comparison

ML-6 trained XGBoost, CatBoost and Random Forest regressors, an ordinal model,
and an ImageNet-initialized MobileNetV3-Small challenger on the same 8,463-image
cohort: 5,944 train / 1,261 validation / 1,258 held-out test. Exact/probable
photograph duplicates were grouped before partitioning. All 84 historical
filename-overlap candidates remain unresolved; the 67 with accepted features
and their connected groups were kept in training only. Person independence is
not verified.

Validation-only selection chose MobileNetV3-Small. Held-out **teacher-label
agreement**, not human-labelled accuracy: continuous MAE 0.644, RMSE 0.845,
rounded agreement 42.53%, macro F1 0.357, balanced accuracy 0.391 and off-by-one
agreement 90.94%. Each evaluation partition has just one score-bin-1 and two
score-bin-10 images, so extreme-bin performance remains inadequately supported.
These targets/cohorts differ from v1/v2; this is not a measured improvement in
independent human-labelled accuracy. Historical MST-E outcomes were not reused
for tuning or presented as a fresh evaluation.

The selected checkpoint is 4.13 MB. On this Apple M1, four-thread CPU comparison,
median/P95 batch-one inference was 63.48/65.63 ms and median complete image
analysis was 84.63 ms. CatBoost is a faster numerical alternative (0.49 ms median,
0.68 MB), with substantially worse teacher agreement (MAE 1.262). CNN training
used MPS: 671.93 seconds of head/fine-tuning epochs plus 108.90 seconds of frozen
embedding preparation. Training times are observed, not controlled throughput
comparisons. All 25 trained candidates have local CPU benchmark records.

See [ML-6 protocol and reproduction](config/PSEUDOLABEL_ML6.md). Detailed results
are local under `reports/pseudolabel_training/v3/experiment_report.md`; experimental
checkpoints are under `models/pseudolabel_experiment/v3/`. Optional deep-learning
dependencies are recorded in `requirements-deep-academic.txt`; existing packages
were reused without upgrades. The live frontend/backend and v1/v2 artifacts remain
unchanged. No model is integrated or deployed. Independent human evaluation,
extreme-tone coverage, calibration and domain validation remain pending.

## ML-7 independent evaluation readiness

The selected MobileNetV3-Small checkpoint, ML-6 XGBoost regression comparator,
preprocessing sources, dependency versions and evaluation protocol are frozen
under ignored `models/independent_evaluation/ml7/frozen/`. No model is tuned,
integrated or deployed by the independent evaluator.

See the [prospective adult-participant protocol](config/ML7_EVALUATION_PROTOCOL.md)
and [strict manifest schema](config/ml7_cohort.schema.json). The evaluator requires
documented applicable institutional approval/exemption, adult consent, new-capture
review and independent human reference ratings. It supports multiple lighting
captures per pseudonymous participant, local participant-level results,
rejection-aware comparisons and participant-cluster uncertainty intervals when
sample size permits. Photographs are identifiable even with pseudonyms. All real
images, consent/linkage information and individual results must remain local and
excluded from Git; do not put identifying information in the manifest.

**No approved independent cohort or institutional approval has been supplied.
Human-labelled evaluation has not been run, and real-world accuracy remains
unverified.** Historical MST-E results were not reused for model selection.
The deliberately pending approval template cannot authorize processing.

Abrupt-process CPU checkpoint/resume tests now pass on artificial fixtures in
both head and fine-tuning phases. New training checkpoints retain the best
parameters inside the atomic last-state file to recover an interrupted separate
best-file write. The existing v1/v2/v3 research artifacts remain untouched. These
tests establish software recovery for epoch-boundary interruptions, not human
accuracy, MPS bitwise determinism or power-loss durability. Local ML-7 status is
under `reports/independent_evaluation/ml7/`.
