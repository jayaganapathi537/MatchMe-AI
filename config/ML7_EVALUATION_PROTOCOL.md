# ML-7: prospective independent human-reference evaluation

Status: protocol/tool preparation only. No approved participant dataset or
institutional approval has been supplied. No new human-labelled accuracy result
exists. Obtain supervisor/institutional review before recruitment or photography.
This document is a proposed protocol for that review, not approval or legal advice.

## Purpose and locked comparison

Evaluate the existing MobileNetV3-Small ML-6 checkpoint against the ML-6
XGBoost regressor (`xgboost_1_unweighted`), using new consenting adults and human
MST references. No training, model selection, calibration, threshold adjustment
or preprocessing tuning on this cohort. Historical MST-E outcomes remain
historical; no MST-E, FACET, STW or FairFace image becomes a new participant image.

`python -m src.independent_evaluation freeze` copies the two selected models into
ignored `models/independent_evaluation/ml7/frozen/`. It records model hashes,
preprocessing/model-definition source hashes, this protocol/schema, package
versions, output clipping/rounding, original training-partition hash and a prior
content-hash index. Existing ML-6 selection hashes must match before copying.
An existing freeze is verified, never silently replaced. Every evaluation checks
these hashes/versions before inference. Changed assumptions require an explicit
protocol revision and a separate evaluation, not post-hoc edits to this cohort.

MobileNet inputs stay at 224x224 with the existing MediaPipe face-hull crop and
ImageNet mean/std. Use unchanged `crop_stable_v2` quality/landmark repeatability
checks. XGBoost uses the unchanged nine features in recorded order, no image
normalization. Predictions are clipped to [1,10] and rounded half-up for class
metrics. No new confidence threshold, colour filter or illumination correction.

## Review, consent and minimum necessary information

Have the applicable institutional research/ethics authority approve the scope,
or formally document exemption where that authority determines it applies.
The software accepts documented `approved` or `formally_exempt` status. It does
not decide exemption or independently verify that an approval is authentic.
The approval reference, scope, consent version and study ID must be recorded
locally. The default approval template is pending and cannot authorize processing.
Institutional approval must cover the intended photographs, annotations, access,
retention, withdrawal, dissemination and any local requirements before collection.

Recruit only consenting adults. Confirm adulthood without retaining birth dates
or identity documents in the evaluation data. Explain that face photographs are
identifiable even with pseudonyms; do not promise anonymity. Explain the academic
purpose, experimental limitations, foreseeable privacy risks, voluntary refusal
without penalty, approved withdrawal deadline/contact, storage/retention and lack
of public deployment. Use an institution-reviewed information sheet and consent
form; do not treat an application checkbox as a complete research-consent process.
Do not seek medical diagnoses or make consequential decisions from predictions.

Generate unrelated random pseudonyms, for example `P-` plus UUID4 hex. Use `I-`
for photographs, `R-` for raters and `C-` for device/session buckets. A device
bucket is not a serial number. Keep any necessary consent/contact linkage in a
separately secured investigator-controlled store, outside the image manifest,
Git and aggregate reports. Pseudonym patterns cannot guarantee absence of PII;
review manifests before use. Do not collect names, contact details, exact age,
race, ethnicity, gender, addresses, GPS, EXIF, image hashes for identification,
biometric embeddings or free-text personal histories as evaluation fields.

The script accepts only an allowlisted schema; unexpected fields are rejected.
No consent/age/independence confirmation means the whole manifest is rejected
before opening any photographs. Withdrawn participants must be removed from
active manifests before processing. Follow the institution's retention/deletion
plan, including derived participant/image results and linkage records. Do not
automatically delete originals through this tool.

Store approved images under an investigator-controlled local directory, preferably
ignored `data/independent_evaluation/`. Restrict access using institution-approved
device/storage controls. Exclude from cloud synchronization unless separately
approved. No image processing/upload to external services, public API, Git commit,
or automatic publication. Photos and individual results remain potentially
identifying and local. Agree a concrete retention/withdrawal schedule before use.

## Recruitment and capture

Use a prospective cohort whose participants/captures have not been examined in
earlier training or evaluations. Investigator attestation and recruitment records
establish that claim; hashes alone cannot establish person independence. Do not
search for identities using faces. The script rejects known historical exact-byte
matches and exact within-cohort copies, and blocks unresolved cross-participant
probable photograph matches. Changed crops/encodings can evade screening. Review
within-participant similarity flags locally; similar skin/face appearance alone
does not prove duplicated photography. No files are automatically deleted.

Aim for coverage across all ten human-rated MST values, especially extremes.
Recruit respectfully without inferring race or imposing invented skin labels.
A practical planning target is 20 adults per MST value (200 total), three to five
photos each; this is a feasibility target, not a statistical power guarantee.
The supervisor/statistician should justify final sample size and precision goals
before recruitment. Do not create artificial darker skin or duplicate people to
meet targets. If some classes remain scarce, report that limitation and the
number of distinct participants rather than implying ten-class reliability.

For each participant, obtain a neutral, evenly lit forward-facing reference and
real captures under bright-neutral, dim-neutral, warm and cool conditions where
practical. Avoid beauty/colour filters and makeup that obscures the sampled
regions; document exclusions at study level without unnecessary personal details.
Use a consistent camera bucket within lighting pairs; rotate capture order where
practical. Additional devices are allowed with separate opaque buckets. Do not
infer lighting from model output or substitute synthetic relighting for real
capture. Retain failed captures so rejection rates are not hidden by cherry-picking.
Allow missing conditions; report actual paired-participant denominators.

## Independent human annotation

Have at least two trained raters independently review neutral reference material
using the official Monk Skin Tone scale (https://skintone.google/), a consistent
display/viewing setup and a written annotation guide. Hide model/teacher outputs,
other ratings and participant preferences during initial ratings. Reference
photos can be the neutral images among the evaluation captures; never fit models
to those images. Preserve individual integer ratings and pseudonymous rater IDs.

Primary target is a participant's neutral-reference MST, held fixed across their
lighting captures. This tests stable-reference prediction under illumination;
it is not a per-image perceived-colour label or scientifically verified ground
truth. Report rating spread and adjudication counts. Two raters must agree;
otherwise a distinct human adjudicator must supply a label. For three or more
raters use an integer median only if spread is <=2; ties/noninteger medians or
larger disagreement require explicit adjudication. The tool never fabricates an
adjudicated value or silently rounds ambiguous human ratings.

## Prespecified analysis and uncertainty

For each frozen model report attempted/accepted/rejected images, reasons, per-class
and per-lighting rejection, exact rounded accuracy, macro F1 including all ten
classes, balanced accuracy over supported reference classes, ordinal MAE of
rounded MST predictions, continuous MAE and off-by-one accuracy. Undefined
accepted-only metrics are null, not zeros when no image is accepted. Also report
correct predictions per attempted image (rejections are not successful outputs).
Show common-accepted comparisons alongside each model's own coverage.

Save participant-specific counts and metrics locally. Report participant-weighted
means so adults with more photos do not dominate. Accepted-only participant means
state how many participants have a defined metric; end-to-end success/rejection
means include participants whose every image was rejected. Report class support
in both images and distinct participants. Small/absent classes remain explicit.

Lighting consistency compares each participant's mean predictions under each
condition with their mean neutral prediction on the same camera bucket. Report
absolute shifts and rounded consistency, then average within participant across
buckets. Show paired denominators and separate actual reference-label accuracy
from consistency: a consistently wrong model is not accurate. Missing/rejected
neutral images do not create artificial pairs. Lighting/device confounds and
repeat-capture correlations limit interpretation.

For >=20 participants, use 2,000 seeded participant-cluster bootstrap draws for
exploratory 95% percentile intervals. Resample whole participants with all their
photos; use identical draws for both models and paired common-accepted metric
differences. Never bootstrap images as independent observations. This follows
the resampling principle described in the SciPy bootstrap documentation
(https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html),
with participant blocks as the sampling units. Percentile intervals are a
practical exploratory choice, not guaranteed coverage. Below 20 participants
suppress intervals; flag classes with <20 participants, degenerate intervals and
the number of valid draws. The threshold is a reporting rule, not proof of power.
Accepted-only and common-accepted comparison intervals also require >=20
participants with accepted outputs in the relevant analysis, even if the whole
cohort is larger. End-to-end success/rejection intervals retain all participants.
Do not turn these intervals into calibrated per-photo confidence. No claims of
population representativeness without an appropriate recruitment design.

## Files and execution

`config/ml7_cohort.schema.json` specifies the strict manifest; no fabricated
participant dataset is supplied. `config/ml7_approval.example.json` is deliberately
pending. Each participant supplies adult/consent/new-capture confirmations,
neutral reference ratings and an array of image ID, relative path, lighting and
opaque camera bucket. Images must remain within the explicit approved image root;
absolute/traversal paths and escaping symlinks are rejected.

From the project root, using the existing venv and local OpenGL capability:

```sh
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/venv/lib/python3.11/site-packages/sklearn/.dylibs"
export MPLCONFIGDIR=/private/tmp/matchme-mpl
venv/bin/python -m src.independent_evaluation freeze
# Only after actual approval/consent and a real annotated cohort exist:
venv/bin/python -m src.independent_evaluation evaluate \
  --approval data/independent_evaluation/approval.json \
  --manifest data/independent_evaluation/cohort.json \
  --image-root data/independent_evaluation/images \
  --output reports/independent_evaluation/ml7/cohort_001
```

Use a new output directory for each authorized run; do not overwrite failed or
completed runs. Aggregate and per-participant/image JSON files stay local and
Git-ignored. Per-image outputs contain opaque IDs, references, predictions and
rejection reasons; they omit original filenames, raw photos, landmarks, feature
vectors and EXIF. `run.json` records hashes/provenance, status and prespecified
bootstrap size. Review institutional disclosure rules before sharing any aggregate.
The code cannot authenticate consent or prove supplied labels are human-authored.

The synthetic crash test is independent of recruitment:

```sh
venv/bin/python -m src.checkpoint_reliability \
  --output reports/independent_evaluation/ml7/checkpoint_resume.json
```

It forcibly exits separate processes after head/fine epoch checkpoints on random
RGB/numerical fixtures, then compares resumed actual training loops against an
uninterrupted run. No real experiment is retrained. It checks optimizer/RNG/current
and best state plus histories. This covers epoch-boundary CPU recovery, not
mid-batch continuation, power-loss filesystem durability or MPS bitwise equality.
