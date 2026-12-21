# ML-6 academic pseudo-label comparison protocol

This phase predicts a teacher's continuous FairFace pseudo-labels. It does not
establish human-labelled skin-tone accuracy, identity independence or product
reliability. No experimental model is connected to the application.

## Immutable inputs and common partitions

Use ML-5's verified images and nine-feature CSV, with `crop_stable_v2`,
`skin-patches-v1`, normalization `none` and the existing feature order:
L, a, b, hue, chroma, ita, ba_ratio, a_std, b_std. Preserve raw `mst_r5` and
`r5_member_sd`. All regressors fit raw continuous targets, including flagged
values above ten. Bound inference outputs to [1,10]; derive reporting bins with
`clip(floor(score+0.5),1,10)`. Ordinal head targets necessarily use those bins.
Continuous MAE/RMSE compare bounded outputs against the untouched raw targets.

Reverify image bytes. The common cohort also requires reproducible MediaPipe
landmarks for the CNN face crop. Report exclusions instead of inventing inputs.
Use exact decoded-image matching plus conservative combined dHash <=4 and
pHash <=6 screening; union connected photographs before splitting. These
similarities are probable photograph matches, not verified duplicate identities.
Inspect all 84 earlier filename candidates, including failed feature rows; keep
accepted candidates and their whole connected groups in training only. Compare
accepted images with eligible historical FairFace crops using exact decoded
pixels or dHash <=6 AND pHash <=8. Group-level stratification by dominant score
bin targets 70/15/15 train/validation/test with seed 61042. Reserve rare strata
across three partitions only if at least three eligible photograph groups exist.
Do not infer person IDs. False-negative crop/encoding overlaps remain possible.
The held-out pseudo-label subset is not a fresh human evaluation cohort.

## Bounded development search

Each feature family has two settings and three weight modes, 24 candidates total:

| Family | Settings |
| --- | --- |
| XGBoost regression | 250 trees/depth 3; 500/depth 5; LR .04, hist, 4 CPU threads |
| CatBoost regression | 300 iterations/depth 4; 600/depth 6; LR .04, 4 CPU threads |
| Random Forest regression | 200 trees; depth 10/min leaf 5 or unlimited/min leaf 2 |
| Ordinal logistic | Nine exceedance heads, scaled features, C .1 or 1 |

Weights: all ones; disagreement `clip(1/(1+sd/trainMedianSD),.25,1)`; combined
disagreement times inverse-square-root bin frequency, bounded [.5,4] relative
to training mean. Normalize final weights to mean one. No row is removed and
no population class is fabricated. Log per-bin weights and compare unweighted
validation outcomes. Disagreement is a provisional signal, not confidence.
Choose the best candidate within each family by validation MAE, then macro F1,
then serialized size. All preprocessing/weight statistics come from training.

## MobileNetV3-Small

Use official torchvision ImageNet1K V1 weights, SHA-256 prefix 047dcff4, cached
locally. Reuse current MediaPipe FaceMesh. Mask only outside its spatial face
hull to neutral RGB (124,116,104), pad the face box 5%, square-pad, resize to
224x224 and apply ImageNet mean/std. Forehead/cheek skin regions remain within
the spatial hull. There is no fixed skin-colour cutoff or colour correction.
This is a face-hull CNN, not a claim of cheek-only skin segmentation. It retains
facial context and can learn spurious non-skin cues; report this limitation.
The same preprocessing function accepts future live input landmarks, but is not
integrated into the live application. Numerical-feature definitions do not change.

Replace the ImageNet classifier with 576->128->1, Hardswish and dropout .2.
Smoke-test 128 training images, then restore initial parameters. Cache frozen
backbone original/flipped embeddings without label fitting; train the head up
to eight epochs at LR .001. Fine-tune the last three feature blocks up to eight
epochs at LR .00003. SmoothL1 beta .5; AdamW decay .0001; clip gradient norm 5.
Patience three based on validation MAE, retain best validation checkpoint across
both stages; frozen BatchNorm statistics. Fine-tuning uses horizontal flips,
rotation +/-3 degrees, translation +/-4 pixels and scale .97..1.03. No colour
augmentation. Batch size defaults to 32. Checkpoint model/optimizer, random
states, phase/epoch, history and partition/preprocessing hashes for resume.
Prefer MPS when available; use CPU fallback. MPS is seeded but not guaranteed
bit-identical. Do not run MobileNetV3-Large unless Small results justify it.

## Selection, efficiency and sealed evaluation

Use development validation only for family selection, stopping and sensitivity
testing. Primary cross-family objective is validation MAE, with documented small
penalties: `.1*(1-macroF1) + .05*(1-offByOne) + .05*(1-minSupportedRecall)`
`+ .05*lightingPredictionShift + .005*min(medianCPUms/10,1)`.
This heuristic is predeclared before model results; it is not a validated fashion
suitability measure. Unsupported/low-support classes remain explicit limitations.
Freeze model choice before opening any held-out prediction outcomes. Compare
the five family winners on that same held-out subset without subsequent tuning.

Benchmark each family winner in a fresh worker on the same CPU, four numerical
threads, batch one, ten warmups and 160 timed calls over the same 32 validation
images. CNN timing includes tensor conversion and normalization; numerical
timing assumes extracted nine features. Separately time complete image decode,
quality/MediaPipe/feature preprocessing and prediction on those same images.
Report fresh-worker load time (OS caches not flushed), training duration,
serialized model size and absolute process RSS sampled every 20ms. RSS includes
libraries and is not isolated parameter memory or GPU memory. Compare CPU
inference even when CNN training uses MPS. CNN embedding preparation is reported
separately from head/fine-tuning epochs.

Validation sensitivity uses identical range-covered examples with brightness
*.85/*1.15, warm/cool channel factors .92/1/1.08, mild blur and 160px resolution.
Reapply existing quality gates without relaxing thresholds. Report acceptance,
rounded prediction consistency and continuous shifts separately from teacher
agreement. These synthetic perturbations are not independently labelled real
illumination accuracy. No MST-E/FACET image is used for fitting, selection or
fresh evaluation. No calibrated-confidence claim, ensemble or export is assumed.

## Local execution and storage

Run from the project root using the existing virtual environment:

```sh
venv/bin/python -m src.pseudolabel_experiment prepare
venv/bin/python -m src.pseudolabel_experiment features
venv/bin/python -m src.pseudolabel_experiment deep --batch-size 32
venv/bin/python -m src.pseudolabel_experiment evaluate
```

On this machine XGBoost's system OpenMP path is absent. Reuse the already
installed scikit-learn runtime without installing/upgrading anything:

```sh
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/venv/lib/python3.11/site-packages/sklearn/.dylibs"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR=/private/tmp/matchme-mpl
```

MediaPipe requires macOS OpenGL access and MPS requires GPU access. A restricted
sandbox can report them unavailable even when the local machine supports them.
Run the image-preparation, MPS-training and image-evaluation stages in an
authorized local environment with those capabilities. No network is required
after downloading the official pretrained checkpoint.

Download official weights from
https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth into
`models/pseudolabel_experiment/v3/cache/` before deep training. The source module
verifies the published hash prefix. Only public weights are downloaded; no local
image, annotation or feature is transmitted. Existing PyTorch/torchvision are
used without upgrading dependencies. Exact runtime versions go in local reports.
`requirements-deep-academic.txt` records the existing optional torch/torchvision
versions, and `requirements-academic.txt` records the existing psutil monitor.
All partitions, images/caches, checkpoints and reports remain Git-ignored under
`models/pseudolabel_experiment/v3/` and `reports/pseudolabel_training/v3/`.
Retain ML-5 FairFace CC BY 4.0 / pseudo-label CC BY-NC-SA 4.0 attribution and
review resulting-weight rights before any distribution. Academic local use only.
V1/v2 experiments and the frontend/backend remain unchanged. No commit/deployment.
