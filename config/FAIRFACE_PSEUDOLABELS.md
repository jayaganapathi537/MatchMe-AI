# ML-5 FairFace pseudo-label acquisition (academic research only)

The scope is the `fairface` configuration of [LITVA2006/monk-skin-tone-pseudolabels](https://huggingface.co/datasets/LITVA2006/monk-skin-tone-pseudolabels). No FFHQ data is acquired. The original annotation Parquet is preserved under ignored `data/fairface_pseudolabels/metadata/`.

## Pinned inputs

- Label repository revision: `7df39b2cbd16a3f2dbc4c5a0166207e3a9d3c6da`.
- Original label Parquet SHA-256: `889f98201f4eb5f9db28e982224eea3c8a8208217bd2045c7719af5ebaf20105`.
- Source images: `HuggingFaceM4/FairFace`, configuration `1.25`, actual Parquet split `train`.
- Source revision: `54d573cdb8b5af490ba8da9da2799628f6e5c496`.
- Source shards are checked against the pinned repository's LFS size/hash, then each extracted `image.bytes` is independently checked against its label record's `image_sha256`.

The table has 90,134 records, including 10,117 references to a **validation** Parquet file despite every source_split field saying train. This inconsistency is recorded, not silently repaired. Only actual training-shard references are eligible: 80,017 rows, reduced to 79,892 unique image hashes after deduplication. No validation shard is downloaded. The original table remains intact for reproducibility.

## Terms and attribution

The [pseudo-label card](https://huggingface.co/datasets/LITVA2006/monk-skin-tone-pseudolabels/blob/7df39b2cbd16a3f2dbc4c5a0166207e3a9d3c6da/README.md) specifies **CC BY-NC-SA 4.0**, with research/knowledge distillation in scope. [FairFace's original provider](https://github.com/joojs/fairface) declares **CC BY 4.0** for images. These are distinct layers; one does not replace the other.

Retain attribution, licence links and change notices. The [CC BY-NC-SA summary](https://creativecommons.org/licenses/by-nc-sa/4.0/) requires non-commercial use and share-alike terms for distributed adaptations. Do not redistribute adapted labels or commercially deploy a research model without reviewing applicable rights and scope; whether particular model weights constitute adapted material needs separate consideration. No rights to ethnicity/race inference, identification or decisions about individuals are asserted. Project source code is not automatically relicensed merely because it processes the dataset.

Attribution:

- LITVA-HUB (2026), *Monk Skin Tone pseudo-labels for FairFace and FFHQ from a CLIP-L ensemble teacher*.
- Kimmo Kärkkäinen and Jungseock Joo (2021), *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation*, WACV.

Changes/preparation performed: training-reference filtering, exact-hash deduplication, stratified selection, derived-bin calculation, image-integrity verification and existing nine-feature extraction. Continuous teacher scores are not edited. No source images, annotations, identities or features are uploaded or committed.

## Label handling and representative selection

`mst_r5` is a model-generated continuous score, **not a human MST annotation**. Original Float32 values are retained as their exact floating-point values in the original Parquet and exported records. Four scores exceed 10; none are below 1. They remain present and flagged as score_outside_nominal_range. No target clipping or recalibration is performed.

Derived sampling bins use `clip(floor(mst_r5 + 0.5), 1, 10)`. This is half-up rounding, not bankers rounding, and clipping applies only to bin assignment. The raw continuous target remains unchanged, including values above 10. Per-record flags and aggregate reports distinguish these cases.

Select up to 10,000 **unique image hashes**, seed 42, round-robin over available score bins. Within each bin, round-robin over low/middle/high relative disagreement terciles. The same selection prefix supplies the 1,000-image pilot. No single disagreement threshold removes difficult/darker bins. Teacher spread is only a provisional quality signal, never calibrated confidence. This is coverage-oriented sampling, not an unbiased population sample. No records are duplicated to reach quotas. Nominal bins 1 and 10 have only 6 and 25 unique training images available; all are selected.

## Image retrieval and preprocessing

The four training shards (approximately 1.87 GB) are cached once, with resumable partial downloads and pinned-file integrity verification. The executed bootstrap/download scripts and receipts are preserved locally in reports/pseudolabel_acquisition/. No Hugging Face account/token is required for these public inputs.

`src/fairface_pseudolabels.py` handles validation, deterministic selection, streamed source-row retrieval, per-image verification, resumable extraction and exports. It reads only `columns=['image']` from source Parquets, using sequential 128-row batches. A shard is scanned at most once per acquisition phase, not once per selected image. The initial pilot and expansion require two source passes. Protected demographic columns may exist in the raw cached source shards, but they are never read as values or exported as predictors/targets.

Raw image bytes are saved without re-encoding. Any hash mismatch, missing bytes or invalid source row is rejected. Image/feature append checkpoints flush incrementally; source/image hashes and annotation identity are checked before resume. An interrupted incomplete final checkpoint fragment is preserved separately before recovery; corruption in a completed record causes an explicit error.

Feature extraction calls ML-4 `development_features(..., requested_policy='crop_stable_v2')`, normalization `none`, with the same nine feature definitions. MediaPipe resources are reused. The 1,000-image pilot must have no image verification failures and at least 500 feature successes before automatic expansion; this is a practical feasibility gate, not a confidence/reliability standard. No threshold was relaxed in ML-5. Only `mst_r5` is the future regression target; only the nine numerical colour features are feature-model predictors. SD is provenance/stratification or a future explicitly evaluated weighting signal, not a protected-attribute or identity proxy input.

## Resume and outputs

```
venv/bin/python -m src.fairface_pseudolabels \
  --root data/fairface_pseudolabels \
  --reports reports/pseudolabel_acquisition \
  --maximum 10000
```

This command validates and resumes the already downloaded pinned metadata/cache; first-acquisition download scripts are archived locally with the report. It does not train models. Install `requirements-academic.txt` in the existing virtual environment first; PyArrow 19.0.1 preserves compatibility with NumPy 1.26. MediaPipe needs normal local macOS OpenGL access; the restricted agent sandbox cannot provide it.

Folders: metadata/ (original cards and annotations), images/ (verified source bytes), manifests/ (selection, integrity, extraction, features, prior-overlap flags), cache/ (pinned raw shards). All are Git-ignored, as are all reports. Rejected feature-extraction images remain locally with their failure reasons. Do not mistake a hash-verified image for a successful feature row.

## Leakage, independence and limitations

The prepared source overlaps the upstream FairFace collection used in prior STW experiments. Exact image hashes are compared with prior cropped exports; different cropping/encoding can evade byte matches. Numeric source-filename links are explicitly **potential** original-image links, not person identifications. Current checks found 84 candidate filename links, zero exact-byte matches, and zero detected prior-holdout links; the latter is not proof of independence. No facial recognition, embeddings or individual identification is performed. No genuine person IDs or identity-independent splits are invented. No new split or model is created here.

The curator reports teacher bias, including light-end compression and errors on dark/dim images; these claims are not independently validated here. Hashes prove correct image lookup, not true skin tone, calibrated confidence or agreement between the teacher's selected face and our sampled region. Our existing multiple-face rejection is retained even though the teacher selected the largest face. This is the main extraction failure mode.

These labels measure teacher predictions. Next-phase model agreement is not real human-labelled MST accuracy. Avoid using prior STW, MST-E or FACET benchmark outcomes for hyperparameter selection; teacher benchmark exposure is another evaluation limitation. No MST-E/FACET images enter preparation/training. A future credible evaluation needs appropriately licensed, independently labelled and appropriately grouped data outside the training/selection process. Do not claim reliable ten-class performance from the rare pseudo-label tails.
