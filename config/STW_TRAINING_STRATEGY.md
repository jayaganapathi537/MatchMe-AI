> Historical ML-2A/2B readiness record. The revised ML-3 academic scope supersedes blanket local-export/production gates for the FairFace subset: published CC BY 4.0 terms plus official STW download and exact mapping were accepted for non-commercial research. See reports/stw_training/academic_fairface_v1/academic_experiment_report.md. Other unresolved sources remain excluded; segmented-mask restrictions still apply to segmented inputs.

# ML-2B full-face pilot and training readiness

**NO-GO for full-dataset feature extraction.** This phase performs local metadata/byte-hash auditing and prepares a permission-gated pilot. No models, real nine-feature tables, thresholds, frontend or live analysis behavior are changed. All individual-level reports remain under ignored `reports/stw_pilot/`; no commit or upload is authorized.

## Full-face verification and source evidence

The official [full_image_dataset.py](https://github.com/vitorpmh/STW/blob/main/data/dataset_creation/images/full_image_dataset.py) was reviewed again. Its reviewed file blob ID is `2a030a08eacddac07dc301deae766bc2fc37565d`. It concatenates new_tokens, the original image stem and `_face_N.jpg`, uses a detected face bounding box with reflection padding when needed, and resizes to 300×300 without skin segmentation. [refactor_annotations.py](https://github.com/vitorpmh/STW/blob/main/data/splits/refactor_annotations.py) adjusts CASIA camera tokens and CelebA paths. `stw_adapter.map_crops` applies the exact expressions without ambiguous basename fallback. `_face_1` is a detected-face index, not evidence that the detected person received the source annotation.

This code-level correspondence supports **14,278 full-face candidates**, distinct from 14,205 underscore-named segmented exports. All full-face headers are 300×300; no mapping ambiguity or unmatched record was found in the local inventory. The filename association is verified against source code, but archive revision, complete export logs, crop-to-person correctness and image content are not authenticated. No statement of verified nonsegmented content is inferred solely from a directory/name. See STW_PREPROCESSING.md for reviewed source file blob IDs and earlier interpretation corrections.

Sources (full-face counts): Brazilian Faces 2,782; LFW 5,985; Faces94 3,040; Faces95 1,440; FairFace 1,031. There are 1,878 source-scoped supplied individual keys. FairFace record keys do not establish distinct real people; cross-source identity linkage is unknown.

## Source permissions: academic terms versus local-export applicability

| Source | Official evidence reviewed | Academic use status | Local pilot status |
| --- | --- | --- | --- |
| STW derivatives/annotations | [STW README](https://github.com/vitorpmh/STW) directs users to each source licence and calls the release work in progress | No finalized blanket licence or authenticated archive/export provenance | Unresolved derivative/annotation provenance; no blanket approval |
| FairFace | [Official README](https://github.com/joojs/fairface) declares CC BY 4.0 | Declared terms permit academic use subject to attribution/conditions; do not conflate the code licence with images | Exact local derivative/release linkage, attribution and STW annotation/export applicability have not been confirmed; excluded from real pilot |
| LFW | [Provider](http://vis-www.cs.umass.edu/lfw/) inaccessible during this review | No authoritative applicable agreement confirmed | Excluded |
| Faces94/95 | [Provider](http://cswww.essex.ac.uk/mv/allfaces/) inaccessible | No authoritative applicable agreement confirmed | Excluded |
| Brazilian Faces/FEI | [Provider](https://fei.edu.br/~cet/facedatabase.html) inaccessible | Research restrictions reported in secondary material; exact agreement remains unresolved | Excluded |
| CelebA | [Provider agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) limits use to noncommercial research with copying/distribution and derived commercial-use restrictions | Conditional academic scope is documented, not unrestricted permission | No local candidates from this source |
| CASIA Africa/V5 | [STW instructions](https://github.com/vitorpmh/STW) require separate provider access | Applicable agreements not confirmed | No local candidates |

Public availability is not unrestricted permission. A source's declared licence does not itself authenticate a third-party crop archive or verify subject/annotation correspondence. No local export currently has confirmed applicable permission/provenance evidence, so **zero real pilot images were decoded or processed by the model pipeline**. PIL header reads and exact-byte hashes for the requested inventory/leakage audit are not MediaPipe or nine-feature evaluation. No additional copies of data were obtained.

## Reproducible, bounded pilot

```
venv/bin/python -m src.validate_full_face_dataset \
  --dataset-dir data/stw \
  --previous-dir reports/stw_readiness \
  --output-dir reports/stw_pilot
```

The output directory must not exist. Default permissions are empty (deny). After an applicable agreement and local-export evidence are genuinely reviewed, a local ignored permission JSON can be supplied with `--permissions data/stw/source_permissions.json`. For each approved source, require academic_training_evaluation_permitted=true, local_export_provenance_verified=true, and nonempty licence, evidence, local_export_evidence and reviewed_on strings. These are reviewer assertions to be supported by actual documents; setting flags is not a permission-verification algorithm. No approval file was fabricated or enabled in ML-2B.

Selection uses seed 42 and stable hashed ordering, source round-robin and supplied-person round-robin, capped at 30 per class. It selects only eligible full-face candidates from train/validation, keeping held-out test out of procedural feasibility decisions. Sample availability can prevent reaching 30 or adequate diversity. It never creates replacement splits. A selection change is recorded by the seed and local sample records.

The evaluator follows `batch_features.process_image(method='none')` in the same order, using existing check_quality, get_landmarks, normalize_image, extract_skin_pixels and compute_features. It does not relax resolution, blur, exposure, face size, number-of-faces or minimum-skin-pixel thresholds. It records readability, resolution suitability, quality gate, face result, extraction result, valid pixel count, nine-feature schema success and wall-clock time, not feature values or landmarks. `skin-patches-v1` and all nine feature definitions remain unchanged. Full-face export resize, reflection padding, compression, field of view and detection artifacts still differ from user selfies, so success alone would not establish domain equivalence.

Stages skipped after a rejection are null, not failures. Conditional stage rates use evaluated-stage denominators; whole-pilot acceptance uses selected records. Runtime/OpenGL failures are processing errors rather than fabricated face-rejection observations. No real rates are reported when zero samples are tested. Synthetic parity tests use generated numerical image arrays and mocked landmarks only; they are infrastructure checks, not skin-tone, real-face detection or class acceptance results. The existing real MediaPipe blank-fixture test can skip when OpenGL is unavailable.

## Duplicate review

The previous 51,154 cross-partition segmented-view pairs were matched to source photographs and grouped into 188 connected review components. The largest has 7,541 photographs: a warning that simple grayscale dHash chaining/mask similarities are not duplicate proof. Every pair remains an unconfirmed similarity; none had matching saved byte hashes, and no corroborated probable duplicate was identified. This is a metadata triage, not visual adjudication.

`duplicate_review_queue.csv` preserves each edge with its component and classification, prioritizing cross-split and large components. Resolve source-photograph clusters before approving either view. Do not infer duplicates from skin colour, transitively label entire components as duplicates, or automatically delete/quarantine thousands of files. Use source/export records and, only after permission, authorized side-by-side inspection and stronger crop/transform checks. Full-face exact-byte hashes show no cross-split overlap. Full-face near-duplicate pixel screening remains unperformed pending permission; segmented candidates only flag corresponding original-photo risks and cannot rule out new full-face similarities.

## Supplied split coverage and proposed correction

Use individual-independent holdout_train/holdout_val/test definitions provisionally. The full-face subset has 9,406 train, 2,174 validation and 2,698 test images. Missing full-face references in the supplied definitions are respectively 9,780 / 2,198 / 3,122. Counts refer to the locally available subset, not all STW research data. Full tables of image and supplied-person counts per MST/split are in partition_distribution.csv and readiness_report.md.

There is no detected cross-split source-original, source-scoped supplied-person or exact-byte overlap. Actual-person independence remains unverified, especially FairFace and across sources. All ten classes occur in train; validation lacks MST-9 and MST-10. Test MST-8/9/10 have only 3/1/1 supplied keys. Five people is only a provisional insufficiency screen, not an adequacy guarantee. The existing training requirement for all ten validation classes must not be bypassed.

Proposed correction, **not implemented**: first resolve licence/provenance, trustworthy person groups and confirmed duplicate clusters. Obtain approved independent examples for rare classes. Freeze test membership; within development data, audit the supplied individual-grouped CV folds for actual local coverage before choosing a validation protocol. If none supports meaningful class coverage, design a new development-only grouped split with explicit approval, assigning each person/original/confirmed-duplicate cluster wholly to one partition. Keep all crop variants grouped even though only full-face is a feature candidate. Do not move test subjects into validation to repair coverage, merge classes, synthesize darker appearances or rebalance samples. A new independent test set requires its own approved protocol if the present one is inadequate.

Future modeling remains class-weighted where supported with group-aware validation and macro F1 selection. Report balanced accuracy, per-class precision/recall/F1, MST MAE and off-by-one/off-by-two. Fit any calibration on grouped development data only and label uncalibrated probabilities correctly. No training in this phase.

## Approval criteria

Applicable local-export permissions and provenance; crop/subject verification; successful representative real pilot with class/source failure reporting and working MediaPipe runtime; resolved duplicate review; adequate independent class coverage; and an approved group-aware evaluation protocol are all outstanding. **Do not begin full-dataset feature extraction on the basis of metadata or synthetic success.** Stop at ML-2B and obtain explicit next-phase approval.
