# Personalized Clothing Colour Recommendation Using Skin Tone Detection and Undertone Analysis

**Application:** Match Me! · **Academic path:** Research<br>
**Author:** Jayaganapathi S · Computer Science and Engineering<br>
**Institution:** Saveetha Engineering College<br>
**Publication status:** Manuscript in preparation

This is a **non-commercial undergraduate academic prototype**. The selected
MobileNetV3-Small achieved **90.94% off-by-one agreement with teacher-generated
pseudo-labels**, not independently verified human-labelled accuracy. Independent
human evaluation remains pending. Manual selection remains the initial application
mode; optional experimental AI requires local configuration, opt-in and correction.

Research: [methodology](#machine-learning-methodology), [datasets](#dataset-description),
[results](#experimental-results), [reproducibility](docs/RESEARCH_METHODOLOGY.md),
[publication](#research-publication). Software: [installation](#installation-and-configuration),
[run](#running-the-application), [output](#output), [tests](#testing-and-validation).

## Title of the Project

The academic title is the heading above. **Match Me!** is the application name;
**Skin AI** remains the underlying technical project. The product name is
provisional, pending trademark and domain clearance. This submission follows the
research path; no patent submission is required for the selected path.

## About

Match Me! connects an explicitly confirmed skin-tone/undertone profile to colour
palettes, perceptual matching against a local fictional fashion catalogue and
explainable outfit combinations. Its seven-page React interface is backed by a
local FastAPI computer-vision pipeline. The academic study compares numerical
colour features with lightweight transfer learning, while keeping model reliability
claims separate from working application features.

The README organization follows the supplied
[college reference repository](https://github.com/gowriganeshns/Miniproject).
Its example claims, code, figures and unrelated citations are not reused.

## Problem Statement

A user may find it difficult to connect colour preferences and approximate skin-tone
references with coordinated garments. Automatic estimation is also affected by
illumination, camera processing, source-domain variation and limited labelled data.
The project investigates a reproducible local estimation pipeline and a correctable
styling workflow without treating generated labels or aesthetic heuristics as
verified personal measurements.

## Abstract

This project implements a local computer-vision-assisted clothing colour
recommendation system and evaluates lightweight skin-tone estimation approaches.
OpenCV and MediaPipe support quality assessment, spatial skin sampling and a shared
nine-feature representation. Historical academic experiments used 10,000 verified
FairFace images with teacher pseudo-labels; 8,463 accepted feature records were
partitioned into 5,944 training, 1,261 validation and 1,258 testing examples after
photograph-level duplicate screening. XGBoost, CatBoost, Random Forest, an ordinal
model and MobileNetV3-Small were compared. The frozen MobileNet regressor obtained
MAE 0.644 and 90.94% off-by-one teacher agreement on that holdout. Reliable person
independence and independent human-labelled accuracy were not established. The
application therefore defaults to manual selection, requires review/correction of
optional AI proposals, and uses explicit rule-based palette and fictional outfit
logic rather than claiming validated aesthetic suitability.

## Objectives

- Preserve a reproducible preprocessing/feature contract and prevent avoidable split leakage.
- Compare numerical regression, ordinal learning and a lightweight image model using development validation.
- Report teacher agreement, per-class limitations, model size and inference cost honestly.
- Connect a user-confirmed profile to explainable palette, garment and outfit recommendations.
- Keep photographs, model artifacts and feedback local and consent-controlled.
- Prepare independent human-reference evaluation without claiming that it has occurred.

## Features

- Home, Colour Analysis, My Palette, Discover Clothing, Outfit Studio, My Profile and About routes.
- JPEG/PNG/WEBP upload and explicit camera capture with Capture, Retake, Cancel and track cleanup.
- Four stages: capture, analysis-mode selection, profile confirmation/correction and palette reveal.
- Manual MST-1–MST-10 selection by default; optional genuine frozen MobileNetV3 assistance.
- Experimental undertone suggestion with warm/cool/neutral/Not sure correction.
- Opt-in skin-region visualization using the actual analysis image and landmarks.
- Recommended/alternative colours, HEX copying and photograph-free 1080×1350 PNG export.
- Thirty fictional garments, perceptual colour matching, filters and demonstration INR prices.
- Bounded, budget-aware outfit combinations with garment-specific explanations.
- Optional consented local feedback, duplicate prevention and aggregate analysis tools.

There are no real merchant links, live stock claims, accounts or authentication.
Profile state is kept in browser memory and clears on refresh.

## Requirements

| Area | Requirement |
| --- | --- |
| Tested environment | macOS on Apple M1, Python 3.11, Node.js/npm |
| Frontend runtime | Vite-compatible Node 20.19+ in 20.x, or Node 22.12+ |
| Application packages | Existing `requirements.txt` and npm lockfile |
| Full research tests | Additional `requirements-academic.txt` and `requirements-deep-academic.txt` |
| Computer vision | Compatible MediaPipe/OpenCV wheels and local graphics context |
| Camera | Supported browser, localhost/HTTPS and explicit permission |
| Optional AI | Authorized genuine frozen local checkpoint and PyTorch/torchvision |
| Manual mode | No trained checkpoint or dataset download required |

Linux/other hardware have not been validated to the same extent. Native Windows
feedback is not supported by the current POSIX `fcntl` locking implementation.
No new hardware/resource requirement is invented for the academic submission.

## Technology Stack

| Layer | Implemented technologies |
| --- | --- |
| Interface | React 19, React Router, Vite 8, JavaScript, CSS, Canvas and MediaDevices APIs |
| Design assets | Bundled Playfair Display/Manrope, Lucide icons, original garment SVGs, credited Pexels imagery |
| API | Python 3.11, FastAPI, Uvicorn, Pydantic, python-multipart |
| Vision / features | OpenCV, MediaPipe, NumPy, Pillow |
| Numerical research | pandas, scikit-learn, XGBoost, CatBoost, joblib |
| Image-model research | PyTorch, torchvision, MobileNetV3-Small |
| Research utilities | PyArrow, Matplotlib, psutil, isolated synthetic tests |

Versions are recorded in the existing dependency manifests/lockfile. No application
dependency was upgraded for this submission. Data, models and generated reports
are not distributed with the source.

## System Architecture

![System architecture](docs/diagrams/system-architecture.svg)

React communicates with the local FastAPI service. Manual/experimental workers
reuse the current quality and spatial feature pipeline; optional frozen-model
inference produces a proposal, not an automatically accepted profile. Confirmation
calls ColourEngine, then actual palette values drive products/outfits. Canvas
creates the PNG in the browser. Feedback has its own consented local JSONL store.

[Editable diagram sources and rendering instructions](docs/diagrams/README.md).
No database schema, account service, cloud image processing or shopping API is implied.

## Project Workflow

![Application workflow](docs/diagrams/application-workflow.svg)

1. Upload an authorized image or explicitly activate the camera.
2. Choose manual MST selection, or opt into available experimental AI.
3. Run image/face/quality checks and inspect the proposed profile; optionally view sampling regions.
4. Confirm or correct MST and undertone; the signed confirmation generates the palette.
5. Copy/export colours, explore fictional garments and request coordinated outfits.
6. Optionally give consented feedback; clear or refresh the temporary session when finished.

![Use cases](docs/diagrams/use-cases.svg)

![Application data flow](docs/diagrams/data-flow.svg)

The separate researcher use cases describe existing offline tools, not experiments
run by an application visitor or newly executed for this submission.

## Machine Learning Methodology

The research target is a teacher-generated continuous MST-like score, not a verified
human annotation. Numerical models consume the fixed nine-feature contract;
MobileNet receives a spatial face-hull image. Feature-family candidates include
XGBoost/CatBoost/Random Forest regression and nine ordinal logistic exceedance heads.
The CNN uses ImageNet initialization, a 576→128→1 regression head, head training
and limited later-block fine-tuning. Colour-changing augmentation was excluded.

![Historical ML training pipeline](docs/diagrams/ml-training-pipeline.svg)

Preparation used seed **61042**, conservative photograph-duplicate groups and
training-only placement of 67 accepted historical-overlap candidates. Model-specific
weighting/scaling statistics were fitted from training data. Each numerical family
had two settings and three weight modes. Family winners were selected on validation
MAE, then macro F1 and size. Cross-family selection used the predeclared validation
MAE-based objective with small documented metric/robustness/latency penalties.
**Test data were not used for selection or tuning.**

MobileNet was frozen before held-out comparison. Teacher-labelled testing has
already been examined and must remain historical evidence, not a fresh selection
set. Genuine identity independence is not established. The full
[research methodology](docs/RESEARCH_METHODOLOGY.md) describes preprocessing,
partitions, weighting, benchmark scope, reproducibility and remaining validity risks.
The [ML-6 protocol](config/PSEUDOLABEL_ML6.md) retains the historical search settings.

## Dataset Description

| Resource | Role and limits |
| --- | --- |
| STW | Earlier mapping/eligibility studies and historical academic baselines; segmented crops were not silently mixed with full-face inputs |
| FairFace source images | Pinned `HuggingFaceM4/FairFace`, configuration 1.25, actual train shards |
| LITVA-HUB pseudo-labels | FairFace configuration only; continuous `mst_r5` target and provisional `r5_member_sd` disagreement |
| Independent participants | Protocol/tools prepared; no approved human-labelled cohort supplied |

The metadata had 90,134 rows. Actual validation-shard references were excluded
rather than silently treated as train. ML-5 acquired 10,000 unique verified images;
8,463 passed feature extraction (**84.63% acceptance**). The shared ML-6 partitions
were **5,944 train / 1,261 validation / 1,258 test**.

FairFace's published image terms are CC BY 4.0; the pseudo-label card specifies
CC BY-NC-SA 4.0. These are distinct rights layers. This repository distributes
neither raw images/annotations nor research weights. See
[dataset provenance](config/FAIRFACE_PSEUDOLABELS.md) and
[third-party acknowledgements](THIRD_PARTY_NOTICES.md).

Original source revision: `54d573cdb8b5af490ba8da9da2799628f6e5c496`.
Pseudo-label revision: `7df39b2cbd16a3f2dbc4c5a0166207e3a9d3c6da`.
Only aggregate experimental values are published in
[experimental-results.json](docs/research/experimental-results.json).

## Image Preprocessing

OpenCV decodes and assesses image size, blur, exposure and colour cast. MediaPipe
requires one usable face. Spatial forehead/cheek regions provide pixels for
**L, a, b, hue, chroma, ita, ba_ratio, a_std, b_std**, using the unchanged
`compute_features()` definitions. The ML-4 crop-aware policy uses a repeatability
screen rather than blindly lowering quality thresholds. It does not fabricate
skin samples by fixed skin-colour thresholds.

The MobileNet path uses the same source image/landmarks, a padded square face hull,
224×224 RGB input, neutral outside fill and the original ImageNet normalization.
It preserves facial context and can therefore learn confounding cues. Training
and opt-in AI inference share this frozen preprocessing; submission preparation does
not extract new research features or alter model parameters. Manual mode retains
the original strict quality path and the same numerical feature definitions.

## Skin Tone Detection

Manual mode uses the user's MST reference and still applies image quality checks.
Opted-in experimental mode validates and loads the genuine frozen MobileNetV3-Small
checkpoint from the existing local ML-7 directory. Its continuous score is bounded
to 1–10 and rounded half-up for the proposed MST level. Raw regression output is
not a probability; no calibrated confidence percentage is displayed.

![ML inference pipeline](docs/diagrams/ml-inference-pipeline.svg)

Every proposal requires confirmation or correction through `/api/profile/confirm`.
Changed values are labelled user-corrected; unchanged fields retain their source.
Manual selections/corrections are not counted as successful model predictions.
Missing or invalid weights leave manual mode available. See
[genuine integration and artifact verification](docs/ML_INTEGRATION.md).

![Opt-in analysis sequence](docs/diagrams/sequence-diagram.svg)

## Undertone Analysis

Undertone is an experimental CIELAB-derived styling heuristic, not an independently
validated classifier. Existing hue/chroma rules suggest warm, cool, neutral or
unknown; low-chroma/unsuitable samples remain uncertain. Illumination, makeup and
camera processing can change the result. The user can override it, and Not sure
uses the neutral palette family. These choices do not establish an identity attribute.

## Personalized Colour Recommendation

`ColourEngine` reads `config/colour_rules.json`, combines confirmed MST depth groups
with undertone palette rules and returns recommended/alternative colours with names
and HEX values. Six recommended shades and alternatives are displayed. This stage
is deterministic rule-based styling, not an ML colour-suitability prediction.
The 1080×1350 exported card includes profile provenance and colours, never the photo.

## Clothing Recommendation

The 30-product fictional catalogue contains tops, bottoms, dresses, outerwear and
accessories, sample INR prices, sizes and style tags. Matching converts sRGB to
floating-point CIELAB/D65, computes CIE76 distance and assigns each deduplicated
product its closest requested palette colour. Filters cover category, price, size,
gender preference and style. Current labels are exact below 5, close below 10 and
approximate up to 15. Thresholds are provisional design choices, not validated
fashion suitability or live availability.

## Outfit Recommendation

A bounded deterministic search assembles top+bottom or dress outfits, with optional
outerwear/accessories and footwear only if present. It enforces existing sizes,
occasion/style/gender preferences, no repeated product and total budget. Ranking
combines palette match, neutral coordination and provisional harmony/tag weights.
Up to three distinct suggestions have actual sample totals and short explanations.
Impossible requests return an empty result. No missing garment or merchant is invented.
See [outfit rules](config/OUTFIT_RULES.md).

## Experimental Results

These historical ML-6 outcomes measure **teacher pseudo-label agreement only** on
1,258 held-out images. They are not independently verified human-labelled accuracy.
The local aggregate reports were checked before preparing this table. No new model
was trained or selected for the submission.

| Model | MAE | RMSE | Rounded agreement | Off-by-one agreement | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost regressor | 1.269 | 1.603 | 21.70% | 64.39% | 0.166 | 0.176 |
| CatBoost regressor | 1.262 | 1.582 | 21.46% | 63.67% | 0.162 | 0.174 |
| Random Forest regressor | 1.282 | 1.600 | 20.03% | 63.91% | 0.141 | 0.163 |
| Ordinal logistic model | 1.319 | 1.635 | 19.40% | 62.80% | 0.149 | 0.157 |
| **MobileNetV3-Small** | **0.644** | **0.845** | **42.53%** | **90.94%** | **0.357** | **0.391** |

| Model | File size (decimal MB) | Median CPU inference | P95 CPU inference | Median full image analysis |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 1.20 | 0.449 ms | 0.548 ms | 17.71 ms |
| CatBoost | 0.68 | 0.488 ms | 0.580 ms | 14.52 ms |
| Random Forest | 8.29 | 26.168 ms | 27.288 ms | 41.40 ms |
| Ordinal | 0.0094 | 2.417 ms | 2.519 ms | 16.71 ms |
| MobileNetV3-Small | 4.13 | 63.484 ms | 65.628 ms | 84.63 ms |

Same Apple M1 CPU, batch one and four-thread budget; 160 timed predictions over
32 common validation images after warmup. Feature-model inference assumes features
already exist; full-image timing includes preprocessing. CNN timing includes tensor
conversion/normalization. Timings are workload-specific. Selected-model validation
MAE was 0.636; selection was frozen before the test results above.

**Important support limitation:** validation/test each contain only one teacher-bin-1
and two teacher-bin-10 examples. These counts do not support dependable ten-class
reliability claims. Photograph grouping is not verified person grouping. See
[aggregate values](docs/research/experimental-results.json) and
[evaluation limitations](docs/RESEARCH_METHODOLOGY.md).

Older v1/v2 FairFace/STW and external MST-E observations are different historical
cohorts/targets, not directly comparable model rankings. They are not reused for
fresh selection. ML-7 prepared frozen-model human-reference evaluation tools but
**no approved independent human-labelled evaluation has been completed**.

## Results and Impact

The implemented contribution is a reproducible comparison of lightweight research
approaches plus a working, correctable local styling workflow. MobileNet improved
agreement with this teacher relative to the compared numerical representations,
while CatBoost/XGBoost were much faster. This does not demonstrate population-level
fairness, human accuracy, validated fashion suitability or measured user benefit.
The prototype supports academic demonstration and motivates independent evaluation.

## Project Directory Structure

```text
README.md                           Academic overview and research results
LICENSE                             Original-source academic licence
THIRD_PARTY_NOTICES.md               Independent data/software/asset rights
frontend/                           Existing React/Vite application
  src/pages/                        Seven routes and four-stage analysis
  src/components/                   Shared controls and original garment visuals
  src/services/                     Existing API client
  src/state/                        In-memory confirmed profile/preferences
src/                                FastAPI, vision, styling and offline ML tools
config/                             Rules, research protocols and pending approval example
data/sample_catalogue.json          Fictional catalogue only
docs/
  diagrams/                         Seven editable DOT diagrams and SVG exports
  screenshots/                      Reviewed synthetic/illustrative application captures
  research/experimental-results.json  Allowlisted aggregate metrics only
  RESEARCH_METHODOLOGY.md            Reproducibility and evaluation limitations
  INSTALLATION.md / API.md           Local setup and endpoint reference
  ML_INTEGRATION.md                  Frozen model/confirmation implementation
tests/                              Synthetic regressions and isolated browser tools
requirements*.txt                   Base and optional research dependencies
```

All other datasets, photographs, extracted features, models, research reports,
feedback, restoration backups, environments and generated builds remain excluded.

## Installation and Configuration

```sh
git clone https://github.com/jayaganapathi537/MatchMe-AI.git
cd MatchMe-AI
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix frontend ci
```

The base installation supports manual mode without weights. Use the unchanged
manifest pins; do not silently upgrade packages to reproduce a result. Full research
regressions need the optional libraries:

```sh
python -m pip install -r requirements-academic.txt
python -m pip install -r requirements-deep-academic.txt
```

See [installation/platform notes](docs/INSTALLATION.md), the existing configuration
examples under `config/` and [ML readiness](ML_READINESS.md). No API credential,
private photo or research dataset is required to start manual mode.

## Running the Application

Backend, terminal one:

```sh
venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Frontend, terminal two:

```sh
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

Open [the local app](http://127.0.0.1:5173) and
[interactive API documentation](http://127.0.0.1:8000/docs).
The checked-in [API reference](docs/API.md) documents requests, errors and privacy.
To enable the existing authorized frozen checkpoint, restart the backend explicitly:

```sh
MATCHME_EXPERIMENTAL_AI=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

This is optional local experimental inference, not public deployment. The user
still starts in manual mode and must choose AI assistance. No weight download or
model training occurs during ordinary startup. Follow
[artifact/setup requirements](docs/ML_INTEGRATION.md), rather than substituting weights.

## Output

The following are actual **1600×1000 browser captures** of the existing application.
They are software demonstrations, not research evaluation images. The upload is
deterministic artificial pixels with injected synthetic face landmarks; the genuine
frozen model processes that fixture without a fabricated response. MST-6/warm is
then deliberately confirmed as a demonstration correction. It is not a human skin
prediction. Home photography is existing credited illustrative Pexels stock.
No participant/private photo or personal feedback appears.
[Capture scope, provenance and reproduction](docs/screenshots/README.md).

### 01 — Home Page

The existing editorial introduction routes users toward colour analysis.
![Home page](docs/screenshots/01-home.png)

### 02 — Colour Analysis

Initial capture stage with upload/camera controls; no background camera access.
![Colour analysis](docs/screenshots/02-colour-analysis.png)

### 03 — Photograph Upload Interface

Artificial image fixture shown in the actual upload preview; not a participant.
![Artificial upload fixture](docs/screenshots/03-photograph-upload.png)

### 04 — Manual and Experimental AI Selection

Manual is selected initially. Experimental AI is available only from a valid local service.
![Analysis modes](docs/screenshots/04-analysis-modes.png)

### 05 — Skin Tone and Undertone Confirmation

Genuine frozen-model output on artificial pixels is reviewable and correctable;
it is not meaningful human-labelled accuracy.
![Fixture profile confirmation](docs/screenshots/05-profile-confirmation.png)

### 06 — Personalized Colour Palette

Actual rule-generated colours from the deliberately confirmed MST-6/warm fixture profile.
![Confirmed fixture palette](docs/screenshots/06-personalized-palette.png)

### 07 — Alternative Shades

Alternative colours and explanations use the same confirmed profile/rules.
![Alternative shades](docs/screenshots/07-alternative-shades.png)

### 08 — Downloadable Palette

The real Canvas export omits the image and preserves profile/HEX values.
[Open the actual 1080×1350 demonstration PNG](docs/screenshots/palette-card-example.png).
![Palette download](docs/screenshots/08-palette-download.png)

### 09 — Discover Clothing

Existing CIELAB matching displays fictional garments and demonstration INR prices.
![Clothing matches](docs/screenshots/09-discover-clothing.png)

### 10 — Clothing Filters

Category/budget/size/style/gender controls operate on the real local catalogue response.
![Clothing filters](docs/screenshots/10-clothing-filters.png)

### 11 — Outfit Studio

The preference form exposes the existing occasion/style/size/budget constraints.
![Outfit Studio](docs/screenshots/11-outfit-studio.png)

### 12 — Personalized Outfit Suggestions

Real deterministic outfit combinations, prices and heuristic explanations from the fixture palette.
![Demonstration outfit suggestions](docs/screenshots/12-outfit-suggestions.png)

### 13 — My Profile

The confirmed fixture profile and styling preferences remain in session memory only.
![Session profile](docs/screenshots/13-my-profile.png)

### 14 — Feedback System

Optional academic evaluation form with consent unchecked; no submission was made for this capture.
![Consent-based feedback](docs/screenshots/14-feedback-system.png)

### 15 — About Page

The existing academic methodology page distinguishes experimental agreement from real-world accuracy.
![About page](docs/screenshots/15-about.png)

## Testing and Validation

```sh
venv/bin/python -m unittest discover -s tests
npm --prefix frontend run build
npm --prefix frontend run lint
```

Full research tests require optional dependencies and an appropriate local graphics
context. Existing macOS OpenMP setup is described in [installation](docs/INSTALLATION.md).
The current submission preparation passed **91 backend regressions**, **92 isolated
browser checks**, frontend build, lint and whitespace checks. Browser checks cover
seven routes, manual/AI confirmation, failure states, camera cleanup, opt-in regions,
PNG content/dimensions, products, outfits, feedback consent and responsive layouts.
Inputs/landmarks/camera are synthetic fixtures; this is software validation.

The original model/research preservation index is checked separately. Source-only
clones explicitly skip the genuine-weight test when private weights are absent.
See [manual checklist](tests/MANUAL_TESTING.md), [browser setup](docs/UI_REFINEMENT.md),
[regression scope](docs/REGRESSION_AUDIT.md) and [academic guide](docs/ACADEMIC_DEMO.md).
Physical-device permissions, screen readers, clipboard/download behavior and approved
real-person evaluation still require manual work.

## Limitations

- Human-labelled accuracy, true person independence and calibrated confidence are unverified.
- Teacher bias, rare extreme bins, crop/face alignment and residual duplication limit inference.
- Illumination, cameras, makeup and source domains can alter features/predictions.
- CNN facial context can introduce non-skin confounding; experimental undertone is a heuristic.
- Colour matching and outfit scoring are provisional styling rules with fictional inventory.
- The prototype has no public-service authentication/security/deployment assessment.
- External editorial imagery needs network access; native Windows feedback is not verified/supported.
- Browser software checks and screenshots do not establish accessibility certification or participant validation.

## Future Enhancements

Priorities are an institutionally reviewed, consented independent adult cohort;
broader minority-bin coverage; credible participant-independent analysis; cross-camera
and lighting studies; uncertainty/calibration/rejection research; and device-level
accessibility validation. Model/export/ensemble changes should follow measured
trade-offs rather than assumptions. Real shopping or commercial deployment requires
separate permissions, privacy/security assessment and brand clearance.

## Privacy and Responsible AI

Camera access starts only after user choice; streams stop on capture, cancel and
route exit. Uploaded/captured images use temporary local processing and are not
persisted in profiles, feedback or palette exports. Visualizations are opt-in.
No third-party image-processing service receives user images. Existing stock
photography loads externally; fonts are bundled locally.

Feedback is optional and consent-based. Its allowlisted local record omits images,
landmarks, filenames, hashes and raw features. Free-text comments may identify a
person, so feedback is not guaranteed anonymous. Keep the receipt for local deletion;
see [feedback documentation](config/FEEDBACK_EVALUATION.md).

Participant research needs applicable institutional approval/documented exemption,
adult consent, minimal metadata and independent annotation. The pending example
configuration is not an approval. Restricted datasets, checkpoints, private feedback,
credentials, research reports, environments and restoration backups stay outside Git.
Only reviewed synthetic/illustrative screenshots and aggregate metrics are included.

## Research Publication

**Status: Manuscript in preparation.**

The manuscript concerns the implemented methodology, teacher-agreement comparison,
reproducibility, integration and evaluation limitations. No conference/journal
submission, acceptance, publication, DOI, acceptance letter or submission proof is
claimed. No patent submission is required for this selected research path.

## Articles Published / References

No project-specific article has been published at this stage. The following are
actual research/software/data sources, not publications claimed by the student:

1. Kimmo Kärkkäinen and Jungseock Joo. *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation*. WACV, 2021. [Paper](https://openaccess.thecvf.com/content/WACV2021/papers/Karkkainen_FairFace_Face_Attribute_Dataset_for_Balanced_Race_Gender_and_Age_WACV_2021_paper.pdf); [official dataset repository](https://github.com/joojs/fairface).
2. Andrew Howard et al. *Searching for MobileNetV3*. ICCV, 2019. [Paper](https://arxiv.org/abs/1905.02244).
3. Camillo Lugaresi et al. *MediaPipe: A Framework for Building Perception Pipelines*. 2019. [Research preprint](https://arxiv.org/abs/1906.08172).
4. LITVA-HUB. *Monk Skin Tone pseudo-labels for FairFace and FFHQ from a CLIP-L ensemble teacher*. [Dataset card](https://huggingface.co/datasets/LITVA2006/monk-skin-tone-pseudolabels). Only the FairFace configuration was used; CC BY-NC-SA 4.0 label terms remain applicable.
5. STW authors. [Official STW source and dataset preparation repository](https://github.com/vitorpmh/STW).
6. Ellis Monk / Google. [Monk Skin Tone scale and research reference](https://skintone.google/).
7. PyTorch/torchvision contributors. [MobileNetV3-Small model and pretrained-weight documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
8. [FairFace source mirror](https://huggingface.co/datasets/HuggingFaceM4/FairFace); source revision and eligibility are recorded above.

Photography, fonts, icons, dependency licences and the academic reference template
are acknowledged separately in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Author

**Jayaganapathi S**<br>
Department of Computer Science and Engineering<br>
Saveetha Engineering College

No student register number, private contact detail or institutional endorsement
is included. This is an undergraduate non-commercial academic research prototype.

## License

The [Academic Evaluation and Non-Commercial Research License](LICENSE)
permits non-commercial academic assessment, study, teaching and research with
attribution, change notices and retained terms. Commercial rights in original
contributions are reserved. This is a custom source-available licence, not an MIT
or unrestricted open-source release.

Datasets, photographs, model weights, libraries, fonts/icons and independently
licensed assets are excluded from that grant and keep their own terms. No rights
over third-party material or institutional contributions are invented. See
[third-party notices](THIRD_PARTY_NOTICES.md).
