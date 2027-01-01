# Match Me! — Personalized Clothing Colour Recommendation

**match me!** — Your colours. Your style. Your match.

Match Me! is a **non-commercial undergraduate academic prototype** for personalized
clothing palettes and fictional outfit recommendations. **Skin AI** remains the
underlying academic technical project. The product name is provisional, pending
trademark and domain clearance.

The application preserves **manual MST skin-profile selection** and experimental
image-based undertone suggestions. An explicitly configured local academic mode
now connects the genuine frozen **MobileNetV3-Small regressor**; users choose AI
assistance and confirm or correct every proposal before creating their palette.
Manual mode is the default and works without research weights.
**Independent human-labelled accuracy remains unverified.**

## Problem statement

Users can find it difficult to translate personal colour preferences and skin-tone
references into coordinated clothing palettes. This project explores a local,
explainable workflow connecting a selected profile, colour recommendations and
budget-aware fictional outfits while investigating the limits of automatic
skin-tone estimation under changing lighting and camera conditions.

## Objectives

- Build an accessible, responsive local colour-styling prototype.
- Extract consistent numerical features from spatial facial skin regions.
- Match palettes to garments using perceptual colour distance.
- Compare lightweight feature-based and transfer-learning models academically.
- Prepare consent-based independent evaluation without overstating reliability.

## Features

- JPG/PNG/WEBP upload and explicitly activated selfie capture with stream cleanup.
- Manual MST-1..10 selection or opt-in experimental AI assistance, followed by
  user confirmation/correction; warm/cool/neutral/Not sure undertone controls.
- Seven routes: Home, Colour Analysis, My Palette, Discover, Outfit Studio,
  My Profile and About; session-only shared state and responsive navigation.
- Optional skin-region visualization, enabled only by user choice.
- Recommended/alternative colours, HEX copying and branded 1080 × 1350 PNG export
  without the photograph.
- Thirty fictional garments with demonstration INR prices and colour placeholders.
- CIELAB/CIE76 matching, product filters and explainable budget-aware outfit ideas.
- Optional consent-based local feedback with validation and duplicate prevention.
- Offline ML benchmarking and approval-gated independent evaluation tools.

Products are not offered for purchase. Colour/outfit scores are design heuristics,
not scientifically validated fashion suitability measurements.

## System architecture

```mermaid
flowchart TD
    A[React / Vite: upload or explicit camera] --> B[Local FastAPI analysis]
    B --> C[OpenCV quality checks and MediaPipe landmarks]
    C --> D[Spatial skin patches and nine numerical features]
    C --> M[Optional frozen MobileNet face-hull inference]
    M --> E[User-confirmed or corrected MST and undertone]
    D --> E
    E --> F[Rule-based colour palette]
    F --> G[PNG card without photograph]
    F --> H[CIELAB fictional product matching and outfit heuristics]
    E --> I[Optional consent-based local feedback]
    J[Separate offline ML experiments] --> K[Frozen research models]
    K --> L[Future approved human-reference evaluation]
```

The local inference service reuses frozen preprocessing and reconstructs the
selected model without fitting or downloading weights. It validates the existing
ML-7 frozen copy in place; nothing is copied into `models/final`.
See [integration, API changes and measured timing](docs/ML_INTEGRATION.md).

## Technology stack

Python 3.11, FastAPI, Uvicorn, Pydantic, OpenCV, MediaPipe, NumPy, pandas,
scikit-learn and Pillow; React 19, Vite 8, JavaScript, CSS and browser Canvas/
MediaDevices APIs. Optional research dependencies include XGBoost, CatBoost,
PyTorch/torchvision, PyArrow and psutil. Existing experiments used Apple M1 MPS
for CNN training and CPU for comparable inference benchmarks.

## Directory structure

```text
frontend/                   React/Vite application and original MM! favicon
src/                        API, preprocessing, styling and offline ML modules
config/                     Styling rules, research protocols and input schemas
data/sample_catalogue.json  Fictional demonstration catalogue only
requirements.txt            Application and regression dependencies
requirements-academic.txt   Additional numerical research dependencies
requirements-deep-academic.txt  Optional deep-learning dependencies
tests/                      Synthetic tests, browser fixture audit, manual checklist
docs/                       Demonstration guide and regression audit
ML_READINESS.md             ML infrastructure documentation
```

Real datasets, photographs, annotations, extracted features, `models/`, `reports/`,
`feedback/`, virtual environments and generated outputs are intentionally excluded.
The repository contains source/tools, not the private local experimental artifacts.

## Installation

Use Python 3.11 and a Node version satisfying Vite 8's engine requirement
(Node 20.19+ or 22.12+). Run from the repository root:

```sh
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix frontend ci
```

Windows activation: `venv\Scripts\activate`. Dependency versions record the tested
local environment; platform wheel availability may differ. MediaPipe can require
an appropriate local graphics/OpenGL context. This is not a tested cross-platform
container or public deployment package.

For optional offline research, after checking dataset permissions:

```sh
python -m pip install -r requirements-academic.txt
# Only for the optional MobileNet research/test modules:
python -m pip install -r requirements-deep-academic.txt
```

No dataset or model download is needed for manual-profile application startup.
Synthetic ML tests requiring optional research libraries need those dependencies.
Do not bypass the documented approval gate for participant evaluation.

## Run locally

Backend, terminal one:

```sh
venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Frontend, terminal two:

```sh
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`; API docs: `http://127.0.0.1:8000/docs`.
The frontend uses API port 8000 and the backend permits local frontend origins on
5173. Camera access requires localhost or HTTPS. Keep the prototype local.
Use an authorized photograph with even lighting, face forward and avoid filters.
Choose manual mode and MST before analysis; no model setup is required. Review
the proposed profile, choose an undertone (including Not sure), then confirm.

For optional, explicitly enabled local academic AI, stop the backend first and run:

```sh
MATCHME_EXPERIMENTAL_AI=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

This requires the existing genuine local frozen artifact and optional PyTorch
dependencies. No weights ship in Git. The UI starts in manual mode; choose
Experimental AI assistance only if available, then confirm or correct the output.
Missing/invalid artifacts show an actionable status without fabricated results.
See [configuration and limitations](docs/ML_INTEGRATION.md).

## ML methodology

The nine-feature contract is **L, a, b, hue, chroma, ita, ba_ratio, a_std, b_std**.
Existing feature definitions and the live application pipeline are preserved.
ML-5 acquired 10,000 unique hash-verified FairFace source images and accepted 8,463
feature records using the documented crop-aware research preprocessing. Continuous
`mst_r5` pseudo-labels and teacher disagreement were retained, including flagged
out-of-range scores. Validation-shard references incorrectly marked train in the
metadata were excluded from this train-only acquisition.

ML-6 compared XGBoost, CatBoost and Random Forest regressors, ordinal logistic
heads and ImageNet-initialized MobileNetV3-Small. The CNN used 224 × 224 spatial
face-hull inputs, a lightweight continuous regression head, frozen-backbone
training and limited later-block fine-tuning, without colour-changing training
augmentation. Exact/probable photograph groups shared partitions; 67 accepted
historical-overlap candidates were restricted to training. No verified person IDs
were available, so **person-independent evaluation is not established**.

Shared partitions: **5,944 train / 1,261 validation / 1,258 held-out test**.
Weighting/hyperparameters and architecture selection used development validation
only. Model choice was frozen before held-out predictions. Outputs are bounded
1..10 and rounded half-up for class metrics; raw continuous targets stay unchanged.

## Actual experimental results

These are **agreement with teacher pseudo-labels**, not independently verified
human-labelled accuracy. The selected MobileNetV3-Small achieved **90.94%
off-by-one agreement with teacher pseudo-labels**.

| Held-out metric | MobileNetV3-Small |
| --- | ---: |
| Rounded agreement | 42.53% |
| Off-by-one agreement | 90.94% |
| Continuous MAE | 0.644 |
| RMSE | 0.845 |
| Macro F1, all ten bins | 0.357 |
| Balanced accuracy | 0.391 |
| Checkpoint size | 4.13 MB |
| CPU inference median / P95 | 63.48 / 65.63 ms |
| Complete image-analysis median | 84.63 ms |

Benchmarks used the same Apple M1 CPU workload and four-thread budget; CNN
training used MPS. Timings are workload-specific. CatBoost was a faster numerical
alternative (0.49 ms median, 0.68 MB) with worse teacher agreement (MAE 1.262).
Detailed model comparisons remain in local ignored reports, with aggregate
methodology in [the ML-6 protocol](config/PSEUDOLABEL_ML6.md).

The older v1 FairFace/STW experiment achieved 36.84% held-out accuracy on a small,
limited-class cohort. Historical external MST-E evaluation gave v1/v2 2 correct
predictions out of 18 reference images (11.1%). Different targets/cohorts prevent
like-for-like comparisons with ML-6. Historical MST-E results are not a fresh
model-selection benchmark and were not used to tune ML-6.

ML-7 froze MobileNet and an XGBoost comparator, prepared an approval-gated adult
participant protocol and tested abrupt-process CPU checkpoint recovery on
artificial fixtures. **No approved independent human-labelled cohort has been
supplied; real-world accuracy is unverified.**

## Dataset and model acknowledgements

Third-party datasets and pretrained weights belong to their respective rights
holders. This repository does not redistribute them, include restricted examples
or grant rights over them. Check original terms before acquisition, processing,
redistribution or use of derived weights; private GitHub visibility does not grant
additional dataset/model permissions.

- Kärkkäinen and Joo, *FairFace: Face Attribute Dataset for Balanced Race, Gender,
  and Age*, WACV 2021: [official repository](https://github.com/joojs/fairface).
  Its published dataset terms specify CC BY 4.0; verify the applicable source copy.
- [STW official repository](https://github.com/vitorpmh/STW): earlier source/mapping
  investigation and separately documented eligible academic subset. STW's original
  source-specific terms must be considered individually.
- LITVA-HUB, *Monk Skin Tone pseudo-labels for FairFace and FFHQ from a CLIP-L
  ensemble teacher*: [dataset card](https://huggingface.co/datasets/LITVA2006/monk-skin-tone-pseudolabels).
  Only the FairFace configuration was used. Published label terms are CC BY-NC-SA
  4.0; preserve attribution/change notices and applicable share-alike conditions.
- [FairFace source mirror](https://huggingface.co/datasets/HuggingFaceM4/FairFace),
  configuration 1.25, train shards, pinned revision
  `54d573cdb8b5af490ba8da9da2799628f6e5c496`.
- Howard et al., *Searching for MobileNetV3*, ICCV 2019:
  [paper](https://arxiv.org/abs/1905.02244) and
  [torchvision model/weight documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
- [Monk Skin Tone scale](https://skintone.google/), used as the MST reference scale.
  MST is not an undertone label or scientifically verified personal styling target.

See [ML-5 provenance/usage notes](config/FAIRFACE_PSEUDOLABELS.md),
[STW preprocessing notes](config/STW_PREPROCESSING.md) and
[ML-7 protocol](config/ML7_EVALUATION_PROTOCOL.md). Do not infer a universal licence
for trained weights or commercial permission from academic-use documentation.

## Privacy and responsible evaluation

Camera access starts only on explicit selection. Uploads are processed in temporary
local storage; optional visualization is returned only when requested. Palette
exports omit photographs. No third-party image-processing service is used.
Feedback requires consent and stores an allowlisted local record, without photo,
landmarks, filename or extracted features. Free-text feedback may identify someone;
it is not guaranteed anonymous. See [feedback/storage/deletion](config/FEEDBACK_EVALUATION.md).

Independent evaluation requires applicable institutional approval or documented
exemption, informed adult consent and independently assigned human annotations.
Use pseudonymous IDs, minimal metadata and participant-cluster uncertainty methods.
Photographs remain identifiable despite pseudonyms. No participant data, private
feedback, restricted inputs, secrets or model artifacts should enter Git history.

## Validation and demonstration

```sh
venv/bin/python -m unittest discover -s tests
npm --prefix frontend run build
npm --prefix frontend run lint
```

Install optional research dependencies to run the full ML test suite. On the
existing macOS environment, XGBoost may need the already installed OpenMP runtime:

```sh
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/venv/lib/python3.11/site-packages/sklearn/.dylibs"
export MPLCONFIGDIR=/private/tmp/matchme-mpl
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

Before this integration, **84 software regressions** passed. The integration
regression run passes **91 software tests** and **92 browser checks**. Browser validation and screenshots
are described in [UI refinement](docs/UI_REFINEMENT.md). The prior finalization
audit passed 44 synthetic browser checks. Browser fixtures use generated pixels, mocked landmarks, a fake
camera and temporary feedback; they do not demonstrate real-face accuracy or
certify accessibility. See [audit/reproduction](docs/REGRESSION_AUDIT.md),
[manual acceptance checklist](tests/MANUAL_TESTING.md),
[academic demonstration guide](docs/ACADEMIC_DEMO.md) and [ML readiness](ML_READINESS.md).

## Limitations and future work

- Independent human-labelled accuracy, actual person independence and calibrated
  confidence remain unverified. Each validation/test partition contains only one
  teacher-bin-1 and two teacher-bin-10 images; extreme-class reliability is unsupported.
- Teacher errors, face/label alignment, lighting, cameras, makeup and source/domain
  shifts may affect results. Human MST annotations are subjective references.
- Fictional product matching and outfits use provisional heuristics, not real
  merchant stock or validated fashion suitability.
- Complete physical-camera checks on target mobile browsers, screen-reader/zoom
  testing and device-specific download checks remain manual.
- Future work: institution-approved independent evaluation with broader class and
  lighting coverage, group-aware domain studies, calibration/rejection research,
  efficient inference/export benchmarking and improved accessibility validation.
- Experimental integration is local and explicitly opt-in. Commercial deployment,
  public hosting and brand clearance remain outside this phase. Keep manual
  corrections and do not present predictions as validated consumer advice.

Current UI and API details: [UI refinement](docs/UI_REFINEMENT.md),
[experimental model integration](docs/ML_INTEGRATION.md). No model retraining,
participant data access, public deployment, commit or push was performed for this change.
