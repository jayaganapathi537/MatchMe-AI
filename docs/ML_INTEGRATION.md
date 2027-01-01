# Local experimental MobileNet integration

Match Me! is a non-commercial academic prototype. This integration is explicitly
opt-in, local CPU inference; it does not establish human-labelled accuracy, calibrated
confidence, dependable ten-class performance or consumer deployment readiness.

## Verified selected artifact

The loader uses the existing ML-7 frozen copy of the ML-6 selected checkpoint:
`models/independent_evaluation/ml7/frozen/mobilenet_best.pt` (4,128,987 bytes).
SHA-256: `cb4c9e6a81d879f0c15ea5ddac26b87a36c3d04a1d3e4000a112bf06392d1a8b`.
The frozen manifest, preprocessing source digests, image specification, partition
digest, strict state dictionary and trained configuration are checked before use.
The trusted local checkpoint is deserialized only after its pinned digest matches.
There is no runtime weight download, fitting, artifact rewrite or automatic fallback
to XGBoost. Original v1/v2/ML-6/ML-7 experiments remain local and unchanged.

Architecture is torchvision MobileNetV3-Small, no requested pretrained download,
with the exact trained 576→128→1 regression head (Hardswish, dropout 0.2).
It runs in eval/inference mode, CPU, four Torch threads, once per analysis worker.
MPS inference has not been validated and is not enabled.

## Exact preprocessing and output semantics

`LocalModel.analyze` reuses ML-4 `development_features` with `crop_stable_v2` and
unchanged nine-feature definitions. The original BGR image and its first successful
full-resolution MediaPipe landmarks feed the existing `face_input`: convex face
hull, neutral outside fill RGB (124,116,104), 5% padded bounding box, square padding,
224×224 area resize, RGB ordering, float /255 and ImageNet mean/std normalization.
A live selfie needs this spatial crop too; neither a solid colour patch nor the
nine numerical features is passed to MobileNet. The capture preview and exported
JPEG are not mirrored. The optional overlay uses those same original landmarks.
Existing repeatability checks may perform additional detection; no feature or
quality thresholds were relaxed. Frozen preprocessing source files are unchanged.

Raw continuous output stays in the temporary analysis response for technical
inspection. Displayed MST is `floor(clip(raw,1,10)+0.5)`. Out-of-range output is
explicitly flagged. No class probabilities or numerical confidence are invented.
The shared confirmed profile omits raw output, features, photo, overlay and token.
Users must confirm or correct every proposal before a palette replaces their old
confirmed profile. Unknown undertone uses the existing neutral palette family.

## Configuration and running

Default backend startup keeps AI disabled and manual analysis usable:

```sh
venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

To explicitly enable the existing, locally held academic artifact:

```sh
MATCHME_EXPERIMENTAL_AI=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

Use [the local frontend](http://127.0.0.1:5173). Manual remains the initial UI mode.
Optional `MATCHME_MODEL_DIR` must resolve under this project's `models/`; only the
pinned checkpoint is accepted. The API accepts no model paths. Optional
`MATCHME_ANALYSIS_TIMEOUT` is clamped to 1–120 seconds (default 30); nonnumeric
configuration falls back to 30. Manual analysis has its own 30-second worker.
A fresh clone intentionally has no weights; do not download or copy arbitrary
weights to bypass validation. Missing/invalid model status gives a specific reason
and leaves manual mode available. Restart the backend after repairing artifacts.
On this Mac, the existing OpenMP runtime may require the `DYLD_FALLBACK_LIBRARY_PATH`
setting documented in README. MediaPipe needs a normal local graphics context.

## API extensions and compatibility

- `GET /api/health` retains existing fields and adds `experimental_model` with
  enabled/available/reason, architecture, version, device and uncertainty wording.
  Availability means the real worker loaded and validated the checkpoint.
- `POST /api/analyze` accepts optional `analysis_mode`: `manual`, `experimental`,
  or legacy (default for earlier clients). Experimental must omit MST; explicit
  manual requires MST. Optional visualization remains false by default. The
  experimental success response adds `model_estimate`, timing and provenance;
  all successful analysis responses add a short-lived `proposal_token`.
- `POST /api/profile/confirm` accepts only proposal_token, integer MST 1–10 and
  warm/cool/neutral/unknown undertone. It verifies the signed proposal and uses
  ColourEngine without rerunning image analysis. Changed fields are marked
  `user_corrected`; unchanged fields retain their actual sources.
- Feedback accepts `user-corrected` provenance. Such records are separate from
  automatic predictions and are never counted as successful model predictions.

JSON errors retain `detail` for earlier clients: invalid mode/manual MST/image 400,
size 413, schema/face/quality/expired confirmation 422, busy 429, unavailable or
failed inference 503, timeout 504. Existing catalogue/outfit/feedback routes remain.
The two-slot processing limit and serialized per-mode workers bound active work;
workers are terminated and joined on processing timeout before temporary cleanup.
Legacy analysis calls preserve the previous synchronous behavior for compatibility;
the new UI explicitly chooses a bounded manual/experimental path. This is not a
public-service rate-limiting or authentication implementation.

Proposal tokens contain only profile provenance and issuance time, signed with an
ephemeral process key; they expire after 15 minutes or a backend restart. Run one
Uvicorn parent worker: tokens are not designed for multi-worker/load-balanced use.
Browser request cancellation discards results; server processing may continue only
until its bounded completion/timeout. No proposal, photograph or model score is
persisted by this service. API access logging is disabled in the commands above;
never enable request-body logging for these endpoints.

## Measurements and evidence

Historical ML-6 holdout: 42.53% rounded teacher agreement, 90.94% within-one,
MAE 0.644, RMSE 0.845, Macro F1 0.357, balanced accuracy 0.391.
**These are teacher pseudo-label agreement, not independently verified human-labelled
accuracy.** Historical real-image median end-to-end latency was 84.63 ms.

Current local benchmark on Apple M1 / arm64 macOS, CPU four threads:

| Measurement | Median | P95 | Repetitions |
| --- | ---: | ---: | ---: |
| Warm model inference | 42.71 ms | 46.21 ms | 100 after 10 warmups |
| Analysis with synthetic spatial detector | 56.86 ms | 58.07 ms | 20 after 5 warmups |
| ASGI API completion, synthetic spatial detector | 60.01 ms | 62.09 ms | 20 after 5 warmups |

First load in a fresh benchmark process: 1.96 s; spawned worker startup: 4.13 s.
These are observations, not guaranteed bounds or a claim of improved real-image
latency. Artificial noisy 400×400 pixels, synthetic landmarks, genuine weights;
API time includes validation, temporary file, worker IPC, unchanged features,
crop, inference, palette and serialization. It excludes actual face detection,
browser/network and physical-camera time. Real MediaPipe rejected a blank
artificial image with `No face found.` A new real-face latency benchmark remains
manual with an authorized photograph; no private or research images were accessed.

Reproduce software timing (requires the genuine local weights):

```sh
python -m tests.benchmark_experimental_inference
```

Aggregate output: ignored `reports/ui_integration/benchmark.json`.
Regression tests load the genuine checkpoint when present (explicit skip when
absent), verify normalization/crop/output parity, deterministic CPU inference,
manual fallback, API analysis/correction and failure behavior on artificial inputs.
No software fixture result is substituted for scientific evaluation.

## Terms and unresolved scientific limitations

Existing [ML-5 terms/attribution](../config/FAIRFACE_PSEUDOLABELS.md) distinguish
[FairFace CC BY 4.0 images](https://github.com/joojs/fairface) from the
[pseudo-label card's CC BY-NC-SA 4.0 labels](https://huggingface.co/datasets/LITVA2006/monk-skin-tone-pseudolabels).
The published scope includes academic research/distillation; the present local
non-commercial experiment stays within that scope. Preserve attribution and
applicable share-alike obligations. No blanket redistribution/commercial rights to
weights are asserted; models and restricted data remain Git-ignored. Network access
to the pinned card failed during the latest recheck; its previously recorded terms
and revision are retained rather than silently replaced with another dataset.

Extreme-class coverage, teacher bias, illumination/domain shift and uncertain
person independence remain material limitations. Human-labelled accuracy,
calibration, low-confidence rejection thresholds and physical-camera reliability
remain unverified. Independent participant evaluation still requires the unchanged
[ML-7 institutional approval/consent protocol](../config/ML7_EVALUATION_PROTOCOL.md).
No participant data were acquired, no model retrained and no public deployment
or redistribution was performed.
