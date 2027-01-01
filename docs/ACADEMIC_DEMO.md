# Match Me! academic demonstration

Allow about seven minutes: four for the styling application and three for the
separate ML research. Skin AI remains the underlying academic technical project.
Match Me! is a provisional name pending trademark/domain clearance.

## Before presenting

Keep the application on localhost. In separate terminals, from the project root:

```sh
venv/bin/uvicorn src.api:app --reload
npm --prefix frontend run dev
```

Open the localhost URL printed by Vite. Use your own authorized photograph or
a consenting adult's authorized demonstration photograph. Do not open private
research images, participant manifests or feedback during a public screen share.
Physical camera permission requires a supported browser on localhost or HTTPS.
The research weights stay outside `models/final`. Manual mode works without them.
For the explicitly opt-in local AI demonstration, use `MATCHME_EXPERIMENTAL_AI=1`
when starting the backend, with the genuine existing frozen ML-7 copy. See
[verified integration and setup](ML_INTEGRATION.md). The UI still defaults to manual.

## Functional styling application

1. Open Colour Analysis, upload an authorized photo or explicitly choose Take
   Selfie. Demonstrate Capture/Retake/Cancel and camera cleanup. Continue to mode
   selection; both modes retain actual image quality/single-face checks.
2. Choose manual MST, or explicitly choose available experimental AI assistance.
   Run real analysis and review the proposal. Demonstrate correction and Not sure
   undertone, then Confirm & reveal. Explain user-selected, experimental-model,
   heuristic and user-corrected provenance; manual selection is not ML success.
3. Show the recommended/alternative colours and HEX codes. Enable skin-region
   visualization only when desired. Download the branded 1080x1350 PNG and point
   out that it contains the palette/profile, never the photograph.
4. Open Shop Your Colours: demonstrate category and zero-budget empty results,
   then reset. Products, INR prices and colour placeholders are fictional demo
   data; there are no merchant links or real purchasing/availability claims.
5. Generate Outfit Ideas; explain occasion, style, sizes and total budget. Show
   explanations and the heuristic-score notice. These rules are not scientifically
   validated fashion suitability measurements.
6. In My Profile, explain optional feedback. Consent starts unchecked; viewing/editing the form
   submits nothing. Submit only demonstration answers you authorize storing, retain
   the receipt for local deletion, and never enter identifying comments. Feedback
   does not include the photograph and is not guaranteed anonymous.

If a photo is rejected, show the error and use a better authorized photo or retry.
Never invent a result or bypass quality thresholds to make the demonstration work.

## Separate offline ML research

Use the README's aggregate figures, not individual datasets or human records.
The selected experimental architecture is ImageNet-initialized MobileNetV3-Small
with a continuous regression head, 224x224 spatial face-hull preprocessing, frozen
backbone training followed by limited fine-tuning. Feature-based comparators use
the existing nine numerical features. No model is fitted during this demonstration.

The pseudo-label experiment used 5,944 train / 1,261 validation / 1,258 held-out
images. Validation selected MobileNet before opening test outcomes. Held-out
teacher agreement: 42.53% rounded agreement, 90.94% off-by-one, MAE 0.644,
RMSE 0.845, Macro F1 0.357 and balanced accuracy 0.391. The checkpoint is
4.13 MB; Apple M1 CPU median/P95 inference was 63.48/65.63 ms and complete
image-analysis median was 84.63 ms. These workload-specific results include
preprocessing/input preparation as documented; they are not universal device speeds.

Say explicitly: **teacher agreement is not independently verified human-labelled
accuracy**. Source/person independence is unverified, teacher errors can transfer,
and each held-out/validation partition contains only one score-bin-1 and two
score-bin-10 images. The historical MST-E assessment is not a fresh selection set.
The baseline XGBoost/CatBoost models are faster but have worse teacher agreement.
Do not claim clinical validity, dependable ten-class accuracy or product reliability.

ML-7 has frozen model/preprocessing hashes, a prospective adult-participant
protocol and approval-gated tools. No approved independent cohort has been
supplied. The protocol requires applicable institutional review, informed adult
consent, pseudonymous IDs, blinded human MST ratings and adequate independent
participant coverage. CPU checkpoint interruption/recovery was verified using
temporary artificial fixtures; that is a software test, not human evaluation.

For preparation details see [ML-7 protocol](../config/ML7_EVALUATION_PROTOCOL.md).
Do not execute the real-cohort evaluator until actual approval, consent and data
are available. Do not rerun training, copy weights into `models/final`, publish
models/data or deploy the prototype as part of this demonstration.

## Close

Summarize the distinction: a functional local styling prototype with manual
selection and optional correctable academic AI. Independent human-labelled
accuracy remains unverified. Keep public deployment pending appropriate validation
and review; opt-in local integration is not validated consumer advice. Shut down the camera and local servers when finished.
