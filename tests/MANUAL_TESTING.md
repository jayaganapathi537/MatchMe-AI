# Current manual acceptance checklist

Keep the non-commercial prototype on localhost. Start commands and optional
`MATCHME_EXPERIMENTAL_AI=1` configuration are in README and docs/ML_INTEGRATION.md.
AI must be disabled by default without the explicit backend flag; manual remains
the initial UI choice even when configured. Do not copy weights to models/final.
No public deployment, dataset access, participant study or retraining is required.

## Guided analysis and privacy

- Open all seven routes directly and with back/forward. Protected pages show an
  actionable empty state before confirmation. Desktop and mobile navigation marks
  the current route; tab/skip link, Escape and modal focus work.
- Upload your own authorized JPG/PNG/WEBP, or drop one. Verify preview, replace,
  remove, unsupported types, >10 MB and corrupt-image errors. A new selection clears
  old analysis/regions. Photograph is sent only to the local backend on analysis.
- Choose Take Selfie on physical desktop, iOS Safari and Android Chrome. Permission
  starts only now. Check front camera, guide, Capture, Retake and Cancel. Navigate
  away and grant a previously pending permission after cancellation: every track
  must stop. Check device indicator turns off. Permission denial, missing camera
  and insecure/unsupported context must retain upload fallback. Capture is JPEG
  without accidental mirroring. On a 1280×800 laptop controls and Continue fit.
- Continue to mode selection. Manual requires MST. Run it and confirm the result
  has user-selected provenance, never successful-ML wording. With a configured,
  validated local checkpoint, explicitly select AI and run. Processing has no fake
  percentage; actual MST, uncertainty and provisional undertone appear only after
  successful analysis. Raw regression output is not confidence. No calibrated
  percentage or fake class probability appears.
- Verify no-face, multiple-face, blur, poor lighting and insufficient-region errors
  with authorized photographs. Do not lower thresholds or invent a fallback result.
  Missing/invalid/disabled checkpoint shows a specific reason and working manual
  mode. Retry model status after temporary busy/backend failure.
- Enable optional regions before analysis, then toggle original/annotated image.
  No visualization key is returned when disabled. It must reflect that photo's
  feature landmarks, never stale output. Do not save either image in feedback.
- Confirm or correct MST and warm/cool/neutral/Not sure undertone. Confirmation
  generates a palette without rerunning inference. Changed fields are user-corrected;
  retained AI/heuristic suggestions remain accurately labelled. Not sure uses the
  neutral palette. A failed new analysis must not overwrite the existing confirmed
  profile. Expired proposal/backend restart requires reanalysis with an explanation.

## Palette, discovery, outfits and profile

- My Palette has six recommended colours, alternatives, names/HEX, source labels
  and rule-derived explanation. Copy individual/all codes. Download 1080×1350 PNG:
  brand, profile, both colour groups and HEX must fit; no photograph is exported.
  Check real iOS/Android download behavior and clipboard permissions.
- Explore clothing from a swatch. Discover receives that actual colour; reset to
  the full palette. Change category, budget, size, style and gender; test sort,
  zero-budget/unsupported-size empty results, reset and mobile filter drawer.
  Stop API/change a filter/restart/retry. Rapid edits cannot show stale products.
- Fictional garments and INR prices are visibly labelled. Illustrations correspond
  to clothing type/colour (including scarf/belt/hat/tote/skirt); no merchant links,
  purchase availability or invented footwear appear.
- Generate Outfit Studio results: valid catalogue items, up to three distinct base
  combinations, per-garment colour/prices, total, explanation and heuristic score.
  Edit occasion/style/category sizes/gender/budget and verify invalidation. Zero
  budget, impossible sizes and unsupported festive combinations should be empty.
  Leave while generating, return and retry without a permanently disabled button.
- Profile edits clothing/budget preferences without requiring another photo.
  Navigate between pages without reanalysis; reset clears profile/preferences/
  outfits. Refresh clears all temporary profile state; inspect browser storage for
  absence of photos, features and profile data. No account is created.

## Consent-based feedback

- In My Profile, verify current manual/AI/corrected sources, required ratings,
  optional corrections, max-500 comments and identifying-information warning.
  Outfit rating appears only for current nonempty outfits. Preferences invalidate it.
- Consent starts unchecked. Viewing/editing submits nothing. Submit authorized
  demonstration answers once; double click/lost-response retry must not duplicate.
  Changed payload under the same submission ID must conflict. Retain the receipt.
- Check loading, failure/retry and success. Inspect only your authorized test record:
  no photo, filename, landmarks, features or raw model score. Delete using the
  reference-ID CLI in config/FEEDBACK_EVALUATION.md. Comments are not guaranteed
  anonymous. Corrected/manual values must not count as model accuracy.

## Layout, accessibility and research claims

- Visually check 390,768,1280,1440 and wide desktop: no horizontal overflow, sticky
  header obstruction, clipped controls, awkward wrapping or unreadable overlays.
  Inspect populated pages, not just empty guards. Test 200% zoom, screen reader,
  keyboard order/focus, errors/loading announcements and reduced motion.
- Home retains original hero/headline, visible CTA, palette link and three fully
  clickable destinations. Task footers are compact; About/Home use full footer.
  About has architecture, citations, correct Pexels credits and qualified ML metrics.
- State 90.94% within-one agreement and 42.53% rounded agreement are with teacher
  pseudo-labels, NOT verified human accuracy. Independent human-labelled evaluation,
  calibrated confidence and extreme-class reliability remain unverified. No
  public deployment or commercial permission is implied.
- Any participant evaluation still needs applicable institutional approval/exemption,
  informed adult consent, independent annotations and coverage review under the
  unchanged config/ML7_EVALUATION_PROTOCOL.md. Do not use private participants for
  development screenshots. Historical MST-E is not a fresh tuning set.

## Automated evidence and remaining manual scope

Before integration: 84 software tests passed. Current suite: 91 tests passed.
Current integration browser audit: 92 checks passed across all seven routes and
five widths; evidence is in docs/UI_REFINEMENT.md. Generated pixels,
mocked spatial landmarks, genuine local weights, fake camera and temporary feedback
verify software; they do not establish real-face accuracy, physical-device camera
behavior or accessibility certification. Genuine-weight tests explicitly skip in
source-only clones. Build/lint and screenshots are recorded separately.

## Historical experiment preservation checks

Academic experimental model:
- The FairFace/STW model lives under models/stw_experiment/academic_fairface_v1, not models/final. This historical comparator is not a live automatic fallback.
- Use src.predict with --allow-experimental for an eligible image. Confirm valid supported MST labels, uncalibrated probability wording, missing/blurred-face failure handling and rejection without explicit opt-in.
- Interpret the local academic report as limited-class, record-disjoint research. Supplied record keys do not establish actual person independence; test minority-class coverage is insufficient for reliable ten-class claims.

ML-4 research checks:
- Confirm v1 file hashes match reports/stw_training/academic_v2/baseline_preservation.json and no new models/final file exists.
- Keep v2 experimental bundles out of the live API. Nine feature definitions remain unchanged; current MobileNet integration uses its frozen crop_stable_v2 policy.
- Distinguish conditional accuracy, acceptance and correct-per-attempt yield. Compare v1/v2 on the same fresh cohort, never claim an accuracy upgrade from acceptance alone.
- Keep MST-E images evaluation-only; do not train, calibrate or tune on them. Its newly examined results are no longer an untouched evaluation set for future development.
