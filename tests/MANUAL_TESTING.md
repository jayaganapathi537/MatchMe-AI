Run the API with `venv/bin/uvicorn src.api:app --reload` and the frontend with `npm --prefix frontend run dev`. Use localhost or HTTPS for camera access.

- Upload an authorized photo, select MST and manual undertone, analyze, copy HEX codes and download the 1080 × 1350 PNG. Confirm the card contains no photograph.
- Repeat with experimental undertone estimation. Without an approved live model, automatic MST must remain unavailable even when separate research checkpoints exist.
- Choose Take Selfie: permission must only be requested now. Capture, verify camera indicator turns off, analyze, then Retake and Cancel. Cancel while a permission request is pending; granting it afterward must stop the acquired stream.
- Deny permission, disconnect the camera, and try an unsupported/insecure browser context. Verify a clear error and working upload fallback.
- Enable skin sampling regions before analysis. Toggle original/regions and verify green forehead/cheek sampling patches. Disable the option and reanalyze: the network response must contain no visualization field.
- Select another photograph or change profile inputs: previous results and overlays must disappear. A photo without a face must show an error with no results.
- Check narrow mobile layout and keyboard focus. Navigate away during preview and verify all camera tracks stop.

Automated tests use generated pixels and mocked landmarks for feature equivalence/API opt-in checks; they do not establish real-face landmark accuracy or physical camera behavior.

Fashion catalogue integration:
- After an authorized analysis, check Shop Your Colours below the palette download. Confirm fictional-data notices, colour placeholders, INR sample prices and matched palette names/HEX codes.
- Change category, budget, size, style and gender. Check closest-first sorting, empty results and Reset filters. Rapid filter changes must not display stale results.
- Stop the API, change a filter, verify the failure state, restart it and choose Try again.
- Check keyboard navigation and mobile grid layout. Repeat photo upload, camera, visualization and PNG download regression checks above.
- No merchant links or purchase availability should appear. Product requests must contain palette/filter data only, never photos.

Outfit ideas:
- After analysis, generate outfits below Shop Your Colours. Verify up to three distinct base combinations, garment swatches/prices, total INR price, palette explanation and heuristic-score notice.
- Change occasion/style, category-specific sizes, gender or budget: old cards must disappear immediately. Generate again. A zero budget or unsupported sizes should return a clear empty result. Festive currently has no tagged catalogue items and should be empty.
- Change the analysis palette while generation is pending; stale cards must not appear. Stop the backend, generate, restart and retry.
- Verify mobile layout and keyboard controls, then rerun existing upload/camera/visualization/palette-download/catalogue checks. No photographs should enter outfit requests.

Consent-based feedback:
- After analysis/outfits, check displayed manual/experimental sources, required ratings, optional corrections, 500-character comment limit and identifying-information warning.
- Consent must start unchecked. No /api/feedback request should occur on viewing/editing the form or before consent and submit.
- Outfit rating appears only for current nonempty outfit results. Change outfit preferences to invalidate results and hide that rating.
- Submit once, keep receipt, double-click and verify one local JSONL record. Simulate a lost response and retry unchanged answers: receipt and record count must stay the same. Changing an already saved payload with its submission ID must return conflict, not a duplicate.
- Stop the API, submit, restart and retry. Verify error/loading/success states and keyboard/mobile layout.
- Inspect only your authorized test record for the documented allowlist; no photograph, filename, landmarks or features may be present. Delete using the receipt CLI and regenerate aggregates. See config/FEEDBACK_EVALUATION.md.
- Rerun existing upload, camera, visualization, palette, catalogue and outfit checks. Keep prototype local.

Match Me! rebrand:
- Verify match me! header/footer, the exact tagline, and Skin AI technical-project attribution on desktop/mobile.
- Check browser title, meta description and original MM! favicon (hard refresh if cached).
- Download a palette: confirm 1080 × 1350 PNG, Match Me branding/tagline, MatchMe filename, all profile/colour fields and no photograph.
- Confirm API docs/root show Match Me! with Skin AI attribution; existing API routes and all earlier workflows must still work.

v0.1.0 MVP acceptance:
- Confirm manual MST selection, experimental undertone estimation and fictional catalogue/outfit recommendations work; no real trained-model accuracy or live purchasing claims should appear.
- Real ML training, final model evaluation and public deployment remain pending. Keep the prototype local.
- Complete upload/camera permission and cleanup, original/regions toggle, 1080 × 1350 branded palette download, catalogue filters, outfit constraints and consent/retry/deletion checks above on desktop and mobile.
- The local Git checkpoint excludes private inputs, research metadata, feedback, secrets, dependencies and generated artifacts. Do not force-add those files when continuing development.

Academic experimental model:
- The FairFace/STW model lives under models/stw_experiment/academic_fairface_v1, not models/final. Automatic classification in the app must remain unchanged.
- Use src.predict with --allow-experimental for an eligible image. Confirm valid supported MST labels, uncalibrated probability wording, missing/blurred-face failure handling and rejection without explicit opt-in.
- Interpret the local academic report as limited-class, record-disjoint research. Supplied record keys do not establish actual person independence; test minority-class coverage is insufficient for reliable ten-class claims.

ML-4 research checks:
- Confirm v1 file hashes match reports/stw_training/academic_v2/baseline_preservation.json and no new models/final file exists.
- Keep v2 experimental bundles out of the live API. The live quality gate and nine feature definitions remain unchanged.
- Distinguish conditional accuracy, acceptance and correct-per-attempt yield. Compare v1/v2 on the same fresh cohort, never claim an accuracy upgrade from acceptance alone.
- Keep MST-E images evaluation-only; do not train, calibrate or tune on them. Its newly examined results are no longer an untouched evaluation set for future development.

v0.3.0 finalization audit:
- Automated checks: 84 backend/software regressions and 44 isolated Chromium UI checks passed using generated pixels, mocked landmarks, a fake camera and temporary feedback. See docs/REGRESSION_AUDIT.md for scope; this is not real-face accuracy or accessibility certification.
- Repeat physical camera capture, deny/grant permissions, Retake/Cancel and late-permission cleanup on iOS Safari and Android Chrome. Verify the device camera indicator turns off after capture/cancel/navigation.
- On desktop and phone, run the complete authorized upload/manual MST/undertone/visualization/PNG/catalogue/outfit/feedback workflow. Confirm no stale results after changes or failures. Test with keyboard and a screen reader, including analysis/camera/feedback status announcements.
- Inspect the no-photo 1080x1350 PNG and confirm brand, profile, recommended/alternative colour names and HEX codes. Check actual device font rendering, browser download handling and zoom.
- Confirm models/final/skin_tone_model.joblib is absent and the app displays manual selection; do not copy the frozen research model into that path. The offline MobileNet metrics are teacher agreement, not independently verified human-labelled accuracy.
- Do not run a participant evaluation until applicable institutional approval/exemption, informed adult consent, independent annotations and recruitment/coverage review are documented under config/ML7_EVALUATION_PROTOCOL.md.
- Use docs/ACADEMIC_DEMO.md to keep the functional application and offline research demonstrations distinct. No retraining, public deployment, real merchant claims or repository push is required.
