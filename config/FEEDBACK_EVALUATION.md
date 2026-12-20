# Local feedback evaluation prototype

Keep this prototype local. Deployment requires a separate security and privacy review, including access control, transport, retention, participant consent and logging. Feedback is optional and is never sent to external services. This is not guaranteed anonymous: free text can identify people. Do not enter names, email addresses, passwords, health details or other identifying information. The server does not retain IP addresses in records; server/proxy access logs must be reviewed separately before any deployment.

## Schema and storage

POST `/api/feedback` accepts only the fields in `src/feedback.py:FeedbackRequest`; extra fields are rejected. Required fields: random UUID submission_id, explicit boolean consent=true, boolean helpful, strict integer skin_profile_rating and palette_rating (1–5), skin_tone (MST-1 through MST-10), tone_source, undertone, undertone_source. Sources are manual, experimental or model-predicted. Undertone allows warm/cool/neutral/unknown. Optional fields: outfit_rating (1–5), model_version (up to 80 characters, only for a model source), reported_skin_tone, reported_undertone (warm/cool/neutral/not sure), comments (up to 500 characters). The current analysis does not expose a model version, so the form omits it rather than inventing one.

The frontend maps user_selected to manual, model_prediction to model-predicted and current image heuristics to experimental. It sends an explicit allowlist, never the full result object. It displays outfit rating only when current outfit results exist. Consent is unchecked by default. Form drafts remain in component memory; nothing is posted until explicit submission with consent. No browser persistent storage or tracking is used.

The server adds a UTC timestamp and random reference_id. It creates `feedback/responses.jsonl` on demand with restrictive file permissions. `feedback/` is gitignored. No photos, landmarks, original filenames, image bytes/hashes, detailed features or request metadata are included. Comments cannot be automatically guaranteed free of identifying information; review storage locally as needed.

A cross-process POSIX file lock serializes duplicate checking, append, read and deletion on this local filesystem. Writes are flushed and fsynced. Repeating the same submission UUID and payload returns the same receipt; using that UUID with different content returns 409. Double clicks are blocked in the form; retries retain the UUID. This prevents retry duplicates, not deliberate repeat participation or submissions from fresh browser sessions. After a network failure, retry unchanged answers first. If an already accepted submission is edited, retain its receipt and delete locally before starting a new evaluation. Damaged JSONL storage causes a safe error requiring local review, rather than silent duplicate insertion.

## Deletion and reports

Save the receipt reference ID. From the project root:

```
venv/bin/python -m src.feedback --delete REFERENCE_UUID
venv/bin/python -m src.analyze_feedback
```

Deletion is local only; there is no public feedback read/delete endpoint. It rewrites the file atomically under the same lock. Delete any local backups separately. Regenerate `feedback/reports/aggregate.json` after deleting responses so aggregates reflect deletion. Set an evaluation retention period before recruiting participants and delete raw feedback/reports when it ends.

The analysis command reports consented response counts, valid counts per rating/helpfulness/correction question, averages, distributions, source-separated summaries, palette usefulness by source/MST/undertone group, optional outfit usefulness and source-specific agreement. Missing values and zero denominators produce counts and null averages, not fabricated values. Malformed JSON lines are counted and skipped. Reports contain no comments, submission IDs or individual records. Optional charts are not generated. Small group aggregates remain local and can be sensitive; do not publish them without disclosure review.

Self-reported corrections are subjective, not scientifically verified ground truth. Agreement is not clinical validity or trained-model accuracy. Manual skin tones never enter automatic agreement denominators. Experimental undertone agreement is separate from model-predicted agreement. Mode grouping uses skin-tone source; undertone source is evaluated independently. Source values are client-reported and not cryptographically bound to an analysis, so this prototype cannot establish trusted model performance. No trained model is assumed. Consent does not authorize training on photographs.

## Suggested user-testing protocol

Recruit consenting adults with varied self-described MST tones, undertones and fashion preferences. Explain voluntary participation, local storage, optional corrections/comments and reference-based deletion. Avoid collecting names or demographic details in feedback comments.

Use participant-authorized images only. Ask each participant to compare upload and selfie workflows, using their own phone/webcam where possible. Try even daylight, indoor diffuse light and a clearly described challenging lighting condition. Face forward and avoid filters; record study conditions separately without identifying participants or photographs. Do not treat repeated sessions as independent people.

Have participants select MST manually while the model is unavailable, optionally compare experimental undertone with manual choice, inspect sampling regions, save a palette, filter garments and generate outfits using stated occasion/style/budget/size preferences. Ask them to explain useful/confusing outcomes before optionally submitting ratings. Never frame manual selection as a prediction success. Include keyboard/mobile usability checks and camera denial/upload fallback. Review counts and missingness before interpreting averages; report limitations from lighting, cameras, subjective taste, catalogue coverage, recruitment and small samples. Only evaluate automatic skin-tone agreement if a real trained model is available and its provenance/version is documented.
