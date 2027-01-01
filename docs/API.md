# Local API reference

Base URL: `http://127.0.0.1:8000`. Interactive generated OpenAPI documentation is
at `/docs`, with the exact schema at `/openapi.json`. These local prototype routes
have no account/authentication system. Do not expose them as a public service.

| Method / route | Purpose |
| --- | --- |
| `GET /` | Application API identity |
| `GET /api/health` | Manual availability and optional frozen model status |
| `POST /api/analyze` | Validate/process a temporarily held image and issue a proposal |
| `POST /api/profile/confirm` | Verify proposal and generate a confirmed palette |
| `GET /api/products` | Fictional catalogue; optional category/price/size/gender/style filters |
| `POST /api/products/match` | Palette-to-catalogue CIELAB/CIE76 matching |
| `POST /api/products/outfits` | Bounded outfit generation from existing products |
| `POST /api/feedback` | Validated consent-based local feedback receipt |

## Analysis and confirmation

`/api/analyze` uses multipart form data:

- `image`: JPEG, PNG or WEBP; up to 10 MiB and 20 million decoded pixels.
- `analysis_mode`: `manual`, `experimental`, or `legacy` (backward-compatible default).
- `mst`: integer 1–10, required in explicit manual mode; omit in experimental mode.
- `undertone`: optional warm/cool/neutral/unknown manual choice.
- `visualize`: boolean, false by default; annotated pixels returned only when enabled.

The current React frontend explicitly supplies manual/experimental mode. Manual
mode does not load a skin-tone classifier. Experimental mode requires an enabled,
validated local frozen MobileNet checkpoint. Both retain image/face/quality gates.
The response includes profile provenance, recommendation and a short-lived signed
`proposal_token`; experimental responses also include a raw continuous estimate.
This score is not confidence. Images/features/raw estimates remain outside the
shared confirmed browser profile.

`/api/profile/confirm` accepts JSON containing `proposal_token`, integer `mst`
and `undertone` in warm/cool/neutral/unknown. Tokens expire after 15 minutes and
become invalid after process restart. Changed values receive `user_corrected`
provenance. Confirmation uses ColourEngine without a second model prediction.
The response includes the confirmed profile and its actual recommended/alternative
colours. Clients must not invent a token or fabricate a successful analysis.

## Product matching and outfits

A `palette` is a list of 1–50 objects such as `{ "name": "Olive", "hex": "#808000" }`.
Matching accepts optional category, maximum price, size, gender and style filters,
and `max_distance` from 0 to 15 (default 15). Returned products carry nearest palette
colour, CIE76 distance and exact/close/approximate labels. All goods/prices are fictional.

Outfits accept the palette plus occasion (casual/formal/work/festive/any), style
(classic/bold/muted/any), optional gender, category-keyed sizes and maximum total
budget. Up to three valid existing-product combinations are returned with prices,
explanations and a heuristic score. An impossible request returns a truthful empty
result, not invented clothing. See [rule configuration](../config/OUTFIT_RULES.md).

## Feedback and privacy

Feedback requires a client-generated `submission_id` UUID, `consent: true`, Boolean
helpfulness, skin-profile/palette ratings 1–5, profile values and their sources.
Outfit rating, reported corrections, model version and comments are optional;
comments are limited to 500 characters. Unknown fields are rejected. Repeating an
identical submission ID returns the same receipt; conflicting reuse is rejected.
No photograph, landmarks, image hash, filename or raw features are accepted.

Only an accepted status and random reference ID are returned. There is no public
feedback retrieval route. See [storage and local deletion](../config/FEEDBACK_EVALUATION.md).
Do not submit identifying comments or infer complete anonymity.

## Errors and concurrency

Errors use JSON `detail`. Typical statuses are 400 invalid mode/manual input/image,
413 excessive file size, 422 schema/face/quality/expired proposal, 429 busy, 503
unavailable/failed inference and 504 worker timeout. Pydantic validation can return
structured `detail` arrays. Image processing is limited to two concurrent requests;
manual and experimental workers serialize their respective work. These are local
resource limits, not public authentication or robust rate limiting.
