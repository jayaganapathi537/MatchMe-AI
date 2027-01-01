# Match Me! UI refinement and local model workflow

The existing seven-route React/Vite application is retained. Forest #243D32,
ivory #F6F4EE, charcoal #262622 and muted gold accents use shared design tokens.
Playfair Display and Manrope are locally bundled; Lucide supplies consistent icons.

## Pages

| Route | Refinement |
| --- | --- |
| `/` | Existing hero photograph/headline preserved, visible primary CTA and palette link; duplicated photographic journey removed, three fully linked editorial destinations. |
| `/analysis` | Compact capture → mode/analysis → confirm/correct → reveal flow, upload/drop/camera, manual default, genuine optional model status, truthful loading, Not sure undertone, opt-in regions. |
| `/palette` | Accurate confirmed provenance, six recommended and alternative swatches, single/all HEX copy, selected-colour discover links, photograph-free PNG, edit and outfit actions. |
| `/discover` | Actual palette/selected-colour matching, original garment SVGs, INR sample prices, filters/sort, mobile modal filters, abort/stale handling. |
| `/outfits` | Existing deterministic constraints; compact coordinated garment boards, supported category sizes, loading/retry/empty handling and shared preferences. |
| `/profile` | Session-only profile/provenance, clothing/budget preferences, reset, PNG and consent-based feedback; no new photograph required to edit preferences. |
| `/about` | Academic title, system-flow diagram, exact model/preprocessing description, qualified real research metrics, limitations, citations and current photo credits. |

Shared sticky navigation has active-route indicators, mobile menu, skip link,
keyboard focus and route titles. Task pages use a compact footer; marketing pages
keep the full forest-green footer. Headings scale with clamp and anchor/focus
scroll margins accommodate the sticky header. Reduced-motion CSS disables animation
and transitions. The Vite development overlay is disabled in the normal interface.

Confirmed profile/preferences/outfits live only in React memory. Photographs and
overlays are analysis-page state and disappear on exit; refresh clears the session.
Confirmation invalidates previous outfit results. Corrections call the signed
confirmation API, not the model again. Failed new analysis does not overwrite a
previous confirmed profile. See [model integration](ML_INTEGRATION.md).

## Images and reference swatches

[Shared editorial photo configuration](../frontend/src/components/editorialPhotos.js)
contains Pexels source pages, authors, alt text and crop positions. The hero is
unchanged. Photo credits in About/footer replace outdated Unsplash attribution.
Historical unused photo references remain in the shared configuration/credit record;
none is treated as inventory,
participant imagery or a model result. Stock images load externally with no-referrer;
user photographs are sent only to the local application API. The
[Pexels licence](https://www.pexels.com/license/) allows website imagery; no endorsement
by pictured people is implied. Failed images receive an explicit placeholder.
Catalogue illustrations are original SVG shapes, including scarf, belt, hat, tote
and skirt variants, with actual fictional-product colour values; no stock is claimed.

The existing ten MST swatches are retained as approximate screen references, linked
to [the Monk scale](https://skintone.google/). They are not calibrated reflectance
measurements or independently certified reproductions. Displays and lighting change
their appearance; MST is not an identity, ethnicity or validated fashion suitability
attribute. No new seasonal or personal-colour science is invented.

## Validation and reproduction

The pre-change full backend run passed 84 tests. The final run passed 91 software
tests and 92 current browser checks. Production build and ESLint passed. Tests distinguish software
behavior on artificial images from independently measured real-photo accuracy.

Isolated browser audit (do not use its fixture server for real photographs):

```sh
python -m tests.browser_audit_server
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5178 --strictPort --bypass-lock
# Separate isolated Chrome instance:
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --remote-debugging-port=9227 --user-data-dir=/private/tmp/matchme-integration-chrome \
  --use-fake-ui-for-media-stream --use-fake-device-for-media-stream about:blank
node tests/integration_browser_audit.mjs
```

The audit redirects only its isolated browser's port-8000 requests to the loopback
fixture on 8007. It uses genuine frozen weights, artificial pixels/spatial landmarks,
a fake camera and temporary feedback. It never accesses datasets or participants.
Original earlier audit `tests/redesign_browser_audit.mjs` documents the superseded
three-stage manual design; use `integration_browser_audit.mjs` for current acceptance.
The current runner requires local research weights; synthetic unit tests skip the
genuine-weight check explicitly on source-only clones.

Checks cover all seven routes in empty and populated states, 390/768/1280/1440/1920
widths, confirm/correct, overlay opt-in, PNG 1080×1350/no image draws, selected-colour
transfer, mobile filter modal, real product/outfit endpoints, consented feedback,
route interruption, camera cleanup, history, refresh/privacy and console exceptions.
Additional model unavailable/manual fallback, camera denial/missing/pending permission
and reduced-motion checks are included. Desktop/mobile screenshot captures are
local at `/private/tmp/matchme-integration-browser/`; aggregate timings are under
ignored `reports/ui_integration/`. Visual review checks cropping and spacing as
well as automated document overflow assertions.

Automated focus/modal/label/layout checks target accessible behavior, not WCAG
certification. Physical iOS/Android cameras, screen readers, 200% zoom, browser
clipboard/download permissions and diverse authorized photographs remain manual.
Do not recruit or access evaluation participants without the ML-7 approval protocol.
No commit, push, model training or public deployment is part of this refinement.

Preservation audit rehashed 210 existing experiment files: zero changes. The ML-7
artifact/preprocessing/dependency freeze verification passed. No models/final artifact
was created. Git changes remain uncommitted for review.
