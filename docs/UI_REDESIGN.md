# Match Me! multi-page frontend redesign

Historical first redesign record. Current four-stage workflow, Pexels credits and
opt-in real model integration supersede earlier descriptions below. See
[UI refinement](UI_REFINEMENT.md) and [model integration](ML_INTEGRATION.md).


The local application now has seven React Router routes. Backend API contracts,
ML training/evaluation logic and research model artifacts are unchanged. No
research model has been enabled for personal styling. Changes are uncommitted.

## Routes

| Route | Experience |
| --- | --- |
| `/` | Editorial landing page, public fashion photograph, illustrative palette, three-step introduction and focused CTA |
| `/analysis` | Photo input/camera, analysis guidance and quality validation, editable profile confirmation |
| `/palette` | Confirmed profile, six recommended swatches, alternatives, HEX copying, PNG export and next steps |
| `/discover` | Palette-matched fictional catalogue, filters, local sorting, garment illustrations, detail modal and loading skeletons |
| `/outfits` | Occasion/style/budget/size/gender preferences and illustrated outfit compositions with explanations |
| `/profile` | Confirmed profile, shared styling preferences, palette export, optional consent-based feedback and clear controls |
| `/about` | Methodology, MST, feature extraction, privacy and honest research evaluation limitations |

An unknown route has a real return-home action. Browser back/forward and direct
route loads work with Vite's SPA fallback. Any future static host needs equivalent
history fallback; no deployment was performed.

## Structure and state

- `frontend/src/App.jsx`: router and providers.
- `layouts/AppLayout.jsx`: shared header, active desktop/mobile navigation,
  route focus/scroll handling and footer.
- `pages/Home.jsx`, `pages/Analysis.jsx`, `pages/Pages.jsx`: page components.
- `components/`: shared buttons/links, headings, modal, empty/error states,
  skeletons, swatches and original demonstration garment illustrations.
- `state/ProfileContext.js`, `state/ProfileProvider.jsx`: in-memory confirmed
  profile, recommendation, shared outfit preferences and completed outfit results.
- `services/api.js`: analysis request service and actionable errors; API base URL
  remains `http://127.0.0.1:8000`.
- Existing camera, palette export, product-filter/matching, outfit and feedback
  components are reused/refactored. No extra state framework is introduced.
- `App.css`, `brand.js`, locally bundled font packages: design tokens, editorial
  typography, responsive layouts, reduced motion and focus styles. Lucide supplies
  icons; React Router supplies routing.

The provider intentionally omits photograph bytes, visualization and extracted
colour diagnostics. Photos exist only in analysis-local state and object URLs are
revoked on replacement/unmount. Camera tracks stop after capture, cancel and route
exit. No application profile/photo is written to localStorage or sessionStorage.
Refresh intentionally clears the profile; protected-purpose pages then show a
useful start-analysis state. There is no fake authentication or saved account.

The three-step analysis needs a user-selected MST reference before calling the
existing endpoint. Profile corrections rerun the existing analysis; confirmation
is blocked until those changes have been applied. A replacement profile does not
overwrite the previous confirmed palette until explicitly confirmed. Visualization
is opt-in and stays on the analysis page. PNG generation still draws profile and
colours only, with exact 1080x1350 dimensions.

Outfit preferences/results are shared between Profile and Outfit Studio. Changes
invalidate old suggestions. Leaving during generation aborts the request and
clears pending state so a return cannot strand a disabled Generate button.

## Visual assets and privacy

Home uses a public externally loaded Unsplash editorial image (asset
`photo-1539109136881-3be0616acf4b`) under the published
[Unsplash licence](https://unsplash.com/license), with an Unsplash link on About.
It is unrelated to user analysis. No source/user photograph is uploaded to that
service. External editorial imagery requires internet access and discloses an
ordinary image request to its provider; `referrerPolicy="no-referrer"` is set.
User photographs continue to go only to the local API. Typography is bundled
locally via Fontsource rather than requested from a remote font API.

Garment illustrations are original SVG colour placeholders. They are explicitly
labelled demonstration illustrations, not product photographs or real inventory.
Products/prices remain fictional, with no merchant or purchase links.

## Validation

- Frontend production build: passed.
- ESLint: passed.
- Existing backend regression suite: 84 passed, zero skipped, using synthetic
  fixtures and temporary test models only; no real experiment retrained.
- `tests/redesign_browser_audit.mjs`: 70 browser assertions passed with no uncaught
  exceptions in isolated Chrome, synthetic pixels, mocked landmarks and fake camera.
- All seven routes checked for horizontal overflow at 320, 390, 768 and 1440px.
- Verified profile persistence across routes, back/forward/direct refresh behavior,
  refresh privacy, manual correction/confirmation, API errors, visualization,
  exact PNG size/photo exclusion, catalogue filtering/sorting/modal/retry/skeletons,
  outfits/regeneration, interrupted-request recovery, consent, upload removal and
  camera stop on capture/route exit.
- Actual rendered desktop Home, mobile Home and Palette screenshots inspected.

To rerun the browser test, use the existing synthetic API fixture on 8007, Vite
on 5178 and isolated fake-camera Chrome CDP on 9227 as described in
`docs/REGRESSION_AUDIT.md`, substituting `node tests/redesign_browser_audit.mjs`.
For Vite versions enforcing a single-project command lock, add `--bypass-lock`
only to that isolated test Vite instance when the normal 5173 server is running.
The earlier `tests/browser_audit.mjs` documents the pre-redesign single-page audit;
use the redesign script for the current route-based interface.

Remaining manual checks: physical camera/OS permissions on target phones,
VoiceOver/TalkBack and keyboard combinations, real-device downloads/clipboard,
network-image fallback and browser font rendering. Automated checks are not WCAG
certification or evidence of human-labelled ML accuracy. Independent human
evaluation still requires institutional review, consent and real annotations.
