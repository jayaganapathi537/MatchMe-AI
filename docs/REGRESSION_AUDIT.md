# Match Me! v0.3.0 local academic regression audit

Outcome: functional local manual-profile prototype, with separate frozen research
models. Not a public-deployment approval or validated automatic skin-tone product.

## Executed checks

| Area | Result and evidence |
| --- | --- |
| Software/API | 84 unittest regressions passed, zero skipped, with local OpenGL. Existing ML smoke tests use artificial fixtures and temporary models; no real-data research experiment was retrained. |
| Browser | 44 checks passed in an isolated headless Chrome profile over loopback, with generated pixels, mocked landmarks and synthetic camera devices; no uncaught browser exceptions. |
| Uploads and profiles | PNG/JPEG/WEBP flows, unsupported/oversize/missing uploads, manual MST selection, manual/experimental undertone, invalid-input/no-face errors, profile invalidation and temporary-upload deletion. |
| Camera | No background access; explicit start, JPEG capture, stopped tracks, Retake/Cancel, denied/missing/unsupported errors and late-permission cleanup. Fake-device testing does not verify actual OS permission dialogs or hardware. |
| Palette and visualization | Actual recommendation palette feeds shopping. Opt-in region toggle works; absent visualization without opt-in. Branded PNG verified at 1080x1350 with profile, HEX, recommended and alternative colours; no photograph draw operation in export. |
| Catalogue and outfits | Real fictional catalogue matching/outfit endpoints; filtering, zero-budget empty results, explanations/totals, loading/failure/retry, stale-request cancellation and preference invalidation. No real merchants or live availability. |
| Feedback | Consent unchecked; no automatic submission; explicit submit/retry with stable idempotency reference, source labels and photo/feature exclusion. Synthetic feedback stored only in temporary test directories. |
| Responsive layout | No horizontal overflow at 320, 375, 390, 768 or 1365 CSS pixels. Mobile screenshot inspected; premium beige/ivory/dark-green styling preserved. |
| Accessibility | Exposed interactive controls have accessible names; keyboard navigation/focus checks passed; primary/muted text tested at >=4.5:1 on page background. Analysis, camera startup and feedback loading have status announcements. Not a WCAG conformance or screen-reader certification. |
| Frontend | Vite production build and ESLint passed. |
| Privacy/separation | No live model under models/final; no research model integration. Original ML artifacts/frozen checks preserved. Private/research outputs remain ignored. No participant data accessed. |

Small fixes from the audit: accessible busy/status messaging for analysis, camera
startup and feedback; corrected app copy explaining that research models are
separate and real-world accuracy is unverified. No recommendation algorithms,
feature definitions, model weights or existing manual-profile behavior changed.

## Reproduction

Run all software tests from the project root in the existing environment:

```sh
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/venv/lib/python3.11/site-packages/sklearn/.dylibs"
export MPLCONFIGDIR=/private/tmp/matchme-mpl
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
venv/bin/python -m unittest discover -s tests
npm --prefix frontend run build
npm --prefix frontend run lint
```

MediaPipe/OpenGL tests need a capable local context. A restricted sandbox may
skip the existing blank-image detector test; the completed local audit had no
skips. New application tests use isolated synthetic fixtures.

The optional browser audit requires an installed Chrome and Node with native
WebSocket support; it does not install browser packages or use a personal profile.
Use separate terminals and ensure the three loopback ports are free:

```sh
# API fixture only: mock landmarks and temporary feedback. NEVER real analysis.
venv/bin/python -m tests.browser_audit_server
# Frontend fixture origin:
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5178 --strictPort
# Isolated synthetic camera browser (macOS):
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port=9227 --user-data-dir=/private/tmp/matchme-v030-chrome \
  --use-fake-device-for-media-stream --use-fake-ui-for-media-stream \
  --no-first-run --disable-background-networking about:blank
node tests/browser_audit.mjs
```

The driver redirects API calls only within its isolated page from 8000 to the
fixture server on 8007; production application settings are unchanged. Output
defaults to `/private/tmp/matchme-v030-browser`, containing synthetic screenshots,
PNG and results. Stop the dedicated servers/browser when finished. Never use
these mocked-landmark fixtures to claim genuine face detection or ML accuracy.

## Remaining manual and research requirements

- Test an authorized real photograph and a physical camera on target desktop,
  iOS Safari and Android Chrome, including permission dialogs, cleanup, navigation
  and downloads. No private/participant photograph was used in this audit.
- Check screen-reader announcements, touch/keyboard interaction, zoom/reflow and
  actual device/font rendering. Automated checks cover limited accessibility scope.
- Follow tests/MANUAL_TESTING.md for the complete interactive acceptance checklist.
- Independent human-labelled accuracy is unverified. Obtain applicable institutional
  approval/exemption, consented adult captures, independent raters/adjudication and
  adequate participant-level class/lighting coverage before ML-7 evaluation.
- Source/identity independence, extreme-class support, calibration, domain effects
  and MPS/power-loss recovery remain limitations. Historical MST-E is not a fresh
  tuning benchmark. Keep models out of the styling app pending evaluation.
- Public deployment, commercial use and trademark/domain clearance remain outside
  this local academic checkpoint. Nothing was pushed to a remote.

## Checkpoint scope

Include source/configuration, fictional catalogue, synthetic tests and documentation.
Exclude all data except data/sample_catalogue.json, models/, reports/, feedback/,
photographs, individual metadata, extracted feature files, credentials, dependencies,
archives, caches and temporary artifacts. Exact staged content must be reviewed
before the requested local commit; no force-add of ignored research files.
