# Installation and local configuration

Match Me! is a non-commercial academic prototype. The verified setup is macOS on
Apple Silicon, Python 3.11, Node.js and npm. The source does not include research
images or trained weights. Manual mode requires neither. Linux needs compatible
MediaPipe graphics support and wheels. Native Windows is not verified: feedback
uses POSIX `fcntl` locking. Do not claim cross-platform readiness from these tests.

## Install

```sh
git clone https://github.com/jayaganapathi537/MatchMe-AI.git
cd MatchMe-AI
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix frontend ci
```

Use Node 20.19+ in the 20.x line or Node 22.12+ (Vite's documented engine range).
The committed manifests/lockfile record the existing environment. Do not silently
upgrade versions if a platform lacks a compatible wheel; document the environment
and resolve compatibility separately.

## Manual mode: no model artifact

Terminal one:

```sh
venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Terminal two:

```sh
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

Open [Match Me!](http://127.0.0.1:5173). Upload an authorized photograph or explicitly
activate the camera; choose manual mode and an MST reference. Quality, single-face
and skin-sampling checks still apply. Review/correct undertone, then confirm the
profile. `Not sure` uses the neutral palette rules. Manual mode is the initial UI
choice. An unavailable research model does not require a replacement model.

## Optional authorized local AI

Only if the existing genuine frozen ML-7 artifact is already held with applicable
permissions, install the optional environment and restart the backend:

```sh
python -m pip install -r requirements-deep-academic.txt
MATCHME_EXPERIMENTAL_AI=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

The required directory is `models/independent_evaluation/ml7/frozen/`, containing
the original checkpoint and freeze manifest. Do not copy arbitrary weights into
`models/final`, train a substitute, or download data to make the UI appear ready.
The service validates the pinned checkpoint and preprocessing; the user must
still opt in and confirm/correct the result. See [ML integration](ML_INTEGRATION.md).
The optional environment includes `requirements-academic.txt`; these extras are
needed for the full historical research test suite, not ordinary manual use.

## Configuration

| Setting | Default / effect |
| --- | --- |
| `MATCHME_EXPERIMENTAL_AI` | Disabled unless exactly `1`; UI still defaults to manual |
| `MATCHME_MODEL_DIR` | Existing frozen directory; must remain inside local `models/` |
| `MATCHME_ANALYSIS_TIMEOUT` | Experimental worker timeout; default 30 seconds, bounded 1–120 |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` | Use 4 for comparable research benchmarks |
| `config/colour_rules.json` | Existing rule-based palette configuration |
| `data/sample_catalogue.json` | Fictional catalogue, not merchant inventory |
| `config/ml7_approval.example.json` | Pending example only; not evidence of approval |

No API key or secret environment file is needed. Frontend API base is the existing
loopback port 8000. On this Mac, the already installed OpenMP runtime can be selected
without adding dependencies:

```sh
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/venv/lib/python3.11/site-packages/sklearn/.dylibs"
export MPLCONFIGDIR=/private/tmp/matchme-mpl
```

## Validation and operation

```sh
venv/bin/python -m unittest discover -s tests
npm --prefix frontend run build
npm --prefix frontend run lint
```

Full research tests need the optional libraries. A source-only clone explicitly
skips the genuine-weight parity test if the private checkpoint is absent. Test
success on synthetic fixtures is separate from human-labelled model accuracy.
Camera access needs localhost or HTTPS and explicit browser permission. No public
hosting or deployment is provided. Refresh clears the in-memory profile; leaving
camera mode stops its tracks. Stop local servers with Ctrl+C when finished.

See [browser reproduction](UI_REFINEMENT.md), [API reference](API.md),
[research methodology](RESEARCH_METHODOLOGY.md) and [manual checklist](../tests/MANUAL_TESTING.md).
