# ML readiness audit

Infrastructure is ready for controlled dataset onboarding, not a claim of trained-model readiness or real skin-tone performance. No real dataset was accessed and no model was installed in models/final. The UI and product features are unchanged.

## Changes and checks

- `ml_schema.py` defines the ordered nine-feature contract, preprocessing version (`skin-patches-v1`), artifact version, seed and dataset audit.
- `build_features.py` now delegates to `batch_features.py`; importing it no longer reads data or writes a CSV. Feature exports include normalization and preprocessing version. Existing feature mathematics, landmarks, quality checks and normalization are unchanged.
- Training requires complete SHA256 provenance, rejects duplicate hashes even within a split, checks every split pair for repeated supplied person IDs, validates all labels/features and accepts only train/val/test. Incomplete/untrusted identity metadata is explicitly reported as unverified. Training and validation must each contain all ten classes. The caller supplies splits; these scripts do not create them.
- Scalers and estimators fit train only. Validation macro F1 selects among Logistic Regression, Random Forest and RBF SVM. Test rows are audited for leakage but never fitted or scored during selection. Selection metrics (`training_results.json`) and metadata (`run_metadata.json`) are separate from held-out evaluation outputs.
- Artifacts record ordered features, classes, normalization, preprocessing/artifact versions, seed, dependency versions, development hashes/IDs, split counts and artificial-data status. Run metadata records all candidate hyperparameters. Prediction/evaluation reject legacy or incompatible contracts instead of assuming defaults. Only load trusted local joblib artifacts: deserialization is executable code.
- Evaluation checks supplied splits plus saved development provenance, preventing a test-only CSV from bypassing train/test duplicate checks. Prediction supports exact-schema numerical dictionaries and the existing image interface. Uncalibrated probabilities are labelled; SVM without predict_proba remains supported. Manual analysis remains separate. The image-analysis pipeline rejects artificial artifacts.

## Validation

Run from the project root:

```
MPLCONFIGDIR=/private/tmp/skin-ai-mpl XDG_CACHE_HOME=/private/tmp/skin-ai-cache PYTHONPYCACHEPREFIX=/private/tmp/skin-ai-pycache venv/bin/python -m unittest discover -s tests -v
npm --prefix frontend run build
npm --prefix frontend run lint
```

`tests/test_ml_readiness.py` generates deterministic ARTIFICIAL numerical features for all ten classes with separate train/validation/test examples. It trains all three families, saves/reloads the winner, evaluates held-out artificial rows and writes metrics/CSV/PNG confusion matrix inside TemporaryDirectory, automatically removed. It tests numerical prediction, a mocked image-extraction interface, no-probability models, schema rejection, missing models, invalid values and duplicate/identity leakage. Artificial metrics are software smoke-test outputs, NEVER evidence of real skin-tone accuracy. No smoke artifact goes into models/final. Validation result: 21 backend tests passed, one existing MediaPipe/OpenGL test skipped; frontend build and lint passed. Existing product tests also run. Real MediaPipe detection can be skipped where macOS OpenGL is unavailable; authorized real-face preprocessing still needs local verification.

## Remaining risks and metadata required

Require authorized access/licensing, image-to-label linkage, MST label provenance and uncertainty, predefined split labels, complete exact-byte hashes, trustworthy pseudonymous person IDs and an explicit identity_trustworthy flag, camera/lighting metadata where permitted, and coverage of all ten classes. Do not use filenames as identity evidence. Byte hashes cannot detect recompressed/cropped duplicates; near-duplicate and session-level leakage require a reviewed dataset curation process. Unknown identities mean person independence cannot be established. Review class imbalance and camera/lighting subgroup coverage before fitting.

The preprocessing version is a maintained contract: bump it whenever extraction/normalization semantics change. Dependency versions are recorded rather than guaranteed portable; use the same pinned environment for reproduction, and record approved dataset version/split manifest externally. Seeded estimators do not guarantee bitwise equality across hardware/library versions. Current probabilities are not calibrated. No accuracy claim, calibration claim, fairness claim or clinical validation follows from synthetic tests. Approved held-out evaluation and real image integration remain pending.

## Starting training after dataset approval

1. Confirm access, consent/licensing and label provenance. Establish immutable person-disjoint train/val/test manifests before experimentation; quarantine test access for final evaluation. Curate exact and near duplicates across all splits. Keep identity mappings private.
2. In the recorded environment, extract each approved split with the SAME method, e.g. `venv/bin/python -m src.build_features --image-dir APPROVED_TRAIN_DIR --output-dir data/approved_features/train --method none`; repeat for val/test into new directories. Both feature CLIs refuse to overwrite output directories.
3. Join each features.csv to its authorized labels/manifest by exact photo_id. Add mst, split, pseudonymous person_id and identity_trustworthy metadata. Preserve sha256, normalization and preprocessing_version. Do not join by ambiguous stems or substitute synthetic rows. Inspect failures and class counts. Save the assembled CSV in an approved local location.
4. Run `venv/bin/python -m src.train --data APPROVED_DATASET.csv --output-dir models/candidate_run_001`. Read identity-independence and split audits, validation metrics and run metadata. Fix curation issues before training; never relax schema checks just to obtain a model.
5. Freeze the selected recipe using validation only. Run `venv/bin/python -m src.evaluate --model models/candidate_run_001/skin_tone_model.joblib --data APPROVED_DATASET.csv --output-dir evaluation/heldout_run_001` once for the frozen decision. Inspect held-out confusion matrix and class/subgroup coverage; do not tune against test results. New selection after test inspection requires a new untouched test set.
6. Verify authorized image extraction/prediction parity, failure behavior and probability wording locally. Only after review should a real compatible model be deliberately promoted to models/final/skin_tone_model.joblib; this audit does not perform promotion.
