# Skin AI

Skin AI is the underlying academic technical project for **Match Me!**, a local consumer prototype for personalized colour palettes and fictional fashion/outfit recommendations.

**match me!** — Your colours. Your style. Your match.

Match Me! is a provisional product name pending trademark and domain clearance. No clearance or domain ownership is claimed. The academic project title remains Skin AI; Python packages, datasets, models and technical paths retain their existing names.

The prototype includes FastAPI analysis, React/Vite upload and camera capture, manual MST selection, experimental undertone estimation, optional skin-region visualization, PNG palette export, a fictional catalogue, outfit heuristics and consent-based local feedback. Automatic classification requires an approved trained model; synthetic smoke tests do not establish real skin-tone accuracy.

Run locally from the project root:

```
venv/bin/uvicorn src.api:app --reload
npm --prefix frontend run dev
```

Use separate terminals. Camera access requires localhost or HTTPS. Keep this prototype local pending a separate security/privacy review. Products and INR prices are fictional demonstration data, not live purchase offers. No external shopping or image-processing services are used.

See [ML readiness](ML_READINESS.md), [feedback/privacy evaluation](config/FEEDBACK_EVALUATION.md), [outfit heuristics](config/OUTFIT_RULES.md) and the [manual checklist](tests/MANUAL_TESTING.md).

## Match Me v0.1.0 MVP checkpoint

This functional academic MVP supports **manual skin tone selection**, **experimental undertone estimation**, and **fictional fashion catalogue recommendations** alongside camera/upload, visualization, palette download, outfit generation and optional feedback.

**Real ML training, final model evaluation and public deployment remain pending.** Synthetic infrastructure tests are not real skin-tone accuracy. The local Git checkpoint includes source, configuration, synthetic tests, fictional catalogue data and documentation only. Private images, research datasets/metadata, feedback, secrets, dependency directories, generated models and reports are excluded. Local backup source snapshots are retained on disk but excluded from the checkpoint. No remote publication is part of this checkpoint.

Follow `tests/MANUAL_TESTING.md` before treating the MVP as manually verified. This checkpoint does not represent completed trademark/domain clearance, dataset approval or public-deployment review.
