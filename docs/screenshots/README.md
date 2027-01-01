# Academic application screenshots

The 15 numbered PNGs are actual browser captures of the unchanged Match Me!
application, using a consistent **1600×1000 CSS-pixel** desktop viewport at device
scale 1. They have no browser chrome. Only the existing credited Pexels editorial
photography and deterministic artificial image fixtures appear.

## What is and is not being demonstrated

- The uploaded image is an artificial 400×400 RGB field, not a photograph of a
  participant, research image or fabricated human face.
- The isolated loopback fixture injects synthetic spatial landmarks. Face detection
  on real people is **not** demonstrated by these screenshots.
- The genuine frozen MobileNetV3-Small weights process the artificial fixture;
  no model result or API response is invented. An output on artificial pixels is
  not a meaningful skin-tone measurement, scientific evaluation or human accuracy.
- After review, MST-6/warm is deliberately selected as a demonstration correction.
  Palette, clothing and outfit responses are computed by the real existing rules
  and fictional catalogue using that confirmed profile.
- Screenshot 14 shows unchecked feedback consent. No feedback is submitted during
  screenshot capture; the browser regression uses separate temporary storage.
- Pexels people are illustrative editorial images, not analysed subjects and not
  endorsers. See [third-party notices](../../THIRD_PARTY_NOTICES.md).
- `palette-card-example.png` is the actual Canvas-generated 1080×1350 export of the
  confirmed fixture profile, not a desktop screenshot. It contains no photograph.

The [manifest](manifest.json) records the viewport, fixture scope and exact files.
No participant identifiers, filenames, comments, receipts or raw model responses
are saved here. PNGs were optimized losslessly after capture.

## Reproduction

Use the isolated fixture setup in [UI refinement](../UI_REFINEMENT.md): API 8007,
Vite 5178 and a separate fake-camera Chrome CDP instance on 9227. Do not use the
fixture API for real photographs. Keep the original application/API on 5173/8000
separate. The genuine local frozen checkpoint and optional dependencies are needed;
they are intentionally absent from Git.

```sh
node tests/capture_submission_screenshots.mjs
```

Run from the repository root. The script generates its own artificial image and
exports browser pixels; it does not read datasets/private photos or train anything.
A source-only clone must not invent a checkpoint to regenerate AI screenshots.
