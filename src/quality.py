import cv2
import numpy as np


def check_quality(img_bgr):
    issues = []
    warnings = []

    result = {
        "passed": False,
        "issues": issues,
        "warnings": warnings,
        "blur": None,
        "brightness": None,
        "cast": None
    }

    # Validate image
    if (
        not isinstance(img_bgr, np.ndarray)
        or img_bgr.size == 0
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.dtype != np.uint8
    ):
        issues.append("Invalid or corrupted image.")
        return result

    h, w = img_bgr.shape[:2]

    # Resolution check
    if h < 200 or w < 200:
        issues.append("Image resolution is too low.")

    # Standardize resolution for blur assessment
    scale = min(1.0, 300 / max(h, w))

    resized = cv2.resize(
        img_bgr,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Blur assessment
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if blur < 30:
        issues.append("Photo appears blurry.")

    # Convert to CIELAB
    lab = cv2.cvtColor(
        resized.astype(np.float32) / 255.0,
        cv2.COLOR_BGR2LAB
    )

    brightness = float(lab[..., 0].mean())

    # Colour cast is diagnostic, not a rejection criterion
    cast = float(np.hypot(
        lab[..., 1].mean(),
        lab[..., 2].mean()
    ))

    # Extreme exposure assessment
    shadow_fraction = float(np.mean(gray <= 8))
    highlight_fraction = float(np.mean(gray >= 247))

    if shadow_fraction > 0.65:
        issues.append("Large areas are severely underexposed.")

    if highlight_fraction > 0.65:
        issues.append("Large areas are severely overexposed.")

    # Non-blocking brightness warnings
    if brightness < 30:
        warnings.append("Low overall image brightness.")

    elif brightness > 85:
        warnings.append("High overall image brightness.")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "blur": blur,
        "brightness": brightness,
        "cast": cast,
        "shadow_fraction": shadow_fraction,
        "highlight_fraction": highlight_fraction,
        "width": w,
        "height": h
    }