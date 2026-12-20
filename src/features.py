import cv2
import numpy as np


def compute_features(skin_bgr):

    if (
        not isinstance(skin_bgr, np.ndarray)
        or skin_bgr.ndim != 2
        or skin_bgr.shape[1] != 3
        or len(skin_bgr) < 10
        or skin_bgr.dtype != np.uint8
    ):
        raise ValueError("Invalid skin pixel array.")

    # Convert BGR skin pixels to CIELAB
    pixels = skin_bgr.reshape(-1, 1, 3)
    pixels = pixels.astype(np.float32) / 255.0

    lab = cv2.cvtColor(
        pixels,
        cv2.COLOR_BGR2LAB
    ).reshape(-1, 3)

    # Remove invalid values
    lab = lab[np.isfinite(lab).all(axis=1)]

    if len(lab) < 10:
        raise ValueError("Not enough valid LAB pixels.")

    # Reduce extreme shadows and highlights
    lower = np.percentile(lab[:, 0], 10)
    upper = np.percentile(lab[:, 0], 95)

    keep = (
        (lab[:, 0] >= lower)
        & (lab[:, 0] <= upper)
    )

    clean_lab = lab[keep]

    # Prevent empty or insufficient samples
    if len(clean_lab) < 10:
        clean_lab = lab

    L, a, b = clean_lab.T

    Lm = float(np.median(L))
    am = float(np.median(a))
    bm = float(np.median(b))

    # Prevent an unstable ratio near zero
    denominator = np.copysign(
        max(abs(am), 1.0), am
    )

    features = {
        "L": Lm,
        "a": am,
        "b": bm,

        "hue": float(np.degrees(
            np.arctan2(bm, am)
        )),

        "chroma": float(
            np.hypot(am, bm)
        ),

        "ita": float(np.degrees(
            np.arctan2(Lm - 50, bm)
        )),

        "ba_ratio": float(bm / denominator),

        "a_std": float(a.std()),

        "b_std": float(b.std())
    }

    if not np.isfinite(list(features.values())).all():
        raise ValueError("Invalid colour features.")

    return features