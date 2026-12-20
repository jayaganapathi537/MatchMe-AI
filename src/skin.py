import cv2
import numpy as np


SKIN_ANCHORS = {
    "forehead": [151, 9],
    "left_cheek": [117, 50],
    "right_cheek": [346, 280]
}

MIN_SKIN_PIXELS = 100


def get_skin_mask(img_bgr, pts):

    h, w = img_bgr.shape[:2]

    face_width = np.linalg.norm(
        pts[234] - pts[454]
    )

    radius = max(2, int(face_width * 0.04))

    mask = np.zeros((h, w), dtype=np.uint8)

    # Sample patches using facial landmarks
    for indices in SKIN_ANCHORS.values():

        for index in indices:

            x, y = pts[index].astype(int)

            cv2.circle(
                mask,
                (x, y),
                radius,
                255,
                -1
            )

    return mask


def extract_skin_pixels(img_bgr, pts):

    if (
        not isinstance(img_bgr, np.ndarray)
        or img_bgr.size == 0
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.dtype != np.uint8
    ):
        return None, "Invalid image."

    if (
        not isinstance(pts, np.ndarray)
        or pts.ndim != 2
        or pts.shape[1] != 2
        or len(pts) <= 454
        or not np.isfinite(pts).all()
    ):
        return None, "Invalid facial landmarks."

    mask = get_skin_mask(img_bgr, pts)

    pixels = img_bgr[mask > 0]

    if len(pixels) < MIN_SKIN_PIXELS:
        return None, "Not enough skin pixels."

    return pixels, None


def visualize_skin_regions(img_bgr, pts):

    mask = get_skin_mask(img_bgr, pts)

    overlay = img_bgr.copy()
    overlay[mask > 0] = (0, 255, 0)

    return cv2.addWeighted(
        img_bgr, 0.7,
        overlay, 0.3,
        0
    )