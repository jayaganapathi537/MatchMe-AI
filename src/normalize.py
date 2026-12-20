import numpy as np


def gray_world(img_bgr, region_mask=None):

    img = img_bgr.astype(np.float32)

    if region_mask is not None:

        pixels = img[region_mask > 0]

    else:

        pixels = img.reshape(-1, 3)

    if pixels.size == 0:
        raise ValueError("No reference pixels available.")

    means = pixels.mean(axis=0)

    # Prevent division by zero
    means = np.maximum(means, 1e-6)

    gains = means.mean() / means

    # Limit excessive colour correction
    gains = np.clip(gains, 0.8, 1.25)

    corrected = np.clip(
        img * gains,
        0,
        255
    )

    return corrected.astype(np.uint8)


def normalize_image(
    img_bgr,
    method="none",
    reference_mask=None
):

    if method == "none":

        return img_bgr.copy()

    elif method == "gray_world":

        return gray_world(img_bgr)

    elif method == "reference":

        if reference_mask is None:
            raise ValueError("Neutral reference required.")

        return gray_world(
            img_bgr,
            region_mask=reference_mask
        )

    else:

        raise ValueError(
            f"Unknown normalization method: {method}"
        )