import argparse
import json
import numpy as np

from pathlib import Path

from src.batch_features import process_image


def estimate_undertone(features, manual=None):

    if manual in ["warm", "cool", "neutral", "unknown"]:

        return {
            "undertone": manual,
            "source": "user_selected",
            "confidence": "not_applicable"
        }

    a = float(features["a"])
    b = float(features["b"])
    chroma = float(features["chroma"])
    hue = float(features["hue"])

    if not np.isfinite([a, b, chroma, hue]).all():

        return {
            "undertone": "unknown",
            "source": "image_estimate",
            "confidence": "low"
        }

    if chroma < 5 or a <= 0 or b <= 0:

        undertone = "unknown"
        explanation = (
            "The sampled colour is unsuitable "
            "for this experimental heuristic."
        )

    elif hue < 45:

        undertone = "cool"
        explanation = (
            "The sampled pixels appear relatively reddish."
        )

    elif hue > 65:

        undertone = "warm"
        explanation = (
            "The sampled pixels appear relatively yellowish."
        )

    else:

        undertone = "neutral"
        explanation = (
            "The sampled colour lies between the "
            "provisional warm and cool boundaries."
        )

    return {
        "undertone": undertone,
        "source": "experimental_image_heuristic",
        "confidence": "low",
        "hue": hue,
        "chroma": chroma,
        "lab_a": a,
        "lab_b": b,
        "explanation": explanation,
        "requires_confirmation": True,
        "disclaimer": (
            "This is an experimental styling suggestion. "
            "Lighting, makeup and camera processing "
            "can affect the result."
        )
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True
    )

    parser.add_argument(
        "--manual",
        choices=["warm", "cool", "neutral"]
    )

    args = parser.parse_args()

    try:

        features = process_image(
            Path(args.image),
            method="none"
        )

        result = estimate_undertone(
            features,
            manual=args.manual
        )

    except Exception as error:

        result = {
            "success": False,
            "error": str(error)
        }

    print(json.dumps(result, indent=4))