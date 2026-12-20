import argparse
import json

from pathlib import Path

from src.batch_features import process_image
from src.predict import SkinTonePredictor
from src.undertone import estimate_undertone
from src.colour_engine import ColourEngine


def analyze_image(
    image_path,
    model_path=None,
    manual_mst=None,
    manual_undertone=None,
    visualize=False
):

    try:

        visualization = {} if visualize else None

        if manual_mst is not None:

            if not 1 <= manual_mst <= 10:
                raise ValueError(
                    "MST level must be between 1 and 10."
                )

            # Manual mode works without a trained model
            features = process_image(
                Path(image_path),
                method="none",
                visualization=visualization
            )

            skin_tone = f"MST-{manual_mst}"
            tone_source = "user_selected"

            probabilities = None

        elif model_path is not None:

            # Automatic ML mode
            predictor = SkinTonePredictor(model_path)

            if predictor.artificial:
                raise ValueError("Artificial smoke-test models cannot be used for image analysis.")

            prediction = predictor.predict(
                image_path, visualization=visualization
            )

            if not prediction["success"]:
                return prediction

            skin_tone = prediction["skin_tone"]
            features = prediction["features"]
            tone_source = "model_prediction"

            probabilities = prediction.get(
                "class_probabilities"
            )

        else:

            raise ValueError(
                "A trained model or manual MST level is required."
            )

        # Undertone estimation or manual selection
        undertone_result = estimate_undertone(
            features,
            manual=manual_undertone
        )

        # Generate personalized palette
        engine = ColourEngine()

        recommendation = engine.recommend(
            skin_tone,
            undertone_result["undertone"]
        )

        # Complete result
        return {
            "success": True,

            "mode": (
                "manual_tone"
                if manual_mst is not None
                else "automatic_tone"
            ),

            "skin_profile": {
                "skin_tone": skin_tone,
                "tone_source": tone_source,
                "undertone": undertone_result,
                "class_probabilities": probabilities,
                **({"probability_note": "Uncalibrated model probabilities; not verified confidence."} if probabilities is not None else {})
            },

            **({"visualization": visualization["image"]} if visualize else {}),

            "features": features,

            "recommendation": recommendation
        }

    except Exception as error:

        return {
            "success": False,
            "error": str(error)
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--model")

    mode.add_argument(
        "--mst",
        type=int,
        choices=range(1, 11)
    )

    parser.add_argument(
        "--undertone",
        choices=["warm", "cool", "neutral"]
    )

    args = parser.parse_args()

    result = analyze_image(
        image_path=args.image,
        model_path=args.model,
        manual_mst=args.mst,
        manual_undertone=args.undertone
    )

    print(json.dumps(result, indent=4))