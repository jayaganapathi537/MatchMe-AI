import argparse
import json
import joblib
import numpy as np

from pathlib import Path

from src.batch_features import process_image
from src.ml_schema import validate_artifact


class SkinTonePredictor:

    def __init__(self, model_path, allow_experimental=False):

        path = Path(model_path)

        if not path.is_file():
            raise FileNotFoundError(
                "Trained model not found."
            )

        artifact = joblib.load(path)

        validate_artifact(artifact, allow_experimental=allow_experimental)
        self.artificial = artifact.get("artificial", False)
        self.model = artifact["model"]
        self.model_name = artifact["name"]
        self.features = artifact["features"]
        self.classes = artifact["classes"]

        self.normalization = artifact.get(
            "normalization", "none"
        )

    def predict(self, image_path, visualization=None):

        try:

            extracted = process_image(
                Path(image_path),
                method=self.normalization,
                visualization=visualization
            )

            return self.predict_features(extracted)

        except Exception as error:
            return {"success": False, "error": str(error)}

    def predict_features(self, extracted):
        try:
            if set(extracted) != set(self.features):
                raise ValueError("Incompatible numerical feature schema.")
            feature_vector = np.array(
                [extracted[name] for name in self.features],
                dtype=np.float64
            ).reshape(1, -1)

            if not np.isfinite(feature_vector).all():
                raise ValueError("Invalid features.")

            prediction = int(
                self.model.predict(feature_vector)[0]
            )

            if prediction not in self.classes:
                raise ValueError("Invalid model prediction.")

            result = {
                "success": True,
                "artificial": self.artificial,
                "model": self.model_name,
                "skin_tone": f"MST-{prediction}",
                "mst_level": prediction,
                "normalization": self.normalization,
                "features": extracted
            }

            # Include class probabilities when supported
            if hasattr(self.model, "predict_proba"):

                probabilities = self.model.predict_proba(
                    feature_vector
                )[0]

                class_probabilities = {
                    f"MST-{int(label)}": float(probability)

                    for label, probability in zip(
                        self.model.classes_,
                        probabilities
                    )
                }

                result["class_probabilities"] = (
                    class_probabilities
                )

                result["probability_note"] = (
                    "Uncalibrated model probabilities."
                )

            return result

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

    parser.add_argument("--model")
    parser.add_argument("--allow-experimental", action="store_true")

    parser.add_argument(
        "--features-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.features_only:

        try:

            features = process_image(
                Path(args.image),
                method="none"
            )

            result = {
                "success": True,
                "mode": "feature_extraction",
                "features": features
            }

        except Exception as error:

            result = {
                "success": False,
                "error": str(error)
            }

    else:

        if not args.model:
            parser.error(
                "--model is required for prediction."
            )

        predictor = SkinTonePredictor(args.model, allow_experimental=args.allow_experimental)
        result = predictor.predict(args.image)

    print(json.dumps(result, indent=4))