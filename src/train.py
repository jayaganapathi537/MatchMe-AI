import argparse
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error
)


from src.ml_schema import FEATURES, CLASSES, PREPROCESSING_VERSION, ARTIFACT_VERSION, SEED, audit_dataset, dependencies

def train_models(data_path, output_dir):

    df = pd.read_csv(data_path)

    audit = audit_dataset(df)
    print("Identity independence:", audit["identity_independence"])

    required = set(FEATURES + ["mst", "split"])

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    if train.empty or val.empty:
        raise ValueError(
            "Training and validation splits are required."
        )

    X_train = train[FEATURES].to_numpy(dtype=float)
    y_train = train["mst"].to_numpy()

    X_val = val[FEATURES].to_numpy(dtype=float)
    y_val = val["mst"].to_numpy()

    if not (
        np.isfinite(X_train).all()
        and np.isfinite(X_val).all()
    ):
        raise ValueError("Invalid numerical features.")

    if (
        set(y_train) != set(CLASSES)
        or set(y_val) != set(CLASSES)
    ):
        raise ValueError(
            "All 10 MST classes must be represented."
        )

    models = {

        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=SEED
            )
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        ),

        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                random_state=SEED,
                class_weight="balanced"
            )
        )
    }

    results = []

    best_model = None
    best_name = None
    best_f1 = -1

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        result = {
            "model": name,
            "artificial": bool("artificial" in df and df["artificial"].eq(True).all()),
            "accuracy": float(
                accuracy_score(y_val, predictions)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_val, predictions
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_val,
                    predictions,
                    labels=CLASSES,
                    average="macro",
                    zero_division=0
                )
            ),
            "mae": float(
                mean_absolute_error(
                    y_val, predictions
                )
            ),
            "off_by_one": float(
                np.mean(
                    np.abs(y_val - predictions) <= 1
                )
            )
        }

        results.append(result)

        print(result)

        if result["macro_f1"] > best_f1:

            best_f1 = result["macro_f1"]
            best_model = model
            best_name = name

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    joblib.dump(
        {
            "model": best_model,
            "name": best_name,
            "features": FEATURES,
            "classes": CLASSES,
            "artifact_version": ARTIFACT_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "normalization": audit['normalization'],
            "random_seed": SEED,
            "dependencies": dependencies(),
            "split_audit": audit,
            "development_hashes": df[df['split'].isin(['train', 'val'])]['sha256'].str.lower().tolist(),
            "development_person_ids": sorted(df[df['split'].isin(['train', 'val'])]['person_id'].dropna().astype(str).str.strip().unique().tolist()) if 'person_id' in df else [],
            "artificial": bool('artificial' in df and df['artificial'].eq(True).all())
        },
        output / "skin_tone_model.joblib"
    )

    with open(
        output / "training_results.json", "w"
    ) as file:

        json.dump(results, file, indent=4)

    with open(output / "run_metadata.json", "w") as file:
        json.dump({"seed": SEED, "dependencies": dependencies(), "split_audit": audit,
                   "selection": "validation macro F1 only; test excluded from fitting and selection",
                   "hyperparameters": {name: model.get_params(deep=True) for name, model in models.items()}}, file, indent=2, default=str)

    print("\nModel comparison:")
    print(pd.DataFrame(results).to_string(index=False))

    print("\nBest model:", best_name)
    print("Validation Macro F1:", best_f1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/training_dataset.csv"
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    args = parser.parse_args()

    train_models(args.data, args.output_dir)