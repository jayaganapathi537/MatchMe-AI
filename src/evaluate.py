from src.ml_schema import audit_dataset, validate_artifact
import argparse
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    ConfusionMatrixDisplay
)


def evaluate_model(model_path, data_path, output_dir, allow_experimental=False):

    # Load our locally trained model
    artifact = joblib.load(model_path)

    validate_artifact(artifact, allow_experimental=allow_experimental)
    model = artifact["model"]
    features = artifact["features"]
    classes = list(range(1, 11)) if artifact.get("experimental_academic") else artifact["classes"]

    df = pd.read_csv(data_path)

    audit = audit_dataset(df)
    if audit["normalization"] != artifact["normalization"]:
        raise ValueError("Evaluation normalization differs from training.")

    required = set(features + ["mst", "split"])

    if not required.issubset(df.columns):
        raise ValueError("Required columns missing.")

    test_df = df[df["split"] == "test"]

    if test_df.empty:
        raise ValueError("Test dataset is empty.")

    development = df[
        df["split"].isin(["train", "val"])
    ]

    # Check test-set leakage
    if "sha256" in df.columns:

        overlap = (
            set(development["sha256"])
            & set(test_df["sha256"])
        )

        if overlap:
            raise ValueError(
                "Duplicate images found in test set."
            )

    if "person_id" in df.columns:

        overlap = (
            set(development["person_id"].dropna())
            & set(test_df["person_id"].dropna())
        )

        if overlap:
            raise ValueError(
                "Identity leakage detected."
            )

    else:
        print("Warning: Identity independence not verified.")

    if set(test_df['sha256'].str.lower()) & set(artifact['development_hashes']):
        raise ValueError('Test images overlap saved development provenance.')
    if 'person_id' in test_df and set(test_df['person_id'].dropna().astype(str).str.strip()) & set(artifact['development_person_ids']):
        raise ValueError('Test identities overlap saved development provenance.')

    X_test = test_df[features].to_numpy(dtype=float)
    y_test = test_df["mst"].to_numpy()

    if not np.isfinite(X_test).all():
        raise ValueError("Invalid test features.")

    if not set(y_test).issubset(set(classes)):
        raise ValueError("Invalid MST labels.")

    if set(y_test) != set(classes):
        print("Warning: Some MST classes are absent.")

    predictions = model.predict(X_test)

    # Classification metrics
    results = {
        "model": artifact["name"],
        "artificial": artifact.get("artificial", False),
        "split_audit": audit,
        "test_samples": len(test_df),

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_test, predictions
            )
        ),

        "macro_precision": float(
            precision_score(
                y_test, predictions,
                labels=classes,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_test, predictions,
                labels=classes,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "macro_f1": float(
            f1_score(
                y_test, predictions,
                labels=classes,
                average="macro",
                zero_division=0
            )
        ),

        "mae": float(
            mean_absolute_error(
                y_test, predictions
            )
        ),

        "off_by_one": float(
            np.mean(
                np.abs(y_test - predictions) <= 1
            )
        ),

        "off_by_two": float(
            np.mean(
                np.abs(y_test - predictions) <= 2
            )
        )
    }

    names = [f"MST-{i}" for i in classes]

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=names,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )

    # Save results
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    with open(
        output / "evaluation.json", "w"
    ) as file:

        json.dump(results, file, indent=4)

    with open(
        output / "evaluation_report.txt", "w"
    ) as file:

        file.write(
            json.dumps(results, indent=4)
        )

        file.write("\n\nClassification Report\n")
        file.write(report)

    pd.DataFrame(
        cm,
        index=names,
        columns=names
    ).to_csv(output / "confusion_matrix.csv")

    # Generate confusion matrix image
    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=names
    ).plot(
        cmap="Blues",
        ax=ax,
        xticks_rotation=45
    )

    plt.title("ARTIFICIAL smoke test - NOT skin tone accuracy" if artifact.get("artificial") else "Skin AI - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        output / "confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)

    print("\nEvaluation Results")

    for key, value in results.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nClassification Report")
    print(report)

    print("\nEvaluation saved to:", output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True
    )

    parser.add_argument(
        "--data",
        default="data/training_dataset.csv"
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    parser.add_argument("--allow-experimental", action="store_true")
    args = parser.parse_args()

    evaluate_model(
        args.model,
        args.data,
        args.output_dir,
        allow_experimental=args.allow_experimental
    )