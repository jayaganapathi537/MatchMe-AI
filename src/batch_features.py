import base64
import argparse
import csv
import hashlib
import cv2
import numpy as np

from pathlib import Path

from src.quality import check_quality
from src.face import get_landmarks
from src.skin import extract_skin_pixels, visualize_skin_regions
from src.features import compute_features
from src.normalize import normalize_image


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

from src.ml_schema import FEATURES as FEATURE_COLUMNS, PREPROCESSING_VERSION


def process_image(path, method, visualization=None):

    img = cv2.imread(str(path))

    if img is None:
        raise ValueError("Unreadable image")

    quality = check_quality(img)

    if not quality["passed"]:
        raise ValueError(
            "; ".join(quality["issues"])
        )

    pts, err = get_landmarks(img)

    if err:
        raise ValueError(err)

    processed = normalize_image(
        img, method=method
    )

    skin, err = extract_skin_pixels(
        processed, pts
    )

    if err:
        raise ValueError(err)

    features = compute_features(skin)

    if visualization is not None:
        annotated = visualize_skin_regions(processed, pts)
        ok, encoded = cv2.imencode(".png", annotated)
        if not ok:
            raise ValueError("Unable to encode skin regions.")
        visualization["image"] = "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")

    return features


def build_dataset(image_dir, output_dir, method):

    root = Path(image_dir).resolve()

    if not root.is_dir():
        raise ValueError("Image directory not found")

    paths = sorted(
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    output = Path(output_dir)

    # Protect existing results from overwriting
    output.mkdir(parents=True, exist_ok=False)

    success = 0
    failed = 0
    duplicates = 0

    seen_hashes = set()

    print("Total images:", len(paths))

    with (
        open(
            output / "features.csv",
            "w", newline=""
        ) as feature_file,

        open(
            output / "failures.csv",
            "w", newline=""
        ) as failure_file
    ):

        writer = csv.DictWriter(
            feature_file,
            fieldnames=[
                "photo_id",
                "sha256",
                "normalization",
                "preprocessing_version",
                *FEATURE_COLUMNS
            ]
        )

        failed_writer = csv.DictWriter(
            failure_file,
            fieldnames=["photo_id", "reason"]
        )

        writer.writeheader()
        failed_writer.writeheader()

        for index, path in enumerate(paths, 1):

            photo_id = path.relative_to(root).as_posix()

            try:

                digest = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                if digest in seen_hashes:

                    duplicates += 1

                    failed_writer.writerow({
                        "photo_id": photo_id,
                        "reason": "Exact duplicate"
                    })

                    continue

                features = process_image(
                    path, method
                )

                writer.writerow({
                    "photo_id": photo_id,
                    "sha256": digest,
                    "normalization": method,
                    "preprocessing_version": PREPROCESSING_VERSION,
                    **features
                })

                seen_hashes.add(digest)

                success += 1

            except Exception as error:

                failed += 1

                failed_writer.writerow({
                    "photo_id": photo_id,
                    "reason": str(error)
                })

            finally:

                if index % 100 == 0:
                    feature_file.flush()
                    failure_file.flush()

                    print(
                        f"Processed {index}/{len(paths)}"
                    )

    print("\nProcessing completed")
    print("Successful:", success)
    print("Failed:", failed)
    print("Duplicates:", duplicates)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-dir",
        default="data/raw"
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    parser.add_argument(
        "--method",
        choices=["none", "gray_world"],
        default="none"
    )

    args = parser.parse_args()

    build_dataset(
        args.image_dir,
        args.output_dir,
        args.method
    )

def extract_manifest(rows, checkpoint_path):
    """Resumable local academic extraction; uses unchanged process_image(none).

    Source eligibility and split assignment are reviewed before calling. A changed
    image hash or metadata record is never silently resumed. Every attempt is
    fsynced, including failures. Nothing is promoted to the live model path.
    """
    import json
    import os
    import time
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    completed = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            record = json.loads(line)
            completed[record['image_path']] = record
    started = time.perf_counter()
    attempted = 0
    output = []
    with checkpoint.open('a', encoding='utf-8') as handle:
        for index, row in enumerate(rows):
            path = Path(row['image_path'])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            old = completed.get(str(path))
            if old:
                if any(old.get(key) != value for key, value in row.items()) or old['sha256'] != digest:
                    raise ValueError('Checkpoint input or provenance changed; use a new run.')
                output.append(old)
                continue
            start = time.perf_counter()
            record = {**row, 'sha256': digest, 'normalization': 'none', 'preprocessing_version': PREPROCESSING_VERSION}
            try:
                record.update(process_image(path, method='none'))
                record['success'] = True
            except Exception as error:
                record.update(success=False, error=f'{type(error).__name__}: {error}')
            record['seconds'] = time.perf_counter()-start
            handle.write(json.dumps(record)+'\n');handle.flush();os.fsync(handle.fileno())
            output.append(record);attempted += 1
            if attempted % 20 == 0 or index == len(rows)-1:
                elapsed = time.perf_counter()-started
                remaining = (len(rows)-index-1)*elapsed/attempted
                print(f'Processed {index+1}/{len(rows)}; elapsed {elapsed:.1f}s; ETA {remaining:.1f}s',flush=True)
    return output
