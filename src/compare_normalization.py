import cv2
import pandas as pd

from pathlib import Path
from src.face import get_landmarks
from src.skin import extract_skin_pixels
from src.normalize import normalize_image
from src.features import compute_features


rows = []

for path in sorted(Path("data/raw").glob("*")):

    if path.suffix.lower() not in (
        ".jpg", ".jpeg", ".png"
    ):
        continue

    img = cv2.imread(str(path))

    if img is None:
        continue

    pts, err = get_landmarks(img)

    if err:
        print(err)
        continue

    for method in ["none", "gray_world"]:

        processed = normalize_image(img, method)

        skin, err = extract_skin_pixels(
            processed, pts
        )

        if err:
            print(err)
            continue

        features = compute_features(skin)

        rows.append({
            "photo": path.stem,
            "method": method,
            **features
        })


df = pd.DataFrame(rows)

print(df[
    ["photo", "method", "L", "a", "b", "ita"]
].to_string(index=False))

df.to_csv(
    "reports/normalization_comparison.csv",
    index=False
)