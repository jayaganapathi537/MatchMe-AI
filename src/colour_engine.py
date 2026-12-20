import argparse
import json
import re

from pathlib import Path


RULES_PATH = (
    Path(__file__).resolve().parent.parent
    / "config"
    / "colour_rules.json"
)


class ColourEngine:

    def __init__(self, rules_path=RULES_PATH):

        with open(rules_path, encoding="utf-8") as file:
            self.rules = json.load(file)

    def recommend(self, mst, undertone):

        mst = str(mst).strip().upper()

        if mst.startswith("MST-"):
            mst = mst[4:]

        if not re.fullmatch(r"(10|[1-9])", mst):
            raise ValueError("MST level must be 1 to 10.")

        level = int(mst)

        undertone = str(undertone).strip().lower()

        if undertone not in [
            "warm", "cool", "neutral", "unknown"
        ]:
            raise ValueError("Invalid undertone.")

        # Use versatile palette if undertone is unknown
        palette_family = (
            "neutral"
            if undertone == "unknown"
            else undertone
        )

        palette = self.rules["undertones"][
            palette_family
        ]

        depth = None
        accents = []

        for group, data in self.rules[
            "depth_groups"
        ].items():

            if level in data["levels"]:

                depth = group
                accents = data["accents"]
                break

        if depth is None:
            raise ValueError("Colour palette not configured.")

        recommended = palette["base"] + accents

        return {
            "skin_tone": f"MST-{level}",
            "depth_group": depth,
            "undertone": undertone,
            "palette_family": palette_family,
            "recommended": recommended,
            "alternatives": palette["alternatives"],
            "explanation": palette["reason"],
            "note": (
                "These are optional styling suggestions. "
                "Personal preference comes first."
            )
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mst",
        required=True
    )

    parser.add_argument(
        "--undertone",
        choices=[
            "warm", "cool", "neutral", "unknown"
        ],
        required=True
    )

    args = parser.parse_args()

    engine = ColourEngine()

    result = engine.recommend(
        args.mst,
        args.undertone
    )

    print(json.dumps(result, indent=4))