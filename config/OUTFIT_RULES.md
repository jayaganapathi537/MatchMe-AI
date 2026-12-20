# Outfit design heuristics

`src/outfit_engine.py` exposes RULES and the occasion/style tag maps. `generate_outfits(..., rules=...)` accepts parameter overrides; API callers cannot change these server settings. These are provisional design choices, not validated aesthetic suitability measurements.

The search retains at most six eligible products per category, sorted by nearest CIE76 palette distance, price and ID. It tests dress bases and top/bottom bases, each with zero or one outerwear item, accessory and footwear item (up to two candidates per optional category). Evaluation stops at 3,000 candidates. This is a bounded approximation, not an exhaustive optimum. The current catalogue contains no footwear; none is synthesized.

Sizes apply only to their named category. Gender accepts matching and unisex items. Occasion is a hard tag filter: casual maps to casual/relaxed; formal to formal/smart/classic; work to work/smart/classic/minimal; festive to festive/bold. The current catalogue has no festive tags, so festive requests return no outfits. Tags and prices remain fictional demonstration data. Style is soft: classic maps to classic/smart, bold to bold, muted to muted/minimal. Missing style tags reduce scores rather than invent compatibility.

At least one base garment must have nearest palette distance <=30. Other pieces may coordinate as neutrals without matching the palette. Neutral means D65 CIELAB chroma <=22. For each garment pair, a neutral earns harmony 0.85; otherwise CIE76 <=25 earns 1, and larger distances earn 0.4 as contrast. A lone dress has harmony 1.

The 0–100 heuristic score weights palette proximity 55%, pair harmony 25%, occasion compatibility 10% and style compatibility 10%. Palette proximity averages max(0, 1-distance/100). Occasion scores 1 after filtering; style scores the fraction of matching tags (1 for any). Required combinations, unique product IDs and the exact decimal budget sum are hard constraints. Price does not otherwise reward expensive or cheap garments.

Ranking uses unrounded scores then product IDs for deterministic ties. Suggestions have distinct base product combinations; products may recur across different suggestions, but never twice inside an outfit. Explanations name the palette anchor and describe pair relationships. The response primary colour is the actual anchor garment colour. Results are capped at three.
