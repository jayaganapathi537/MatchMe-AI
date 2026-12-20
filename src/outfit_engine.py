"""Bounded, deterministic outfit suggestions. All scoring is a design heuristic."""
from itertools import combinations, product
from decimal import Decimal
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field
from src.product_matcher import Product, PaletteColour, Category, Gender, NOTICE, delta_e, srgb_to_lab, hex_to_rgb

# Tunable design parameters, not measured aesthetic suitability.
RULES = {
    'per_category_limit': 6, 'optional_limit': 2, 'max_candidates': 3000,
    'palette_anchor_distance': 30., 'neutral_chroma': 22.,
    'similar_distance': 25., 'neutral_pair_score': .85,
    'contrast_pair_score': .4,
    'weights': {'palette': .55, 'harmony': .25, 'occasion': .1, 'style': .1},
}
OCCASION_TAGS = {
    'casual': {'casual', 'relaxed'}, 'formal': {'formal', 'smart', 'classic'},
    'work': {'work', 'smart', 'classic', 'minimal'}, 'festive': {'festive', 'bold'},
}
STYLE_TAGS = {'classic': {'classic', 'smart'}, 'bold': {'bold'}, 'muted': {'muted', 'minimal'}}


class OutfitRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    palette: list[PaletteColour] = Field(min_length=1, max_length=50)
    occasion: Literal['casual', 'formal', 'work', 'festive', 'any'] = 'any'
    style: Literal['classic', 'bold', 'muted', 'any'] = 'any'
    gender: Gender | None = None
    sizes: dict[Category, Annotated[str, Field(min_length=1, max_length=30, pattern=r'\S')]] = Field(default_factory=dict, max_length=6)
    max_budget: float | None = Field(default=None, ge=0, allow_inf_nan=False)



class Outfit(BaseModel):
    name: str
    products: list[Product]
    total_price: float
    currency: Literal['INR'] = 'INR'
    primary_colour: PaletteColour
    colour_harmony_explanation: str
    occasion: str
    style: str
    heuristic_match_score: float


class OutfitResponse(BaseModel):
    demonstration: bool = True
    notice: str = NOTICE
    score_note: str = 'Heuristic score out of 100; not scientifically validated fashion suitability.'
    outfits: list[Outfit]
    message: str


def generate_outfits(products, request, rules=None):
    settings = {**RULES, **(rules or {})}
    distances, nearest, neutrals, tags = {}, {}, {}, {}
    groups = {category: [] for category in ('tops', 'bottoms', 'dresses', 'outerwear', 'accessories', 'footwear')}
    seen = set()
    for item in sorted(products, key=lambda p: p.product_id):
        if item.product_id in seen:
            continue
        seen.add(item.product_id)
        item_tags = {tag.casefold() for tag in item.style_tags}
        size = request.sizes.get(item.category)
        if size and size.casefold() not in {s.casefold() for s in item.available_sizes}:
            continue
        if request.gender and item.gender not in (request.gender, 'unisex'):
            continue
        if request.occasion != 'any' and not item_tags & OCCASION_TAGS[request.occasion]:
            continue
        distance, index = min((delta_e(item.primary_colour_hex, colour.hex), i) for i, colour in enumerate(request.palette))
        distances[item.product_id], nearest[item.product_id] = distance, request.palette[index]
        _, a, b = srgb_to_lab(hex_to_rgb(item.primary_colour_hex))
        neutrals[item.product_id] = (a*a + b*b)**.5 <= settings['neutral_chroma']
        tags[item.product_id] = item_tags
        groups[item.category].append(item)
    for category in groups:
        groups[category] = sorted(groups[category], key=lambda p: (distances[p.product_id], p.price, p.product_id))[:settings['per_category_limit']]
    bases = [(dress,) for dress in groups['dresses']] + list(product(groups['tops'], groups['bottoms']))
    optional = [[None] + groups[category][:settings['optional_limit']] for category in ('outerwear', 'accessories', 'footwear')]
    ranked, evaluated = [], 0
    for base in bases:
        for extras in product(*optional):
            evaluated += 1
            if evaluated > settings['max_candidates']:
                break
            items = base + tuple(p for p in extras if p is not None)
            if len({p.product_id for p in items}) != len(items):
                continue
            anchor = min(base, key=lambda p: (distances[p.product_id], p.product_id))
            if distances[anchor.product_id] > settings['palette_anchor_distance']:
                continue
            total = sum((Decimal(str(p.price)) for p in items), Decimal(0))
            if request.max_budget is not None and total > Decimal(str(request.max_budget)):
                continue
            pair_scores, relations = [], []
            for first, second in combinations(items, 2):
                distance = delta_e(first.primary_colour_hex, second.primary_colour_hex)
                if neutrals[first.product_id] or neutrals[second.product_id]:
                    pair_scores.append(settings['neutral_pair_score'])
                    relations.append(f'{first.name} and {second.name} use a low-chroma neutral to balance colour.')
                elif distance <= settings['similar_distance']:
                    pair_scores.append(1.)
                    relations.append(f'{first.name} and {second.name} share similar colours (ΔE {distance:.1f}).')
                else:
                    pair_scores.append(settings['contrast_pair_score'])
                    relations.append(f'{first.name} and {second.name} create colour contrast (ΔE {distance:.1f}).')
            palette_score = sum(max(0., 1 - distances[p.product_id]/100) for p in items)/len(items)
            style_score = 1. if request.style == 'any' else sum(bool(tags[p.product_id] & STYLE_TAGS[request.style]) for p in items)/len(items)
            metrics = {'palette': palette_score, 'harmony': sum(pair_scores)/len(pair_scores) if pair_scores else 1., 'occasion': 1., 'style': style_score}
            weights = settings['weights']
            score = 100 * sum(metrics[key]*weight for key, weight in weights.items()) / sum(weights.values())
            colour = nearest[anchor.product_id]
            explanation = f'{anchor.name} ({anchor.primary_colour_hex}) is nearest to {colour.name} ({colour.hex}), ΔE {distances[anchor.product_id]:.1f}. '
            explanation += ' '.join(relations[:3]) if relations else 'The dress supplies the complete base outfit.'
            if request.occasion != 'any':
                explanation += f' All pieces carry tags mapped to {request.occasion}.'
            if request.style != 'any':
                aligned = [p.name for p in items if tags[p.product_id] & STYLE_TAGS[request.style]]
                explanation += f' {request.style.title()} tag alignment: ' + (', '.join(aligned) if aligned else 'none; this preference lowers the score') + '.'
            outfit = Outfit(name=f'{anchor.name} coordination', products=list(items), total_price=float(total), primary_colour=PaletteColour(name=anchor.name, hex=anchor.primary_colour_hex), colour_harmony_explanation=explanation, occasion=request.occasion, style=request.style, heuristic_match_score=round(score, 2))
            ranked.append((score, tuple(p.product_id for p in base), tuple(p.product_id for p in items), outfit))
        if evaluated > settings['max_candidates']:
            break
    # Distinct base garments prevent three accessory-only variations of one look.
    selected, used_bases = [], set()
    for _, base_ids, _, outfit in sorted(ranked, key=lambda row: (-row[0], row[2])):
        if base_ids in used_bases:
            continue
        used_bases.add(base_ids)
        selected.append(outfit)
        if len(selected) == 3:
            break
    return OutfitResponse(outfits=selected, message='Up to three distinct base outfits from a bounded search.' if selected else 'No complete outfits meet the palette, size, occasion and budget constraints. Try relaxing preferences.')
