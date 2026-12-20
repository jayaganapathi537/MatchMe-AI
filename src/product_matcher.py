"""Local demonstration catalogue matching using CIE76, sRGB/D65."""
import json
import math
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

HexColour = Annotated[str, Field(pattern=r'^#[0-9a-fA-F]{6}$')]
Category = Literal['tops', 'bottoms', 'dresses', 'outerwear', 'accessories', 'footwear']
Gender = Literal['women', 'men', 'unisex']
CATALOGUE_PATH = Path(__file__).resolve().parent.parent / 'data' / 'sample_catalogue.json'
NOTICE = 'Fictional demonstration products and prices. Not available for purchase.'
THRESHOLD_NOTE = 'Colour-distance thresholds are provisional design choices, not validated fashion suitability measurements.'


class Product(BaseModel):
    model_config = ConfigDict(extra='forbid')
    product_id: str
    name: str
    category: Category
    primary_colour_hex: HexColour
    price: float = Field(ge=0, allow_inf_nan=False)
    currency: Literal['INR']
    gender: Gender
    available_sizes: list[str]
    style_tags: list[str]


class PaletteColour(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    hex: HexColour


class ProductFilters(BaseModel):
    model_config = ConfigDict(extra='forbid')
    category: Category | None = None
    max_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    size: str | None = Field(default=None, max_length=30)
    gender: Gender | None = None
    style: str | None = Field(default=None, max_length=50)


class MatchRequest(ProductFilters):
    palette: list[PaletteColour] = Field(min_length=1, max_length=50)
    max_distance: float = Field(default=15, ge=0, le=15, allow_inf_nan=False)


class MatchedProduct(Product):
    matched_palette_colour: PaletteColour
    delta_e: float
    match_quality: Literal['exact', 'close', 'approximate']


class CatalogueResponse(BaseModel):
    demonstration: bool = True
    notice: str = NOTICE
    products: list[Product]


class MatchResponse(BaseModel):
    demonstration: bool = True
    notice: str = NOTICE
    threshold_note: str = THRESHOLD_NOTE
    max_distance: float
    products: list[MatchedProduct]


def hex_to_rgb(value):
    if not isinstance(value, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', value):
        raise ValueError('HEX colour must use #RRGGBB format.')
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def srgb_to_lab(rgb):
    """Convert 8-bit sRGB to floating-point CIELAB with D65 white."""
    linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in (c / 255 for c in rgb)]
    r, g, b = linear
    xyz = ((.4124564*r + .3575761*g + .1804375*b) / .95047,
           (.2126729*r + .7151522*g + .0721750*b),
           (.0193339*r + .1191920*g + .9503041*b) / 1.08883)
    delta = 6 / 29
    x, y, z = (v ** (1/3) if v > delta**3 else v / (3*delta**2) + 4/29 for v in xyz)
    return (116*y - 16, 500*(x-y), 200*(y-z))


def delta_e(colour_a, colour_b):
    return math.dist(srgb_to_lab(hex_to_rgb(colour_a)), srgb_to_lab(hex_to_rgb(colour_b)))


def load_catalogue(path=CATALOGUE_PATH):
    with open(path, encoding='utf-8') as handle:
        return [Product.model_validate(item) for item in json.load(handle)['products']]


def filter_products(products, filters):
    for product in products:
        if filters.category and product.category != filters.category:
            continue
        if filters.max_price is not None and product.price > filters.max_price:
            continue
        if filters.size and filters.size.casefold() not in [s.casefold() for s in product.available_sizes]:
            continue
        if filters.gender and product.gender not in (filters.gender, 'unisex'):
            continue
        if filters.style and filters.style.casefold() not in [s.casefold() for s in product.style_tags]:
            continue
        yield product


def match_products(products, request):
    matches = []
    for product in filter_products(products, request):
        distance, _, colour = min((delta_e(product.primary_colour_hex, colour.hex), index, colour) for index, colour in enumerate(request.palette))
        if distance <= request.max_distance:
            matches.append(MatchedProduct(**product.model_dump(), matched_palette_colour=colour, delta_e=distance,
                                          match_quality='exact' if distance < 5 else 'close' if distance < 10 else 'approximate'))
    unique = {}
    for product in sorted(matches, key=lambda p: (p.delta_e, p.product_id, p.name)):
        unique.setdefault(product.product_id, product)
    return list(unique.values())
