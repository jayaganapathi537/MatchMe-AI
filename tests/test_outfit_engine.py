import unittest
from fastapi.testclient import TestClient
from src.api import app
from src.outfit_engine import OutfitRequest, OutfitResponse, generate_outfits
from src.product_matcher import load_catalogue, delta_e


class OutfitTests(unittest.TestCase):
    def setUp(self):
        self.products = load_catalogue()
        self.request = OutfitRequest(palette=[{'name': 'Ivory', 'hex': '#FFFFF0'}, {'name': 'Teal', 'hex': '#008080'}])

    def test_valid_categories_prices_palette_and_determinism(self):
        result = generate_outfits(self.products + self.products, self.request)
        self.assertTrue(result.outfits)
        self.assertLessEqual(len(result.outfits), 3)
        bases = set()
        for outfit in result.outfits:
            categories = [p.category for p in outfit.products]
            self.assertTrue(('dresses' in categories and 'tops' not in categories and 'bottoms' not in categories) or ('tops' in categories and 'bottoms' in categories and 'dresses' not in categories))
            self.assertEqual(len(categories), len(set(categories)))
            self.assertEqual(len(outfit.products), len({p.product_id for p in outfit.products}))
            self.assertAlmostEqual(outfit.total_price, sum(p.price for p in outfit.products))
            base = tuple(p.product_id for p in outfit.products if p.category in ('tops', 'bottoms', 'dresses'))
            self.assertNotIn(base, bases)
            bases.add(base)
            self.assertTrue(any(delta_e(p.primary_colour_hex, colour.hex) <= 30 for p in outfit.products if p.category in ('tops', 'bottoms', 'dresses') for colour in self.request.palette))
        self.assertEqual(result, generate_outfits(list(reversed(self.products)), self.request))

    def test_budget(self):
        for budget in (0, 1000, 3000):
            result = generate_outfits(self.products, self.request.model_copy(update={'max_budget': budget}))
            self.assertTrue(all(p.total_price <= budget for p in result.outfits))
            if budget == 0:
                self.assertEqual(result.outfits, [])

    def test_sizes_occasion_and_gender(self):
        request = self.request.model_copy(update={'occasion': 'casual', 'sizes': {'tops': 'M', 'bottoms': 'L', 'dresses': 'M'}, 'gender': 'men'})
        result = generate_outfits(self.products, request)
        self.assertTrue(result.outfits)
        for outfit in result.outfits:
            for p in outfit.products:
                self.assertTrue(set(p.style_tags) & {'casual', 'relaxed'})
                self.assertIn(p.gender, ('men', 'unisex'))
                if p.category in request.sizes:
                    self.assertIn(request.sizes[p.category], p.available_sizes)
        request = self.request.model_copy(update={'sizes': {'tops': 'XXXL', 'bottoms': 'XXXL', 'dresses': 'XXXL'}})
        self.assertEqual(generate_outfits(self.products, request).outfits, [])

    def test_empty_insufficient_and_optional_footwear(self):
        self.assertEqual(generate_outfits([], self.request).outfits, [])
        self.assertEqual(generate_outfits([p for p in self.products if p.category == 'tops'], self.request).outfits, [])
        self.assertEqual(generate_outfits(self.products, self.request.model_copy(update={'occasion': 'festive'})).outfits, [])
        # Optional footwear is accepted when supplied, never invented for this catalogue.
        shoe = self.products[0].model_copy(update={'product_id': 'test-shoe', 'category': 'footwear'})
        result = generate_outfits(self.products + [shoe], self.request)
        self.assertTrue(all(p in self.products + [shoe] for o in result.outfits for p in o.products))

    def test_neutral_coordination(self):
        top = self.products[0].model_copy(update={'primary_colour_hex': '#FF0000'})
        bottom = self.products[6].model_copy(update={'primary_colour_hex': '#808080'})
        request = OutfitRequest(palette=[{'name': 'Red', 'hex': '#FF0000'}])
        result = generate_outfits([top, bottom], request)
        self.assertEqual(len(result.outfits), 1)
        self.assertIn('neutral', result.outfits[0].colour_harmony_explanation)
        self.assertGreater(delta_e(bottom.primary_colour_hex, '#FF0000'), 30)

    def test_api_validation(self):
        client = TestClient(app)
        payload = self.request.model_dump()
        response = client.post('/api/products/outfits', json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(OutfitResponse.model_validate(response.json()).outfits)
        for changes in ({'palette': []}, {'occasion': 'party'}, {'style': 'unknown'}, {'max_budget': -1}, {'gender': 'bad'}, {'sizes': {'hats': 'M'}}, {'sizes': {'tops': ''}}, {'palette': [{'name': 'Bad', 'hex': '#XYZXYZ'}]}):
            self.assertEqual(client.post('/api/products/outfits', json={**payload, **changes}).status_code, 422)
