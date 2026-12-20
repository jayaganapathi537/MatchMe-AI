import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.api import app
from src.product_matcher import (
    Product, MatchRequest, MatchResponse, CatalogueResponse, delta_e,
    hex_to_rgb, srgb_to_lab, match_products, load_catalogue,
)


class ProductMatchingTests(unittest.TestCase):
    def setUp(self):
        self.products = load_catalogue()
        self.client = TestClient(app)

    def test_identical_symmetry_and_reference_lab(self):
        self.assertEqual(delta_e('#123456', '#123456'), 0)
        self.assertAlmostEqual(delta_e('#123456', '#ABCDEF'), delta_e('#ABCDEF', '#123456'))
        for actual, expected in zip(srgb_to_lab((255, 0, 0)), (53.2408, 80.0925, 67.2032)):
            self.assertAlmostEqual(actual, expected, places=3)
        self.assertEqual(srgb_to_lab((0, 0, 0)), (0, 0, 0))

    def test_invalid_hex(self):
        for value in ('red', '#FFF', '#GG0000', '123456', None):
            with self.assertRaises(ValueError):
                hex_to_rgb(value)

    def test_nearest_threshold_dedup_and_order(self):
        request = MatchRequest(palette=[{'name': 'Black', 'hex': '#000000'}, {'name': 'Ivory', 'hex': '#FFFFF0'}])
        output = match_products(self.products + self.products, request)
        self.assertEqual(len(output), len({p.product_id for p in output}))
        self.assertEqual([p.delta_e for p in output], sorted(p.delta_e for p in output))
        ivory = next(p for p in output if p.product_id == 'demo-001')
        self.assertEqual(ivory.matched_palette_colour.name, 'Ivory')
        self.assertEqual(ivory.match_quality, 'exact')
        self.assertEqual(ivory.delta_e, 0)
        exact = match_products(self.products, request.model_copy(update={'max_distance': 0}))
        self.assertTrue(exact)
        self.assertTrue(all(p.delta_e == 0 for p in exact))

    def test_quality_boundaries(self):
        request = MatchRequest(palette=[{'name': 'Ivory', 'hex': '#FFFFF0'}])
        for distance, label in ((0, 'exact'), (4.99, 'exact'), (5, 'close'), (9.99, 'close'), (10, 'approximate'), (15, 'approximate'), (15.01, None)):
            with patch('src.product_matcher.delta_e', return_value=distance):
                result = match_products(self.products[:1], request)
                self.assertEqual(result[0].match_quality if result else None, label)

    def test_filters(self):
        base = {'palette': [{'name': 'Ivory', 'hex': '#FFFFF0'}], 'category': 'tops', 'max_price': 500, 'size': 'm', 'gender': 'men', 'style': 'CASUAL'}
        self.assertEqual([p.product_id for p in match_products(self.products, MatchRequest(**base))], ['demo-001'])
        for key, value in [('category', 'dresses'), ('max_price', 0), ('size', 'XXXL'), ('style', 'sporty'), ('gender', 'women')]:
            changes = {**base, key: value}
            if key == 'gender':
                # Unisex garments are included for women and men.
                self.assertTrue(match_products(self.products, MatchRequest(**changes)))
            else:
                self.assertEqual(match_products(self.products, MatchRequest(**changes)), [])

    def test_api_validation_and_response(self):
        response = self.client.get('/api/products')
        self.assertEqual(response.status_code, 200)
        catalogue = CatalogueResponse.model_validate(response.json())
        self.assertGreaterEqual(len(catalogue.products), 24)
        response = self.client.post('/api/products/match', json={'palette': [{'name': 'Ivory', 'hex': '#FFFFF0'}]})
        self.assertEqual(response.status_code, 200)
        matches = MatchResponse.model_validate(response.json())
        self.assertTrue(matches.demonstration)
        self.assertTrue(matches.products)
        for body in ({'palette': []}, {'palette': [{'name': 'Bad', 'hex': 'red'}]}, {'palette': [{'name': 'OK', 'hex': '#123456'}], 'max_price': -1}, {'palette': [{'name': 'OK', 'hex': '#123456'}], 'max_distance': 16}):
            self.assertEqual(self.client.post('/api/products/match', json=body).status_code, 422)
        self.assertEqual(self.client.get('/api/products?category=invalid').status_code, 422)
        with patch('src.api.load_catalogue', side_effect=OSError):
            self.assertEqual(self.client.get('/api/products').status_code, 503)
