import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from fastapi.testclient import TestClient
from src.api import app
from src.feedback import FeedbackRequest, store_feedback, delete_feedback
from src.analyze_feedback import analyze_records


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.client = TestClient(app)
        self.payload = dict(submission_id=str(uuid4()), consent=True, helpful=True,
                            skin_profile_rating=4, palette_rating=5, skin_tone='MST-5',
                            tone_source='manual', undertone='warm', undertone_source='experimental')
        patcher = patch('src.feedback.FEEDBACK_DIR', self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_consent_and_validation(self):
        for changes in ({'consent': False}, {'consent': 'true'}, {'skin_profile_rating': 0}, {'palette_rating': 6}, {'outfit_rating': 2.5}, {'comments': 'x'*501}, {'raw_image': 'data:image/png;base64,private'}, {'skin_tone': 'MST-11'}):
            self.assertEqual(self.client.post('/api/feedback', json={**self.payload, **changes}).status_code, 422)
        body = {**self.payload}
        del body['consent']
        self.assertEqual(self.client.post('/api/feedback', json=body).status_code, 422)
        self.assertFalse((self.path / 'responses.jsonl').exists())

    def test_submission_optional_allowlist_and_delete(self):
        body = {**self.payload, 'outfit_rating': 3, 'reported_skin_tone': 'MST-6', 'reported_undertone': 'not sure', 'comments': 'Useful palette'}
        response = self.client.post('/api/feedback', json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(set(response.json()), {'reference_id', 'status'})
        record = json.loads((self.path / 'responses.jsonl').read_text())
        self.assertEqual(set(record), set(FeedbackRequest.model_fields) | {'reference_id', 'timestamp'})
        self.assertNotIn('image', json.dumps(record))
        self.assertNotIn('features', record)
        self.assertTrue(delete_feedback(response.json()['reference_id'], self.path))
        self.assertEqual((self.path / 'responses.jsonl').read_text(), '')

    def test_duplicate_concurrent_and_conflict(self):
        payload = FeedbackRequest(**self.payload)
        with ThreadPoolExecutor(max_workers=8) as pool:
            receipts = list(pool.map(lambda _: store_feedback(payload, self.path), range(16)))
        self.assertEqual(len({r.reference_id for r in receipts}), 1)
        self.assertEqual(len((self.path / 'responses.jsonl').read_text().splitlines()), 1)
        self.assertEqual(self.client.post('/api/feedback', json=self.payload).json()['reference_id'], str(receipts[0].reference_id))
        self.assertEqual(self.client.post('/api/feedback', json={**self.payload, 'helpful': False}).status_code, 409)

    def test_empty_and_missing_analysis(self):
        report = analyze_records([])
        self.assertEqual(report['total_responses'], 0)
        self.assertIsNone(report['overall']['ratings']['palette_rating']['average'])
        report = analyze_records([{'consent': True}, {}, None, {'consent': False}])
        self.assertEqual(report['total_responses'], 1)
        self.assertEqual(report['overall']['helpfulness']['valid_responses'], 0)

    def test_manual_and_automatic_separated(self):
        manual = {**self.payload, 'reported_skin_tone': 'MST-5', 'comments': 'Never export this text'}
        automatic = {**manual, 'tone_source': 'model-predicted', 'reported_skin_tone': 'MST-6'}
        report = analyze_records([manual, automatic])
        self.assertEqual(report['by_tone_source']['manual']['responses'], 1)
        self.assertEqual(report['by_tone_source']['model-predicted']['responses'], 1)
        self.assertEqual(report['overall']['skin_tone_model_agreement']['comparable_responses'], 1)
        self.assertEqual(report['overall']['skin_tone_model_agreement']['agreement_percentage'], 0)
        self.assertNotIn('Never export this text', json.dumps(report))
        self.assertNotIn('submission_id', json.dumps(report))
