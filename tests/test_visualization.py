import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.batch_features import process_image


class VisualizationTests(unittest.TestCase):
    def test_same_features_and_one_detection(self):
        image = np.random.default_rng(7).integers(70, 190, (400, 400, 3), dtype=np.uint8)
        points = np.full((468, 2), 200., dtype=float)
        points[234] = [50, 200]
        points[454] = [350, 200]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.png'
            cv2.imwrite(str(path), image)
            with patch('src.batch_features.check_quality', return_value={'passed': True}), patch('src.batch_features.get_landmarks', return_value=(points, None)) as detection:
                plain = process_image(path, 'none')
                detection.reset_mock()
                output = {}
                annotated = process_image(path, 'none', visualization=output)
                self.assertEqual(plain, annotated)
                detection.assert_called_once()
                self.assertTrue(output['image'].startswith('data:image/png;base64,'))

    def test_real_detector_rejects_synthetic_blank(self):
        from src.face import get_landmarks
        try:
            points, error = get_landmarks(np.full((400, 400, 3), 128, np.uint8))
        except RuntimeError as error:
            if "NSOpenGLPixelFormat" in str(error):
                self.skipTest("MediaPipe OpenGL context unavailable in this environment")
            raise
        self.assertIsNone(points)
        self.assertEqual(error, "No face found.")

    def test_api_opt_in_and_errors(self):
        client = TestClient(app)
        ok, encoded = cv2.imencode('.png', np.zeros((400, 400, 3), np.uint8))
        self.assertTrue(ok)
        payload = encoded.tobytes()
        with patch('src.pipeline.process_image', return_value={'L': 50, 'a': 10, 'b': 15}) as extract:
            def extraction(*args, **kwargs):
                if kwargs.get('visualization') is not None:
                    kwargs['visualization']['image'] = 'data:image/png;base64,synthetic'
                return {'L': 50, 'a': 10, 'b': 15}
            extract.side_effect = extraction
            for enabled in (False, True):
                response = client.post('/api/analyze', files={'image': ('synthetic.png', payload, 'image/png')}, data={'mst': '5', 'undertone': 'warm', 'visualize': str(enabled).lower()})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual('visualization' in response.json(), enabled)
                self.assertEqual(response.json()['mode'], 'manual_tone')
        with patch('src.pipeline.process_image', side_effect=ValueError('No face detected.')):
            response = client.post('/api/analyze', files={'image': ('synthetic.png', payload, 'image/png')}, data={'mst': '5', 'visualize': 'true'})
            self.assertEqual(response.status_code, 422)
            self.assertNotIn('visualization', response.json())
        with patch('src.api.MODEL_PATH') as model:
            model.is_file.return_value = False
            response = client.post('/api/analyze', files={'image': ('synthetic.png', payload, 'image/png')})
            self.assertEqual(response.status_code, 503)


if __name__ == '__main__':
    unittest.main()
