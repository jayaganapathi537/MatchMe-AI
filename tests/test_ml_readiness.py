"""Artificial numerical infrastructure tests, NEVER evidence of skin tone accuracy."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from src.ml_schema import FEATURES, PREPROCESSING_VERSION, audit_dataset
from src.train import train_models
from src.evaluate import evaluate_model
from src.predict import SkinTonePredictor


def artificial_dataset():
    rng = np.random.default_rng(42)
    rows = []
    for split, count in [('train', 6), ('val', 2), ('test', 2)]:
        for label in range(1, 11):
            for index in range(count):
                identifier = f'artificial-{split}-{label}-{index}'
                rows.append({**dict(zip(FEATURES, label * 5 + rng.normal(0, .1, len(FEATURES)))),
                             'mst': label, 'split': split, 'sha256': hashlib.sha256(identifier.encode()).hexdigest(),
                             'person_id': identifier, 'identity_trustworthy': True, 'artificial': True,
                             'normalization': 'none', 'preprocessing_version': PREPROCESSING_VERSION})
    return pd.DataFrame(rows)


class MLReadinessTests(unittest.TestCase):
    def test_artificial_end_to_end(self):
        with tempfile.TemporaryDirectory(prefix='skin-ai-artificial-') as directory:
            root = Path(directory)
            frame = artificial_dataset()
            data = root / 'ARTIFICIAL.csv'
            frame.to_csv(data, index=False)
            train_models(data, root / 'selection')
            model_path = root / 'selection' / 'skin_tone_model.joblib'
            results = json.loads((root / 'selection' / 'training_results.json').read_text())
            self.assertEqual({r['model'] for r in results}, {'Logistic Regression', 'Random Forest', 'SVM'})
            evaluate_model(model_path, data, root / 'evaluation')
            self.assertTrue((root / 'evaluation' / 'confusion_matrix.png').exists())
            self.assertTrue(json.loads((root / 'evaluation' / 'evaluation.json').read_text())['artificial'])
            predictor = SkinTonePredictor(model_path)
            numerical = frame.loc[frame['split'] == 'test', FEATURES].iloc[0].to_dict()
            prediction = predictor.predict_features(numerical)
            self.assertTrue(prediction['success'])
            self.assertTrue(prediction['artificial'])
            with patch('src.predict.process_image', return_value=numerical) as extraction:
                self.assertEqual(predictor.predict('not-an-image'), prediction)
                self.assertEqual(extraction.call_args.kwargs['method'], 'none')
            for bad in ({}, {**numerical, 'extra': 1}, {**numerical, 'L': float('nan')}):
                self.assertFalse(predictor.predict_features(bad)['success'])
            artifact = joblib.load(model_path)
            from sklearn.svm import SVC
            svm = SVC().fit(frame[FEATURES].to_numpy(), frame['mst'])
            artifact['model'] = svm
            joblib.dump(artifact, root / 'svm.joblib')
            self.assertNotIn('class_probabilities', SkinTonePredictor(root / 'svm.joblib').predict_features(numerical))
            for key, value in [('features', FEATURES[::-1]), ('preprocessing_version', 'old'), ('normalization', 'invalid'), ('artifact_version', 0)]:
                bad = {**artifact, key: value}
                joblib.dump(bad, root / 'bad.joblib')
                with self.assertRaises(ValueError):
                    SkinTonePredictor(root / 'bad.joblib')

    def test_split_audit_failures(self):
        frame = artificial_dataset()
        for split in ('val', 'test'):
            bad = frame.copy()
            bad.loc[bad['split'] == split, 'sha256'] = frame.iloc[0]['sha256']
            with self.assertRaises(ValueError): audit_dataset(bad)
            bad = frame.copy()
            bad.loc[bad['split'] == split, 'person_id'] = frame.iloc[0]['person_id']
            with self.assertRaises(ValueError): audit_dataset(bad)
        for key, value in [('normalization', 'gray_world'), ('preprocessing_version', 'old'), ('mst', 11), ('split', 'unknown'), ('sha256', None)]:
            bad = frame.copy()
            bad.loc[0, key] = value
            with self.assertRaises(ValueError): audit_dataset(bad)
        self.assertIn('unverified', audit_dataset(frame.drop(columns=['person_id']))['identity_independence'])
        with self.assertRaises(FileNotFoundError): SkinTonePredictor('/private/tmp/nonexistent-skin-ai-model.joblib')
