"""Synthetic regression checks; no real research dataset access."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.ml_schema import FEATURES,ARTIFACT_VERSION,PREPROCESSING_VERSION
from src.predict import SkinTonePredictor
from src.batch_features import extract_manifest


class AcademicExperimentTests(unittest.TestCase):
    def test_partial_class_artifact_requires_explicit_opt_in(self):
        X=np.array([[0.]*9,[1.]*9,[2.]*9,[3.]*9])
        model=LogisticRegression().fit(X,[2,2,3,3])
        artifact={'model':model,'name':'Synthetic partial coverage fixture','features':FEATURES,'classes':[2,3],
                  'artifact_version':ARTIFACT_VERSION,'preprocessing_version':PREPROCESSING_VERSION,
                  'normalization':'none','experimental_academic':True,'artificial':True}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'fixture.joblib';joblib.dump(artifact,path)
            with self.assertRaises(ValueError):SkinTonePredictor(path)
            prediction=SkinTonePredictor(path,allow_experimental=True).predict_features(dict(zip(FEATURES,X[0])))
            self.assertTrue(prediction['success']);self.assertIn(prediction['mst_level'],[2,3])

    def test_resumable_extraction_and_provenance_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);image=root/'artificial.bin';image.write_bytes(b'synthetic fixture')
            rows=[{'image_path':str(image),'mst':2,'split':'train'}]
            with patch('src.batch_features.process_image',return_value=dict.fromkeys(FEATURES,1.)) as process:
                first=extract_manifest(rows,root/'checkpoint.jsonl')
                second=extract_manifest(rows,root/'checkpoint.jsonl')
                self.assertEqual(first,second);process.assert_called_once()
            with self.assertRaises(ValueError):extract_manifest([{**rows[0],'mst':3}],root/'checkpoint.jsonl')
            image.write_bytes(b'different synthetic input')
            with self.assertRaises(ValueError):extract_manifest(rows,root/'checkpoint.jsonl')

    def test_failed_extraction_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);image=root/'fixture.bin';image.write_bytes(b'fixture')
            with patch('src.batch_features.process_image',side_effect=ValueError('Synthetic failure')):
                records=extract_manifest([{'image_path':str(image)}],root/'checkpoint.jsonl')
            self.assertFalse(records[0]['success']);self.assertIn('Synthetic failure',records[0]['error'])
