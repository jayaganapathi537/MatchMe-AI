"""ML-4 synthetic regression tests; never loads real dataset pixels."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from src.academic_v2 import (development_features, failure_group, adaptive_pixels,
    OrdinalThresholdClassifier, BoundedMSTRegressor, three_group_labels, compare_development)
from src.ml_schema import FEATURES


class AcademicV2Tests(unittest.TestCase):
    def landmarks(self,image):
        h,w=image.shape[:2]
        points=np.full((468,2),[w*.5,h*.5],dtype=float)
        points[234]=[w*.2,h*.5];points[454]=[w*.8,h*.5]
        points[10]=[w*.5,h*.1];points[152]=[w*.5,h*.9]
        for i in (151,9):points[i]=[w*.5,h*.25]
        for i in (117,50):points[i]=[w*.35,h*.5]
        for i in (346,280):points[i]=[w*.65,h*.5]
        return points,None

    def test_blur_recovery_requires_repeatability(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'synthetic.png'
            cv2.imwrite(str(path),np.full((300,300,3),[25,40,60],np.uint8))
            quality={'passed':False,'issues':['Photo appears blurry.'],'blur':1.}
            with patch('src.academic_v2.check_quality',return_value=quality):
                result=development_features(path,detector=self.landmarks)
                self.assertNotIn('strict_v1',result['policies'])
                self.assertIn('crop_stable_v2',result['policies'])
                self.assertEqual(list(result['policies']['crop_stable_v2']),FEATURES)
                calls=[]
                def unstable(image):
                    calls.append(1)
                    return self.landmarks(image) if len(calls)==1 else (None,'No face found.')
                self.assertFalse(development_features(path,detector=unstable)['policies'])

    def test_other_quality_issues_remain_hard_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'black.png';cv2.imwrite(str(path),np.zeros((300,300,3),np.uint8))
            with patch('src.academic_v2.check_quality',return_value={'passed':False,'issues':['Large areas are severely underexposed.'],'blur':0.}):
                def detector(_):raise AssertionError('Must not run detection after a hard failure')
                self.assertFalse(development_features(path,detector=detector)['policies'])

    def test_adaptive_sampling_is_spatial_and_preserves_dark_pixels(self):
        image=np.full((300,300,3),[1,2,3],np.uint8)
        points,_=self.landmarks(image)
        selected=adaptive_pixels(image,points)
        self.assertGreater(len(selected),100);self.assertTrue(np.all(selected==[1,2,3]))

    def test_ordinal_order_and_bounded_predictions(self):
        X=np.arange(90,dtype=float).reshape(10,9);y=np.arange(1,11)
        model=OrdinalThresholdClassifier().fit(X,y)
        predicted=model.predict(X)
        self.assertTrue(np.all((predicted>=1)&(predicted<=10)))
        self.assertGreaterEqual(predicted[-1],predicted[0])
        np.testing.assert_array_equal(three_group_labels([1,3,4,6,7,10]),[0,0,1,1,2,2])
        with self.assertRaises(ValueError):three_group_labels([0])

    def test_failure_categories_and_historical_test_guard(self):
        for text,expected in [('Photo appears blurry.','quality'),('No face found.','face_detection'),('Not enough skin pixels.','insufficient_skin_pixels'),('Image resolution is too low.','resolution')]:
            self.assertEqual(failure_group(text),expected)
        import json
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'fixture.jsonl';path.write_text(json.dumps({'split':'test'})+'\n')
            with self.assertRaises(ValueError):compare_development(path,directory,Path(directory)/'models')

    def test_selected_policy_shortcut_keeps_feature_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'fixture.png';cv2.imwrite(str(path),np.full((300,300,3),[25,40,60],np.uint8))
            quality={'passed':True,'issues':[],'blur':40.}
            with patch('src.academic_v2.check_quality',return_value=quality):
                full=development_features(path,detector=self.landmarks)
                selected=development_features(path,detector=self.landmarks,requested_policy='crop_stable_v2')
                self.assertEqual(full['policies']['crop_stable_v2'],selected['policies']['crop_stable_v2'])
            with self.assertRaises(ValueError):development_features(path,requested_policy='unknown')
