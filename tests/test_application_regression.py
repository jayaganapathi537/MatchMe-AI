"""Application regression audit: generated images only, isolated feedback."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src import api
from tests.browser_audit_server import synthetic_landmarks


class ApplicationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.client=TestClient(api.app)
        for name,value in [('src.api.MODEL_PATH',self.root/'absent.joblib'),('src.feedback.FEEDBACK_DIR',self.root/'feedback'),('src.batch_features.get_landmarks',synthetic_landmarks)]:
            p=patch(name,value); p.start(); self.addCleanup(p.stop)
        self.image=np.random.default_rng(77).integers(70,190,(400,400,3),dtype=np.uint8)
        self.raw=cv2.imencode('.png',self.image)[1].tobytes()

    def analyze(self,**data):
        return self.client.post('/api/analyze',files={'image':('ARTIFICIAL.png',self.raw,'image/png')},data={'mst':'5','undertone':'warm',**data})

    def test_manual_profile_palette_catalogue_outfit_feedback_chain(self):
        response=self.analyze(visualize='true'); self.assertEqual(response.status_code,200,response.text)
        data=response.json(); profile=data['skin_profile']; palette=data['recommendation']['recommended']
        self.assertEqual(profile['tone_source'],'user_selected'); self.assertIsNone(profile['class_probabilities'])
        self.assertTrue(data['visualization'].startswith('data:image/png;base64,')); self.assertEqual(len(data['features']),9)
        match=self.client.post('/api/products/match',json={'palette':palette})
        self.assertEqual(match.status_code,200); self.assertTrue(match.json()['products'])
        outfits=self.client.post('/api/products/outfits',json={'palette':palette,'occasion':'any','style':'any'})
        self.assertEqual(outfits.status_code,200); self.assertTrue(outfits.json()['outfits'])
        for outfit in outfits.json()['outfits']:
            self.assertAlmostEqual(outfit['total_price'],sum(p['price'] for p in outfit['products']))
        payload={'submission_id':str(uuid4()),'consent':True,'helpful':True,'skin_profile_rating':4,'palette_rating':5,'outfit_rating':4,
            'skin_tone':profile['skin_tone'],'tone_source':'manual','undertone':'warm','undertone_source':'manual'}
        first=self.client.post('/api/feedback',json=payload); second=self.client.post('/api/feedback',json=payload)
        self.assertEqual(first.status_code,200); self.assertEqual(first.json(),second.json())
        rows=(self.root/'feedback/responses.jsonl').read_text().splitlines(); self.assertEqual(len(rows),1)
        record=json.loads(rows[0]); self.assertNotIn('visualization',record); self.assertNotIn('features',record); self.assertNotIn('image',record)

    def test_manual_modes_without_research_model(self):
        self.assertFalse(self.client.get('/api/health').json()['model_file_available'])
        self.assertTrue(self.client.get('/api/health').json()['manual_mode_available'])
        for tone in ('1','5','10'):
            result=self.analyze(mst=tone,undertone='').json()
            self.assertTrue(result['success']); self.assertEqual(result['skin_profile']['skin_tone'],'MST-'+tone)
            self.assertEqual(result['skin_profile']['undertone']['source'],'experimental_image_heuristic')
            self.assertNotIn('visualization',result)
        response=self.client.post('/api/analyze',files={'image':('artificial.png',self.raw,'image/png')})
        self.assertEqual(response.status_code,503)

    def test_upload_and_face_errors(self):
        self.assertEqual(self.analyze(mst='11').status_code,400)
        self.assertEqual(self.analyze(undertone='invented').status_code,400)
        self.assertEqual(self.client.post('/api/analyze',data={'mst':'5'}).status_code,422)
        self.assertEqual(self.client.post('/api/analyze',files={'image':('invalid.png',b'not-an-image','image/png')},data={'mst':'5'}).status_code,400)
        with patch('src.api.MAX_FILE_SIZE',16): self.assertEqual(self.analyze().status_code,413)
        with patch('src.batch_features.get_landmarks',return_value=(None,'No face found.')):
            response=self.analyze(); self.assertEqual(response.status_code,422); self.assertNotIn('skin_profile',response.json())

    def test_product_outfit_and_feedback_failure_states(self):
        palette=[{'name':'artificial','hex':'#394C3A'}]
        for endpoint,body in [('/api/products/match',{'palette':[{'hex':'invalid'}]}),('/api/products/outfits',{'palette':palette,'max_budget':-1}),('/api/feedback',{'consent':False})]:
            self.assertEqual(self.client.post(endpoint,json=body).status_code,422)
        for endpoint in ('/api/products/match','/api/products/outfits'):
            response=self.client.post(endpoint,json={'palette':palette,'max_budget':0} if endpoint.endswith('outfits') else {'palette':palette,'max_price':0})
            self.assertEqual(response.status_code,200); self.assertFalse(response.json().get('products') or response.json().get('outfits'))
        with patch('src.api.load_catalogue',side_effect=OSError('artificial outage')):
            self.assertEqual(self.client.get('/api/products').status_code,503)

    def test_upload_temporary_files_removed_after_success_and_failure(self):
        original=api.analyze_image; seen=[]
        def analysis(**kwargs):
            seen.append(Path(kwargs['image_path']))
            self.assertTrue(seen[-1].is_file())
            return original(**kwargs)
        with patch('src.api.analyze_image',side_effect=analysis):
            self.assertEqual(self.analyze().status_code,200)
            with patch('src.batch_features.get_landmarks',return_value=(None,'No face found.')):
                self.assertEqual(self.analyze().status_code,422)
        self.assertEqual(len(seen),2)
        self.assertTrue(all(not path.exists() and not path.parent.exists() for path in seen))


if __name__=='__main__': unittest.main()
