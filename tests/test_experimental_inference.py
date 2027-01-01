"""Software integration only: genuine local weights + artificial pixels/landmarks."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from fastapi.testclient import TestClient
from src import api
from src.experimental_inference import LocalModel, ModelProcess, ManualProcess, DEFAULT_DIRECTORY, SELECTED_SHA, score_to_mst
from src.profile_confirmation import ConfirmProfile, issue_proposal, confirm_profile
from tests.browser_audit_server import synthetic_landmarks

class InferenceTests(unittest.TestCase):
    def test_continuous_conversion(self):
        for raw,expected in [(-2,1),(1.5,2),(6.49,6),(6.5,7),(12,10)]:
            value=score_to_mst(raw);self.assertEqual(value['mst'],expected);self.assertEqual(value['raw_score'],raw)
        self.assertTrue(score_to_mst(12)['out_of_range'])
        with self.assertRaises(ValueError):score_to_mst(float('nan'))

    def test_missing_and_invalid_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):LocalModel(directory)
            p=Path(directory);spec={'model_files':{'mobilenet':'mobilenet_best.pt'},'artifact_sha256':{'mobilenet_best.pt':SELECTED_SHA}}
            (p/'freeze.json').write_text(json.dumps(spec));(p/'mobilenet_best.pt').write_bytes(b'ARTIFICIAL invalid')
            with self.assertRaisesRegex(ValueError,'checksum'):LocalModel(p)

    def test_disabled_and_path_status(self):
        self.assertFalse(ModelProcess(False).status()['available'])
        service=ModelProcess(True,'/private/tmp');self.assertIn('local models',service.status()['reason'])

    @unittest.skipUnless((DEFAULT_DIRECTORY/'mobilenet_best.pt').is_file(),'Local research weights intentionally not in Git')
    def test_genuine_loading_parity_determinism_and_automatic_api(self):
        import torch
        from src.pseudolabel_experiment import face_input
        from src.pseudolabel_mobilenet import normalized
        model=LocalModel();image=np.random.default_rng(731).integers(70,190,(400,400,3),dtype=np.uint8)
        points,_=synthetic_landmarks(image);crop=face_input(image,points)
        a=model.predict_crop(crop);b=model.predict_crop(crop)
        self.assertAlmostEqual(a['raw_score'],b['raw_score'],places=6)
        with torch.inference_mode():expected=float(model.model(normalized(crop).unsqueeze(0)).item())
        self.assertAlmostEqual(expected,a['raw_score'],places=6)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'artificial.png';cv2.imwrite(str(path),image)
            result=model.analyze(path,True,synthetic_landmarks)
            self.assertTrue(result['success']);self.assertIsNone(result['skin_profile']['class_probabilities'])
            self.assertEqual(result['model_estimate']['raw_score'],a['raw_score']);self.assertIn('visualization',result)
            self.assertEqual(result['skin_profile']['tone_source'],'model_prediction')
        service=ModelProcess(True,detector=synthetic_landmarks)
        self.addCleanup(service.close)
        with patch('src.api.get_service',return_value=service):
            client=TestClient(api.app);self.assertTrue(client.get('/api/health').json()['experimental_model']['available'])
            raw=cv2.imencode('.png',image)[1].tobytes()
            response=client.post('/api/analyze',files={'image':('ARTIFICIAL.png',raw,'image/png')},data={'analysis_mode':'experimental'})
            self.assertEqual(response.status_code,200,response.text);proposal=response.json()
            self.assertIn('proposal_token',proposal);self.assertNotIn('visualization',proposal)
            corrected=client.post('/api/profile/confirm',json={'proposal_token':proposal['proposal_token'],'mst':1 if proposal['skin_profile']['skin_tone']!='MST-1' else 2,'undertone':'unknown'})
            self.assertEqual(corrected.status_code,200);self.assertEqual(corrected.json()['skin_profile']['tone_source'],'user_corrected')
            self.assertIsNone(corrected.json()['skin_profile']['class_probabilities'])

    def test_explicit_manual_worker_and_invalid_images(self):
        service=ManualProcess(detector=synthetic_landmarks)
        self.addCleanup(service.close)
        image=np.random.default_rng(19).integers(70,190,(400,400,3),dtype=np.uint8)
        raw=cv2.imencode('.png',image)[1].tobytes()
        with patch('src.api.get_manual_service',return_value=service):
            client=TestClient(api.app)
            response=client.post('/api/analyze',files={'image':('ARTIFICIAL.png',raw,'image/png')},data={'analysis_mode':'manual','mst':'5'})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()['skin_profile']['tone_source'],'user_selected')
            self.assertNotIn('model_estimate',response.json())
            corrupt=client.post('/api/analyze',files={'image':('ARTIFICIAL.png',b'invalid','image/png')},data={'analysis_mode':'manual','mst':'5'})
            self.assertEqual(corrupt.status_code,400)
            missing=client.post('/api/analyze',files={'image':('ARTIFICIAL.png',raw,'image/png')},data={'analysis_mode':'manual'})
            self.assertEqual(missing.status_code,400)

    def test_confirmation_tampering_expiry_and_provenance(self):
        result={'skin_profile':{'skin_tone':'MST-5','tone_source':'model_prediction','model_version':'artificial-test-only','prediction_kind':'experimental','undertone':{'undertone':'warm','source':'experimental_image_heuristic'}}}
        token=issue_proposal(result)
        confirmed=confirm_profile(ConfirmProfile(proposal_token=token,mst=5,undertone='warm'))
        self.assertEqual(confirmed['skin_profile']['tone_source'],'model_prediction')
        self.assertNotIn('features',confirmed)
        with self.assertRaises(ValueError):confirm_profile(ConfirmProfile(proposal_token=token+'bad',mst=5,undertone='warm'))
        with patch('src.profile_confirmation.time.time',return_value=time.time()+1000):
            with self.assertRaises(ValueError):confirm_profile(ConfirmProfile(proposal_token=token,mst=5,undertone='warm'))

    def test_busy_timeout_and_unavailable_api(self):
        client=TestClient(api.app)
        image=np.full((300,300,3),120,np.uint8);raw=cv2.imencode('.png',image)[1].tobytes()
        service=ModelProcess(False)
        with patch('src.api.get_service',return_value=service):
            response=client.post('/api/analyze',files={'image':('artificial.png',raw,'image/png')},data={'analysis_mode':'experimental'})
            self.assertEqual(response.status_code,503)
        class FakeConnection:
            def send(self,data):pass
            def poll(self,timeout):return False
        with patch.object(service,'_start',return_value=None),patch.object(service,'close') as close:
            service.connection=FakeConnection();result=service.analyze('unused-artificial')
            self.assertEqual(result['error_code'],'timeout');close.assert_called_once()
        service.lock.acquire()
        try:self.assertEqual(service.analyze('unused')['error_code'],'busy')
        finally:service.lock.release()

if __name__=='__main__':unittest.main()
