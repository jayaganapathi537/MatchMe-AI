"""Opt-in genuine local-weight benchmark on artificial pixels. No accuracy claims.

Run: python -m tests.benchmark_experimental_inference
Writes aggregate timing only under ignored reports/. No training or private data.
"""
import json
import platform
from pathlib import Path
import tempfile
from time import perf_counter
import cv2
import numpy as np
from fastapi.testclient import TestClient
from unittest.mock import patch
from src import api
from src.experimental_inference import LocalModel, ModelProcess, DEFAULT_DIRECTORY, SELECTED_SHA
from src.independent_evaluation import verify_freeze
from tests.browser_audit_server import synthetic_landmarks


def summary(values):
    return {'count':len(values),'median_ms':float(np.median(values)), 'p95_ms':float(np.percentile(values,95))}


def main():
    verify_freeze()
    started=perf_counter();model=LocalModel();load=(perf_counter()-started)*1000
    rng=np.random.default_rng(731)
    image=rng.integers(70,190,(400,400,3),dtype=np.uint8)
    from src.pseudolabel_experiment import face_input
    crop=face_input(image,synthetic_landmarks(image)[0])
    for _ in range(10):model.predict_crop(crop)
    inference=[model.predict_crop(crop)['inference_ms'] for _ in range(100)]
    service=ModelProcess(True,detector=synthetic_landmarks)
    try:
        started=perf_counter();status=service.status();startup=(perf_counter()-started)*1000
        if not status['available']:raise RuntimeError(status['reason'])
        raw=cv2.imencode('.png',image)[1].tobytes()
        with patch('src.api.get_service',return_value=service):
            client=TestClient(api.app);latency=[];analysis=[]
            for index in range(25):
                started=perf_counter()
                response=client.post('/api/analyze',files={'image':('ARTIFICIAL.png',raw,'image/png')},data={'analysis_mode':'experimental'})
                elapsed=(perf_counter()-started)*1000
                if response.status_code!=200:raise RuntimeError(response.text)
                if index>=5:latency.append(elapsed);analysis.append(response.json()['timing']['analysis_ms'])
        # Real MediaPipe path on artificial blank input: rejection correctness only.
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ARTIFICIAL.png';cv2.imwrite(str(path),np.full((400,400,3),128,np.uint8))
            reject=model.analyze(path)
            if reject['success']:raise RuntimeError('Blank artificial image should be rejected')
        report={'scope':'Software performance on artificial noisy pixels and injected spatial landmarks, genuine frozen weights. End-to-end includes ASGI validation/temp-file/worker/feature/crop/inference/recommendation/serialization, but excludes real face-detection latency and browser/network. Not real-face performance or accuracy.',
            'hardware':platform.processor(),'platform':platform.platform(),'device':'cpu','torch_threads':4,
            'checkpoint_sha256':SELECTED_SHA,'checkpoint_bytes':(DEFAULT_DIRECTORY/'mobilenet_best.pt').stat().st_size,
            'first_load_in_fresh_process_ms':load,'spawned_worker_startup_ms':startup,
            'model_warm':summary(inference),'analysis_mock_detector':summary(analysis),'asgi_end_to_end_mock_detector':summary(latency),
            'real_pipeline_blank_rejection':reject['error'],'freeze_integrity':'verified'}
        destination=Path('reports/ui_integration');destination.mkdir(parents=True,exist_ok=True)
        (destination/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:service.close()

if __name__=='__main__':main()
