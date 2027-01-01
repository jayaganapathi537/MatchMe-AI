"""Opt-in local academic MobileNet inference. No fitting, downloads or artifact writes."""
import atexit
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DIRECTORY = PROJECT/'models/independent_evaluation/ml7/frozen'
SELECTED_SHA = 'cb4c9e6a81d879f0c15ea5ddac26b87a36c3d04a1d3e4000a112bf06392d1a8b'
MODEL_VERSION = 'ml6-mobilenet-v3-small-regression-v3'
UNCERTAINTY = 'Experimental teacher-trained estimate. Independent human-labelled accuracy and calibrated confidence are unverified. Confirm or correct this reference.'


def score_to_mst(raw):
    raw = float(raw)
    if not np.isfinite(raw): raise ValueError('Nonfinite model output.')
    bounded = float(np.clip(raw, 1, 10))
    return {'raw_score': raw, 'bounded_score': bounded, 'mst': int(np.floor(bounded+.5)),
            'out_of_range': raw < 1 or raw > 10, 'rounding': 'floor(clip(raw,1,10)+0.5)'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LocalModel:
    def __init__(self, directory=DEFAULT_DIRECTORY, expected_sha=SELECTED_SHA, check_sources=True):
        import torch
        from src.pseudolabel_mobilenet import network
        from src.pseudolabel_experiment import IMAGE_SPEC
        directory = Path(directory).resolve()
        specification = json.loads((directory/'freeze.json').read_text())
        filename = specification['model_files']['mobilenet']
        if filename != 'mobilenet_best.pt': raise ValueError('Unexpected selected model filename.')
        checkpoint_path = (directory/filename).resolve()
        if checkpoint_path.parent != directory: raise ValueError('Model path escapes configured directory.')
        if sha(checkpoint_path) != expected_sha or specification['artifact_sha256'].get(filename) != expected_sha:
            raise ValueError('Checkpoint checksum does not match the frozen selection.')
        if specification['image_spec'] != IMAGE_SPEC: raise ValueError('Incompatible frozen image preprocessing.')
        if check_sources:
            for name, digest in specification['source_sha256'].items():
                target = (PROJECT/name).resolve()
                if PROJECT not in target.parents or sha(target) != digest:
                    raise ValueError('Frozen preprocessing source integrity check failed.')
        # Deserialization is allowed only after the locally pinned checksum matches.
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if checkpoint['image_spec'] != IMAGE_SPEC or checkpoint['partition_sha256'] != specification['training_partition_sha256']:
            raise ValueError('Incompatible checkpoint metadata.')
        config = checkpoint['configuration']
        if config['image_spec'] != IMAGE_SPEC or config['partition_sha256'] != checkpoint['partition_sha256']:
            raise ValueError('Inconsistent trained configuration.')
        torch.set_num_threads(4)
        self.model = network(pretrained=False).eval()
        self.model.load_state_dict(checkpoint['model'], strict=True)
        self.model.requires_grad_(False)

    def predict_crop(self, crop):
        import torch
        from src.pseudolabel_mobilenet import normalized
        tensor = normalized(crop).unsqueeze(0)
        started = perf_counter()
        with torch.inference_mode(): raw = self.model(tensor).reshape(-1)
        if raw.numel() != 1: raise ValueError('Unexpected regression output shape.')
        return {**score_to_mst(raw.item()), 'inference_ms': (perf_counter()-started)*1000}

    def analyze(self, path, visualize=False, detector=None):
        from src.academic_v2 import development_features
        from src.face import get_landmarks
        from src.pseudolabel_experiment import face_input
        from src.skin import visualize_skin_regions
        from src.undertone import estimate_undertone
        from src.colour_engine import ColourEngine
        import base64
        points = []
        def capture(image):
            pts, error = (detector or get_landmarks)(image)
            if not points and pts is not None: points.append(pts)
            return pts, error
        started = perf_counter()
        extracted = development_features(path, detector=capture, requested_policy='crop_stable_v2')
        features = extracted['policies'].get('crop_stable_v2')
        if features is None:
            reason = extracted.get('failure') or extracted.get('policy_failures', {}).get('crop_stable_v2', 'Skin region extraction failed.')
            return {'success': False, 'error': reason, 'error_code': 'image_quality_or_face'}
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        # Same full-resolution landmarks used by feature extraction; no mirroring.
        crop = face_input(image, points[0])
        prediction = self.predict_crop(crop)
        tone = f"MST-{prediction['mst']}"
        undertone = estimate_undertone(features)
        response = {'success': True, 'mode': 'experimental_ai',
            'skin_profile': {'skin_tone': tone, 'tone_source': 'model_prediction',
                'prediction_kind': 'experimental', 'model_version': MODEL_VERSION,
                'undertone': undertone, 'class_probabilities': None, 'uncertainty_note': UNCERTAINTY},
            'model_estimate': prediction, 'features': features,
            'recommendation': ColourEngine().recommend(tone, undertone['undertone'])}
        if visualize:
            ok, encoded = cv2.imencode('.png', visualize_skin_regions(image, points[0]))
            if not ok: raise ValueError('Could not encode the requested visualization.')
            response['visualization'] = 'data:image/png;base64,'+base64.b64encode(encoded).decode('ascii')
        response['timing'] = {'model_inference_ms': prediction['inference_ms'], 'analysis_ms': (perf_counter()-started)*1000}
        return response


def _worker(connection, directory, detector):
    try:
        model = LocalModel(directory)
        connection.send({'ready': True})
        while True:
            task = connection.recv()
            if task is None: break
            try: connection.send(model.analyze(task['path'], task['visualize'], detector))
            except Exception: connection.send({'success': False, 'error': 'Experimental inference failed. Use manual selection or retry.', 'error_code': 'inference_failure'})
    except Exception as error:
        if isinstance(error, (ValueError, FileNotFoundError, KeyError)):
            message = 'Missing checkpoint/metadata.' if isinstance(error, FileNotFoundError) else str(error) if isinstance(error, ValueError) else 'Required checkpoint metadata is missing.'
        else: message = f'Model initialization failed ({type(error).__name__}).'
        try: connection.send({'ready': False, 'reason': message})
        except (BrokenPipeError, EOFError): pass
    finally: connection.close()


class ModelProcess:
    """One cached model per worker; serialized work, bounded wait, kill on timeout."""
    def __init__(self, enabled=False, directory=DEFAULT_DIRECTORY, timeout=30, detector=None):
        self.enabled = enabled
        self.directory = Path(directory).resolve()
        self.timeout = max(1, min(float(timeout), 120))
        self.detector = detector
        self.process = None; self.connection = None; self.lock = Lock(); self.failure = None

    def _start(self):
        if not self.enabled: return 'Experimental AI is disabled by local configuration.'
        if not self.directory.is_relative_to(PROJECT/'models'): return 'Configured model directory must remain under the local models directory.'
        if self.process is not None and self.process.is_alive(): return None
        self.close()
        if self.failure: return self.failure
        parent, child = mp.get_context('spawn').Pipe()
        process = mp.get_context('spawn').Process(target=_worker, args=(child, str(self.directory), self.detector), daemon=True)
        process.start(); child.close(); self.process = process; self.connection = parent
        if not parent.poll(self.timeout): self.close(); return 'Model startup timed out. Retry or use manual selection.'
        try: status = parent.recv()
        except EOFError: self.close(); return 'Model worker exited during initialization.'
        if not status.get('ready'):
            self.failure = status.get('reason', 'Invalid checkpoint.'); self.close(); return self.failure
        return None

    def status(self):
        if not self.lock.acquire(blocking=False): return {'enabled': self.enabled, 'available': False, 'reason': 'Analysis worker is busy. Retry shortly.'}
        try:
            reason = self._start()
            return {'enabled': self.enabled, 'available': reason is None, 'reason': reason,
                    'architecture': 'MobileNetV3-Small continuous regressor', 'model_version': MODEL_VERSION,
                    'uncertainty_note': UNCERTAINTY, 'device': 'cpu'}
        finally: self.lock.release()

    def analyze(self, path, visualize=False):
        if not self.lock.acquire(blocking=False): return {'success': False, 'error': 'Analysis worker is busy. Retry shortly.', 'error_code': 'busy'}
        try:
            reason = self._start()
            if reason: return {'success': False, 'error': reason, 'error_code': 'model_unavailable'}
            try: self.connection.send({'path': str(path), 'visualize': visualize})
            except (BrokenPipeError, EOFError, OSError):
                self.close(); return {'success':False,'error':'Analysis worker disconnected. Please retry.','error_code':'inference_failure'}
            if not self.connection.poll(self.timeout):
                self.close()
                return {'success': False, 'error': 'Analysis timed out. The worker was stopped safely. Retry or use manual selection.', 'error_code': 'timeout'}
            try: return self.connection.recv()
            except EOFError:
                self.close(); return {'success': False, 'error': 'Analysis worker exited. Please retry.', 'error_code': 'inference_failure'}
        finally: self.lock.release()

    def close(self):
        if self.process is not None:
            if self.process.is_alive(): self.process.terminate()
            self.process.join(timeout=3)
            if self.process.is_alive(): self.process.kill(); self.process.join()
        if self.connection is not None: self.connection.close()
        self.process = None; self.connection = None


_cached_service = None
_cached_config = None

def get_service():
    global _cached_service, _cached_config
    config = (os.environ.get('MATCHME_EXPERIMENTAL_AI') == '1', os.environ.get('MATCHME_MODEL_DIR', str(DEFAULT_DIRECTORY)), os.environ.get('MATCHME_ANALYSIS_TIMEOUT', '30'))
    if config != _cached_config:
        if _cached_service: _cached_service.close()
        try: timeout = float(config[2])
        except ValueError: timeout = 30
        _cached_service = ModelProcess(config[0], config[1], timeout)
        _cached_config = config
    return _cached_service


def shutdown():
    if _cached_service: _cached_service.close()
atexit.register(shutdown)


def _manual_worker(connection, detector):
    try:
        from src.pipeline import analyze_image
        if detector is not None:
            from src import batch_features
            batch_features.get_landmarks = detector
        connection.send({'ready':True})
        while True:
            task = connection.recv()
            if task is None: break
            connection.send(analyze_image(image_path=task['path'],manual_mst=task['mst'],
                manual_undertone=task['undertone'],visualize=task['visualize']))
    except (EOFError, BrokenPipeError): pass
    finally: connection.close()


class ManualProcess(ModelProcess):
    def __init__(self, timeout=30, detector=None):
        super().__init__(True, timeout=timeout, detector=detector)

    def _start(self):
        if self.process is not None and self.process.is_alive(): return None
        self.close()
        parent,child=mp.get_context('spawn').Pipe()
        self.process=mp.get_context('spawn').Process(target=_manual_worker,args=(child,self.detector),daemon=True)
        self.process.start();child.close();self.connection=parent
        if not parent.poll(self.timeout): self.close();return 'Manual analysis startup timed out. Please retry.'
        try: parent.recv()
        except EOFError: self.close();return 'Manual analysis worker could not start.'
        return None

    def analyze(self,path,visualize=False,mst=None,undertone=None):
        if not self.lock.acquire(blocking=False): return {'success':False,'error':'Manual analysis is busy. Retry shortly.','error_code':'busy'}
        try:
            reason=self._start()
            if reason:return {'success':False,'error':reason,'error_code':'model_unavailable'}
            try: self.connection.send({'path':str(path),'visualize':visualize,'mst':mst,'undertone':undertone})
            except (BrokenPipeError, EOFError, OSError):
                self.close();return {'success':False,'error':'Manual analysis worker disconnected. Please retry.','error_code':'inference_failure'}
            if not self.connection.poll(self.timeout):
                self.close();return {'success':False,'error':'Manual analysis timed out. Retry with a smaller photograph.','error_code':'timeout'}
            try:return self.connection.recv()
            except EOFError:
                self.close();return {'success':False,'error':'Manual analysis worker exited. Please retry.','error_code':'inference_failure'}
        finally:self.lock.release()


_manual_service=None

def get_manual_service():
    global _manual_service
    if _manual_service is None: _manual_service=ManualProcess()
    return _manual_service

def close_manual():
    if _manual_service: _manual_service.close()
atexit.register(close_manual)
