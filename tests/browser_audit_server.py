"""Loopback-only UI fixture server. NEVER use for real analysis.

Generated pixels/mocked spatial landmarks, genuine local model and temporary feedback.
Real application endpoints/recommendations/catalogue/outfits remain exercised.
"""
import tempfile
from pathlib import Path

import numpy as np
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

from src import api, batch_features, feedback
from src.experimental_inference import ModelProcess, ManualProcess


def synthetic_landmarks(image):
    h,w=image.shape[:2]
    points=np.tile([w*.5,h*.45],(468,1)).astype(float)
    points[234]=[w*.15,h*.5]; points[454]=[w*.85,h*.5]
    for index,position in {151:(.5,.2),9:(.5,.25),117:(.3,.5),50:(.32,.55),346:(.7,.5),280:(.68,.55)}.items():
        points[index]=[w*position[0],h*position[1]]
    return points,None


if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='matchme-browser-synthetic-') as directory:
        api.MODEL_PATH=Path(directory)/'absent-model.joblib'
        feedback.FEEDBACK_DIR=Path(directory)/'feedback'
        batch_features.get_landmarks=synthetic_landmarks
        experimental=ModelProcess(True,detector=synthetic_landmarks)
        manual=ManualProcess(detector=synthetic_landmarks)
        api.get_service=lambda: experimental
        api.get_manual_service=lambda: manual
        api.app.add_middleware(CORSMiddleware,allow_origins=['http://127.0.0.1:5178'],allow_methods=['GET','POST'],allow_headers=['*'])
        try: uvicorn.run(api.app,host='127.0.0.1',port=8007,access_log=False)
        finally: experimental.close();manual.close()
