"""Short-lived signed proposals; no images, features or persistent profile store."""
import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from src.colour_engine import ColourEngine

_KEY = secrets.token_bytes(32)
class ConfirmProfile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    proposal_token: str = Field(min_length=20, max_length=4096)
    mst: int = Field(strict=True, ge=1, le=10)
    undertone: Literal['warm','cool','neutral','unknown']


def issue_proposal(result):
    p = result['skin_profile']
    proposal = {'mst': int(p['skin_tone'].split('-')[1]), 'undertone': p['undertone']['undertone'],
        'tone_source': p['tone_source'], 'undertone_source': p['undertone']['source'],
        'model_version': p.get('model_version'), 'prediction_kind': p.get('prediction_kind'),
        'issued': time.time()}
    payload = base64.urlsafe_b64encode(json.dumps(proposal, separators=(',',':')).encode()).decode()
    return payload+'.'+hmac.new(_KEY, payload.encode(), hashlib.sha256).hexdigest()


def confirm_profile(request):
    try:
        payload, signature = request.proposal_token.rsplit('.',1)
        if not hmac.compare_digest(signature, hmac.new(_KEY,payload.encode(),hashlib.sha256).hexdigest()): raise ValueError()
        original = json.loads(base64.urlsafe_b64decode(payload))
        if not 0 <= time.time()-original['issued'] <= 900: raise ValueError()
    except Exception:
        raise ValueError('Analysis proposal expired or invalid. Re-analyse your photograph.') from None
    tone_source = original['tone_source'] if request.mst == original['mst'] else 'user_corrected'
    undertone_source = original['undertone_source'] if request.undertone == original['undertone'] else 'user_corrected'
    profile = {'skin_tone':f'MST-{request.mst}','tone_source':tone_source,
        'undertone':{'undertone':request.undertone,'source':undertone_source}, 'class_probabilities':None,
        'confirmed':True, 'prediction_kind':original.get('prediction_kind')}
    if tone_source == 'model_prediction': profile['model_version'] = original['model_version']
    if original['tone_source'] == 'model_prediction':
        profile['uncertainty_note'] = 'Experimental model suggestion reviewed by the user; independent human-labelled accuracy remains unverified.'
    return {'success':True,'mode':'confirmed_profile','skin_profile':profile,
        'recommendation':ColourEngine().recommend(request.mst,request.undertone)}
