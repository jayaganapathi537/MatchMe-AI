"""Shared ML contract and split audit; no image files are opened here."""
from importlib.metadata import version
from itertools import combinations
import platform
import numpy as np

FEATURES = ['L', 'a', 'b', 'hue', 'chroma', 'ita', 'ba_ratio', 'a_std', 'b_std']
CLASSES = list(range(1, 11))
PREPROCESSING_VERSION = 'skin-patches-v1'
ARTIFACT_VERSION = 1
SEED = 42


def dependencies():
    import cv2
    return {'python': platform.python_version(), 'opencv': cv2.__version__, **{name: version(name) for name in ('numpy', 'pandas', 'scikit-learn', 'mediapipe', 'joblib')}}


def validate_artifact(artifact, allow_experimental=False):
    experimental = artifact.get("experimental_academic", False)
    if experimental and not allow_experimental:
        raise ValueError("Academic experimental models require explicit opt-in and are not production models.")
    expected_classes = artifact.get("classes") if experimental else CLASSES
    if experimental and (not isinstance(expected_classes, list) or not expected_classes or expected_classes != sorted(set(expected_classes)) or not set(expected_classes).issubset(CLASSES)):
        raise ValueError("Invalid experimental class schema.")
    if artifact.get('artifact_version') != ARTIFACT_VERSION or artifact.get('features') != FEATURES or artifact.get('classes') != expected_classes:
        raise ValueError('Incompatible model feature schema or artifact version.')
    if artifact.get('preprocessing_version') != PREPROCESSING_VERSION or artifact.get('normalization') not in ('none', 'gray_world'):
        raise ValueError('Incompatible preprocessing settings.')
    model = artifact.get('model')
    if getattr(model, 'n_features_in_', None) != len(FEATURES) or list(getattr(model, 'classes_', [])) != expected_classes:
        raise ValueError('Estimator schema does not match artifact.')


def audit_dataset(df):
    required = set(FEATURES + ['mst', 'split', 'sha256', 'normalization', 'preprocessing_version'])
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(df.columns))}')
    if df.empty or not df['split'].isin(['train', 'val', 'test']).all():
        raise ValueError('Invalid or empty dataset splits.')
    if not df['mst'].isin(CLASSES).all() or not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError('Invalid labels or numerical features.')
    if not df['sha256'].astype(str).str.fullmatch(r'[0-9a-fA-F]{64}').all():
        raise ValueError('Complete SHA256 provenance is required for duplicate auditing.')
    hashes = df['sha256'].str.lower()
    if hashes.duplicated().any():
        raise ValueError('Exact duplicate images detected within or across splits.')
    if df['normalization'].nunique(dropna=False) != 1 or df['normalization'].iloc[0] not in ('none', 'gray_world'):
        raise ValueError('Inconsistent normalization.')
    if not (df['preprocessing_version'] == PREPROCESSING_VERSION).all():
        raise ValueError('Incompatible preprocessing version.')
    identity = 'unverified: trustworthy complete identity metadata unavailable'
    if 'person_id' in df:
        ids = df['person_id'].astype('string').str.strip().replace('', None)
        for left, right in combinations(('train', 'val', 'test'), 2):
            if set(ids[df['split'] == left].dropna()) & set(ids[df['split'] == right].dropna()):
                raise ValueError('Identity leakage detected across splits.')
        if ids.notna().all() and 'identity_trustworthy' in df and df['identity_trustworthy'].eq(True).all():
            identity = 'verified against supplied trustworthy identity metadata'
    return {'normalization': df['normalization'].iloc[0], 'identity_independence': identity,
            'splits': {split: {'samples': int((df['split'] == split).sum()), 'classes': {str(k): int(v) for k, v in df[df['split'] == split]['mst'].value_counts().sort_index().items()}} for split in ('train', 'val', 'test')}}
