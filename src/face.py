import atexit
import cv2
import mediapipe as mp
import numpy as np
from threading import Lock


mp_face = mp.solutions.face_mesh

_detector = None
_lock = Lock()


def get_detector():
    global _detector

    if _detector is None:
        _detector = mp_face.FaceMesh(
            static_image_mode=True,
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.6
        )

    return _detector


def get_landmarks(img_bgr):

    # Validate input
    if (
        not isinstance(img_bgr, np.ndarray)
        or img_bgr.size == 0
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.dtype != np.uint8
    ):
        return None, "Invalid image."

    h, w = img_bgr.shape[:2]

    img_rgb = cv2.cvtColor(
        img_bgr, cv2.COLOR_BGR2RGB
    )

    # Reuse detector safely
    with _lock:
        detector = get_detector()
        result = detector.process(img_rgb)

    if not result.multi_face_landmarks:
        return None, "No face found."

    if len(result.multi_face_landmarks) > 1:
        return None, "More than one face found."

    pts = np.array([
        (p.x * w, p.y * h)
        for p in result.multi_face_landmarks[0].landmark
    ], dtype=np.float32)

    # Validate landmark coordinates
    if not np.isfinite(pts).all():
        return None, "Invalid facial landmarks."

    # Ensure coordinates remain within image boundaries
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

    # Check face size
    face_width = np.linalg.norm(
        pts[234] - pts[454]
    )

    if face_width < 50:
        return None, "Face is too small."

    return pts, None


def close_detector():
    global _detector

    with _lock:
        if _detector is not None:
            _detector.close()
            _detector = None


atexit.register(close_detector)