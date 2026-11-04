"""Estimate the facial expression in one photo with a pretrained model (DeepFace).

No model is trained here. The photo is decoded in memory, analysed, and discarded. Nothing is
written to disk.

The result is an estimate of the facial expression visible in the photo. It is not a measure
of how the person feels, and it says nothing about their mental state.

analyze_face() matches the `analyze_fn(image_bytes)` contract used by ui/face_emotion_page.py.
"""

import logging
import math

import cv2
import numpy as np

from services.mood_mapping_service import EMOTION_MOODS, suggested_mood

logger = logging.getLogger(__name__)

# The seven labels the pretrained model outputs.
EMOTIONS = tuple(EMOTION_MOODS)
MAX_IMAGE_BYTES = 10 * 1024 * 1024

NO_PHOTO = "No photo was received. Take a photo and try again."
TOO_LARGE = "That photo is too large. Try a smaller image."
UNREADABLE = "The photo could not be read. Take another photo."
NO_FACE = "No face was found. Take another photo with one face in the frame, in good light."
MULTIPLE_FACES = "More than one face was found. Take a photo with only one face in the frame."
NO_SCORES = "The emotion model returned no usable scores. Try another photo."


def decode_photo(image_bytes):
    """Decode JPEG or PNG bytes into a BGR image in memory. Raises ValueError if unusable."""
    if not image_bytes:
        raise ValueError(NO_PHOTO)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(TOO_LARGE)
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(UNREADABLE)
    return image


def dominant_emotion(scores):
    """Return (emotion, confidence) for one face's {label: score} dict.

    Labels outside the seven supported emotions are ignored. Scores are normalised over the
    supported labels, so the result works whether the model reports percentages or fractions.
    """
    usable = {}
    for label, value in scores.items():
        key = str(label).strip().lower()
        if key not in EMOTIONS:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0:
            usable[key] = number

    total = sum(usable.values())
    if not usable or total <= 0:
        raise ValueError(NO_SCORES)

    best = max(usable, key=usable.get)
    return best, usable[best] / total


def _deepface_detect(image_bgr):
    """Return one {label: score} dict per face, using the pretrained DeepFace emotion model.

    DeepFace raises ValueError when enforce_detection finds no face. That case returns an empty
    list, so the caller reports it as "no face".
    """
    try:
        from deepface import DeepFace
    except ImportError as exc:
        raise RuntimeError(
            "DeepFace is not installed. Install requirements-emotion.txt to use face emotion "
            "detection."
        ) from exc

    try:
        results = DeepFace.analyze(
            img_path=image_bgr,
            actions=["emotion"],
            enforce_detection=True,
            detector_backend="opencv",
        )
    except ValueError:
        logger.info("DeepFace found no face in the photo")
        return []

    if isinstance(results, dict):
        results = [results]
    return [item["emotion"] for item in results if isinstance(item, dict) and "emotion" in item]


def analyze_face(image_bytes, detect_fn=None):
    """Return {'emotion', 'confidence', 'suggested_mood'} for one photo.

    `detect_fn(image_bgr)` returns one {label: score} dict per detected face. It defaults to
    DeepFace. Tests pass a fake detector.

    Raises ValueError with a user-facing message when the photo cannot be read, has no face,
    or has more than one face. Other failures, including a missing DeepFace install, propagate.
    """
    image = decode_photo(image_bytes)
    detect = detect_fn or _deepface_detect

    faces = detect(image)
    if not faces:
        raise ValueError(NO_FACE)
    if len(faces) > 1:
        raise ValueError(MULTIPLE_FACES)

    emotion, confidence = dominant_emotion(faces[0])
    return {
        "emotion": emotion.capitalize(),
        "confidence": confidence,
        "suggested_mood": suggested_mood(emotion),
    }
