"""Emotion-to-mood mapping, and mood-based song ranking on the existing recommender.

The dataset has no mood labels. A mood is a target profile over the existing audio features,
written as z-scores: 0 means the catalogue average, +1 means one standard deviation above it.
Features not listed in a profile are 0.

Ranking reuses the SongRecommender's own scaled feature matrix and cosine distance, the same
method its recommend_songs() uses. This module does not change recommendation_service.py.

The profile values are design choices, not learned from data. Tune them by listening to the
results.
"""

import numpy as np
from scipy.spatial.distance import cdist

from utils.csv_handler import METADATA_COLS, NUMERIC_FEATURE_COLS

# Emotion -> moods, from the project spec. The first mood is suggested; the rest are alternatives.
EMOTION_MOODS = {
    "happy": ["Happy", "Energetic"],
    "sad": ["Calm", "Melancholic"],
    "angry": ["Calm", "Relaxing"],
    "neutral": ["Balanced", "Popular"],
    "fear": ["Calm", "Soothing"],
    "surprise": ["Energetic", "Upbeat"],
    "disgust": ["Relaxing", "Positive"],
}

# Mood -> target z-scores over the audio features.
MOOD_PROFILES = {
    "Happy": {"valence": 1.0, "energy": 0.5, "danceability": 0.5},
    "Energetic": {"energy": 1.0, "tempo": 0.5, "loudness": 0.5},
    "Calm": {"energy": -1.0, "acousticness": 1.0, "loudness": -0.5},
    "Melancholic": {"valence": -1.0, "energy": -0.5, "acousticness": 0.5},
    "Relaxing": {"energy": -0.8, "acousticness": 0.8, "tempo": -0.5},
    "Soothing": {"energy": -0.6, "acousticness": 0.6, "instrumentalness": 0.4, "loudness": -0.4},
    "Balanced": {"valence": 0.2, "energy": 0.2, "popularity": 0.4},
    "Popular": {"popularity": 1.0},
    "Upbeat": {"energy": 0.7, "valence": 0.7, "tempo": 0.7, "danceability": 0.5},
    "Positive": {"valence": 1.0, "popularity": 0.3},
}

MOODS = list(MOOD_PROFILES)


def _check_profiles():
    """Fail at import time if a profile names a feature the recommender does not use."""
    for mood, profile in MOOD_PROFILES.items():
        unknown = [feature for feature in profile if feature not in NUMERIC_FEATURE_COLS]
        if unknown:
            raise ValueError(f"Mood '{mood}' uses unknown features: {', '.join(unknown)}")
    for emotion, moods in EMOTION_MOODS.items():
        missing = [mood for mood in moods if mood not in MOOD_PROFILES]
        if missing:
            raise ValueError(f"Emotion '{emotion}' maps to undefined moods: {', '.join(missing)}")


_check_profiles()


def suggested_mood(emotion):
    """Return the mood suggested for an emotion label, e.g. 'happy' -> 'Happy'."""
    key = str(emotion).strip().lower()
    if key not in EMOTION_MOODS:
        raise ValueError(f"Unknown emotion: {emotion!r}")
    return EMOTION_MOODS[key][0]


def alternative_moods(emotion):
    """Return every mood listed for an emotion, suggested mood first."""
    key = str(emotion).strip().lower()
    if key not in EMOTION_MOODS:
        raise ValueError(f"Unknown emotion: {emotion!r}")
    return list(EMOTION_MOODS[key])


def mood_target_vector(mood):
    """Return the mood's target as a vector in the recommender's scaled feature space.

    The recommender standardises features with StandardScaler, so a z-score target can be
    used directly. Its order matches NUMERIC_FEATURE_COLS, which is the recommender's order.
    """
    if mood not in MOOD_PROFILES:
        raise ValueError(f"Unknown mood: {mood!r}")
    vector = np.zeros(len(NUMERIC_FEATURE_COLS))
    for feature, z_score in MOOD_PROFILES[mood].items():
        vector[NUMERIC_FEATURE_COLS.index(feature)] = z_score
    return vector


def recommend_by_mood(recommender, mood, n_songs=10):
    """Return up to n_songs catalogue songs closest to the mood's target profile.

    `recommender` is a SongRecommender. Each result is {'name', 'year', 'artists'}, the same
    shape as recommend_songs(). Songs are not filtered by seed, since there are no seeds here.
    """
    n_songs = int(n_songs)
    if n_songs < 1:
        raise ValueError('n_songs must be at least 1')

    target = mood_target_vector(mood).reshape(1, -1)
    distances = cdist(target, recommender.scaled_features, 'cosine')[0]
    # A song with no usable features gives NaN distance. Push it to the end of the ranking.
    distances = np.where(np.isnan(distances), np.inf, distances)

    closest = np.argsort(distances)[:n_songs]
    return recommender.songs.iloc[closest][METADATA_COLS].to_dict(orient='records')
