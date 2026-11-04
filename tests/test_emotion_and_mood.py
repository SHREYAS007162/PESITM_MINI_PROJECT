import json
import random
import sys
import unittest
from unittest import mock

import cv2
import numpy as np
import pandas as pd

from services import emotion_service as es
from services import mood_mapping_service as mms
from services.recommendation_service import SongRecommender
from utils.csv_handler import NUMERIC_FEATURE_COLS


def _catalogue(n_per_group=20, seed=0):
    """Deterministic catalogue: half energetic, half calm, so mood rankings have a clear answer."""
    rng = random.Random(seed)
    rows = []
    for i in range(2 * n_per_group):
        energetic = i < n_per_group
        row = {
            "name": f"{'Fast' if energetic else 'Slow'} song {i}",
            "artists": "['Test Artist']",
        }
        for col in NUMERIC_FEATURE_COLS:
            row[col] = rng.uniform(0.0, 1.0)
        # 'year' is also a numeric feature, so it is set after the random fill, not before.
        row["year"] = 1990 + (i % 30)
        # Make the two groups clearly different on the features the moods use.
        row["energy"] = 0.9 + rng.uniform(-0.03, 0.03) if energetic else 0.2 + rng.uniform(-0.03, 0.03)
        row["acousticness"] = 0.1 if energetic else 0.9
        row["loudness"] = -4.0 if energetic else -15.0
        row["tempo"] = 140.0 if energetic else 80.0
        row["valence"] = 0.7 if energetic else 0.3
        rows.append(row)
    return pd.DataFrame(rows)


def _recommender():
    return SongRecommender(_catalogue())


def _jpeg_bytes():
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


class MoodMappingTests(unittest.TestCase):
    def test_every_emotion_has_one_suggested_and_alternatives(self):
        self.assertEqual(set(mms.EMOTION_MOODS), {"happy", "sad", "angry", "neutral", "fear", "surprise", "disgust"})
        self.assertEqual(mms.suggested_mood("sad"), "Calm")
        self.assertEqual(mms.suggested_mood("Happy"), "Happy")
        self.assertEqual(mms.alternative_moods("sad"), ["Calm", "Melancholic"])

    def test_unknown_emotion_rejected(self):
        with self.assertRaises(ValueError):
            mms.suggested_mood("confused")

    def test_profiles_use_only_recommender_features(self):
        for mood, profile in mms.MOOD_PROFILES.items():
            for feature in profile:
                self.assertIn(feature, NUMERIC_FEATURE_COLS, f"{mood} uses {feature}")

    def test_target_vector_is_in_feature_order_and_nonzero(self):
        for mood in mms.MOODS:
            vector = mms.mood_target_vector(mood)
            self.assertEqual(vector.shape, (len(NUMERIC_FEATURE_COLS),))
            self.assertGreater(np.linalg.norm(vector), 0.0, f"{mood} target is zero")
        calm = mms.mood_target_vector("Calm")
        self.assertEqual(calm[NUMERIC_FEATURE_COLS.index("energy")], -1.0)
        self.assertEqual(calm[NUMERIC_FEATURE_COLS.index("acousticness")], 1.0)

    def test_unknown_mood_rejected(self):
        with self.assertRaises(ValueError):
            mms.mood_target_vector("Furious")


class RecommendByMoodTests(unittest.TestCase):
    def test_returns_requested_count_with_metadata_only(self):
        songs = mms.recommend_by_mood(_recommender(), "Happy", n_songs=5)
        self.assertEqual(len(songs), 5)
        for song in songs:
            self.assertEqual(set(song), {"name", "year", "artists"})
        self.assertEqual(len({s["name"] for s in songs}), 5)

    def test_result_is_json_serialisable(self):
        songs = mms.recommend_by_mood(_recommender(), "Calm", n_songs=4)
        json.dumps(songs)

    def test_calm_picks_lower_energy_than_energetic(self):
        recommender = _recommender()
        calm = mms.recommend_by_mood(recommender, "Calm", n_songs=10)
        energetic = mms.recommend_by_mood(recommender, "Energetic", n_songs=10)

        def mean_energy(songs):
            names = {s["name"] for s in songs}
            rows = recommender.songs[recommender.songs["name"].isin(names)]
            return rows["energy"].mean()

        self.assertLess(mean_energy(calm), mean_energy(energetic))

    def test_invalid_inputs_rejected(self):
        recommender = _recommender()
        with self.assertRaises(ValueError):
            mms.recommend_by_mood(recommender, "Calm", n_songs=0)
        with self.assertRaises(ValueError):
            mms.recommend_by_mood(recommender, "Furious", n_songs=5)

    def test_existing_recommender_still_works(self):
        recommender = _recommender()
        seeds = [{"name": "Fast song 0", "year": 1990}]
        out = recommender.recommend_songs(seeds, n_songs=3)
        # As documented in recommend_songs: the closest n are picked first, then seeds are
        # removed, so the result can be shorter than n. The seed itself must not appear.
        self.assertLessEqual(len(out), 3)
        self.assertNotIn("Fast song 0", {s["name"] for s in out})


class AnalyzeFaceTests(unittest.TestCase):
    def _detector(self, *faces):
        return lambda image: list(faces)

    def test_single_face_returns_emotion_confidence_and_mood(self):
        scores = {"happy": 80.0, "sad": 5.0, "neutral": 15.0}
        result = es.analyze_face(_jpeg_bytes(), detect_fn=self._detector(scores))
        self.assertEqual(result["emotion"], "Happy")
        self.assertEqual(result["suggested_mood"], "Happy")
        self.assertAlmostEqual(result["confidence"], 0.8, places=6)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_sad_maps_to_calm_suggestion(self):
        scores = {"sad": 0.7, "neutral": 0.3}
        result = es.analyze_face(_jpeg_bytes(), detect_fn=self._detector(scores))
        self.assertEqual(result["emotion"], "Sad")
        self.assertEqual(result["suggested_mood"], "Calm")

    def test_scores_are_normalised_over_supported_labels(self):
        # Unsupported labels and bad values are ignored; the rest are normalised.
        scores = {"happy": 3.0, "sad": 1.0, "unknown_label": 50.0, "neutral": float("nan"), "fear": "x"}
        result = es.analyze_face(_jpeg_bytes(), detect_fn=self._detector(scores))
        self.assertEqual(result["emotion"], "Happy")
        self.assertAlmostEqual(result["confidence"], 0.75, places=6)

    def test_no_face_raises_user_message(self):
        with self.assertRaises(ValueError) as ctx:
            es.analyze_face(_jpeg_bytes(), detect_fn=self._detector())
        self.assertEqual(str(ctx.exception), es.NO_FACE)

    def test_multiple_faces_raise_user_message(self):
        faces = ({"happy": 90.0}, {"sad": 90.0})
        with self.assertRaises(ValueError) as ctx:
            es.analyze_face(_jpeg_bytes(), detect_fn=self._detector(*faces))
        self.assertEqual(str(ctx.exception), es.MULTIPLE_FACES)

    def test_unreadable_or_empty_bytes_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            es.analyze_face(b"not an image", detect_fn=self._detector({"happy": 1.0}))
        self.assertEqual(str(ctx.exception), es.UNREADABLE)
        with self.assertRaises(ValueError) as ctx:
            es.analyze_face(b"", detect_fn=self._detector({"happy": 1.0}))
        self.assertEqual(str(ctx.exception), es.NO_PHOTO)

    def test_no_usable_scores_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            es.analyze_face(_jpeg_bytes(), detect_fn=self._detector({"unknown": 1.0}))
        self.assertEqual(str(ctx.exception), es.NO_SCORES)

    def test_missing_deepface_gives_clear_error(self):
        # Force the import to fail, so the test does not depend on what is installed.
        with mock.patch.dict(sys.modules, {"deepface": None}):
            with self.assertRaises(RuntimeError) as ctx:
                es.analyze_face(_jpeg_bytes())
        self.assertIn("DeepFace is not installed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
