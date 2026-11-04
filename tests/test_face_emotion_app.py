import os
import random
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

# Import the real modules first so OpenCV and friends load before any stubbing.
from services import emotion_service
from services.mood_mapping_service import MOODS
from utils.csv_handler import NUMERIC_FEATURE_COLS

REPO = Path(__file__).resolve().parent.parent
APP = REPO / "face_emotion_app.py"
ENV_KEY = "MOODTUNES_DATA_CSV"


class _StopApp(Exception):
    """Raised by the stubbed st.stop(), which ends a Streamlit run early."""


def _synthetic_catalogue_csv(path, n=30, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        row = {"name": f"Test Song {i}", "artists": f"['Artist {i % 5}']"}
        for col in NUMERIC_FEATURE_COLS:
            row[col] = rng.uniform(0.0, 1.0)
        row["year"] = 1980 + (i % 40)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return {row["name"] for row in rows}


def _fake_streamlit():
    st = mock.MagicMock(name="streamlit")
    # Make the cache decorator a no-op, so the wrapped function runs directly in tests.
    st.cache_resource = lambda **kwargs: (lambda func: func)
    st.stop = mock.Mock(side_effect=_StopApp)
    return st


class AppWiringTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

        # Save only the entries this test changes, then restore them exactly afterwards.
        self._saved_modules = {
            key: sys.modules.get(key) for key in ("streamlit", "ui.face_emotion_page")
        }
        self._saved_env = os.environ.get(ENV_KEY)

        self.st = _fake_streamlit()
        self.render = mock.Mock(name="render_face_emotion_page")
        page_module = types.ModuleType("ui.face_emotion_page")
        page_module.render_face_emotion_page = self.render
        sys.modules["streamlit"] = self.st
        sys.modules["ui.face_emotion_page"] = page_module

    def tearDown(self):
        for key, value in self._saved_modules.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        if self._saved_env is None:
            os.environ.pop(ENV_KEY, None)
        else:
            os.environ[ENV_KEY] = self._saved_env
        self._tmp.cleanup()

    def _run_app(self):
        try:
            runpy.run_path(str(APP), run_name="__main__")
        except _StopApp:
            return "stopped"
        return "rendered"

    def test_missing_dataset_shows_error_and_does_not_render(self):
        os.environ[ENV_KEY] = str(self.tmp / "missing.csv")
        outcome = self._run_app()
        self.assertEqual(outcome, "stopped")
        self.st.error.assert_called_once()
        self.assertIn("could not be loaded", self.st.error.call_args[0][0])
        self.render.assert_not_called()

    def test_page_receives_real_analysis_moods_and_dataset_recommendations(self):
        csv_path = self.tmp / "data.csv"
        names = _synthetic_catalogue_csv(csv_path)
        os.environ[ENV_KEY] = str(csv_path)

        self.assertEqual(self._run_app(), "rendered")
        self.render.assert_called_once()
        kwargs = self.render.call_args.kwargs

        self.assertIs(kwargs["analyze_fn"], emotion_service.analyze_face)
        self.assertEqual(kwargs["mood_options"], MOODS)
        self.assertEqual(kwargs["n_songs"], 10)

        songs = kwargs["recommend_fn"]("Calm", 5)
        self.assertEqual(len(songs), 5)
        for song in songs:
            self.assertEqual(set(song), {"name", "year", "artists"})
            self.assertIn(song["name"], names)  # every song comes from the CSV


if __name__ == "__main__":
    unittest.main()
