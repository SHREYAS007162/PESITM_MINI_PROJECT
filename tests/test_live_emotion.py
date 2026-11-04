import time
import unittest

import numpy as np

from services import live_emotion_service as live


def _frame(value=128):
    return np.full((48, 64, 3), value, dtype=np.uint8)


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _reading(emotion="Happy", confidence=0.8, mood="Happy"):
    return {"emotion": emotion, "confidence": confidence, "suggested_mood": mood}


class EncodeTests(unittest.TestCase):
    def test_returns_jpeg_bytes(self):
        data = live.encode_jpeg(_frame())
        self.assertIsInstance(data, bytes)
        self.assertEqual(data[:2], b"\xff\xd8")  # JPEG start-of-image marker


class SmootherTests(unittest.TestCase):
    def test_no_result_until_enough_votes(self):
        smoother = live.EmotionSmoother(window=5, min_votes=3)
        smoother.add("Happy", 0.9, "Happy")
        smoother.add("Happy", 0.9, "Happy")
        self.assertIsNone(smoother.current())

    def test_majority_wins_and_confidence_is_averaged_over_matches(self):
        smoother = live.EmotionSmoother(window=5, min_votes=3)
        for emotion, conf, mood in [
            ("Happy", 0.8, "Happy"), ("Sad", 0.6, "Calm"), ("Happy", 0.6, "Happy"),
            ("Happy", 0.7, "Happy"), ("Sad", 0.9, "Calm"),
        ]:
            smoother.add(emotion, conf, mood)
        result = smoother.current()
        self.assertEqual(result["emotion"], "Happy")
        self.assertAlmostEqual(result["confidence"], (0.8 + 0.6 + 0.7) / 3)
        self.assertEqual(result["votes"], 3)
        self.assertEqual(result["window"], 5)

    def test_old_readings_fall_out_of_the_window(self):
        smoother = live.EmotionSmoother(window=3, min_votes=3)
        for _ in range(3):
            smoother.add("Sad", 0.9, "Calm")
        for _ in range(3):
            smoother.add("Happy", 0.9, "Happy")
        self.assertEqual(smoother.current()["emotion"], "Happy")

    def test_clear_resets(self):
        smoother = live.EmotionSmoother(window=3, min_votes=2)
        smoother.add("Happy", 0.9, "Happy")
        smoother.add("Happy", 0.9, "Happy")
        smoother.clear()
        self.assertIsNone(smoother.current())

    def test_invalid_vote_settings_rejected(self):
        with self.assertRaises(ValueError):
            live.EmotionSmoother(window=3, min_votes=4)
        with self.assertRaises(ValueError):
            live.EmotionSmoother(window=3, min_votes=0)


class AnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.mode = "ok"

    def _analyze(self, image_bytes):
        self.calls.append(image_bytes)
        if self.mode == "no_face":
            raise ValueError("No face was found.")
        if self.mode == "crash":
            raise KeyError("boom")
        if self.mode == "setup":
            raise RuntimeError("DeepFace is not installed.")
        return _reading()

    def _analyzer(self):
        return live.LiveEmotionAnalyzer(self._analyze, interval_s=0.01)

    def test_shows_result_after_stable_readings(self):
        analyzer = self._analyzer()
        analyzer.start()
        try:
            analyzer.submit(_frame(100))
            # Each new frame is analysed once. Submit fresh frames until the vote is stable.
            for _ in range(20):
                analyzer.submit(_frame(100))
                time.sleep(0.03)
                if analyzer.snapshot()["result"]:
                    break
            self.assertTrue(_wait_for(lambda: analyzer.snapshot()["result"] is not None))
            result = analyzer.snapshot()["result"]
            self.assertEqual(result["emotion"], "Happy")
            self.assertEqual(result["suggested_mood"], "Happy")
        finally:
            analyzer.stop()

    def test_same_frame_is_not_analysed_twice(self):
        analyzer = self._analyzer()
        analyzer.start()
        try:
            analyzer.submit(_frame(100))
            self.assertTrue(_wait_for(lambda: len(self.calls) >= 1))
            time.sleep(0.2)
            self.assertEqual(len(self.calls), 1)
        finally:
            analyzer.stop()

    def test_no_face_reports_message_and_clears_result(self):
        self.mode = "no_face"
        analyzer = self._analyzer()
        analyzer.start()
        try:
            analyzer.submit(_frame(100))
            self.assertTrue(_wait_for(lambda: analyzer.snapshot()["message"] == "No face was found."))
            snap = analyzer.snapshot()
            self.assertIsNone(snap["result"])
            self.assertEqual(snap["analysed"], 0)
            self.assertTrue(analyzer.running)  # a missing face is not a reason to stop
        finally:
            analyzer.stop()

    def test_unexpected_error_keeps_running(self):
        self.mode = "crash"
        analyzer = self._analyzer()
        analyzer.start()
        try:
            analyzer.submit(_frame(100))
            self.assertTrue(_wait_for(lambda: "Trying again" in analyzer.snapshot()["message"]))
            self.assertTrue(analyzer.running)
        finally:
            analyzer.stop()

    def test_setup_error_message_is_shown_and_loop_stops(self):
        self.mode = "setup"
        analyzer = self._analyzer()
        analyzer.start()
        try:
            analyzer.submit(_frame(100))
            self.assertTrue(_wait_for(lambda: not analyzer.running))
            self.assertIn("DeepFace is not installed", analyzer.snapshot()["message"])
        finally:
            analyzer.stop()

    def test_stop_joins_thread(self):
        analyzer = self._analyzer()
        analyzer.start()
        self.assertTrue(analyzer.running)
        analyzer.stop()
        self.assertFalse(analyzer.running)

    def test_start_is_idempotent(self):
        analyzer = self._analyzer()
        analyzer.start()
        thread = analyzer._thread
        analyzer.start()
        self.assertIs(analyzer._thread, thread)
        analyzer.stop()

    def test_rejects_non_callable(self):
        with self.assertRaises(TypeError):
            live.LiveEmotionAnalyzer("not callable")


if __name__ == "__main__":
    unittest.main()
