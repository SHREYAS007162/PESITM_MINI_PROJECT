import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts import evaluate_emotion as ev


def _fake_detect(image_bgr):
    """Fake detector driven by brightness: dark -> no face, bright -> happy, mid -> sad."""
    mean = float(image_bgr.mean())
    if mean < 50:
        return []
    if mean > 200:
        return [{"happy": 1.0}]
    return [{"sad": 1.0}]


def _write_photo(folder, name, value):
    folder.mkdir(parents=True, exist_ok=True)
    image = np.full((64, 64, 3), value, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    (folder / name).write_bytes(buffer.tobytes())


class EvaluateEmotionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "eval_set"

        # happy: 3 bright photos (predicted happy, correct), 1 dark photo (no face)
        for i in range(3):
            _write_photo(self.root / "happy", f"h{i}.png", 230)
        _write_photo(self.root / "happy", "h_noface.png", 20)

        # sad: 2 mid photos (predicted sad, correct), 1 bright photo (predicted happy, wrong)
        for i in range(2):
            _write_photo(self.root / "sad", f"s{i}.png", 120)
        _write_photo(self.root / "sad", "s_wrong.png", 230)

        # Folder name is not a supported emotion, so it must be skipped entirely.
        _write_photo(self.root / "bored", "b0.png", 120)

    def tearDown(self):
        self._tmp.cleanup()

    def test_counts_and_accuracy(self):
        summary = ev.evaluate(self.root, detect_fn=_fake_detect)
        self.assertEqual(summary["photos"], 7)          # bored/ skipped
        self.assertEqual(summary["predicted"], 6)
        self.assertEqual(summary["no_prediction"], 1)
        self.assertEqual(summary["correct"], 5)
        self.assertAlmostEqual(summary["accuracy_predicted"], 5 / 6)
        self.assertAlmostEqual(summary["accuracy_all"], 5 / 7)

    def test_per_emotion_recall_and_confusion(self):
        summary = ev.evaluate(self.root, detect_fn=_fake_detect)
        self.assertAlmostEqual(summary["per_emotion_recall"]["happy"], 1.0)
        self.assertAlmostEqual(summary["per_emotion_recall"]["sad"], 2 / 3)
        self.assertEqual(summary["confusion"]["sad"], {"sad": 2, "happy": 1})
        self.assertNotIn("bored", summary["confusion"])

    def test_records_explain_no_prediction(self):
        summary = ev.evaluate(self.root, detect_fn=_fake_detect)
        missed = [r for r in summary["records"] if r["status"] != "ok"]
        self.assertEqual(len(missed), 1)
        self.assertTrue(missed[0]["path"].endswith("h_noface.png"))
        self.assertEqual(missed[0]["prediction"], "")

    def test_no_predictions_gives_no_accuracy(self):
        summary = ev.summarise([{"path": "x", "label": "happy", "prediction": "", "confidence": "", "status": "no face"}])
        self.assertIsNone(summary["accuracy_predicted"])
        self.assertEqual(summary["accuracy_all"], 0.0)

    def test_missing_folder_exits(self):
        with self.assertRaises(SystemExit):
            ev.evaluate(Path(self._tmp.name) / "does_not_exist", detect_fn=_fake_detect)

    def test_csv_output(self):
        summary = ev.evaluate(self.root, detect_fn=_fake_detect)
        out = Path(self._tmp.name) / "results.csv"
        ev.write_csv(summary["records"], out)
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], ",".join(ev.CSV_FIELDS))
        self.assertEqual(len(lines), 1 + 7)


if __name__ == "__main__":
    unittest.main()
