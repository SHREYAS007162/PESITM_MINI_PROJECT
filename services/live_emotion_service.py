"""Live camera analysis: analyse frames in the background and keep the shown result steady.

The video stream is never blocked. The camera callback only stores the newest frame. A
background thread takes that frame every `interval_s` seconds, encodes it as JPEG, and passes
it to the same analyze_fn(image_bytes) that snapshot mode uses. Readings are smoothed by
majority vote, so the displayed emotion doesn't flicker from frame to frame.

Frames are held in memory only. Nothing is written to disk.
"""

import logging
import threading
from collections import Counter, deque

import cv2

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_S = 1.0
DEFAULT_WINDOW = 5
DEFAULT_MIN_VOTES = 3
JPEG_QUALITY = 85

WAITING_MESSAGE = "Waiting for the camera..."


def encode_jpeg(frame_bgr):
    """Encode a BGR frame as JPEG bytes, the same input analyze_face() takes."""
    ok, buffer = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("The camera frame could not be encoded. Check the camera and try again.")
    return buffer.tobytes()


class EmotionSmoother:
    """Majority vote over the last `window` readings.

    A result is shown only when the same emotion wins at least `min_votes` of those readings.
    Until then, current() returns None, so the page does not show an unstable value.
    """

    def __init__(self, window=DEFAULT_WINDOW, min_votes=DEFAULT_MIN_VOTES):
        if not 1 <= min_votes <= window:
            raise ValueError("min_votes must be between 1 and window")
        self._min_votes = min_votes
        self._window = window
        self._readings = deque(maxlen=window)

    def add(self, emotion, confidence, suggested_mood):
        self._readings.append((emotion, float(confidence), suggested_mood))

    def clear(self):
        self._readings.clear()

    def current(self):
        if not self._readings:
            return None
        counts = Counter(emotion for emotion, _, _ in self._readings)
        emotion, votes = counts.most_common(1)[0]
        if votes < self._min_votes:
            return None
        matching = [(confidence, mood) for e, confidence, mood in self._readings if e == emotion]
        return {
            "emotion": emotion,
            "confidence": sum(c for c, _ in matching) / len(matching),
            "suggested_mood": matching[-1][1],
            "votes": votes,
            "window": self._window,
        }


class LiveEmotionAnalyzer:
    """Analyses the newest submitted frame in a background thread.

    submit() is cheap and never blocks, so it is safe to call from a video callback.
    Each frame is analysed at most once. If no new frame arrives, nothing is re-analysed.
    """

    def __init__(self, analyze_fn, interval_s=DEFAULT_INTERVAL_S, smoother=None):
        if not callable(analyze_fn):
            raise TypeError("analyze_fn must be callable")
        self._analyze_fn = analyze_fn
        self._interval = interval_s
        self._smoother = smoother or EmotionSmoother()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._latest_frame = None
        self._frame_seq = 0
        self._last_analysed_seq = 0
        self._analysed = 0
        self._message = WAITING_MESSAGE

    def submit(self, frame_bgr):
        with self._lock:
            self._latest_frame = frame_bgr
            self._frame_seq += 1

    def start(self):
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="live-emotion", daemon=True)
        self._thread.start()

    def stop(self, timeout=5.0):
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        self._thread = None

    @property
    def running(self):
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop_event.is_set()
        )

    def snapshot(self):
        with self._lock:
            return {
                "message": self._message,
                "analysed": self._analysed,
                "result": self._smoother.current(),
            }

    def _run(self):
        while not self._stop_event.is_set():
            frame = None
            with self._lock:
                if self._latest_frame is not None and self._frame_seq != self._last_analysed_seq:
                    frame = self._latest_frame
                    self._last_analysed_seq = self._frame_seq
            if frame is None:
                self._stop_event.wait(0.1)
                continue
            self._analyse(frame)
            self._stop_event.wait(self._interval)

    def _analyse(self, frame):
        try:
            reading = self._analyze_fn(encode_jpeg(frame))
        except ValueError as exc:
            # No usable face in this frame, or several faces. Drop earlier readings so the
            # display does not keep showing an emotion for a face that has left.
            self._set_failure(str(exc).strip() or "No usable face in view.")
            return
        except RuntimeError as exc:
            # A setup problem, such as DeepFace not being installed. Retrying won't help.
            logger.error("Live emotion analysis cannot continue: %s", exc)
            self._set_failure(str(exc))
            self._stop_event.set()
            return
        except Exception:
            logger.exception("Live emotion analysis failed for one frame")
            self._set_failure("Analysis failed for this frame. Trying again.")
            return

        with self._lock:
            self._smoother.add(reading["emotion"], reading["confidence"], reading["suggested_mood"])
            self._analysed += 1
            self._message = ""

    def _set_failure(self, message):
        with self._lock:
            self._smoother.clear()
            self._message = message
