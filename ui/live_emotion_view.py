"""Live camera panel for the face-emotion page (streamlit-webrtc).

The camera starts only when the user presses START in the widget. Frames are analysed in the
background by LiveEmotionAnalyzer, and the shown result refreshes once a second. Frames are
not saved.

streamlit-webrtc is imported only when the panel is drawn, so snapshot mode works without it.
"""

import streamlit as st

from services.live_emotion_service import LiveEmotionAnalyzer

LIVE_ANALYZER_KEY = "fe_live_analyzer"
LIVE_STREAM_KEY = "fe_live_stream"
USE_MOOD_KEY = "fe_live_use_mood"
REFRESH_SECONDS = 1

DISCLAIMER = (
    "This is an estimate of the facial expression in view. It does not show how you feel "
    "or your mental state."
)

_SINK_CLASS = None


def _get_analyzer(analyze_fn):
    analyzer = st.session_state.get(LIVE_ANALYZER_KEY)
    if analyzer is None:
        analyzer = LiveEmotionAnalyzer(analyze_fn)
        st.session_state[LIVE_ANALYZER_KEY] = analyzer
    return analyzer


def stop_live_analyzer():
    """Stop background analysis. The page calls this when it leaves live mode."""
    analyzer = st.session_state.get(LIVE_ANALYZER_KEY)
    if analyzer is not None:
        analyzer.stop()


def _frame_sink_class():
    """Return the video processor class, building it on first use."""
    global _SINK_CLASS
    if _SINK_CLASS is None:
        from streamlit_webrtc import VideoProcessorBase

        class LiveFrameSink(VideoProcessorBase):
            def __init__(self, analyzer):
                self._analyzer = analyzer

            def recv(self, frame):
                # Store the newest frame and return immediately, so the video is never held up.
                self._analyzer.submit(frame.to_ndarray(format="bgr24"))
                return frame

        _SINK_CLASS = LiveFrameSink
    return _SINK_CLASS


@st.fragment(run_every=REFRESH_SECONDS)
def _show_live_result(analyzer):
    if not analyzer.running:
        st.info("Camera is off. Press START above to begin live analysis.")
        return

    snap = analyzer.snapshot()
    result = snap["result"]
    if result is None:
        st.info(snap["message"] or "Looking for a face. Hold still, face the camera, in good light.")
        st.caption(f"Frames analysed: {snap['analysed']}")
        return

    st.markdown(f"**Detected expression:** {result['emotion']}")
    st.progress(result["confidence"], text=f"Confidence {round(result['confidence'] * 100)}%")
    st.markdown(f"**Suggested mood:** {result['suggested_mood']}")
    st.caption(
        f"Stable: {result['votes']} of the last {result['window']} readings agree. "
        f"Frames analysed: {snap['analysed']}"
    )
    st.caption(DISCLAIMER)


def render_live_panel(analyze_fn, mood_key, mood_options):
    """Draw live mode: the camera stream, a steady result, and an optional mood update.

    `mood_key` is the session-state key of the page's mood selector. Pressing "Use suggested
    mood" sets it, and the Recommend button then uses that mood as usual.
    """
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    analyzer = _get_analyzer(analyze_fn)
    st.markdown(
        '<div class="mt-panel">Press START to turn on the camera. Your browser will ask for '
        'permission. Frames are analysed about once a second and are not saved.</div>',
        unsafe_allow_html=True,
    )

    sink_cls = _frame_sink_class()
    ctx = webrtc_streamer(
        key=LIVE_STREAM_KEY,
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: sink_cls(analyzer),
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
        async_processing=True,
    )

    # Analysis runs only while the stream is playing.
    if ctx.state.playing:
        analyzer.start()
    else:
        analyzer.stop()

    _show_live_result(analyzer)

    result = analyzer.snapshot()["result"]
    if st.button("Use suggested mood", key=USE_MOOD_KEY, disabled=result is None):
        result = analyzer.snapshot()["result"]
        if result and result["suggested_mood"] in mood_options:
            # Set before the mood selector is drawn later in this run, so it shows the new value.
            st.session_state[mood_key] = result["suggested_mood"]
