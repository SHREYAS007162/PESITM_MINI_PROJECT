"""Front end for the face-emotion music page (Streamlit).

This module builds the user interface only. It does not load an emotion model or rank
songs. The host app supplies both behaviours as callables, so the existing recommender
stays unchanged:

    analyze_fn(image_bytes: bytes) -> dict
        Returns {"emotion": str, "confidence": float, "suggested_mood": str}, with
        confidence on a 0-1 scale. Raise ValueError with a user-facing message when the
        photo has no face, more than one face, or cannot be read.

    recommend_fn(mood: str, n_songs: int) -> list[dict]
        Returns songs as {"name": str, "artists": str, "year": int}.

Photos stay in memory for the browser session and are never written to disk by this page.
Requires Streamlit 1.37 or newer (for st.fragment with run_every). Live mode also needs
streamlit-webrtc, which is imported only when live mode is used.

Example, inside the host app:

    from ui.face_emotion_page import render_face_emotion_page

    render_face_emotion_page(
        analyze_fn=emotion_service.analyze_face,
        recommend_fn=recommender.recommend_by_mood,
        mood_options=mood_mapping_service.MOODS,
        on_back=None,  # or a callable that opens the existing recommendations page
    )
"""

import ast
import html
import logging
import math
from typing import Callable, Optional, Sequence

import streamlit as st

from ui.live_emotion_view import render_live_panel, stop_live_analyzer

logger = logging.getLogger(__name__)

EMOTION_COLORS = {
    "happy": "#facc15",
    "sad": "#60a5fa",
    "angry": "#f87171",
    "neutral": "#a1a1aa",
    "fear": "#a78bfa",
    "surprise": "#2dd4bf",
    "disgust": "#86efac",
}
DEFAULT_EMOTION_COLOR = "#a1a1aa"

DETECTION_FAILED = "Something went wrong while analysing the photo. Please try again."
RECOMMENDATION_FAILED = "Something went wrong while finding songs. Please try again."
NO_FACE_MESSAGE = "No usable face was found. Take another photo with one face in the frame."
NO_SONGS_MESSAGE = "No songs matched this mood. Try a different mood."
UNKNOWN_ARTIST = "Unknown artist"
DISCLAIMER = (
    "This is an estimate of the facial expression in this photo. It does not show how you "
    "feel or your mental state."
)

_CAMERA_ON = "fe_camera_on"
_CAPTURE_NONCE = "fe_capture_nonce"
_ANALYSIS = "fe_analysis"
_SONGS = "fe_songs"
_MOOD_SELECT = "fe_mood_select"
_CAMERA_MODE = "fe_camera_mode"

_STYLE = """
<style>
:root {
  --mt-bg: #0c0c14;
  --mt-surface: #161624;
  --mt-border: #262640;
  --mt-text: #f2f2f7;
  --mt-muted: #9a9ab0;
  --mt-accent: #8b5cf6;
  --mt-accent-2: #22d3ee;
  --mt-radius: 14px;
}
.mt-hero { padding: 4px 0 12px; }
.mt-hero h1 { font-size: 2rem; margin: 0 0 6px; letter-spacing: -0.02em; }
.mt-hero p { color: var(--mt-muted); margin: 0; max-width: 62ch; }
.mt-panel {
  background: var(--mt-surface); border: 1px solid var(--mt-border);
  border-radius: var(--mt-radius); padding: 16px 18px; margin-bottom: 12px; line-height: 1.5;
}
.mt-muted { color: var(--mt-muted); font-size: 0.875rem; }
.mt-badge {
  display: inline-block; padding: 4px 14px; border-radius: 999px;
  font-weight: 700; font-size: 0.95rem; color: #0c0c14;
}
.mt-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 14px; margin-top: 8px;
}
.mt-card {
  position: relative; overflow: hidden; background: var(--mt-surface);
  border: 1px solid var(--mt-border); border-radius: var(--mt-radius);
  padding: 16px 16px 14px; transition: transform 0.15s ease, border-color 0.15s ease;
}
.mt-card::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--mt-accent), var(--mt-accent-2));
}
.mt-card:hover { transform: translateY(-2px); border-color: var(--mt-accent); }
.mt-card__index { color: var(--mt-muted); font-size: 0.75rem; font-variant-numeric: tabular-nums; }
.mt-card__title {
  color: var(--mt-text); font-weight: 600; margin-top: 6px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.mt-card__meta {
  color: var(--mt-muted); font-size: 0.85rem; margin-top: 2px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
@media (prefers-reduced-motion: reduce) {
  .mt-card { transition: none; }
  .mt-card:hover { transform: none; }
}
</style>
"""


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit calls, so they can be tested directly)
# ---------------------------------------------------------------------------

def _esc(value) -> str:
    """Escape any value for safe insertion into HTML."""
    return html.escape(str(value), quote=True)


def _normalise_analysis(raw) -> Optional[dict]:
    """Return a clean analysis dict, or None if the host returned something unusable."""
    try:
        emotion = str(raw["emotion"]).strip()
        suggested = str(raw["suggested_mood"]).strip()
        confidence = float(raw["confidence"])
    except (KeyError, TypeError, ValueError):
        return None
    if not emotion or not suggested or not math.isfinite(confidence):
        return None
    return {
        "emotion": emotion,
        "suggested_mood": suggested,
        "confidence": min(max(confidence, 0.0), 1.0),
    }


def _format_artists(value) -> str:
    """Turn the dataset's artists field into readable text.

    The Spotify CSV stores artists as a Python list literal, e.g. "['Nirvana', 'X']".
    That is shown as "Nirvana, X". Anything else is shown as given.
    """
    text = str(value or "").strip()
    if not text:
        return UNKNOWN_ARTIST
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
        if isinstance(parsed, (list, tuple)):
            return ", ".join(str(a) for a in parsed) or UNKNOWN_ARTIST
    return text


def _normalise_song(raw) -> Optional[dict]:
    """Return {'name', 'year', 'artists'} for one song, or None if it is unusable."""
    try:
        name = str(raw["name"]).strip()
        year = int(raw["year"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not name:
        return None
    return {"name": name, "year": year, "artists": _format_artists(raw.get("artists"))}


def _song_grid_html(songs: Sequence[dict]) -> str:
    """Build the card grid. Every value is escaped, so song metadata cannot inject markup."""
    cards = []
    for index, song in enumerate(songs, start=1):
        name = _esc(song["name"])
        artists = _esc(song["artists"])
        cards.append(
            '<div class="mt-card">'
            f'<div class="mt-card__index">{index:02d}</div>'
            f'<div class="mt-card__title" title="{name}">{name}</div>'
            f'<div class="mt-card__meta" title="{artists}">{artists}</div>'
            f'<div class="mt-card__meta">{_esc(song["year"])}</div>'
            '</div>'
        )
    return '<div class="mt-grid">' + "".join(cards) + "</div>"


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_state() -> None:
    st.session_state.setdefault(_CAMERA_ON, False)
    st.session_state.setdefault(_CAPTURE_NONCE, 0)
    st.session_state.setdefault(_ANALYSIS, None)
    st.session_state.setdefault(_SONGS, None)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def _run_detection(image_bytes: bytes, analyze_fn, mood_options: Sequence[str]) -> None:
    st.session_state[_ANALYSIS] = None
    st.session_state[_SONGS] = None
    try:
        with st.spinner("Estimating facial expression..."):
            raw = analyze_fn(image_bytes)
    except ValueError as exc:
        st.warning(str(exc).strip() or NO_FACE_MESSAGE)
        return
    except Exception:
        logger.exception("Facial expression analysis failed")
        st.error(DETECTION_FAILED)
        return

    analysis = _normalise_analysis(raw)
    if analysis is None:
        logger.error("analyze_fn returned an unexpected result of type %s", type(raw).__name__)
        st.error(DETECTION_FAILED)
        return

    st.session_state[_ANALYSIS] = analysis
    # Pre-select the suggested mood. The user can still change it in the selector below.
    if analysis["suggested_mood"] in mood_options:
        st.session_state[_MOOD_SELECT] = analysis["suggested_mood"]


def _run_recommendation(mood: str, recommend_fn, n_songs: int) -> None:
    st.session_state[_SONGS] = None
    try:
        with st.spinner("Finding songs..."):
            raw_songs = recommend_fn(mood, n_songs)
            songs = [s for s in (_normalise_song(r) for r in (raw_songs or [])) if s]
    except ValueError as exc:
        st.warning(str(exc).strip() or NO_SONGS_MESSAGE)
        return
    except Exception:
        logger.exception("Song recommendation failed for mood %r", mood)
        st.error(RECOMMENDATION_FAILED)
        return
    st.session_state[_SONGS] = songs


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _render_intro() -> None:
    st.markdown(
        '<div class="mt-hero">'
        '<h1>Face emotion music</h1>'
        '<p>Take a photo and we will estimate your facial expression, then suggest songs that '
        'fit the mood. You can change the mood yourself at any time.</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def _render_camera(analyze_fn, mood_options: Sequence[str]) -> None:
    st.subheader("Face photo")
    mode = st.radio(
        "Camera mode",
        ["Snapshot", "Live"],
        horizontal=True,
        key=_CAMERA_MODE,
        help="Snapshot: take one photo and analyse it. Live: analyse the camera about once a second.",
    )
    if mode == "Live":
        render_live_panel(analyze_fn, _MOOD_SELECT, mood_options)
        return
    stop_live_analyzer()

    if not st.session_state[_CAMERA_ON]:
        st.markdown(
            '<div class="mt-panel">'
            '<div>Start the camera to take a photo. Your browser will ask for camera permission. '
            'Nothing is captured until you take a photo.</div>'
            '<div class="mt-muted" style="margin-top:8px">Photos are not saved to disk. '
            'You can skip the camera and choose a mood directly.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("Start camera", type="primary", key="fe_start_camera"):
            st.session_state[_CAMERA_ON] = True
            st.rerun()
        return

    photo = st.camera_input(
        "Take a photo",
        key=f"fe_camera_{st.session_state[_CAPTURE_NONCE]}",
        help="Face the camera with one face in the frame, in good light.",
    )

    detect_col, stop_col = st.columns(2)
    with detect_col:
        detect_clicked = st.button(
            "Detect emotion", type="primary", disabled=photo is None, key="fe_detect",
        )
    with stop_col:
        stop_clicked = st.button("Stop camera", key="fe_stop_camera")

    if stop_clicked:
        st.session_state[_CAMERA_ON] = False
        st.session_state[_ANALYSIS] = None
        st.session_state[_SONGS] = None
        st.rerun()

    if detect_clicked and photo is not None:
        _run_detection(photo.getvalue(), analyze_fn, mood_options)


def _render_result_panel() -> None:
    analysis = st.session_state[_ANALYSIS]
    if analysis is None:
        st.markdown(
            '<div class="mt-panel mt-muted">The detected expression and suggested mood appear '
            'here. You can also pick a mood below without the camera.</div>',
            unsafe_allow_html=True,
        )
        return

    color = EMOTION_COLORS.get(analysis["emotion"].lower(), DEFAULT_EMOTION_COLOR)
    st.markdown(
        '<div class="mt-panel">'
        '<div class="mt-muted">Estimated facial expression</div>'
        f'<div style="margin:8px 0 14px">'
        f'<span class="mt-badge" style="background:{color}">{_esc(analysis["emotion"])}</span>'
        '</div>'
        '<div class="mt-muted">Suggested mood: '
        f'<strong style="color:var(--mt-text)">{_esc(analysis["suggested_mood"])}</strong>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    percent = round(analysis["confidence"] * 100)
    st.progress(analysis["confidence"], text=f"Confidence {percent}%")
    st.caption(DISCLAIMER)


def _render_songs() -> None:
    songs = st.session_state[_SONGS]
    if songs is None:
        return
    if not songs:
        st.info(NO_SONGS_MESSAGE)
        return
    st.subheader(f"Recommended songs ({len(songs)})")
    st.markdown(_song_grid_html(songs), unsafe_allow_html=True)


def _render_footer(on_back: Optional[Callable[[], None]]) -> None:
    camera_on = st.session_state[_CAMERA_ON] and st.session_state.get(_CAMERA_MODE) != "Live"
    if not camera_on and on_back is None:
        return

    st.divider()
    left, right = st.columns(2)
    with left:
        if camera_on and st.button("Capture another image", key="fe_capture_another"):
            st.session_state[_CAPTURE_NONCE] += 1
            st.session_state[_ANALYSIS] = None
            st.session_state[_SONGS] = None
            st.rerun()
    with right:
        if on_back is not None and st.button("Back to normal recommendations", key="fe_back"):
            on_back()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def render_face_emotion_page(
    analyze_fn: Callable[[bytes], dict],
    recommend_fn: Callable[[str, int], list],
    mood_options: Sequence[str],
    on_back: Optional[Callable[[], None]] = None,
    n_songs: int = 10,
) -> None:
    """Draw the page. Call once per Streamlit script run."""
    if not mood_options:
        st.error("No moods are configured for this page.")
        return

    _init_state()
    st.markdown(_STYLE, unsafe_allow_html=True)
    _render_intro()

    camera_col, result_col = st.columns([1, 1], gap="large")
    with camera_col:
        _render_camera(analyze_fn, mood_options)
    with result_col:
        _render_result_panel()
        mood = st.selectbox(
            "Music mood",
            options=list(mood_options),
            key=_MOOD_SELECT,
            help="After detection, the suggested mood is selected. Change it to override.",
        )
        if st.button("Recommend music", type="primary", key="fe_recommend"):
            _run_recommendation(mood, recommend_fn, n_songs)

    _render_songs()
    _render_footer(on_back)
