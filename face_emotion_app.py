"""Live face-emotion music recommender. Run from the repo root:

    streamlit run face_emotion_app.py

The app loads the Spotify songs CSV once, with the existing create_recommender(), and passes the
real recommender into the face-emotion page. Every song shown comes from that CSV, and every mood
comes from services/mood_mapping_service.py. The CSV is read only, never written.

The CSV path defaults to data/data.csv in the repo. Set MOODTUNES_DATA_CSV to use another file.
"""

import os
from pathlib import Path

import streamlit as st

from services.emotion_service import analyze_face
from services.mood_mapping_service import MOODS, recommend_by_mood
from services.recommendation_service import create_recommender
from ui.face_emotion_page import render_face_emotion_page
from utils.csv_handler import DatasetError

DEFAULT_DATA_CSV = Path(__file__).resolve().parent / "data" / "data.csv"
N_SONGS = 10


@st.cache_resource(show_spinner="Loading the song catalogue...")
def load_recommender(csv_path):
    """Load and fit the recommender once per server process, then reuse it for every session."""
    return create_recommender(csv_path)


def main():
    st.set_page_config(page_title="Face Emotion Music", page_icon="🎵", layout="wide")

    csv_path = os.environ.get("MOODTUNES_DATA_CSV") or str(DEFAULT_DATA_CSV)
    try:
        recommender = load_recommender(csv_path)
    except DatasetError as exc:
        st.error(
            f"The song catalogue could not be loaded. {exc} "
            "Place the Spotify data.csv file at data/data.csv, or set MOODTUNES_DATA_CSV, "
            "then restart the app."
        )
        st.stop()

    render_face_emotion_page(
        analyze_fn=analyze_face,
        recommend_fn=lambda mood, n: recommend_by_mood(recommender, mood, n),
        mood_options=MOODS,
        n_songs=N_SONGS,
    )


main()
