import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import sys
import os
import numpy as np
import time
from collections import Counter

# ---------------- PATH FIX ---------------- #
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.preprocessing import clean_text

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="Sentiment Intelligence Pro", layout="wide")

PRIMARY_BG = "#0B0F19"
CARD_BG = "#121826"
ACCENT_GREEN = "#00F5A0"
ACCENT_RED = "#FF4D6D"
ACCENT_BLUE = "#3A86FF"
TEXT_COLOR = "#E6EDF3"

# ---------------- CSS ---------------- #
st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-color: {PRIMARY_BG};
}}
[data-testid="stMetric"] {{
    background-color: {CARD_BG};
    padding: 15px;
    border-radius: 12px;
    transition: 0.3s;
}}
h1, h2, h3 {{
    color: {TEXT_COLOR};
}}
.alert-box {{
    background-color: #2a0f1c;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid {ACCENT_RED};
    animation: pulse 1s infinite;
}}
@keyframes pulse {{
    0% {{ opacity: 0.7; }}
    50% {{ opacity: 1; }}
    100% {{ opacity: 0.7; }}
}}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ---------------- #
model = joblib.load(os.path.join(ROOT_DIR, "models/model.pkl"))
vectorizer = joblib.load(os.path.join(ROOT_DIR, "models/vectorizer.pkl"))

# ---------------- DATA ---------------- #
df = pd.read_csv(os.path.join(ROOT_DIR, "data/social_media_data.csv"))
df["date"] = pd.date_range(start="2024-01-01", periods=len(df), freq="h")

brands = ["Amazon", "Flipkart", "Zomato", "Swiggy", "Netflix", "Uber", "Paytm"]
df["brand"] = np.random.choice(brands, size=len(df))

# ---------------- NLP ---------------- #
df["cleaned"] = df["text"].apply(clean_text)
X_vec = vectorizer.transform(df["cleaned"])
df["prediction"] = model.predict(X_vec)
df["confidence"] = model.predict_proba(X_vec).max(axis=1)

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("⚙️ Controls")
selected_brands = st.sidebar.multiselect("Brands", brands, default=brands)
speed = st.sidebar.slider("Simulation Speed", 1, 5, 2)

df = df[df["brand"].isin(selected_brands)]

# ---------------- SESSION ---------------- #
if "index" not in st.session_state:
    st.session_state.index = 50

if "running" not in st.session_state:
    st.session_state.running = True

# ---------------- BUTTONS ---------------- #
colb1, colb2, colb3 = st.columns(3)

if colb1.button("▶ Start"):
    st.session_state.running = True

if colb2.button("⏸ Pause"):
    st.session_state.running = False

if colb3.button("🔄 Reset"):
    st.session_state.index = 50
    st.session_state.running = True

# ---------------- CURRENT DATA ---------------- #
current_df = df.iloc[:st.session_state.index]

# ---------------- TITLE ---------------- #
st.title("🚀 Sentiment Intelligence Dashboard")

# ---------------- KPIs ---------------- #
col1, col2, col3, col4, col5 = st.columns(5)

pos = (current_df["prediction"] == "positive").sum()
neg = (current_df["prediction"] == "negative").sum()
neu = (current_df["prediction"] == "neutral").sum()

total = len(current_df)
score = (pos - neg) / total if total > 0 else 0

col1.metric("Total", total)
col2.metric("Positive", pos)
col3.metric("Negative", neg)
col4.metric("Neutral", neu)
col5.metric("Score", round(score, 2))

# ---------------- ALERT ---------------- #
recent = current_df.tail(20)
neg_ratio = (recent["prediction"] == "negative").sum() / len(recent) if len(recent) > 0 else 0

if neg_ratio > 0.5:
    st.markdown(
        f'<div class="alert-box">🚨 Negative Spike ({round(neg_ratio*100)}%)</div>',
        unsafe_allow_html=True
    )

# ---------------- CHARTS ---------------- #
tab1, tab2, tab3 = st.tabs(["Overview", "Trends", "Insights"])

with tab1:
    fig = px.pie(
        current_df,
        names="prediction",
        hole=0.5,
        color="prediction",
        color_discrete_map={
            "positive": ACCENT_GREEN,
            "negative": ACCENT_RED,
            "neutral": ACCENT_BLUE
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    counts = current_df["prediction"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]

    fig = px.bar(
        counts,
        x="Sentiment",
        y="Count",
        color="Sentiment",
        color_discrete_map={
            "positive": ACCENT_GREEN,
            "negative": ACCENT_RED,
            "neutral": ACCENT_BLUE
        }
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    trend = current_df.groupby(["date", "prediction"]).size().reset_index(name="count")

    fig = px.line(
        trend,
        x="date",
        y="count",
        color="prediction",
        color_discrete_map={
            "positive": ACCENT_GREEN,
            "negative": ACCENT_RED,
            "neutral": ACCENT_BLUE
        }
    )
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    negative_texts = current_df[current_df["prediction"] == "negative"]["cleaned"]
    words = " ".join(negative_texts).split()
    common_words = Counter(words).most_common(10)

    st.dataframe(pd.DataFrame(common_words, columns=["Issue", "Count"]))

# ---------------- LIVE FEED ---------------- #
st.subheader("📡 Live Feed")
st.dataframe(current_df.tail(10))

# ---------------- AUTO UPDATE ---------------- #
if st.session_state.running:
    time.sleep(1 / speed)

    if st.session_state.index < len(df):
        st.session_state.index += 5

    st.rerun()