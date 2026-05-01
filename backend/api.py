from fastapi import FastAPI
import pandas as pd
import joblib
import numpy as np
import time
import sys
import os

sys.path.append(os.path.abspath("../src"))
from preprocessing import clean_text

app = FastAPI()

# Load model
model = joblib.load("../models/model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

# Load data
df = pd.read_csv("../data/social_media_data.csv")

df["date"] = pd.date_range(start="2024-01-01 09:00", periods=len(df), freq="10min")
df["platform"] = np.random.choice(["Twitter", "YouTube", "Instagram"], size=len(df))

df["cleaned"] = df["text"].apply(clean_text)
X_vec = vectorizer.transform(df["cleaned"])

df["prediction"] = model.predict(X_vec)
df["confidence"] = model.predict_proba(X_vec).max(axis=1)

df = df.sort_values("date").reset_index(drop=True)

# STREAM INDEX
stream_index = 0

@app.get("/")
def home():
    return {"message": "Sentiment API Running"}

@app.get("/stream")
def stream_data():
    global stream_index

    if stream_index >= len(df):
        stream_index = 0

    row = df.iloc[stream_index].to_dict()
    stream_index += 1

    return row

@app.get("/batch")
def get_batch():
    return df.head(50).to_dict(orient="records")