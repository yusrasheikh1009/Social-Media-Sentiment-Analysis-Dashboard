# 🚀 AI-Powered Social Media Sentiment Analysis Dashboard

---

## 📌 Overview

This project is an **AI-powered Sentiment Analysis Dashboard** designed to analyze social media data and classify user opinions into **Positive, Negative, and Neutral sentiments**.

It simulates a **real-time analytics system** used by modern companies to monitor brand reputation, customer feedback, and public opinion.

The system combines **Natural Language Processing (NLP)**, **Machine Learning**, and **interactive dashboards** to generate meaningful insights from textual data.

---

## 🎯 Objective

To build a complete end-to-end system that:

* Analyzes social media comments/posts
* Predicts sentiment using Machine Learning
* Visualizes insights in a real-time dashboard
* Simulates real-world production analytics systems

---

## 🚀 Key Features

* 📊 Real-time sentiment monitoring simulation
* 🤖 Machine Learning-based sentiment classification
* 🧠 NLP preprocessing (cleaning, stopwords removal)
* 📈 Interactive charts (Pie, Bar, Trend analysis)
* 🚨 Negative sentiment spike detection (alerts)
* ⏸ Pause / Resume live simulation
* 🎨 Dark-themed modern UI dashboard
* 📡 Live streaming data simulation
* 🧾 Insights generation (top issues, positive feedback)

---

## 🔄 System Workflow

Raw Text Data → Text Cleaning → NLP Processing → TF-IDF Vectorization → ML Model → Sentiment Prediction → Visualization → Dashboard

---

## 🧠 Tech Stack

| Category           | Tools Used          |
| ------------------ | ------------------- |
| Programming        | Python              |
| Data Handling      | Pandas, NumPy       |
| NLP                | NLTK                |
| Machine Learning   | Scikit-learn        |
| Feature Extraction | TF-IDF              |
| Model              | Logistic Regression |
| Visualization      | Plotly              |
| Dashboard          | Streamlit           |
| Model Storage      | Joblib              |
| Version Control    | Git & GitHub        |

---

## 🤖 Model Details

### 🔹 Model Used:

Logistic Regression

### 🔹 Why this model?

* Fast and efficient
* Works well for text classification
* Performs well with TF-IDF features
* Easy to interpret

---

### 🔹 Input:

* Cleaned social media text

### 🔹 Output:

* Positive
* Negative
* Neutral

---

## 📊 Dashboard Features

✔ KPI Metrics:

* Total Posts
* Positive Count
* Negative Count
* Neutral Count
* Sentiment Score

✔ Visualizations:

* 🥧 Sentiment Distribution (Pie Chart)
* 📊 Sentiment Count (Bar Chart)
* 📈 Sentiment Trend Over Time
* 🏆 Brand Comparison Analysis

✔ Insights:

* 🧠 Top Negative Issues (word frequency)
* 🔥 Positive Highlights
* 🚨 Real-time Alerts for negative spikes

---

## 📊 Outputs

* ✔ Sentiment Predictions
* ✔ Confidence Scores
* ✔ Trend Analysis
* ✔ Business Insights

---

## 📸 Output Screenshots

### 📊 Dashboard Overview

![alt text](<Screenshot 2026-05-01 123717.png>)


### 🚨 Trend System

![alt text](<Screenshot 2026-05-01 123726.png>)

### 📡 Live Feed

![alt text](<Screenshot 2026-05-01 123735.png>)

---

## 🖥️ Demo

Run the project:

```
python main.py
```

Run the dashboard:

```
streamlit run app/app.py
```

Open in browser:

```
http://localhost:8501
```

---

## 📁 Project Structure

Social-Media-Sentiment-Analysis-Dashboard/
│
├── data/
│   └── social_media_data.csv
│
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   └── predict.py
│
├── app/
│   └── app.py
│
├── outputs/
│   └── results.csv
│
├── images/
│   └── screenshots/
│
├── requirements.txt
├── README.md
└── main.py

---

## ▶️ How to Run

### Step 1: Clone Repository

```
git clone https://github.com/YOUR_USERNAME/AI-Social-Media-Sentiment-Analysis-Dashboard.git
cd AI-Social-Media-Sentiment-Analysis-Dashboard
```

### Step 2: Create Virtual Environment

```
python -m venv venv
```

### Step 3: Activate Environment

Windows:

```
venv\Scripts\activate
```

Mac/Linux:

```
source venv/bin/activate
```

### Step 4: Install Dependencies

```
pip install -r requirements.txt
```

### Step 5: Run Model (optional)

```
python src/train_model.py
```

### Step 6: Run Dashboard

```
streamlit run app/app.py
```

---

## ⚠️ Important Notes

* Dataset must be placed inside:
  data/social_media_data.csv

* Model files:
  models/model.pkl
  models/vectorizer.pkl

* Ensure all dependencies are installed before running

---

## 🎯 Conclusion

This project demonstrates how **Machine Learning + NLP** can be used to analyze large-scale social media data and extract meaningful business insights.

It simulates a real-world analytics system used in:

* E-commerce platforms
* Food delivery apps
* OTT platforms
* Startups & enterprises

---

## 📚 Learning Outcomes

* NLP preprocessing techniques
* TF-IDF feature engineering
* Machine Learning model building
* Data visualization
* Real-time dashboard development
* Simulation of production-like systems

---

## 👩‍💻 Author
Yusra Sheikh Ashfaq
