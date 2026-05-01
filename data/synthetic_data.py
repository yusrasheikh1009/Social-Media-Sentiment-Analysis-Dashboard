import pandas as pd

data = {
    "text": [
        "I love this product",
        "Worst service ever",
        "It is okay",
        "Amazing experience",
        "Very bad delivery",
        "Not bad, could be better"
    ],
    "sentiment": [
        "positive", "negative", "neutral",
        "positive", "negative", "neutral"
    ]
}

df = pd.DataFrame(data)
df.to_csv("data/social_media_data.csv", index=False)
print("Dataset created")