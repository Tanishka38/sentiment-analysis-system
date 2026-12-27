import re
import pandas as pd


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.replace("’", "'")
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = text.replace("n't", " not")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


if __name__ == "__main__":
    df = pd.read_json("data/All_Beauty.jsonl", lines=True, nrows=100000)
    df["sentiment"] = df["rating"].apply(get_sentiment)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"] != ""]
    df = df.drop_duplicates(subset="clean_text")
    df[["text", "clean_text", "sentiment"]].to_csv("data/cleaned_reviews.csv", index=False)
    print(df.shape)
    print(df["sentiment"].value_counts())