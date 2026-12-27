import pandas as pd

df = pd.read_json("data/All_Beauty.jsonl", lines=True, nrows=100000)

print(df.shape)
print(df.columns.tolist())
print(df[["rating", "text"]].head())
print(df["rating"].value_counts().sort_index())