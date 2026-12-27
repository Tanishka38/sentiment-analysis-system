import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/cleaned_reviews.csv")
df = df.dropna(subset=["clean_text"])

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["sentiment"],
    test_size=0.2, random_state=42, stratify=df["sentiment"],
)

model = joblib.load("models/sentiment_model.joblib")
predictions = model.predict(X_test)

labels = ["Negative", "Neutral", "Positive"]
accuracy = accuracy_score(y_test, predictions)
baseline = (y_test == y_train.mode()[0]).mean()
report = classification_report(y_test, predictions, labels=labels, output_dict=True)
matrix = confusion_matrix(y_test, predictions, labels=labels)

print("Accuracy:", accuracy)
print("Baseline:", baseline)
print(classification_report(y_test, predictions, labels=labels))
print(matrix)

results = {"accuracy": accuracy, "baseline": float(baseline),
           "report": report, "matrix": matrix.tolist(), "labels": labels}
with open("models/metrics.json", "w") as file:
    json.dump(results, file, indent=2)