import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from src.preprocess import clean_text

st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="💬", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("models/sentiment_model.joblib")


model = load_model()

with open("models/metrics.json") as file:
    metrics = json.load(file)

with st.sidebar:
    st.header("📊 Model performance")
    st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.metric("Macro F1", f"{metrics['report']['macro avg']['f1-score']:.2f}")
    st.caption(f"Baseline accuracy: {metrics['baseline']:.1%}")
    st.caption("Neutral reviews are harder to predict.")

st.title("💬 Customer Review Sentiment Analyzer")
st.write("Enter a product review in English.")

with st.expander("📊 Confusion matrix (test set)"):
    matrix_chart = px.imshow(
        metrics["matrix"],
        x=metrics["labels"],
        y=metrics["labels"],
        text_auto="d",
        color_continuous_scale="Blues",
        labels={"x": "Predicted", "y": "Actual", "color": "Reviews"},
    )
    st.plotly_chart(matrix_chart)
tab1, tab2 = st.tabs(["✍️ Single review", "📂 CSV upload"])

with tab1:
    review = st.text_area("Your review", height=150)

    if st.button("Analyze", type="primary"):
        cleaned = clean_text(review)
        if cleaned == "":
            st.warning("Please enter a valid review.")
        else:
            prediction = model.predict([cleaned])[0]
            if prediction == "Positive":
                st.success("Positive 😊")
            elif prediction == "Negative":
                st.error("Negative 😞")
            else:
                st.info("Neutral 😐")

            probabilities = model.predict_proba([cleaned])[0]
            for label, score in zip(model.classes_, probabilities):
                st.progress(float(score), text=f"{label}: {score:.1%}")

with tab2:
    uploaded = st.file_uploader("Upload a CSV file", type="csv")

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
        except Exception as error:
            st.error(f"Could not read the file: {error}")
            st.stop()

        column = st.selectbox("Select the review column", data.columns)
        data["clean_text"] = data[column].fillna("").apply(clean_text)
        data = data[data["clean_text"] != ""].copy()

        if data.empty:
            st.warning("No valid reviews found.")
        else:
            data["sentiment"] = model.predict(data["clean_text"])
            counts = data["sentiment"].value_counts().reset_index()

            cols = st.columns(3)
            for col, label in zip(cols, ["Positive", "Neutral", "Negative"]):
                col.metric(label, int((data["sentiment"] == label).sum()))

            colors = {"Positive": "green", "Negative": "red", "Neutral": "gray"}
            chart = px.pie(counts, names="sentiment", values="count",
                           color="sentiment", color_discrete_map=colors)
            st.plotly_chart(chart)
            st.dataframe(data)

            st.download_button(
                "Download results",
                data.to_csv(index=False).encode("utf-8-sig"),
                file_name="sentiment_results.csv",
                mime="text/csv",
            )