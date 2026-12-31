# AI-Powered Customer Review Sentiment Analysis System

A Streamlit app that classifies English customer reviews as Positive, Negative or Neutral.

## Demo Video


https://github.com/user-attachments/assets/19d9a153-25ef-4994-b0f5-a824a1fdad0a

## Live Demo
[🚀 Try the app](https://sentiment-analysis-system-xcfj2rpxx774n3varsbeyz.streamlit.app/)

## Features
- Single review prediction with class probabilities
- Bulk CSV analysis with summary cards and pie chart
- Downloadable results

## Tech Stack
Python, pandas, scikit-learn, Streamlit, Plotly, joblib

## Dataset and Approach
- Amazon Reviews 2023 (McAuley Lab), All_Beauty, first 100,000 reviews
- Labels from ratings: 4-5 Positive, 3 Neutral, 1-2 Negative
- Text cleaning, TF-IDF (unigrams and bigrams), Logistic Regression with balanced class weights
- 80/20 stratified train-test split

## Results
| Metric | Score |
|---|---|
| Accuracy | 81.5% |
| Majority-class baseline | 72.6% |
| Macro F1 | 0.68 |

F1 by class: Positive 0.91, Negative 0.73, Neutral 0.40

## Run Locally
```
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Retrain (optional)
Download All_Beauty.jsonl from the McAuley-Lab/Amazon-Reviews-2023 dataset on Hugging Face into `data/`, then run:
```
python src/preprocess.py
python src/train.py
python src/evaluate.py
```

## Limitations
- English only; Hinglish input can be misclassified
- Neutral reviews are the hardest to classify
- Star ratings are imperfect sentiment labels
- Trained only on beauty product reviews
