# train.py
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
from datetime import datetime

DATA_PATH = "data/airline_customer_requests_10000.csv"
MODELS_DIR = "models"
REPORTS_DIR = "reports"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    if 'request_type' in df.columns:
        df = df.rename(columns={'request_type': 'intent'})
    if 'utterance' in df.columns:
        df = df.rename(columns={'utterance': 'message'})
    if 'message' not in df.columns or 'intent' not in df.columns:
        raise ValueError("Dataset must have 'message' and 'intent' columns")
    return df

def train():
    df = load_data(DATA_PATH)

    # optional noise
    noise_fraction = 0.05
    n_noisy = int(noise_fraction * len(df))
    noisy_idx = np.random.choice(len(df), n_noisy, replace=False)
    df.loc[noisy_idx, 'intent'] = np.random.choice(df['intent'].unique(), n_noisy)

    # split
    train_df, test_df = train_test_split(df, test_size=0.5, random_state=42, stratify=df["intent"])
    X_train, y_train = train_df["message"].astype(str), train_df["intent"].astype(str)
    X_test, y_test = test_df["message"].astype(str), test_df["intent"].astype(str)

    # vectorizer
    vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1,2), stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # model
    model = LogisticRegression(max_iter=200, C=1.0, solver='lbfgs', multi_class='auto', n_jobs=-1)
    model.fit(X_train_tfidf, y_train)

    # evaluate
    X_test_tfidf = vectorizer.transform(X_test)
    preds = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, zero_division=0)

    # save
    timestamp = datetime.utcnow().isoformat()
    with open(os.path.join(REPORTS_DIR, "metrics.txt"), "w") as f:
        f.write(f"Training time: {timestamp}\nAccuracy: {acc:.4f}\n\n{report}")
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.pkl"))
    joblib.dump(model, os.path.join(MODELS_DIR, "model.pkl"))
    test_df.to_csv("data/test_data.csv", index=False)
    print(f"Training complete. Accuracy: {acc:.4f}")

if __name__ == "__main__":
    train()
