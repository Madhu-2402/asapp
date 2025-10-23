import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

MODELS_DIR = "models"
VECTOR_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
DATA_PATH = "data/airline_customer_requests_10000.csv"
FEEDBACK_PATH = "data/feedback.csv"

def load_model_and_vectorizer():
    vectorizer = joblib.load(VECTOR_PATH)
    model = joblib.load(MODEL_PATH)
    return model, vectorizer

def predict_with_probs(message, top_k=5):
    model, vectorizer = load_model_and_vectorizer()
    X = vectorizer.transform([message])
    proba = model.predict_proba(X)[0]
    classes = model.classes_
    idx = proba.argsort()[::-1]
    top = [{"intent": classes[i], "probability": float(proba[i])} for i in idx[:top_k]]
    return {
        "predicted_intent": top[0]["intent"],
        "confidence": float(top[0]["probability"]),
        "top_k": top
    }

def append_feedback(record):
    df = pd.DataFrame([record])
    header = not os.path.exists(FEEDBACK_PATH)
    df.to_csv(FEEDBACK_PATH, mode="a", index=False, header=header)

def retrain_with_feedback():
    orig = pd.read_csv(DATA_PATH).dropna(subset=["message","intent"])
    fb = pd.read_csv(FEEDBACK_PATH)
    fb_corrected = fb[(fb["correct"]==False) & (fb["correct_intent"]!="")]
    fb_corrected = fb_corrected.rename(columns={"correct_intent":"intent"})
    if not fb_corrected.empty:
        fb_corrected = fb_corrected[["message","intent"]]
        new_df = pd.concat([orig, fb_corrected], ignore_index=True)
    else:
        new_df = orig

    X = new_df["message"].astype(str)
    y = new_df["intent"].astype(str)

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words="english")
    X_tfidf = vectorizer.fit_transform(X)
    model = LogisticRegression(max_iter=200, solver='lbfgs', multi_class='auto', n_jobs=-1)
    model.fit(X_tfidf, y)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(vectorizer, VECTOR_PATH)
    joblib.dump(model, MODEL_PATH)
    return model, vectorizer
