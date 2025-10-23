# app.py
import os
from flask import Flask, request, jsonify, render_template
import pandas as pd
from rapidfuzz import fuzz, process
from model_utils import (
    predict_with_probs,
    append_feedback,
    retrain_with_feedback,
    load_model_and_vectorizer
)

# ------------------------
# Helper functions
# ------------------------
def normalize_message(msg):
    """Normalize message for comparison."""
    return msg.strip().lower()

def fuzzy_match_map(message, mapping, threshold=80):
    """
    Fuzzy match message to keys in a map.
    Returns the value if match found, else None.
    """
    msg_norm = normalize_message(message)
    choices = list(mapping.keys())
    if not choices:
        return None
    best_match, score, _ = process.extractOne(msg_norm, choices, scorer=fuzz.token_sort_ratio)
    if score >= threshold:
        return mapping[best_match]
    return None

# Load original dataset and normalize column names
orig_data = pd.read_csv("data/airline_customer_requests_10000.csv").dropna(subset=["utterance", "request_type"])
orig_data.rename(columns={"utterance": "message", "request_type": "intent"}, inplace=True)
orig_data["message_norm"] = orig_data["message"].apply(normalize_message)

CONFIDENCE_THRESHOLD = 0.6
app = Flask(__name__)

# Keyword map for quick auto-assignment
AUTO_INTENT_MAP = {
    "meal": "Meal Preference",
    "food": "Meal Preference",
    "cancel": "Cancel Flight",
    "refund": "Cancel Flight",
    "check flight": "Flight Status",
    "status": "Flight Status",
    "seat": "Seat Availability",
    "luggage": "Missing Bag",
    "lost bag": "Missing Bag",
    "missing bag": "Missing Bag",
    "pet": "Pet Travel",
    "dog": "Pet Travel",
    "chocolate": "Prohibited Items Faq",
    "snack": "Prohibited Items Faq",
    "liquid": "Prohibited Items Faq",
    "cutlery": "Prohibited Items Faq",
}

# Ambiguous keywords map: if message contains one of these, ask confirmation
AMBIGUOUS_KEYWORDS = {
    "food": ["Pet Travel", "Meal Preference", "Prohibited Items Faq"],
    "dog": ["Pet Travel", "Prohibited Items Faq"],
    "cutlery": ["Prohibited Items Faq", "Meal Preference"],
    "liquid": ["Prohibited Items Faq", "Meal Preference"],
    "snack": ["Prohibited Items Faq", "Meal Preference"],
}

# Load model and vectorizer
model, vectorizer = load_model_and_vectorizer()

# In-memory map of corrected messages to latest correct intent
corrected_intents_map = {}
if os.path.exists("data/feedback.csv") and os.path.getsize("data/feedback.csv") > 0:
    df_fb = pd.read_csv("data/feedback.csv")
    if "correct" in df_fb.columns and "correct_intent" in df_fb.columns:
        df_fb = df_fb[(df_fb["correct"] == False) & df_fb["correct_intent"].notna()]
        for _, row in df_fb.iterrows():
            corrected_intents_map[normalize_message(row["message"])] = row["correct_intent"]

# ------------------------
# Auto-assign intent
# ------------------------
def auto_assign_intent(message, predicted_intent):
    """Return corrected intent if exists, else use keyword map, else predicted intent"""
    # 1. Check corrected intents first (with fuzzy matching)
    corrected = fuzzy_match_map(message, corrected_intents_map, threshold=80)
    if corrected:
        return corrected

    # 2. Check keyword map (with fuzzy matching)
    keyword_intent = fuzzy_match_map(message, AUTO_INTENT_MAP, threshold=80)
    if keyword_intent:
        return keyword_intent

    # 3. Fallback to predicted intent
    return predicted_intent

# ------------------------
# Check for ambiguous keywords
# ------------------------
def contains_ambiguous_keyword(message):
    msg_lower = message.lower()
    for kw, intents in AMBIGUOUS_KEYWORDS.items():
        if kw in msg_lower and len(intents) > 1:
            return True
    return False

# ------------------------
# Routes
# ------------------------
@app.errorhandler(Exception)
def handle_exception(e):
    return jsonify({"error": str(e)}), 500

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    message = data.get("message","")
    if not message:
        return jsonify({"error":"No message provided"}), 400

    res = predict_with_probs(message, top_k=5)

    # Apply fuzzy auto-corrections
    predicted_auto = auto_assign_intent(message, res["predicted_intent"])
    if predicted_auto != res["predicted_intent"]:
        res["predicted_intent"] = predicted_auto
        res["confidence"] = max(res["confidence"], 0.4)

    # Ask confirmation if confidence is low OR message is ambiguous
    ask_confirmation = res["confidence"] < CONFIDENCE_THRESHOLD or contains_ambiguous_keyword(message)

    return jsonify({
        "predicted_intent": res["predicted_intent"],
        "confidence": res["confidence"],
        "top_k": res["top_k"],
        "ask_confirmation": ask_confirmation
    })

@app.route("/feedback", methods=["POST"])
def feedback():
    try:
        data = request.get_json(force=True)
        message = data.get("message")
        predicted_intent = data.get("predicted_intent")
        correct = data.get("correct")
        correct_intent = data.get("correct_intent", None)  # free-text input

        if not all([message, predicted_intent]) or correct is None:
            return jsonify({"error": "Required fields missing"}), 400

        if not correct and (not correct_intent or correct_intent.strip() == ""):
            return jsonify({"error": "Please provide a valid intent"}), 400

        msg_norm = normalize_message(message)
        record = {
            "timestamp": pd.Timestamp.utcnow(),
            "message": message,
            "predicted_intent": predicted_intent,
            "correct": bool(correct),
            "correct_intent": correct_intent if correct_intent else ""
        }

        append_feedback(record)

        global model, vectorizer
        retrain_needed = False

        # Only retrain if user correction is new or different
        if not correct and correct_intent:
            previous_correct = corrected_intents_map.get(msg_norm)
            if previous_correct != correct_intent:
                retrain_needed = True
                corrected_intents_map[msg_norm] = correct_intent

        if retrain_needed:
            model, vectorizer = retrain_with_feedback()
            response_msg = f"Feedback saved and model retrained with new intent '{correct_intent}'"
        else:
            response_msg = "Feedback saved (no retrain needed)"

        return jsonify({"status": "ok", "response": response_msg})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------------
# Run app
# ------------------------
if __name__=="__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
