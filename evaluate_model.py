# evaluate_model.py
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from model_utils import load_model_and_vectorizer

# Load model
model, vectorizer = load_model_and_vectorizer()

# Load test set
TEST_PATH = "data/test_data.csv"
INTENT_COL = "intent"
MESSAGE_COL = "message"

df = pd.read_csv(TEST_PATH).dropna(subset=[MESSAGE_COL, INTENT_COL])

X_test = vectorizer.transform(df[MESSAGE_COL].astype(str))
y_test = df[INTENT_COL].astype(str)

# Predict
y_pred = model.predict(X_test)

# Overall accuracy
overall_acc = accuracy_score(y_test, y_pred)
print(f"\nOverall Accuracy on unseen messages: {overall_acc*100:.2f}%\n")

# Per-intent metrics
print("Per-intent classification report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion matrix
labels = sorted(df[INTENT_COL].unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print("Confusion Matrix on unseen messages:\n")
print(cm_df)

# Optional: list misclassified messages
misclassified = df[y_test != pd.Series(y_pred)]
print("\nSample misclassified messages:\n")
print(misclassified.head(10))
