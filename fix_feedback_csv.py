import pandas as pd

fb_path = "data/feedback.csv"
cols = ["timestamp", "message", "predicted_intent", "correct", "correct_intent"]

df = pd.read_csv(fb_path, names=cols, header=None)
df["correct"] = df["correct"].astype(bool)
df["correct_intent"] = df["correct_intent"].fillna("")
df.to_csv(fb_path, index=False)
print("Feedback CSV fixed")
