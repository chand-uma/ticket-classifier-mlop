import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/val.csv")

for strategy in ["most_frequent", "stratified"]:
    d = DummyClassifier(strategy=strategy, random_state=42)
    d.fit(train["ticket_text"], train["category"])
    pred = d.predict(val["ticket_text"])
    acc = accuracy_score(val["category"], pred)
    f1 = f1_score(val["category"], pred, average="macro")
    print(f"{strategy:15s} acc={acc:.4f} macro_f1={f1:.4f}")