"""Modèle de base : TF-IDF + régression logistique (A)."""
import json

import joblib
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from src.common import DATA, LABELS, MODELS, best_thresholds, clean_text, metrics
from src.tracking import setup

df = pd.read_csv(DATA / "split.csv")
train, val = df[df["split"] == "train"], df[df["split"] == "val"]
params = {"max_features": 50000, "C": 1.0}

model = make_pipeline(
    TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                    max_features=params["max_features"]),
    OneVsRestClassifier(LogisticRegression(C=params["C"], max_iter=1000,
                                           class_weight="balanced")),
)

setup()
with mlflow.start_run(run_name="tfidf-logreg"):
    model.fit(train["comment_text"], train[LABELS])
    proba = model.predict_proba(val["comment_text"])
    y = val[LABELS].to_numpy()
    thresholds = best_thresholds(y, proba)
    scores = metrics(y, proba, thresholds, "val")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "baseline.joblib")
    (MODELS / "baseline_thresholds.json").write_text(json.dumps(thresholds))

    mlflow.log_params(params)
    mlflow.log_metrics(scores)
    mlflow.log_artifact(str(MODELS / "baseline.joblib"))
    mlflow.log_artifact(str(MODELS / "baseline_thresholds.json"))
print(scores)
