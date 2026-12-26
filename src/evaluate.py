"""Comparaison finale sur le test. À lancer une seule fois, à la fin."""
import mlflow
import pandas as pd

from src.common import DATA, LABELS, ROOT, metrics
from src.predict import available_models, get_thresholds, predict_batch
from src.tracking import setup

df = pd.read_csv(DATA / "split.csv")
test = df[df["split"] == "test"]
setup()
rows = []
for kind in available_models():
    proba = predict_batch(test["comment_text"], kind)
    scores = metrics(test[LABELS].to_numpy(), proba, get_thresholds(kind), "test")
    with mlflow.start_run(run_name=f"test-{kind}"):
        mlflow.log_metrics(scores)
    rows.append({"modele": kind, **scores})

table = pd.DataFrame(rows)
table.to_csv(ROOT / "report" / "resultats_test.csv", index=False)
print(table)
