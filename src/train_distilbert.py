"""Fine-tuning de DistilBERT (B). À lancer avec un GPU (Google Colab).

Essai rapide : python -m src.train_distilbert --limit 5000
Complet      : python -m src.train_distilbert
"""
import argparse
import json

import mlflow
import pandas as pd
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from src.common import DATA, LABELS, MODELS, best_thresholds, clean_text, metrics
from src.tracking import setup

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--epochs", type=float, default=2)
args = parser.parse_args()

df = pd.read_csv(DATA / "split.csv")
train, val = df[df["split"] == "train"], df[df["split"] == "val"]
if args.limit:
    train = train.head(args.limit)

tokenizer = AutoTokenizer.from_pretrained(args.model)


def make(part):
    enc = tokenizer([clean_text(t) for t in part["comment_text"]],
                    truncation=True, max_length=128)
    return [{**{k: enc[k][i] for k in enc}, "labels": [float(v) for v in y]}
            for i, y in enumerate(part[LABELS].to_numpy())]


model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=len(LABELS), problem_type="multi_label_classification")

setup()
with mlflow.start_run(run_name="distilbert"):
    mlflow.log_params({"base_model": args.model, "epochs": args.epochs,
                       "train_size": len(train)})
    trainer = Trainer(
        model=model,
        args=TrainingArguments("out", num_train_epochs=args.epochs, learning_rate=2e-5,
                               per_device_train_batch_size=16,
                               save_strategy="no", report_to="none"),
        train_dataset=make(train),
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    result = trainer.train()

    proba = torch.sigmoid(torch.tensor(trainer.predict(make(val)).predictions)).numpy()
    y = val[LABELS].to_numpy()
    thresholds = best_thresholds(y, proba)
    scores = metrics(y, proba, thresholds, "val")

    out = MODELS / "distilbert"
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "thresholds.json").write_text(json.dumps(thresholds))

    mlflow.log_metrics({"train_loss": result.training_loss, **scores})
    mlflow.log_artifact(str(out / "thresholds.json"))
print(scores)
