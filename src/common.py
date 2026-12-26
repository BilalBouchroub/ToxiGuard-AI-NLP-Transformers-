"""Fichier commun (A et B) : étiquettes, nettoyage, métriques."""
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def clean_text(text):
    text = re.sub(r"http\S+", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def best_thresholds(y, proba):
    """Pour chaque étiquette, le seuil qui donne le meilleur F1 (sur la validation)."""
    grid = np.arange(0.1, 0.95, 0.05)
    result = {}
    for i, label in enumerate(LABELS):
        scores = [f1_score(y[:, i], proba[:, i] >= t, zero_division=0) for t in grid]
        result[label] = float(grid[int(np.argmax(scores))])
    return result


def metrics(y, proba, thresholds, prefix):
    pred = proba >= np.array([thresholds[l] for l in LABELS])
    return {
        f"{prefix}_roc_auc": float(roc_auc_score(y, proba, average="macro")),
        f"{prefix}_f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
    }
