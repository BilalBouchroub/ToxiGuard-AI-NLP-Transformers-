"""Le lien entre les modèles et Streamlit (B)."""
import json
from functools import lru_cache

import numpy as np

from src.common import LABELS, MODELS, clean_text


def available_models():
    found = []
    if (MODELS / "distilbert" / "config.json").exists():
        found.append("distilbert")
    if (MODELS / "baseline.joblib").exists():
        found.append("baseline")
    return found


def get_thresholds(kind):
    name = "distilbert/thresholds.json" if kind == "distilbert" else "baseline_thresholds.json"
    return json.loads((MODELS / name).read_text())


@lru_cache
def load(kind):
    if kind == "baseline":
        import joblib
        return joblib.load(MODELS / "baseline.joblib")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = MODELS / "distilbert"
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return AutoTokenizer.from_pretrained(path), model


def predict_batch(texts, kind):
    """Renvoie un tableau (nombre de textes, 6) de probabilités."""
    texts = [str(t) for t in texts]
    if kind == "baseline":
        return load(kind).predict_proba(texts)
    import torch
    tokenizer, model = load(kind)
    parts = []
    for i in range(0, len(texts), 32):
        x = tokenizer([clean_text(t) for t in texts[i:i + 32]], return_tensors="pt",
                      padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            x.pop("token_type_ids", None)
            parts.append(torch.sigmoid(model(**x).logits).numpy())
    return np.vstack(parts)


def predict(text, kind):
    proba = predict_batch([text], kind)[0]
    return {label: float(p) for label, p in zip(LABELS, proba)}
