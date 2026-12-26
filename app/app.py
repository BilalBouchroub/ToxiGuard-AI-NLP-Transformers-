"""Application Streamlit (B). Lancer : python -m streamlit run app/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.common import LABELS
from src.predict import available_models, get_thresholds, predict, predict_batch

st.title("Détection de commentaires toxiques")

models = available_models()
if not models:
    st.error("Aucun modèle. Lancez d'abord : python -m src.baseline")
    st.stop()

kind = st.sidebar.selectbox("Modèle", models)
thresholds = get_thresholds(kind)
one, many = st.tabs(["Un commentaire", "Fichier CSV"])

with one:
    text = st.text_area("Commentaire (en anglais)")
    if st.button("Analyser"):
        if not text.strip():
            st.warning("Écrivez un commentaire.")
        else:
            scores = predict(text, kind)
            found = [l for l in LABELS if scores[l] >= thresholds[l]]
            if found:
                st.error("Détecté : " + ", ".join(found))
            else:
                st.success("Aucune toxicité détectée")
            for label, score in scores.items():
                st.write(f"{label} : {score:.0%}")
                st.progress(score)

with many:
    file = st.file_uploader("CSV avec une colonne comment_text", type="csv")
    if file:
        data = pd.read_csv(file)
        if "comment_text" not in data.columns or data.empty:
            st.error("Il faut une colonne comment_text avec au moins une ligne.")
        else:
            proba = predict_batch(data["comment_text"].fillna(""), kind)
            for i, label in enumerate(LABELS):
                data[label] = proba[:, i] >= thresholds[label]
            st.dataframe(data)
            st.download_button("Télécharger", data.to_csv(index=False), "resultats.csv")
