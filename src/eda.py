"""Exploration des données (A). Les graphiques vont dans report/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common import DATA, LABELS, ROOT

df = pd.read_csv(DATA / "split.csv")
print(df.shape)
print(df[LABELS].sum())
print("Sans étiquette :", (df[LABELS].sum(axis=1) == 0).mean())


def save(name, title):
    plt.title(title)
    plt.tight_layout()
    plt.savefig(ROOT / "report" / name, dpi=150)
    plt.close()


df[LABELS].sum().sort_values().plot.barh()
save("etiquettes.png", "Commentaires par étiquette")
df["comment_text"].str.split().str.len().plot.hist(bins=50)
save("longueurs.png", "Nombre de mots par commentaire")
df[LABELS].sum(axis=1).value_counts().sort_index().plot.bar()
save("nb_etiquettes.png", "Nombre d'étiquettes par commentaire")
