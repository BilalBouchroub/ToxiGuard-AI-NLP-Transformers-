"""Découpe train.csv en train / val / test (70 / 15 / 15). À lancer une seule fois."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import DATA, LABELS

df = pd.read_csv(DATA / "train.csv")
toxic = df[LABELS].max(axis=1)
train, temp = train_test_split(df, test_size=0.3, stratify=toxic, random_state=42)
val, test = train_test_split(temp, test_size=0.5, stratify=toxic.loc[temp.index], random_state=42)
for name, part in [("train", train), ("val", val), ("test", test)]:
    df.loc[part.index, "split"] = name
df.to_csv(DATA / "split.csv", index=False)
print(df["split"].value_counts())
