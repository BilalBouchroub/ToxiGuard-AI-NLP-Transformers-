# Projet 16 : détection de commentaires toxiques

## Qui fait quoi (une branche par tâche, Pull Request vers develop)
| Branche | Qui | Fichiers |
|---|---|---|
| develop (base commune) | A et B | common.py, tracking.py, make_split.py, .gitignore, requirements.txt, README.md |
| feature/eda | A | src/eda.py |
| feature/baseline | A | src/baseline.py |
| feature/streamlit-app | B | src/predict.py, app/app.py |
| feature/distilbert | B | src/train_distilbert.py, notebooks/colab_distilbert.ipynb |
| feature/evaluation | A | src/evaluate.py, notebooks/final.ipynb |

## Ordre des commandes (depuis le dossier projet16)
1. `python -m venv .venv` puis `.venv\Scripts\activate`
2. `pip install -r requirements.txt`
3. Mettre train.csv (Kaggle) dans data/
4. `python -m src.make_split` (une seule fois, puis partager data/split.csv)
5. `python -m src.eda`
6. `python -m src.baseline`
7. `python -m streamlit run app/app.py`
8. DistilBERT : notebooks/colab_distilbert.ipynb. Décompresser distilbert.zip dans le dossier projet16.
9. `python -m src.evaluate` (à la fin)
10. `mlflow ui --backend-store-uri sqlite:///mlflow.db` (si vous n'utilisez pas DagsHub)

## Connexion avec Streamlit
app/app.py appelle src/predict.py, qui charge les fichiers de models/.
La baseline suffit pour démarrer. DistilBERT apparaît dans le menu dès que models/distilbert/ existe.
