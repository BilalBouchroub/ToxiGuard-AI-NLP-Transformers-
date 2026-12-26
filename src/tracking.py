"""Configuration MLflow (commune)."""
import os
import mlflow


def setup():
    # DagsHub si la variable existe, sinon base locale mlflow.db
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("toxic-comments")
