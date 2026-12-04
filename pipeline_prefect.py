"""
pipeline_prefect.py : pipeline Prefect complet (Ateliers 3 et 4).
"""

import argparse
import os
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    predict_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


def run_command(cmd):
    """Exécute une commande système et lève une erreur si elle échoue."""
    print("Commande :", " ".join(cmd))
    subprocess.run(cmd, check=True)


@task(name="Récupération depuis Git")
def pull_git_repo():
    if os.path.exists(".git"):
        run_command(["git", "pull"])


@task(name="Installer les dépendances")
def install_dependencies():
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run_command([sys.executable, "-m", "black", *CODE_FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    run_command([sys.executable, "-m", "flake8", "--max-line-length=100", *CODE_FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    run_command([sys.executable, "-m", "bandit", "-q", "-ll", *CODE_FILES])


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    run_command([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


@task(name="Préparation des données")
def prepare_data_task():
    return prepare_data(DATA_PATH)


@task(name="Entraînement du modèle")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_model_task(model):
    save_model(model, MODEL_PATH)


@task(name="Chargement du modèle")
def load_model_task():
    return load_model(MODEL_PATH)


@task(name="Évaluation du modèle")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="Prédiction")
def predict_task(model, x_test):
    predictions = predict_model(model, x_test.head(5))
    print("Prédictions (0 = reste, 1 = part) :", [int(p) for p in predictions])
    return predictions


@task(name="Démarrer l'API FastAPI")
def start_api_task():
    run_command(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",  # nosec B104
            "--port",
            "8000",
        ]
    )


@flow(name="git")
def git_flow():
    pull_git_repo()


@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    x_train, _, y_train, _ = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    _, x_test, _, _ = prepare_data_task()
    model = load_model_task()
    predict_task(model, x_test)


@flow(name="api")
def api_flow():
    start_api_task()


@flow(name="all")
def all_flow():
    pull_git_repo()
    install_dependencies()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)
    predict_task(model, x_test)


FLOWS = {
    "git": git_flow,
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "api": api_flow,
    "all": all_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
