"""
pipeline_prefect.py : pipeline Prefect (Atelier 3).

Utilisation :
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train        (ou entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow all
"""

import argparse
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
# On ne cible que nos 3 fichiers (sinon l'analyse scanne aussi venv/ : très lent)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(cmd):
    """Exécute une commande système et lève une erreur si elle échoue."""
    print("Commande :", " ".join(cmd))
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------- TASKS code
@task(name="Installer les dépendances")
def install_dependencies():
    """Installe les paquets de requirements.txt."""
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    """Reformate nos fichiers avec black."""
    run_command([sys.executable, "-m", "black", *CODE_FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    """Vérifie la qualité du code avec flake8."""
    run_command([sys.executable, "-m", "flake8", "--max-line-length=100", *CODE_FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    """Analyse la sécurité du code avec bandit (niveau moyen et plus)."""
    run_command([sys.executable, "-m", "bandit", "-q", "-ll", *CODE_FILES])


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    """Exécute les tests unitaires."""
    run_command([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


# --------------------------------------------------------------- TASKS data
@task(name="Préparation des données")
def prepare_data_task():
    """Charge et prépare les données."""
    return prepare_data(DATA_PATH)


@task(name="Entraînement du modèle")
def train_model_task(x_train, y_train):
    """Entraîne le modèle."""
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_model_task(model):
    """Sauvegarde le modèle."""
    save_model(model, MODEL_PATH)


@task(name="Chargement du modèle")
def load_model_task():
    """Charge le modèle sauvegardé."""
    return load_model(MODEL_PATH)


@task(name="Évaluation du modèle")
def evaluate_model_task(model, x_test, y_test):
    """Évalue le modèle."""
    return evaluate_model(model, x_test, y_test)


@task(name="Prédiction")
def predict_task(model, x_test):
    """Prédit sur 5 clients du jeu de test."""
    predictions = predict_model(model, x_test.head(5))
    print("Prédictions (0 = reste, 1 = part) :", [int(p) for p in predictions])
    return predictions


# -------------------------------------------------------------------- FLOWS
@flow(name="install")
def install_flow():
    """Flow : installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Flow : suivi du code (formatage, qualité, sécurité, tests)."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Flow : préparation des données et entraînement."""
    x_train, _, y_train, _ = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Flow : chargement du modèle et évaluation."""
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    """Flow : chargement du modèle et prédiction."""
    _, x_test, _, _ = prepare_data_task()
    model = load_model_task()
    predict_task(model, x_test)


@flow(name="all")
def all_flow():
    """Flow complet : installation, code, puis données/modèle (tâches 2-3-4-6)."""
    install_dependencies()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)
    predict_task(model, x_test)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "all": all_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
