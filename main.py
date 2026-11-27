"""
main.py : exécute les étapes du pipeline via des arguments CLI.
"""

import argparse
import sys

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Prépare les données, entraîne et sauvegarde le modèle",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Charge le modèle sauvegardé et l'évalue",
    )
    parser.add_argument("--data", default=DATA_PATH, help="Chemin du CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="Chemin du modèle")
    args = parser.parse_args()

    if not (args.train or args.evaluate):
        parser.print_help()
        sys.exit(1)

    x_train, x_test, y_train, y_test = prepare_data(args.data)

    if args.train:
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.evaluate:
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
