"""Tests unitaires du pipeline (lancés avec pytest)."""
import pytest

from model_pipeline import prepare_data, train_model, save_model, load_model


def test_prepare_data_shapes():
    """Les jeux train/test ont 9 colonnes et un découpage 80/20."""
    x_train, x_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert x_train.shape[1] == 9
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_train) > len(x_test)


def test_train_save_load(tmp_path):
    """Un modèle entraîné peut être sauvegardé puis rechargé."""
    x_train, x_test, y_train, _ = prepare_data("Churn_Modelling.csv")
    model = train_model(x_train, y_train, n_estimators=10)
    path = str(tmp_path / "m.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert (loaded.predict(x_test) == model.predict(x_test)).all()


def test_load_model_missing_file():
    """Charger un modèle inexistant doit lever une erreur claire."""
    with pytest.raises(FileNotFoundError):
        load_model("fichier_inexistant.joblib")
