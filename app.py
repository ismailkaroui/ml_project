"""
app.py : API REST FastAPI exposant la fonction predict_model (Atelier 4).
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict_model

MODEL_PATH = "classifier.joblib"

app = FastAPI(
    title="API Prédiction Churn Bancaire",
    description="Service REST exposant le modèle de prédiction (Atelier 4).",
    version="0.1.0",
)

# Chargement du modèle au démarrage de l'API
try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as err:
    print(f"Erreur chargement modèle : {err}")
    model = None


class ClientFeatures(BaseModel):
    """Caractéristiques d'un client (9 colonnes attendues par le modèle)."""

    CreditScore: int = Field(650, example=650)
    Geography: int = Field(
        0, description="0 = France, 1 = Germany, 2 = Spain", example=0
    )
    Gender: int = Field(1, description="0 = Female, 1 = Male", example=1)
    Age: int = Field(38, example=38)
    Tenure: int = Field(5, example=5)
    Balance: float = Field(75000.0, example=75000.0)
    NumOfProducts: int = Field(1, example=1)
    HasCrCard: int = Field(1, example=1)
    IsActiveMember: int = Field(1, example=1)


@app.post("/predict")
def predict(features: ClientFeatures):
    """Effectue une prédiction à partir des caractéristiques fournies."""
    if model is None:
        raise HTTPException(
            status_code=500, detail=f"Modèle introuvable : {MODEL_PATH}"
        )
    try:
        row = [
            [
                features.CreditScore,
                features.Geography,
                features.Gender,
                features.Age,
                features.Tenure,
                features.Balance,
                features.NumOfProducts,
                features.HasCrCard,
                features.IsActiveMember,
            ]
        ]
        prediction = predict_model(model, row)
        return {"prediction": int(prediction[0])}
    except Exception as err:
        raise HTTPException(status_code=400, detail=str(err))
