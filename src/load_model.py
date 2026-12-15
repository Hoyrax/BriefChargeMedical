import joblib
from pathlib import Path

chemin = Path(__file__).resolve().parents[1] / "models" / "baseline.joblib"

modele = joblib.load(chemin)

print("Modèle chargé avec succès")