import joblib
from pathlib import Path

chemin = Path(__file__).resolve().parents[1] / "models" / "modele_final.joblib"

modele = joblib.load(chemin)

print("Modèle chargé avec succès")