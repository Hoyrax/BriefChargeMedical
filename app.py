from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configuration générale de la page Streamlit
st.set_page_config(
    page_title="Prédiction des charges médicales",
    page_icon="🩺",
    layout="wide",
)

RANDOM_SEED = 42
COLS_NUM = ["age", "bmi", "children"]
COLS_CAT = ["sex", "smoker", "region"]
TARGET_COL = "charges"


@st.cache_resource
def charger_et_entrainer_modele():
    """
    Charge le dataset insurance.csv, applique le prétraitement de la Semaine 2
    sans fuite de données, entraîne la baseline LinearRegression et retourne
    le modèle, le préprocesseur et la RMSE calculée sur le jeu de test.
    """
    # Adapte le chemin si tu places ce fichier dans src/ (ex. Path(__file__).resolve().parent.parent / "data/raw/insurance.csv")
    chemin_csv = Path("data/raw/insurance.csv")
    if not chemin_csv.exists():
        chemin_csv = Path("../data/raw/insurance.csv")

    df = pd.read_csv(chemin_csv)

    # Décision de la Semaine 2 : suppression de l'unique doublon exact
    df_clean = df.drop_duplicates().copy()

    X = df_clean[COLS_NUM + COLS_CAT]
    y = df_clean[TARGET_COL]

    # Split reproductible 80% train / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )

    # Prétraitement ajusté uniquement sur X_train
    preprocesseur = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), COLS_NUM),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), COLS_CAT),
        ],
        remainder="drop",
    )

    X_train_prep = preprocesseur.fit_transform(X_train)
    X_test_prep = preprocesseur.transform(X_test)

    # Modèle baseline : Régression Linéaire
    modele = LinearRegression()
    modele.fit(X_train_prep, y_train)

    # Calcul de la RMSE sur le jeu de test pour l'intervalle d'erreur approximatif
    y_pred_test = modele.predict(X_test_prep)
    rmse_test = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))

    return modele, preprocesseur, rmse_test


# Chargement mis en cache pour éviter de réentraîner à chaque clic
modele, preprocesseur, rmse_test = charger_et_entrainer_modele()

# ==============================================================================
# EN-TÊTE DE LA MINI-APP
# ==============================================================================
st.title("🩺 Prédiction des charges médicales — Mini-app")
st.markdown(
    "Estimez les **charges médicales** (`charges`) d'un profil assuré à partir de notre modèle "
    "baseline (**Régression Linéaire**, Semaine 2), avec un intervalle d'erreur approximatif "
    "basé sur la **RMSE** du jeu de test."
)
st.divider()

# ==============================================================================
# FORMULAIRE UTILISATEUR
# ==============================================================================
st.subheader("1. Renseigner le profil de l'assuré")

with st.form("formulaire_prediction"):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Âge (`age`)",
            min_value=18,
            max_value=100,
            value=35,
            step=1,
            help="Âge du bénéficiaire principal (en années).",
        )
        sex = st.selectbox(
            "Sexe (`sex`)",
            options=["female", "male"],
            index=0,
        )

    with col2:
        bmi = st.number_input(
            "IMC (`bmi`)",
            min_value=10.0,
            max_value=65.0,
            value=27.5,
            step=0.1,
            format="%.2f",
            help="Indice de Masse Corporelle (un IMC >= 30 correspond au seuil d'obésité).",
        )
        children = st.number_input(
            "Nombre d'enfants (`children`)",
            min_value=0,
            max_value=10,
            value=1,
            step=1,
        )

    with col3:
        smoker = st.selectbox(
            "Statut fumeur (`smoker`)",
            options=["no", "yes"],
            index=0,
        )
        region = st.selectbox(
            "Région (`region`)",
            options=["northeast", "northwest", "southeast", "southwest"],
            index=0,
        )

    soumis = st.form_submit_button("Calculer l'estimation", type="primary")

# ==============================================================================
# RÉSULTATS, INTERVALLE D'ERREUR, FEATURES ENTRÉES & EXPLICATION SIMPLE
# ==============================================================================
if soumis:
    # Construction d'un DataFrame d'une ligne avec exactement les colonnes attendues
    df_entree = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "bmi": float(bmi),
                "children": children,
                "smoker": smoker,
                "region": region,
            }
        ]
    )

    # Transformation via le préprocesseur ajusté sur le train puis prédiction
    X_entree_prep = preprocesseur.transform(df_entree)
    estimation = float(modele.predict(X_entree_prep)[0])

    # Intervalle d'erreur approximatif basé sur la RMSE (borné à 0 en bas)
    borne_basse = max(0.0, estimation - rmse_test)
    borne_haute = estimation + rmse_test

    st.divider()
    st.subheader("2. Estimation et intervalle d'erreur approximatif")

    m1, m2, m3 = st.columns(3)
    m1.metric("Charges estimées", f"{estimation:,.2f}")
    m2.metric("Borne basse approx. (- RMSE)", f"{borne_basse:,.2f}")
    m3.metric("Borne haute approx. (+ RMSE)", f"{borne_haute:,.2f}")

    st.info(
        f"**Intervalle d'erreur approximatif (basé sur la RMSE test = {rmse_test:,.2f}) :** "
        f"entre **{borne_basse:,.2f}** et **{borne_haute:,.2f}**."
    )

    # Affichage clair des features entrées
    st.subheader("3. Features entrées")
    st.dataframe(df_entree, use_container_width=True, hide_index=True)

    # Explication simple et transparente de la prédiction
    st.subheader("4. Explication simple de l'estimation")

    points_cles = []
    if smoker == "yes":
        points_cles.append(
            "Le profil est marqué comme **fumeur (`smoker = yes`)**, qui est le facteur qui fait "
            "le plus augmenter les charges dans notre régression linéaire baseline."
        )
    else:
        points_cles.append(
            "Le profil est **non-fumeur (`smoker = no`)**, ce qui maintient l'estimation de base "
            "nettement plus basse qu'à profil équivalent fumeur."
        )

    if bmi >= 30:
        points_cles.append(
            f"L'IMC saisi (**{bmi:.2f}**) est **supérieur ou égal à 30** : l'IMC contribue "
            "à la hausse des charges, et notre analyse d'erreurs de la Semaine 2 a montré que "
            "le modèle additif simple peut sous-estimer certains profils cumulant **tabagisme et IMC élevé**."
        )
    else:
        points_cles.append(
            f"L'IMC saisi (**{bmi:.2f}**) est **inférieur à 30**."
        )

    points_cles.append(
        f"L'**âge ({age} ans)** et le **nombre d'enfants ({children})** ajoutent un effet progressif "
        f"dans ce modèle linéaire, tandis que le sexe (**{sex}**) et la région (**{region}**) "
        "ont un impact plus limité."
    )

    for point in points_cles:
        st.markdown(f"- {point}")

    st.caption(
        "Note : cet intervalle (± RMSE) est un ordre de grandeur approximatif issu du modèle baseline "
        "additif de la Semaine 2, pas un intervalle de confiance statistique formel."
    )