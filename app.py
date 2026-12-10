from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configuration de la page Streamlit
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

# EN-TÊTE DE LA MINI-APP
st.title(" Prédiction des charges médicales — Mini-app")
st.markdown(
    "Estimez les **charges médicales** (`charges`) d'un profil assuré à partir de notre modèle "
    "baseline (**Régression Linéaire**, Semaine 2), avec un intervalle d'erreur approximatif "
    "basé sur la **RMSE** du jeu de test."
)
st.divider()


# FORMULAIRE UTILISATEUR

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


 # Insertion Graphiques compacts pour situer la prédiction et les erreurs
@st.cache_data
def charger_donnees_graphiques():
    """Charge les données nettoyées de la Semaine 2 pour l'affichage compact."""
    chemin_csv = Path("data/raw/insurance.csv")
    if not chemin_csv.exists():
        chemin_csv = Path("../data/raw/insurance.csv")

    df = pd.read_csv(chemin_csv).drop_duplicates().copy()
    df["profil_bmi"] = np.where(df["bmi"] >= 30, "BMI >= 30", "BMI < 30")
    return df
def afficher_graphiques_compacts(df_ref, age, bmi, smoker, estimation, rmse_val):
    """Affiche 3 graphiques compacts côte à côte pour situer la prédiction et le modèle."""
    sns.set_theme(style="whitegrid")
    st.subheader("Graphiques de repère (compacts)")

    g1, g2, g3 = st.columns(3)

    # 1. Position du profil estimé sur Charges vs BMI (selon tabagisme)
    with g1:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        sns.scatterplot(
            data=df_ref,
            x="bmi",
            y="charges",
            hue="smoker",
            alpha=0.35,
            s=20,
            palette={"no": "#2b6cb0", "yes": "#e53e3e"},
            ax=ax,
        )
        ax.errorbar(
            x=bmi,
            y=estimation,
            yerr=rmse_val,
            fmt="o",
            color="#111827",
            ecolor="#111827",
            elinewidth=1.6,
            capsize=3.5,
            markersize=6.5,
            zorder=5,
            label="Profil (± RMSE)",
        )
        ax.set_title("Estimation vs IMC & tabagisme", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("IMC (bmi)", fontsize=8)
        ax.set_ylabel("Charges", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.legend(fontsize=7, loc="upper left", frameon=True)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # 2. MAE de référence par segment (smoker x profil_bmi)
    with g2:
        df_mae_seg = pd.DataFrame(
            [
                {"smoker": "no", "profil_bmi": "BMI < 30", "mae": 2017.05},
                {"smoker": "no", "profil_bmi": "BMI >= 30", "mae": 3379.39},
                {"smoker": "yes", "profil_bmi": "BMI < 30", "mae": 8694.60},
                {"smoker": "yes", "profil_bmi": "BMI >= 30", "mae": 9261.88},
            ]
        )

        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        sns.barplot(
            data=df_mae_seg,
            x="smoker",
            y="mae",
            hue="profil_bmi",
            palette=["#63b3ed", "#f6ad55"],
            ax=ax,
        )
        ax.set_title("MAE baseline par segment (Test)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Statut fumeur", fontsize=8)
        ax.set_ylabel("MAE moyenne", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.legend(title="IMC", fontsize=7, title_fontsize=7.5, loc="upper left")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # 3. Repère des erreurs globales (MAE vs RMSE) sur le jeu de test
    with g3:
        df_erreurs_globales = pd.DataFrame(
            {
                "Métrique": ["MAE (Test)", "RMSE (Test)"],
                "Valeur": [4177.05, rmse_val],
            }
        )

        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        bars = ax.bar(
            df_erreurs_globales["Métrique"],
            df_erreurs_globales["Valeur"],
            color=["#3182ce", "#dd6b20"],
            width=0.5,
        )
        for bar in bars:
            hauteur = bar.get_height()
            ax.annotate(
                f"{hauteur:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, hauteur),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
        ax.set_ylim(0, max(4177.05, rmse_val) * 1.2)
        ax.set_title("Erreur globale (R² = 0,81)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Montant (charges)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)





# RÉSULTATS, INTERVALLE D'ERREUR, FEATURES ENTRÉES & EXPLICATION SIMPLE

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

    # Affichage des features entrées
    st.subheader("3. Features entrées")
    st.dataframe(df_entree, use_container_width=True, hide_index=True)

    # Explication de la prédiction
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
    df_ref = charger_donnees_graphiques()
    afficher_graphiques_compacts(df_ref, age, float(bmi), smoker, estimation, rmse_test)