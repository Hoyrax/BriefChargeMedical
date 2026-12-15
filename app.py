from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance


# ==============================================================================
# 1. CONFIGURATION GÉNÉRALE DE LA PAGE
# ==============================================================================
st.set_page_config(
    page_title="BriefChargeMedical — Estimation & Explicabilité (v2)",
    page_icon="🩺",
    layout="wide",
)


# ==============================================================================
# 2. FONCTIONS DE CHARGEMENT (MISE EN CACHE)
# ==============================================================================
def trouver_fichier(candidats: list[Path]) -> Path | None:
    """Retourne le premier chemin existant parmi une liste de candidats."""
    return next((p for p in candidats if p.exists()), None)

def add_smoker_bmi_interaction(df_in):
    """Ajoute l'interaction numérique entre le statut fumeur (1/0) et le BMI."""
    df_out = df_in.copy()
    is_smoker = (df_out["smoker"].astype(str).str.lower() == "yes").astype(float)
    df_out["smoker_x_bmi"] = is_smoker * df_out["bmi"]
    return df_out


@st.cache_resource
def charger_artefact_modele():
    """Charge le pipeline scikit-learn sérialisé avec joblib."""
    candidats = [
        Path("notebooks/models/best_insurance_pipeline.joblib"),
        Path("../models/best_insurance_pipeline.joblib"),
        Path("best_insurance_pipeline.joblib"),
    ]
    chemin = trouver_fichier(candidats)
    if chemin is None:
        return None, None
    return joblib.load(chemin), chemin






@st.cache_data
def charger_dataset_reference():
    """Charge le dataset insurance.csv si présent pour contextualiser les prédictions."""
    candidats = [
        Path("data/raw/insurance.csv"),
        Path("insurance.csv"),
        Path("../data/insurance.csv"),
        Path("../insurance.csv"),
    ]
    chemin = trouver_fichier(candidats)
    if chemin is None:
        return None
    df = pd.read_csv(chemin).drop_duplicates().reset_index(drop=True)
    if "charges" not in df.columns and "expenses" in df.columns:
        df = df.rename(columns={"expenses": "charges"})
    return df


@st.cache_data
def charger_log_experiences():
    """Charge le journal experiments_log.csv s'il existe."""
    candidats = [
        Path("data/notebooks/experiments_log.csv"),
        Path("../experiments_log.csv"),
    ]
    chemin = trouver_fichier(candidats)
    if chemin is None:
        return None
    return pd.read_csv(chemin)


def extraire_coefficients(pipeline):
    """
    Tente d'extraire les noms de features transformées et les coefficients
    si l'estimateur final est un modèle linéaire (LinearRegression, Ridge, Lasso, ElasticNet).
    """
    if not hasattr(pipeline, "named_steps"):
        return None

    regressor = pipeline.named_steps.get("regressor")
    preprocessor = pipeline.named_steps.get("preprocessor")

    if regressor is None or not hasattr(regressor, "coef_"):
        return None

    coef = np.ravel(regressor.coef_)
    feature_names = None

    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        try:
            feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            feature_names = None

    if feature_names is None or len(feature_names) != len(coef):
        feature_names = [f"feature_{i}" for i in range(len(coef))]

    df_coef = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef,
        "abs_coef": np.abs(coef),
    }).sort_values("abs_coef", ascending=False)

    return df_coef


# ==============================================================================
# 3. CHARGEMENT DES RESSOURCES & NAVIGATION
# ==============================================================================
artefact, chemin_modele = charger_artefact_modele()
df_ref = charger_dataset_reference()
df_logs = charger_log_experiences()

st.sidebar.title("Navigation — Streamlit v2")
page = st.sidebar.radio(
    "Choisir une page :",
    ["1. Prédiction", "2. Explication / Limites"],
)

st.sidebar.markdown("---")
if artefact is not None:
    st.sidebar.success(f"Modèle chargé : `{artefact.get('model_name', 'Pipeline')}`")
    st.sidebar.caption(f"Fichier : `{chemin_modele}`")
else:
    st.sidebar.error(
        "Modèle `best_insurance_pipeline.joblib` introuvable. "
        "Exécutez d'abord l'entraînement Semaine 3 pour générer `models/best_insurance_pipeline.joblib`."
    )


# ==============================================================================
# 4. PAGE 1 : PRÉDICTION
# ==============================================================================
if page == "1. Prédiction":
    st.title("Simulation de charges médicales annuelles")
    st.markdown(
        "Renseignez le profil de l'assuré pour obtenir une estimation issue du **Pipeline scikit-learn** "
        "optimisé en validation croisée."
    )

    if artefact is None:
        st.warning("Aucun modèle sérialisé n'a été détecté. Lancez d'abord votre script d'entraînement Semaine 3.")
        st.stop()

    pipeline = artefact["pipeline"]
    feature_cols = artefact.get("feature_columns", ["age", "sex", "bmi", "children", "smoker", "region"])
    metrics = artefact.get("metrics", {})

    col_form, col_res = st.columns([1.15, 1], gap="large")

    with col_form:
        st.subheader("Profil de l'assuré")
        with st.form("formulaire_prediction"):
            age = st.slider("Âge (années)", min_value=18, max_value=100, value=35, step=1)
            sex = st.selectbox("Sexe", options=["female", "male"], format_func=lambda x: "Femme" if x == "female" else "Homme")
            bmi = st.slider("IMC / BMI (kg/m²)", min_value=12.0, max_value=60.0, value=26.5, step=0.1)
            children = st.slider("Nombre d'enfants à charge", min_value=0, max_value=8, value=1, step=1)
            smoker = st.selectbox("Statut tabagique", options=["no", "yes"], format_func=lambda x: "Non-fumeur" if x == "no" else "Fumeur")
            region = st.selectbox(
                "Région",
                options=["northeast", "northwest", "southeast", "southwest"],
            )

            submitted = st.form_submit_button("Calculer l'estimation", type="primary", use_container_width=True)

    profil_dict = {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }
    df_input = pd.DataFrame([profil_dict])[feature_cols]
    pred_annuelle = float(pipeline.predict(df_input)[0])
    pred_mensuelle = pred_annuelle / 12.0

    with col_res:
        st.subheader("Estimation prédite")
        st.metric(
            label="Charges annuelles estimées",
            value=f"{pred_annuelle:,.2f} $",
            delta=f"{pred_mensuelle:,.2f} $ / mois",
            delta_color="off",
        )

        if df_ref is not None and "charges" in df_ref.columns:
            moyenne_dataset = float(df_ref["charges"].mean())
            ecart_moyenne = pred_annuelle - moyenne_dataset
            st.metric(
                label="Écart vs moyenne du dataset",
                value=f"{ecart_moyenne:+,.2f} $",
                delta=f"Moyenne dataset : {moyenne_dataset:,.2f} $",
                delta_color="off",
            )

        if metrics:
            st.caption(
                f"Performances du modèle retenu ({artefact.get('model_name')}) — "
                f"Test R² : {metrics.get('Test_R2', 'N/A')} | "
                f"Test MAE : {metrics.get('Test_MAE', 'N/A')} $ | "
                f"Test RMSE : {metrics.get('Test_RMSE', 'N/A')} $"
            )

        st.markdown("#### Sensibilité rapide (effet du statut fumeur)")
        profil_alt = dict(profil_dict)
        profil_alt["smoker"] = "yes" if smoker == "no" else "no"
        pred_alt = float(pipeline.predict(pd.DataFrame([profil_alt])[feature_cols])[0])

        df_sens = pd.DataFrame({
            "Scénario": [
                f"Profil saisi ({'Fumeur' if smoker == 'yes' else 'Non-fumeur'})",
                f"Alternative ({'Fumeur' if profil_alt['smoker'] == 'yes' else 'Non-fumeur'})",
            ],
            "Charges annuelles ($)": [round(pred_annuelle, 2), round(pred_alt, 2)],
        })
        st.bar_chart(df_sens.set_index("Scénario"))


# ==============================================================================
# 5. PAGE 2 : EXPLICATION / LIMITES
# ==============================================================================
elif page == "2. Explication / Limites":
    st.title("Explicabilité du modèle & Limites méthodologiques")
    st.markdown(
        "Cette page présente ce qui pilote les prédictions du modèle, les diagnostics de résidus "
        "et les limites à garder en tête avant toute utilisation métier."
    )

    if artefact is None:
        st.warning("Aucun modèle sérialisé trouvé. Exécutez d'abord votre entraînement Semaine 3.")
        st.stop()

    pipeline = artefact["pipeline"]
    feature_cols = artefact.get("feature_columns", ["age", "sex", "bmi", "children", "smoker", "region"])

    # --- Bloc 1 : Coefficients ou Permutation Importance ---
    st.subheader("1. Poids des variables & importance")
    col_coef, col_perm = st.columns(2, gap="large")

    with col_coef:
        st.markdown("**Coefficients du régresseur (sur variables standardisées / encodées)**")
        df_coef = extraire_coefficients(pipeline)
        if df_coef is not None and not df_coef.empty:
            st.dataframe(
                df_coef[["feature", "coefficient"]].head(12),
                use_container_width=True,
                hide_index=True,
            )
            st.bar_chart(df_coef.set_index("feature")["coefficient"].head(10))
        else:
            st.info("Coefficients directs non applicables pour ce type d'estimateur.")

    with col_perm:
        st.markdown("**Permutation Importance (baisse de R² si la variable est mélangée)**")
        if df_ref is not None and "charges" in df_ref.columns:
            X_sample = df_ref[feature_cols].sample(min(300, len(df_ref)), random_state=42)
            y_sample = df_ref.loc[X_sample.index, "charges"]
            perm = permutation_importance(
                pipeline, X_sample, y_sample, n_repeats=10, random_state=42, scoring="r2"
            )
            df_perm = pd.DataFrame({
                "variable": feature_cols,
                "importance_R2": np.round(perm.importances_mean, 4),
            }).sort_values("importance_R2", ascending=False)

            st.dataframe(df_perm, use_container_width=True, hide_index=True)
            st.bar_chart(df_perm.set_index("variable")["importance_R2"])
        else:
            st.info("Ajoutez `insurance.csv` dans le dossier du projet pour calculer l'importance par permutation.")

    # --- Bloc 2 : Diagnostic des résidus & Historique des runs ---
    st.markdown("---")
    st.subheader("2. Diagnostic des résidus & historique des modèles")

    chemin_residus = trouver_fichier([
        Path("diagnostic_residus.png"),
        Path("../diagnostic_residus.png"),
    ])
    if chemin_residus is not None:
        st.image(str(chemin_residus), caption="Analyse des résidus générée en Semaine 3", use_container_width=True)
    else:
        st.info(
            "Astuce : exécutez le script Semaine 3 pour générer `diagnostic_residus.png` et l'afficher ici automatiquement."
        )

    if df_logs is not None and not df_logs.empty:
        st.markdown("**Journal des expériences (`experiments_log.csv`)**")
        st.dataframe(df_logs, use_container_width=True, hide_index=True)

    # --- Bloc 3 : Limites & Risques métier ---
    st.markdown("---")
    st.subheader("3. Limites du modèle & précautions métier")

    st.markdown(
        """
        * **Hétéroscédasticité des erreurs** : les écarts entre prédiction et réalité augmentent fortement sur les dossiers à coûts élevés (notamment chez les fumeurs avec IMC élevé), ce qui indique des effets non linéaires / d'interaction.
        * **Variables médicales absentes** : le jeu de données ne contient ni antécédents médicaux, ni pathologies chroniques, ni volume de cigarettes fumées, ni niveau de couverture — une prédiction reste donc une estimation statistique indicative, pas une tarification actuarielle complète.
        * **Biais potentiel et équité** : l'utilisation de variables comme l'âge, le sexe, l'IMC ou le statut tabagique dans une décision tarifaire soulève des enjeux réglementaires, éthiques et de transparence à encadrer.
        * **Pistes d'amélioration (Roadmap)** : tester des modèles non linéaires (Random Forest, Gradient Boosting / HistGradientBoosting), modéliser explicitement l'interaction `smoker × bmi` ou `log(charges)`, et mettre en place un suivi de dérive des données en production.
        """
    )