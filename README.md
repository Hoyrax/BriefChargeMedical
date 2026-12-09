# BriefChargeMedical — Analyse & Prédiction des Charges Médicales

## Contexte du projet

En tant qu'équipe **Dev Data IA** au sein d'un cabinet d'analytique, notre mission est d'accompagner un assureur dans l'anticipation des frais de santé individuels (`charges`) à partir de données démographiques et médicales. L'objectif final est de concevoir, sur 3 semaines, un modèle de régression linéaire fiable et justifié pour optimiser l'estimation des risques et la tarification.

Ce dépôt couvre actuellement la **Semaine 1 : Analyse Exploratoire des Données (EDA)**.

---

## Données utilisées

Le jeu de données provient de **Kaggle** (`insurance.csv`) et comporte **1338 observations** décrites par 7 variables :

| Variable               | Type               | Description                                                                                                   |
| :--------------------- | :----------------- | :------------------------------------------------------------------------------------------------------------ |
| **`age`**      | Numérique         | Âge du bénéficiaire principal                                                                              |
| **`sex`**      | Catégorielle      | Genre (`female`, `male`)                                                                                  |
| **`bmi`**      | Numérique         | Indice de Masse Corporelle (IMC)                                                                              |
| **`children`** | Numérique         | Nombre d'enfants / personnes à charge couverts par l'assurance                                               |
| **`smoker`**   | Catégorielle      | Statut tabagique (`yes`, `no`)                                                                            |
| **`region`**   | Catégorielle      | Zone géographique de résidence aux États-Unis (`northeast`, `southeast`, `southwest`, `northwest`) |
| **`charges`**  | Numérique (Cible) | Frais médicaux individuels facturés par l'assurance                                                         |

---

## Objectifs de la Semaine 1 (EDA)

Le notebook `notebooks/01_eda.ipynb` répond aux exigences suivantes :

- **Prise en main & Qualité des données :** Chargement, vérification des types, détection des valeurs manquantes et gestion des éventuels doublons.
- **Analyse univariée :** Étude des distributions (histogrammes, boxplots) pour identifier l'asymétrie (*skewness*) et les valeurs aberrantes (*outliers*).
- **Analyse bivariée :** Matrices de corrélation et croisement des variables explicatives avec la cible (`charges` vs `smoker`, `bmi`, `age`, etc.).
- **Insights métier & Risques :** Formalisation de 5 à 10 constats argumentés par des visualisations et identification des défis techniques pour la future modélisation (encodage des variables catégorielles, distribution asymétrique de la cible).

## Objectifs & Résultats de la Semaine 2 (Data Preparation + Baseline)

Le notebook `notebooks/02_preparation_baseline.ipynb` met en place le protocole de préparation des données et le premier modèle de référence (**Régression Linéaire**) :

### 1. Protocole d'évaluation & Préparation des données

- **Nettoyage préalable :** Suppression de l'unique doublon exact identifié en Semaine 1 (1 337 observations conservées) afin d'éviter toute fuite ou redondance entre l'entraînement et le test.
- **Séparation reproductible :** Découpage `train_test_split` (80 % entraînement : 1 069 lignes / 20 % test : 268 lignes) avec une graine fixe (`RANDOM_SEED = 42`).
- **Gestion des valeurs manquantes :** Aucune valeur manquante présente dans le jeu de données brut ; stratégie explicite définie pour toute nouvelle donnée (imputation par la médiane pour les variables numériques et par la modalité la plus fréquente pour les variables catégorielles, apprise uniquement sur le jeu d'entraînement).
- **Prétraitement sans fuite de données (*data leakage*) :** Ajustement (`fit`) uniquement sur `X_train` via un `ColumnTransformer` combinant :
  - `StandardScaler` sur les variables numériques (`age`, `bmi`, `children`).
  - `OneHotEncoder(drop="first")` sur les variables catégorielles (`sex`, `smoker`, `region`).

### 2. Performances de la Baseline (`LinearRegression`)

| Métrique      | Jeu d'entraînement |    Jeu de test    |
| :------------- | :-----------------: | :----------------: |
| **MAE**  |      4 181,90      | **4 177,05** |
| **RMSE** |      6 081,11      | **5 956,34** |
| **R²**  |        0,73        |   **0,81**   |

- **Généralisation :** Les scores entre l'entraînement et le test sont cohérents (absence de surapprentissage). L'écart entre la **RMSE** (5 956,34) et la **MAE** (4 177,05) confirme néanmoins l'impact d'erreurs importantes sur les montants élevés.

### 3. Interprétation des coefficients & Analyse des erreurs

- **Variables dominantes :** Le statut fumeur (`smoker_yes` : **+23 077,76**) est le premier facteur explicatif, suivi de l'âge (`age` : **+3 472,98** par écart-type) et de l'IMC (`bmi` : **+1 927,83** par écart-type). Le nombre d'enfants, le sexe et la région ont un impact marginal dans ce modèle additif simple.
- **Segments où le modèle se trompe :**
  - **Non-fumeurs (`n = 208` en test) :** MAE contenue à **2 770,27** (biais moyen de -354,74).
  - **Fumeurs (`n = 60` en test) :** MAE élevée à **9 053,87** (dont **9 261,88** lorsque `BMI >= 30`), avec une sous-estimation moyenne marquée (**+3 129,26**).
- **Pistes retenues pour la Semaine 3 :** Ajout du terme d'interaction **`smoker * bmi`**, test d'une transformation logarithmique de la cible (`log(charges)`), comparaison avec des modèles régularisés (`Ridge`, `Lasso`, `ElasticNet`) via validation croisée et mise en place d'un `Pipeline` complet.

---

## Structure du projet

```
BriefChargeMedical
│ 
├── data/
│   └── raw/
│       └── insurance.csv           	# Fichier de données brut Kaggle                                 
│
├── notebooks/
│   └── 01_eda.ipynb               		# Carnet d'Analyse Exploratoire des Données (EDA)
│	└── 02_preparation_baseline.ipynb  	# Analyse et regression lineaire
├── reports/
│   └── figures/                    	# Graphiques de représentations
│ 
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation & Execution

### Prérequis

- Python 3.12 ou plus récent
- Git

### 1. Cloner le dépôt

```bash
git clone https://github.com/Hoyrax/BriefChargeMedical.git
cd BriefChargeMedical
```

### 2. Environnement virtuel

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> Si PowerShell bloque l'activation : `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

### 3. Dépendances

```bash
pip install -r requirements.txt
```

Le fichier `requirements.txt` est à la racine du dépôt et contient notamment NumPy, Pandas, Matplotlib, et Jupyter.

### 4. Lancer Jupyter Notebook :

```bash
jupyter notebook notebooks/01_eda.ipynb
```

---

## Feuille de route

- [X] **Semaine 1 :** Analyse Exploratoire des Données (EDA) & Insights métier.
- [X] **Semaine 2 :** Prétraitement (*Preprocessing*), Feature Engineering et modélisation Baseline.
- [ ] **Semaine 3 :** Optimisation du modèle de régression linéaire, évaluation et interprétabilité.

---

## Équipe

- Benjamin
- Xavier
- Clovis

---
