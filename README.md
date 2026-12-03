# BriefChargeMedical — Analyse & Prédiction des Charges Médicales


## Contexte du projet
En tant qu'équipe **Dev Data IA** au sein d'un cabinet d'analytique, notre mission est d'accompagner un assureur dans l'anticipation des frais de santé individuels (`charges`) à partir de données démographiques et médicales. L'objectif final est de concevoir, sur 3 semaines, un modèle de régression linéaire fiable et justifié pour optimiser l'estimation des risques et la tarification.

Ce dépôt couvre actuellement la **Semaine 1 : Analyse Exploratoire des Données (EDA)**.

---

## Données utilisées
Le jeu de données provient de **Kaggle** (`insurance.csv`) et comporte **1338 observations** décrites par 7 variables :

| Variable | Type | Description |
| :--- | :--- | :--- |
| **`age`** | Numérique | Âge du bénéficiaire principal |
| **`sex`** | Catégorielle | Genre (`female`, `male`) |
| **`bmi`** | Numérique | Indice de Masse Corporelle (IMC) |
| **`children`** | Numérique | Nombre d'enfants / personnes à charge couverts par l'assurance |
| **`smoker`** | Catégorielle | Statut tabagique (`yes`, `no`) |
| **`region`** | Catégorielle | Zone géographique de résidence aux États-Unis (`northeast`, `southeast`, `southwest`, `northwest`) |
| **`charges`** | Numérique (Cible) | Frais médicaux individuels facturés par l'assurance |

---

## Objectifs de la Semaine 1 (EDA)
Le notebook `notebooks/01_eda.ipynb` répond aux exigences suivantes :
- **Prise en main & Qualité des données :** Chargement, vérification des types, détection des valeurs manquantes et gestion des éventuels doublons.
- **Analyse univariée :** Étude des distributions (histogrammes, boxplots) pour identifier l'asymétrie (*skewness*) et les valeurs aberrantes (*outliers*).
- **Analyse bivariée :** Matrices de corrélation et croisement des variables explicatives avec la cible (`charges` vs `smoker`, `bmi`, `age`, etc.).
- **Insights métier & Risques :** Formalisation de 5 à 10 constats argumentés par des visualisations et identification des défis techniques pour la future modélisation (encodage des variables catégorielles, distribution asymétrique de la cible).


---

## Structure du projet
```
BriefChargeMedical
│ 
├── data/
│   └── raw/
│       └── insurance.csv           # Fichier de données brut Kaggle `insurance.csv` (1338 lignes de données utiles)
│
├── notebooks/
│   └── 01_eda.ipynb                # Carnet d'Analyse Exploratoire des Données (EDA)
│
├── reports/
│   └── figures/
│       └── insurance.csv           # Graphiques de représentations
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
- [x] **Semaine 1 :** Analyse Exploratoire des Données (EDA) & Insights métier.
- [ ] **Semaine 2 :** Prétraitement (*Preprocessing*), Feature Engineering et modélisation Baseline.
- [ ] **Semaine 3 :** Optimisation du modèle de régression linéaire, évaluation et interprétabilité.

---

## Équipe

- Benjamin
- Xavier
- Clovis

---

## Pistes d'amélioration