# 🔍 LinkedIn CV Screener — Projet Data Science

Système de présélection automatique de candidats basé sur des profils LinkedIn, développé dans le cadre du Master **IA & Systèmes de Décision Optimale** — Université Moulay Ismail, Meknès.

---

## 🎯 Objectif

Prédire l'admissibilité d'un candidat à partir de son profil LinkedIn (expérience, formation, compétences) en utilisant un pipeline Machine Learning complet.

---

## 🗂️ Structure du projet

```
linkedin-recruitment-ml/
├── assets/
│   ├── screenshot_candidat_unique.png
│   ├── screenshot_batch_csv.png
│   └── screenshot_resultat.png
├── data/
│   ├── raw/                          # Dataset brut (non versionné)
│   └── processed/
│       ├── dataset_for_eda.csv       # Dataset nettoyé pour l'EDA
│       └── dataset_for_ml.csv        # Dataset prêt pour le ML
│
├── notebooks/
│   ├── 01_data_preparation.ipynb    # Nettoyage & Feature Engineering
│   ├── 02_EDA_dataset.ipynb         # Analyse Exploratoire
│   └── 03_ml_dataset.ipynb          # Modélisation & Évaluation
│
├── models/
│   ├── model_recrutement_lr.pkl     # Modèle Régression Logistique
│   └── scaler_recrutement.pkl       # StandardScaler entraîné
│
├── reports/
│   └── EDA_LinkedIn_Clean_Report.html
│
├── app.py                           # Interface Streamlit
├── requirements.txt
└── README.md
```

---

## ⚙️ Pipeline ML

| Étape | Détail |
|-------|--------|
| **Source** | Dataset LinkedIn Profits (6764 profils, 68 colonnes) |
| **Nettoyage** | Suppression colonnes non pertinentes, normalisation diplômes, parsing dates, plafonnement expérience (40 ans) et compétences (30) |
| **Feature Engineering** | `Total_Years_Experience`, `Num_Skills`, `Has_Senior_Position`, `Highest_Education_Level_encoded`, `Average_Skill_Level` |
| **Target** | Score pondéré probabiliste avec bruit gaussien (simulé — pas de label réel disponible) |
| **Modèles testés** | Régression Logistique, Arbre de Décision, KNN, Random Forest |
| **Meilleur modèle** | **Régression Logistique** (F1 = 0.752, Accuracy = 0.752) |
| **Optimisation** | GridSearchCV (C, penalty, solver) → confirme C=1 optimal |

### Comparaison des modèles

| Modèle | Accuracy | F1-score | Gap Train/Test | Cohérence logique |
|--------|----------|----------|----------------|-------------------|
| **Régression Logistique** | **0.752** | **0.752** | **✅ 0.011** | **✅ Monotone** |
| KNN | 0.782 | 0.789 | ⚠️ 0.054 | ❌ Incohérent |
| Random Forest | 0.781 | 0.781 | ⚠️ 0.153 | ❌ Refuse tout |
| Arbre de Décision | 0.750 | 0.750 | ⚠️ 0.184 | ❌ Non testé |

> La Régression Logistique a été retenue non pas pour ses métriques brutes, mais car c'est le seul modèle sans overfitting et avec un comportement monotone cohérent : un diplôme plus élevé ou plus d'expérience améliore systématiquement la probabilité d'admission.

---

## 🚀 Lancer l'application

```bash
# 1. Cloner le projet
git clone https://github.com/<votre-username>/linkedin-recruitment-ml.git
cd linkedin-recruitment-ml

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer Streamlit
streamlit run app.py
```

---

## 📸 Interface

### Candidat unique
![Candidat unique](assets/screenshot_candidat_unique.png)

### Batch CSV — plusieurs candidats
![Batch CSV](assets/screenshot_batch_csv.png)

### Résultat de prédiction
![Résultat](assets/screenshot_resultat.png)

---

## 📊 Fonctionnalités de l'interface

- **Candidat unique** : saisie manuelle du profil via sliders et menus
- **Batch (CSV)** : import d'un fichier de plusieurs candidats + export des résultats
- Affichage de la probabilité d'admission avec gauge visuelle

---

## ⚠️ Limites et perspectives

Ce projet est un exercice pédagogique visant à maîtriser le déploiement d'un pipeline Data Science complet. Plusieurs simplifications ont été faites volontairement :

- Le label `Target` n'existant pas dans les données brutes, il a été généré à partir de critères métier pondérés avec un bruit gaussien pour éviter une séparation déterministe triviale.
- Le domaine du poste et les compétences spécifiques requises ne sont pas pris en compte — un recruteur réel filtre d'abord par domaine avant l'expérience.
- Certaines valeurs aberrantes persistent dans le dataset (expériences très longues dues à des dates manquantes) et ont été plafonnées à 40 ans et 30 compétences.

---

## 🧑‍💻 Auteur

**Amine LMEKKEDDEM** — Master IA & SDO, Faculté des Sciences de Meknès
Université Moulay Ismail