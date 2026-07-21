import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ─── Configuration ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LinkedIn CV Screener",
    page_icon="🔍",
    layout="centered",
)

# ─── Chargement Modèle & Scaler ───────────────────────────────────────────────
MODEL_PATH  = os.path.join("models", "model_recrutement_lr.pkl")
SCALER_PATH = os.path.join("models", "scaler_recrutement.pkl")

@st.cache_resource
def load_artifacts():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

model, scaler = load_artifacts()

COLS_TO_SCALE = ['Total_Years_Experience', 'Num_Skills', 'Average_Skill_Level']

EDUCATION_MAP = {
    "Bac":                1.0,
    "Bac+2 (Technicien)": 2.0,
    "Bac+3 (Licence)":    3.0,
    "Bac+5 (Master)":     4.0,
    "Bac+5 (Ingénieur)":  5.0,
    "Bac+8 (Doctorat)":   6.0,
}

def build_input_df(years_exp, has_senior_val, num_skills, edu_encoded, avg_skill):
    """Construit le DataFrame avec les 5 features attendues par le modèle"""
    return pd.DataFrame([{
        'Total_Years_Experience':          float(years_exp),
        'Has_Senior_Position':             has_senior_val,
        'Num_Skills':                      float(num_skills),
        'Highest_Education_Level_encoded': edu_encoded,
        'Average_Skill_Level':             float(avg_skill),
    }])

# ─── UI ───────────────────────────────────────────────────────────────────────
st.title("🔍 LinkedIn CV Screener")
st.markdown(
    "Outil de présélection automatique de candidats basé sur un modèle de "
    "**Régression Logistique** entraîné sur des profils LinkedIn "
    "(Accuracy : 75.2% · F1-score : 0.752)."
)
st.divider()

tab1, tab2 = st.tabs(["👤 Candidat unique", "📋 Plusieurs candidats (CSV)"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Candidat unique
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Renseigner le profil du candidat")

    col1, col2 = st.columns(2)

    with col1:
        education = st.selectbox(
            "Niveau d'éducation",
            options=list(EDUCATION_MAP.keys()),
            index=3,
        )
        years_exp = st.slider(
            "Années d'expérience",
            min_value=0, max_value=40, value=5, step=1
        )
        has_senior = st.radio(
            "Poste senior dans le parcours ?",
            options=["Non", "Oui"],
            horizontal=True,
        )

    with col2:
        num_skills = st.slider(
            "Nombre de compétences",
            min_value=0, max_value=30, value=15, step=1
        )
        avg_skill = st.slider(
            "Niveau moyen des compétences (0 → 3)",
            min_value=0.0, max_value=3.0, value=1.5, step=0.1
        )

    st.divider()

    if st.button("🚀 Analyser ce profil", use_container_width=True):

        has_senior_val = 1 if has_senior == "Oui" else 0
        edu_encoded    = EDUCATION_MAP[education]

        input_df = build_input_df(
            years_exp, has_senior_val, num_skills, edu_encoded, avg_skill
        )

        input_scaled = input_df.copy()
        input_scaled[COLS_TO_SCALE] = scaler.transform(input_df[COLS_TO_SCALE])

        pred  = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0][1]

        if pred == 1:
            st.success(f"### ✅ ADMIS — Confiance : {proba*100:.1f}%")
        else:
            st.error(f"### ❌ REFUSÉ — Confiance de refus : {(1-proba)*100:.1f}%")

        st.progress(int(proba * 100), text=f"Probabilité d'admission : {proba*100:.1f}%")

        with st.expander("📄 Récapitulatif du profil analysé"):
            st.dataframe(input_df.T.rename(columns={0: "Valeur"}))

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Plusieurs candidats via CSV
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Importer un fichier CSV de candidats")

    st.markdown("""
    Le CSV doit contenir ces colonnes :
    ```
    Total_Years_Experience | Has_Senior_Position | Num_Skills |
    Highest_Education_Level_encoded | Average_Skill_Level
    ```
    **Encodage du diplôme :** Bac=1 · Technicien=2 · Licence=3 · Master=4 · Ingénieur=5 · Doctorat=6
    **Num_Skills :** valeur entre 0 et 30
    """)

    template = pd.DataFrame({
        'Total_Years_Experience':          [12.0, 1.0, 5.0, 0.0, 20.0],
        'Has_Senior_Position':             [1,    0,   0,   0,   1   ],
        'Num_Skills':                      [20,   3,   10,  2,   25  ],
        'Highest_Education_Level_encoded': [4.0,  1.0, 3.0, 2.0, 5.0],
        'Average_Skill_Level':             [2.5,  0.5, 1.5, 0.8, 3.0],
    })
    st.download_button(
        "⬇️ Télécharger un CSV exemple",
        data=template.to_csv(index=False),
        file_name="candidats_exemple.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Importer votre CSV", type=["csv"])

    if uploaded:
        df_upload = pd.read_csv(uploaded)
        st.write(f"**{len(df_upload)} candidats détectés**")
        st.dataframe(df_upload, use_container_width=True)

        required = {
            'Total_Years_Experience', 'Has_Senior_Position', 'Num_Skills',
            'Highest_Education_Level_encoded', 'Average_Skill_Level'
        }
        missing_cols = required - set(df_upload.columns)

        if missing_cols:
            st.error(f"Colonnes manquantes : {missing_cols}")
        else:
            # Plafonnement des valeurs aberrantes
            df_upload['Total_Years_Experience'] = df_upload['Total_Years_Experience'].clip(0, 40)
            df_upload['Num_Skills']             = df_upload['Num_Skills'].clip(0, 30)

            df_scaled = df_upload.copy()
            df_scaled[COLS_TO_SCALE] = scaler.transform(df_upload[COLS_TO_SCALE])

            preds  = model.predict(df_scaled)
            probas = model.predict_proba(df_scaled)[:, 1]

            df_result = df_upload.copy()
            df_result['Statut']    = ["✅ ADMIS" if p == 1 else "❌ REFUSÉ" for p in preds]
            df_result['Confiance'] = [f"{p*100:.1f}%" for p in probas]

            st.divider()
            st.subheader("📊 Résultats")

            col_m1, col_m2 = st.columns(2)
            admitted = int(sum(preds))
            col_m1.metric("Candidats admis",  f"{admitted} / {len(preds)}")
            col_m2.metric("Taux d'admission", f"{admitted/len(preds)*100:.1f}%")

            st.dataframe(
                df_result[['Statut', 'Confiance'] + list(df_upload.columns)],
                use_container_width=True,
            )

            st.download_button(
                "⬇️ Télécharger les résultats",
                data=df_result.to_csv(index=False),
                file_name="resultats_predictions.csv",
                mime="text/csv",
            )

# ─── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("Projet Data Science — Master IA & SDO | Université Moulay Ismail — Meknès")