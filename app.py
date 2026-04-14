import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap

# ============================================================
# CONFIGURATION DE LA PAGE
# ============================================================
st.set_page_config(
    page_title="Biofilm Risk Predictor",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# STYLE CSS
# ============================================================
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Arial', sans-serif;
}
.main-title {
    font-size: 2.5rem;
    font-weight: 700;
    color: #0f172a;
}
.sub-title {
    font-size: 1.1rem;
    color: #475569;
    margin-bottom: 1rem;
}
.card {
    background-color: #f8fafc;
    padding: 1rem;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    margin-bottom: 1rem;
}
.small-note {
    color: #64748b;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# CHARGEMENT DU MODELE
# ============================================================
@st.cache_resource
def load_model():
    model_path = "model_biofilm.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Le fichier model_biofilm.pkl est introuvable. "
            "Ajoute-le dans le même dossier que app.py."
        )
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Erreur lors du chargement du modèle : {e}")
    st.stop()

# ============================================================
# FONCTIONS
# ============================================================
def build_input_df(year, medium, strain, growth, od, blank):
    return pd.DataFrame({
        "year": [year],
        "medium": [medium],
        "strain": [strain],
        "growth": [growth],
        "OD": [od],
        "blank": [blank]
    })

def get_prediction_and_proba(model, input_df):
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    return pred, proba

def get_risk_text(pred):
    return "Risque élevé" if pred == 1 else "Risque faible"

def get_risk_color(pred):
    return "#ef4444" if pred == 1 else "#22c55e"

def get_shap_explanation(model, input_df):
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_trans = preprocessor.transform(input_df)
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_trans)

    if isinstance(shap_values, list):
        shap_class_1 = shap_values[1][0]
    else:
        shap_class_1 = shap_values[0]

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_class_1
    })

    shap_df["abs_value"] = shap_df["shap_value"].abs()
    shap_df = shap_df.sort_values("abs_value", ascending=False)
    shap_df["impact"] = np.where(
        shap_df["shap_value"] >= 0,
        "Augmente le risque",
        "Réduit le risque"
    )
    return shap_df

# ============================================================
# EN-TETE
# ============================================================
st.markdown('<div class="main-title">🧪 Biofilm Risk Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Application intelligente pour prédire le risque d’apparition du biofilm bactérien.</div>',
    unsafe_allow_html=True
)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.header("Paramètres d’entrée")

year = st.sidebar.number_input("Année", min_value=2000, max_value=2035, value=2016, step=1)
medium = st.sidebar.selectbox("Milieu", ["ABTCAA", "LB", "LB-NaCl(0)"])
strain = st.sidebar.text_input("Strain", value="B366")
growth = st.sidebar.slider("Growth", min_value=0.0, max_value=2.0, value=0.65, step=0.01)
od = st.sidebar.slider("OD", min_value=0.0, max_value=2.0, value=0.85, step=0.01)
blank = st.sidebar.slider("Blank", min_value=0.0, max_value=1.0, value=0.08, step=0.01)

run_btn = st.sidebar.button("Lancer la prédiction", use_container_width=True)

# ============================================================
# LAYOUT PRINCIPAL
# ============================================================
col1, col2 = st.columns([1, 1])

input_df = build_input_df(year, medium, strain, growth, od, blank)

with col1:
    st.markdown("### Données saisies")
    st.dataframe(input_df, use_container_width=True)

    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(
        r=[growth, od, blank, year - 2000],
        theta=["Growth", "OD", "Blank", "Year offset"],
        fill="toself",
        name="Profil"
    ))
    radar.update_layout(
        title="Profil expérimental",
        polar=dict(radialaxis=dict(visible=True)),
        showlegend=False
    )
    st.plotly_chart(radar, use_container_width=True)

with col2:
    st.markdown("### Résultat")

    if run_btn:
        try:
            pred, proba = get_prediction_and_proba(model, input_df)

            st.metric("Classe prédite", get_risk_text(pred))
            st.metric("Probabilité de risque élevé", f"{proba*100:.2f}%")

            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                title={"text": "Score de risque (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": get_risk_color(pred)},
                    "steps": [
                        {"range": [0, 40], "color": "#bbf7d0"},
                        {"range": [40, 70], "color": "#fde68a"},
                        {"range": [70, 100], "color": "#fecaca"},
                    ],
                }
            ))
            st.plotly_chart(gauge, use_container_width=True)

            if pred == 1:
                st.error("Le modèle estime un risque élevé d’apparition du biofilm.")
            else:
                st.success("Le modèle estime un risque faible d’apparition du biofilm.")

        except Exception as e:
            st.error(f"Erreur pendant la prédiction : {e}")
    else:
        st.info("Saisis les paramètres puis clique sur « Lancer la prédiction ».")

# ============================================================
# EXPLICATION IA SHAP
# ============================================================
st.markdown("---")
st.markdown("### Explication IA de la prédiction")

if run_btn:
    try:
        shap_df = get_shap_explanation(model, input_df)
        top_shap = shap_df.head(12)

        fig_shap = px.bar(
            top_shap.sort_values("shap_value"),
            x="shap_value",
            y="feature",
            color="impact",
            orientation="h",
            title="Variables influençant la décision du modèle"
        )
        fig_shap.update_layout(
            xaxis_title="Contribution SHAP",
            yaxis_title="Variables"
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        st.dataframe(top_shap[["feature", "shap_value", "impact"]], use_container_width=True)

    except Exception as e:
        st.warning(f"L’explication SHAP n’a pas pu être générée : {e}")

# ============================================================
# SECTION INFORMATIVE
# ============================================================
st.markdown("---")
st.markdown("### À propos de l’application")
st.write(
    "Cette application utilise un modèle de machine learning pour prédire le risque "
    "d’apparition du biofilm à partir de paramètres expérimentaux. "
    "Elle fournit également une interprétation locale de la prédiction grâce à SHAP."
)