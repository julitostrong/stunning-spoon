"""
APPLICATION DE PRÉDICTION DU RISQUE D'ABANDON SCOLAIRE
Modèle: Random Forest
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
#import joblib
import os
import base64
from datetime import datetime

# Configuration de la page (doit être la première commande Streamlit)
st.set_page_config(
    page_title="Prédiction Abandon Scolaire",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CHARGEMENT DU MODÈLE ET DU SCALER
# =============================================================================

@st.cache_resource
def load_model_and_scaler():
    """Charge le modèle Random Forest et le scaler pré-entraînés"""
    try:
        # Tentative de chargement avec pickle
        with open('models/random_forest_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('models/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        
        return model, scaler, feature_names
    
    except FileNotFoundError:
        # Fallback: fichiers dans le répertoire courant
        try:
            model = joblib.load('random_forest_model.joblib')
            scaler = joblib.load('scaler.joblib')
            feature_names = ['age', 'gender', 'average_grade', 'absenteeism_rate', 
                           'internet_access', 'study_time_hours', 'extra_activities', 
                           'vulnerability_score']
            return model, scaler, feature_names
        except:
            st.error("""
            ⚠️ Modèle introuvable!
            
            Veuillez vous assurer que les fichiers suivants sont présents:
            - models/random_forest_model.pkl
            - models/scaler.pkl
            
            Ou exécutez d'abord la cellule de sauvegarde dans le notebook.
            """)
            return None, None, None

# Chargement
model, scaler, feature_names = load_model_and_scaler()

# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

def calculate_vulnerability_score(avg_grade, absenteeism_rate, study_time_hours):
    """Calcule le score de vulnérabilité selon la même logique que l'entraînement"""
    score = 0
    if avg_grade < 10:
        score += 1
    if absenteeism_rate > 0.30:
        score += 1
    if study_time_hours < 1:
        score += 1
    return score

def predict_dropout(age, gender, avg_grade, absenteeism_rate, 
                   internet_access, study_time_hours, extra_activities):
    """Fait une prédiction à partir des entrées utilisateur"""
    
    # Calcul du score de vulnérabilité
    vulnerability_score = calculate_vulnerability_score(
        avg_grade, absenteeism_rate, study_time_hours
    )
    
    # Encodage des variables catégorielles
    gender_encoded = 1 if gender == "Masculin" else 0
    internet_encoded = 1 if internet_access == "Oui" else 0
    extra_encoded = 1 if extra_activities == "Oui" else 0
    
    # Création du DataFrame des features
    input_data = pd.DataFrame([[
        age,
        gender_encoded,
        avg_grade,
        absenteeism_rate,
        internet_encoded,
        study_time_hours,
        extra_encoded,
        vulnerability_score
    ]], columns=feature_names)
    
    # Normalisation
    input_scaled = scaler.transform(input_data)
    
    # Prédiction
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]
    
    return prediction, prediction_proba, vulnerability_score

def get_risk_level(proba):
    """Détermine le niveau de risque à partir de la probabilité"""
    if proba >= 0.7:
        return "CRITIQUE", "🔴"
    elif proba >= 0.5:
        return "ÉLEVÉ", "🟠"
    elif proba >= 0.3:
        return "MODÉRÉ", "🟡"
    else:
        return "FAIBLE", "🟢"

def get_recommendations(avg_grade, absenteeism_rate, study_time_hours, vulnerability_score):
    """Génère des recommandations personnalisées"""
    recommendations = []
    
    if avg_grade < 10:
        recommendations.append("📚 **Soutien académique recommandé** : Sessions de tutorat et révisions encadrées")
    
    if absenteeism_rate > 0.30:
        recommendations.append("📅 **Assiduité préoccupante** : Entretien avec le responsable pédagogique")
    
    if study_time_hours < 1:
        recommendations.append("⏰ **Gestion du temps** : Mise en place d'un planning d'étude personnalisé")
    
    if vulnerability_score >= 2:
        recommendations.append("🤝 **Accompagnement personnalisé** : Contacter le service de réussite étudiante")
    
    if not recommendations:
        recommendations.append("✅ **Bon profil** : Continuer les efforts et maintenir les bonnes habitudes")
    
    return recommendations

# =============================================================================
# INTERFACE UTILISATEUR
# =============================================================================

# Header avec logo/titre
col1, col2, col3 = st.columns([1, 4, 1])
with col2:
    st.markdown("""
    <h1 style='text-align: center; color: #2c3e50;'>
        🎓 Prédiction du Risque d'Abandon Scolaire
    </h1>
    <p style='text-align: center; color: #7f8c8d;'>
        Modèle Random Forest - Interface décisionnelle
    </p>
    """, unsafe_allow_html=True)

st.markdown("---")

# Sidebar - Informations
with st.sidebar:
    st.header("ℹ️ À propos")
    st.markdown("""
    Cette application utilise un modèle **Random Forest** entraîné sur des données académiques et comportementales pour prédire le risque d'abandon d'un étudiant.
    
    **Modèle entraîné avec :**
    - 300 observations
    - 8 caractéristiques
    - Accuracy: 100% sur test
    
    **Facteurs analysés :**
    - Âge, sexe
    - Moyenne générale
    - Taux d'absentéisme
    - Accès Internet
    - Temps d'étude
    - Activités extrascolaires
    - Score de vulnérabilité (calculé)
    """)
    
    st.markdown("---")
    st.caption(f"📅 Dernière mise à jour: {datetime.now().strftime('%d/%m/%Y')}")
    st.caption("🔬 Projet Data Science - Prédiction Abandon Scolaire")

# Formulaire principal
st.subheader("📝 Informations de l'étudiant")

col1, col2 = st.columns(2)

with col1:
    age = st.slider(
        "Âge", 
        min_value=15, 
        max_value=30, 
        value=20, 
        step=1,
        help="Âge de l'étudiant"
    )
    
    gender = st.selectbox(
        "Sexe",
        options=["Masculin", "Féminin"],
        help="Genre de l'étudiant"
    )
    
    avg_grade = st.number_input(
        "Moyenne générale (/20)",
        min_value=0.0,
        max_value=20.0,
        value=12.0,
        step=0.5,
        format="%.1f",
        help="Moyenne des notes sur 20"
    )
    
    absenteeism_rate = st.slider(
        "Taux d'absentéisme",
        min_value=0.0,
        max_value=1.0,
        value=0.15,
        step=0.01,
        format="%.2f",
        help="Proportion de cours manqués (0 = 0%, 1 = 100%)"
    )

with col2:
    internet_access = st.selectbox(
        "Accès à Internet",
        options=["Oui", "Non"],
        help="Accès à une connexion internet fiable à domicile"
    )
    
    study_time_hours = st.number_input(
        "Temps d'étude journalier (heures)",
        min_value=0.0,
        max_value=10.0,
        value=2.0,
        step=0.5,
        format="%.1f",
        help="Heures d'étude par jour"
    )
    
    extra_activities = st.selectbox(
        "Activités extrascolaires",
        options=["Oui", "Non"],
        help="Participation à des activités en dehors des cours"
    )

# Bouton de prédiction
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button(
        "🔮 PRÉDIRE LE RISQUE D'ABANDON",
        type="primary",
        use_container_width=True
    )

# Résultats
if predict_button and model is not None:
    # Prédiction
    prediction, proba, vuln_score = predict_dropout(
        age, gender, avg_grade, absenteeism_rate,
        internet_access, study_time_hours, extra_activities
    )
    
    risk_level, risk_emoji = get_risk_level(proba[1])
    
    # Affichage des résultats
    st.markdown("---")
    st.subheader("📊 RÉSULTAT DE LA PRÉDICTION")
    
    # Cartes de résultats
    result_col1, result_col2 = st.columns(2)
    
    with result_col1:
        if prediction == 1:
            st.error(f"""
            ### {risk_emoji} RISQUE D'ABANDON : **ÉLEVÉ**
            
            **Probabilité : {proba[1]*100:.1f}%**
            
            Une intervention est recommandée.
            """)
        else:
            st.success(f"""
            ### {risk_emoji} RISQUE D'ABANDON : **FAIBLE**
            
            **Probabilité : {(1-proba[0])*100:.1f}%**
            
            L'étudiant présente un profil favorable.
            """)
    
    with result_col2:
        st.info(f"""
        ### 📈 Détails de la prédiction
        
        | Métrique | Valeur |
        |----------|--------|
        | Score vulnérabilité | **{vuln_score}/3** |
        | Confiance | **{max(proba)*100:.1f}%** |
        | Classe prédite | **{prediction}** (0=Non, 1=Oui) |
        """)
    
    # Analyse des facteurs de risque
    st.markdown("---")
    st.subheader("⚠️ Analyse des facteurs de risque")
    
    # Indicateurs visuels
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        if avg_grade < 10:
            st.metric("Moyenne générale", f"{avg_grade:.1f}/20", delta="Critique", delta_color="inverse")
        elif avg_grade < 12:
            st.metric("Moyenne générale", f"{avg_grade:.1f}/20", delta="À améliorer", delta_color="off")
        else:
            st.metric("Moyenne générale", f"{avg_grade:.1f}/20", delta="Correcte", delta_color="normal")
    
    with col_b:
        if absenteeism_rate > 0.30:
            st.metric("Taux d'absentéisme", f"{absenteeism_rate*100:.0f}%", delta="Élevé", delta_color="inverse")
        elif absenteeism_rate > 0.15:
            st.metric("Taux d'absentéisme", f"{absenteeism_rate*100:.0f}%", delta="Modéré", delta_color="off")
        else:
            st.metric("Taux d'absentéisme", f"{absenteeism_rate*100:.0f}%", delta="Normal", delta_color="normal")
    
    with col_c:
        if study_time_hours < 1:
            st.metric("Temps d'étude", f"{study_time_hours}h/jour", delta="Insuffisant", delta_color="inverse")
        elif study_time_hours < 2:
            st.metric("Temps d'étude", f"{study_time_hours}h/jour", delta="Limite", delta_color="off")
        else:
            st.metric("Temps d'étude", f"{study_time_hours}h/jour", delta="Suffisant", delta_color="normal")
    
    # Recommandations personnalisées
    st.markdown("---")
    st.subheader("💡 Recommandations personnalisées")
    
    recommendations = get_recommendations(avg_grade, absenteeism_rate, study_time_hours, vuln_score)
    for rec in recommendations:
        st.info(rec)
    
    # Interprétation du modèle
    with st.expander("🔬 Détail de l'analyse du modèle"):
        st.markdown("""
        **Facteurs les plus importants selon le modèle Random Forest :**
        
        1. **Score de vulnérabilité** (53.6%) - Indicateur composite
        2. **Moyenne générale** (15.5%) - Performance académique
        3. **Taux d'absentéisme** (14.1%) - Assiduité
        4. **Temps d'étude** (13.8%) - Investissement personnel
        
        **Précision du modèle :** 100% sur les données de test
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #7f8c8d;'>
    <p>🎓 Application développée dans le cadre d'un projet de Data Science</p>
    <p>Modèle Random Forest - Prédiction du risque d'abandon scolaire</p>
</div>
""", unsafe_allow_html=True)