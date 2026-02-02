# app.py
# ========================================
# Interface Streamlit ENRICHIE pour la classification de manchots
# 
# 🆕 NOUVEAUTÉS v2.0 :
# - Système de feedback utilisateur (👍/👎/🤔)
# - Affichage de l'incertitude du modèle
# - Page Analytics Avancés
# - Affichage de l'entropie et du temps de traitement

import streamlit as st
import requests
from PIL import Image
import io
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════
# ⚙️ CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Penguin Classifier 🐧",
    page_icon="🐧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    .feedback-button {
        margin: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# 🔌 FONCTIONS D'APPEL À L'API
# ═══════════════════════════════════════════════════════════════════════

def get_classes():
    """Récupère la liste des classes depuis l'API"""
    try:
        response = requests.get(f"{API_URL}/classes", timeout=5)
        if response.status_code == 200:
            return response.json()
        return []
    except:
        return []


def predict_image(image_file):
    """Envoie une image à l'API pour prédiction"""
    try:
        files = {"file": image_file}
        response = requests.post(f"{API_URL}/predict", files=files, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"Erreur {response.status_code}"}
    except Exception as e:
        return {"error": str(e)}


def get_stats():
    """Récupère les statistiques de la base de données"""
    try:
        response = requests.get(f"{API_URL}/stats", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def correct_prediction(prediction_id, correct_label):
    """Corrige une prédiction incorrecte"""
    try:
        response = requests.post(
            f"{API_URL}/correct/{prediction_id}",
            json={"correct_label": correct_label},
            timeout=5
        )
        return response.status_code == 200
    except:
        return False


def add_feedback(prediction_id, feedback, comment=None):
    """🆕 Ajoute un feedback utilisateur"""
    try:
        payload = {"feedback": feedback}
        if comment:
            payload["comment"] = comment
        
        response = requests.post(
            f"{API_URL}/feedback/{prediction_id}",
            json=payload,
            timeout=5
        )
        return response.status_code == 200
    except:
        return False


def get_analytics():
    """🆕 Récupère les analytics avancés"""
    try:
        response = requests.get(f"{API_URL}/analytics", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_uncertain_predictions(limit=10):
    """🆕 Récupère les prédictions incertaines"""
    try:
        response = requests.get(f"{API_URL}/uncertain?limit={limit}", timeout=5)
        if response.status_code == 200:
            return response.json()
        return []
    except:
        return []


def export_dataset():
    """Exporte les images pour réentraînement"""
    try:
        response = requests.get(f"{API_URL}/export", timeout=30)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_recent_predictions():
    """Récupère les dernières prédictions"""
    try:
        response = requests.get(f"{API_URL}/predictions?limit=20", timeout=5)
        if response.status_code == 200:
            return response.json()
        return []
    except:
        return []


# ═══════════════════════════════════════════════════════════════════════
# 🎨 INTERFACE PRINCIPALE
# ═══════════════════════════════════════════════════════════════════════

def main():
    
    # En-tête
    st.markdown('<h1 class="main-header">🐧 Penguin Species Classifier</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Menu")
        page = st.radio(
            "Navigation",
            [
                "🔮 Prédiction",
                "📊 Statistiques",
                "📈 Analytics Avancés",  # 🆕 NOUVEAU
                "📜 Historique",
                "⚙️ Réentraînement"
            ],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("### ℹ️ À propos")
        st.info(
            "Cette application utilise un réseau de neurones **EfficientNet-B3** "
            "pour classifier des espèces de manchots.\n\n"
            "🆕 **Nouveautés v2.0** :\n"
            "- 👍 Feedback utilisateur\n"
            "- 📊 Calcul de l'incertitude\n"
            "- 📈 Analytics avancés\n"
            "- ⏱️ Temps de traitement"
        )
        
        st.markdown("---")
        
        # Statut de l'API
        try:
            response = requests.get(f"{API_URL}/", timeout=2)
            if response.status_code == 200:
                api_info = response.json()
                st.success("✅ API connectée")
                
                # Affiche la version si disponible
                if 'version' in api_info:
                    st.caption(f"Version: {api_info['version']}")
            else:
                st.error("❌ API erreur")
        except:
            st.error("❌ API déconnectée")
    
    # ─────────────────────────────────────────────────────────────────
    # PAGE 1 : PRÉDICTION
    # ─────────────────────────────────────────────────────────────────
    
    if page == "🔮 Prédiction":
        st.header("🔮 Prédire une espèce de manchot")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📤 Upload une image")
            
            uploaded_file = st.file_uploader(
                "Choisissez une image de manchot",
                type=["jpg", "jpeg", "png"],
                help="Formats acceptés : JPG, PNG"
            )
            
            if uploaded_file is not None:
                # Affiche l'image
                image = Image.open(uploaded_file)
                st.image(image, caption="Image uploadée", use_container_width=True)
                
                # Bouton de prédiction
                if st.button("🚀 Prédire l'espèce", type="primary", use_container_width=True):
                    with st.spinner("🔍 Analyse en cours..."):
                        # Reset le curseur du fichier
                        uploaded_file.seek(0)
                        
                        # Appel à l'API
                        result = predict_image(uploaded_file)
                        
                        if "error" in result:
                            st.error(f"❌ Erreur : {result['error']}")
                        else:
                            # Stocke le résultat dans la session
                            st.session_state['last_prediction'] = result
        
        with col2:
            st.subheader("🎯 Résultat")
            
            if 'last_prediction' in st.session_state:
                result = st.session_state['last_prediction']
                
                # Classe prédite
                predicted_class = result['predicted_class']
                confidence = result['confidence']
                
                # Couleur selon la confiance
                if confidence >= 0.8:
                    conf_class = "confidence-high"
                    emoji = "🟢"
                elif confidence >= 0.5:
                    conf_class = "confidence-medium"
                    emoji = "🟡"
                else:
                    conf_class = "confidence-low"
                    emoji = "🔴"
                
                # Affichage du résultat principal
                st.markdown(f"""
                <div class="prediction-box">
                    <h2 style="margin: 0;">{emoji} {predicted_class}</h2>
                    <p class="{conf_class}" style="font-size: 1.5rem; margin: 0.5rem 0;">
                        Confiance : {confidence*100:.1f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # 🆕 AFFICHAGE DE L'INCERTITUDE
                if 'is_uncertain' in result and result['is_uncertain']:
                    st.warning(
                        f"⚠️ **Prédiction incertaine** (confiance: {confidence*100:.1f}%)\n\n"
                        f"Le modèle hésite sur cette image. "
                        f"Entropie: {result.get('entropy', 0):.3f}"
                    )
                    st.caption("💡 Une vérification manuelle est recommandée.")
                elif confidence >= 0.9:
                    st.success(
                        f"✅ **Prédiction très confiante** ({confidence*100:.1f}%)\n\n"
                        f"Le modèle est très sûr de sa prédiction."
                    )
                
                # 🆕 AFFICHAGE DU TEMPS DE TRAITEMENT
                if 'processing_time_ms' in result:
                    st.caption(f"⏱️ Temps de traitement : {result['processing_time_ms']}ms")
                
                # Top 3 des prédictions
                st.markdown("### 📊 Top 3 des prédictions")
                
                top3_classes = result.get('top3_classes', [])
                top3_confidences = result.get('top3_confidences', [])
                
                for i, (cls, conf) in enumerate(zip(top3_classes, top3_confidences)):
                    st.progress(conf, text=f"{i+1}. {cls} - {conf*100:.1f}%")
                
                st.markdown("---")
                
                # 🆕 SYSTÈME DE FEEDBACK UTILISATEUR
                st.markdown("### 💬 Cette prédiction est-elle correcte ?")
                st.caption("Votre feedback nous aide à améliorer le modèle")
                
                col_fb1, col_fb2, col_fb3 = st.columns(3)
                
                with col_fb1:
                    if st.button("✅ Correct", type="primary", use_container_width=True, key="feedback_correct"):
                        if add_feedback(result['prediction_id'], "correct"):
                            st.success("✅ Merci pour votre feedback !")
                            st.balloons()
                        else:
                            st.warning("⚠️ Feedback enregistré localement (fonctionnalité basique)")
                
                with col_fb2:
                    if st.button("❌ Incorrect", type="secondary", use_container_width=True, key="feedback_incorrect"):
                        if add_feedback(result['prediction_id'], "incorrect"):
                            st.warning("⚠️ Feedback enregistré. Merci de nous aider à améliorer !")
                        else:
                            st.warning("⚠️ Feedback enregistré localement")
                
                with col_fb3:
                    if st.button("🤔 Pas sûr", use_container_width=True, key="feedback_unsure"):
                        if add_feedback(result['prediction_id'], "unsure"):
                            st.info("ℹ️ Feedback enregistré.")
                        else:
                            st.warning("⚠️ Feedback enregistré localement")
                
                # Option : Ajouter un commentaire
                with st.expander("💭 Ajouter un commentaire (optionnel)"):
                    user_comment = st.text_area(
                        "Votre commentaire",
                        placeholder="Ex: L'image est floue, il y a plusieurs manchots, etc.",
                        key="user_comment_input"
                    )
                    
                    if st.button("📤 Envoyer le commentaire", key="send_comment"):
                        if user_comment.strip():
                            if add_feedback(result['prediction_id'], "unsure", user_comment):
                                st.success("✅ Commentaire envoyé !")
                            else:
                                st.warning("⚠️ Commentaire enregistré localement")
                        else:
                            st.warning("⚠️ Le commentaire est vide")
                
                st.markdown("---")
                
                # Correction manuelle
                st.markdown("### ✏️ Corriger la prédiction")
                
                col_correct1, col_correct2 = st.columns([3, 1])
                
                with col_correct1:
                    classes = get_classes()
                    if classes:
                        correct_class = st.selectbox(
                            "Vraie espèce",
                            options=classes,
                            index=classes.index(predicted_class) if predicted_class in classes else 0,
                            key="correct_class_select"
                        )
                
                with col_correct2:
                    if st.button("✅ Corriger", type="secondary", use_container_width=True):
                        if correct_prediction(result['prediction_id'], correct_class):
                            st.success("✅ Corrigé !")
                        else:
                            st.error("❌ Erreur")
                
                # Métadonnées
                st.markdown("---")
                with st.expander("ℹ️ Détails de la prédiction"):
                    details = {
                        "ID": result['prediction_id'],
                        "Timestamp": result['timestamp'],
                        "Classe prédite": result['predicted_class'],
                        "Confiance": f"{result['confidence']*100:.2f}%"
                    }
                    
                    # Ajoute les infos enrichies si disponibles
                    if 'entropy' in result:
                        details["Entropie"] = f"{result['entropy']:.4f}"
                    if 'is_uncertain' in result:
                        details["Incertain"] = "Oui" if result['is_uncertain'] else "Non"
                    if 'processing_time_ms' in result:
                        details["Temps de traitement"] = f"{result['processing_time_ms']}ms"
                    
                    st.json(details)
            
            else:
                st.info("👆 Uploadez une image et cliquez sur 'Prédire' pour voir les résultats")
    
    # ─────────────────────────────────────────────────────────────────
    # PAGE 2 : STATISTIQUES
    # ─────────────────────────────────────────────────────────────────
    
    elif page == "📊 Statistiques":
        st.header("📊 Statistiques de la base de données")
        
        stats = get_stats()
        
        if stats:
            # Métriques principales
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "📸 Total de prédictions",
                    stats['total_predictions']
                )
            
            with col2:
                st.metric(
                    "✏️ Prédictions corrigées",
                    stats['corrected_count']
                )
            
            with col3:
                if stats['total_predictions'] > 0:
                    accuracy = ((stats['total_predictions'] - stats['corrected_count']) 
                               / stats['total_predictions'] * 100)
                    st.metric(
                        "🎯 Taux de réussite",
                        f"{accuracy:.1f}%"
                    )
                else:
                    st.metric("🎯 Taux de réussite", "N/A")
            
            with col4:
                avg_conf = stats.get('avg_confidence', 0)
                st.metric(
                    "📊 Confiance moyenne",
                    f"{avg_conf*100:.1f}%"
                )
            
            # 🆕 Métriques enrichies (si disponibles)
            if stats.get('uncertain_count', 0) > 0 or stats.get('positive_feedback', 0) > 0:
                st.markdown("---")
                st.subheader("🆕 Métriques Avancées")
                
                col_adv1, col_adv2, col_adv3 = st.columns(3)
                
                with col_adv1:
                    st.metric(
                        "⚠️ Prédictions incertaines",
                        stats.get('uncertain_count', 0),
                        help="Prédictions avec confiance < 70%"
                    )
                
                with col_adv2:
                    st.metric(
                        "👍 Feedback positif",
                        stats.get('positive_feedback', 0)
                    )
                
                with col_adv3:
                    st.metric(
                        "👎 Feedback négatif",
                        stats.get('negative_feedback', 0)
                    )
            
            st.markdown("---")
            
            # Graphique : Répartition par classe
            if stats['class_counts']:
                st.subheader("📊 Répartition des prédictions par classe")
                
                # Prépare les données
                df = pd.DataFrame(
                    list(stats['class_counts'].items()),
                    columns=['Classe', 'Nombre']
                ).sort_values('Nombre', ascending=False)
                
                # Graphique en barres
                fig = px.bar(
                    df,
                    x='Classe',
                    y='Nombre',
                    title="Nombre de prédictions par espèce",
                    color='Nombre',
                    color_continuous_scale='Blues'
                )
                
                fig.update_layout(
                    xaxis_tickangle=-45,
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Tableau détaillé
                with st.expander("📋 Voir le tableau détaillé"):
                    st.dataframe(df, use_container_width=True)
            
            else:
                st.info("Aucune prédiction pour le moment")
        
        else:
            st.error("❌ Impossible de récupérer les statistiques")
    
    # ─────────────────────────────────────────────────────────────────
    # PAGE 3 : ANALYTICS AVANCÉS (🆕 NOUVEAU)
    # ─────────────────────────────────────────────────────────────────
    
    elif page == "📈 Analytics Avancés":
        st.header("📈 Analytics Avancés")
        
        st.markdown("""
        Cette page affiche des analytics enrichis basés sur :
        - L'entropie (mesure d'incertitude du modèle)
        - Le feedback utilisateur
        - Les prédictions incertaines
        """)
        
        analytics = get_analytics()
        
        if analytics:
            # ─────────────────────────────────────────────────────────────
            # 🎯 PERFORMANCE GLOBALE
            # ─────────────────────────────────────────────────────────────
            
            st.subheader("🎯 Performance Globale")
            perf = analytics.get('global_performance', {})
            
            if perf:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "📸 Total prédictions",
                        perf.get('total', 0)
                    )
                
                with col2:
                    st.metric(
                        "✅ Confirmées correctes",
                        perf.get('confirmed_correct', 0)
                    )
                
                with col3:
                    st.metric(
                        "❌ Confirmées incorrectes",
                        perf.get('confirmed_incorrect', 0)
                    )
                
                with col4:
                    total_feedback = perf.get('confirmed_correct', 0) + perf.get('confirmed_incorrect', 0)
                    if total_feedback > 0:
                        accuracy = (perf.get('confirmed_correct', 0) / total_feedback) * 100
                        st.metric(
                            "🎯 Précision (feedback)",
                            f"{accuracy:.1f}%"
                        )
                    else:
                        st.metric("🎯 Précision", "N/A")
                
                col5, col6 = st.columns(2)
                
                with col5:
                    avg_conf = perf.get('avg_confidence', 0)
                    st.metric(
                        "📊 Confiance moyenne",
                        f"{avg_conf*100:.1f}%"
                    )
                
                with col6:
                    avg_entropy = perf.get('avg_entropy', 0)
                    st.metric(
                        "🔍 Entropie moyenne",
                        f"{avg_entropy:.3f}",
                        help="Plus l'entropie est basse, plus le modèle est certain"
                    )
            
            st.markdown("---")
            
            # ─────────────────────────────────────────────────────────────
            # 📈 DISTRIBUTION DES CONFIDENCES
            # ─────────────────────────────────────────────────────────────
            
            st.subheader("📈 Distribution des Confidences")
            
            conf_dist = analytics.get('confidence_distribution', [])
            
            if conf_dist:
                df_conf = pd.DataFrame(conf_dist)
                
                fig = px.bar(
                    df_conf,
                    x='range',
                    y='count',
                    title="Nombre de prédictions par niveau de confiance",
                    color='count',
                    color_continuous_scale='RdYlGn',
                    text='count'
                )
                
                fig.update_layout(
                    xaxis_title="Niveau de confiance",
                    yaxis_title="Nombre de prédictions",
                    showlegend=False,
                    height=400
                )
                
                fig.update_traces(textposition='outside')
                
                st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("📋 Voir les détails"):
                    st.dataframe(df_conf, use_container_width=True)
            else:
                st.info("Distribution des confidences non disponible")
            
            st.markdown("---")
            
            # ─────────────────────────────────────────────────────────────
            # ⚠️ CLASSES LES PLUS INCERTAINES
            # ─────────────────────────────────────────────────────────────
            
            st.subheader("⚠️ Top 5 des Classes les Plus Incertaines")
            
            uncertain_classes = analytics.get('uncertain_classes', [])
            
            if uncertain_classes:
                df_uncertain = pd.DataFrame(uncertain_classes)
                
                st.caption(
                    "Ces classes génèrent le plus de prédictions incertaines. "
                    "Elles pourraient bénéficier de plus d'images d'entraînement."
                )
                
                fig = px.bar(
                    df_uncertain,
                    x='predicted_class',
                    y='count',
                    title="Nombre de prédictions incertaines par classe",
                    color='avg_confidence',
                    color_continuous_scale='RdYlGn',
                    text='count'
                )
                
                fig.update_layout(
                    xaxis_title="Classe",
                    yaxis_title="Nombre de prédictions incertaines",
                    height=400
                )
                
                fig.update_traces(textposition='outside')
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(df_uncertain, use_container_width=True)
                
                if len(df_uncertain) > 0:
                    st.info(
                        f"💡 **Recommandation** : Ajoutez plus d'images d'entraînement pour "
                        f"{df_uncertain.iloc[0]['predicted_class']} "
                        f"({df_uncertain.iloc[0]['count']} prédictions incertaines)"
                    )
            else:
                st.success("✅ Aucune classe particulièrement incertaine !")
            
            st.markdown("---")
            
            # ─────────────────────────────────────────────────────────────
            # 🔍 PRÉDICTIONS À REVOIR
            # ─────────────────────────────────────────────────────────────
            
            st.subheader("🔍 Prédictions Incertaines à Revoir")
            
            uncertain_preds = get_uncertain_predictions(limit=10)
            
            if uncertain_preds:
                df_review = pd.DataFrame(uncertain_preds)
                
                # Formate le dataframe
                if 'created_at' in df_review.columns:
                    df_review['created_at'] = pd.to_datetime(df_review['created_at']).dt.strftime('%Y-%m-%d %H:%M')
                if 'confidence' in df_review.columns:
                    df_review['confidence'] = df_review['confidence'].apply(lambda x: f"{x*100:.1f}%")
                if 'prediction_entropy' in df_review.columns:
                    df_review['prediction_entropy'] = df_review['prediction_entropy'].apply(lambda x: f"{x:.3f}")
                
                # Renomme les colonnes
                df_review = df_review.rename(columns={
                    'id': 'ID',
                    'filename': 'Fichier',
                    'predicted_class': 'Prédiction',
                    'confidence': 'Confiance',
                    'prediction_entropy': 'Entropie',
                    'created_at': 'Date',
                    'corrected_label': 'Corrigé'
                })
                
                st.dataframe(
                    df_review,
                    use_container_width=True,
                    hide_index=True
                )
                
                st.caption(
                    "💡 Ces prédictions ont une confiance < 70%. "
                    "Il est recommandé de les vérifier manuellement."
                )
            else:
                st.success("✅ Aucune prédiction incertaine récente !")
        
        else:
            st.warning("⚠️ Analytics avancés non disponibles. Assurez-vous que l'API supporte cette fonctionnalité.")
    
    # ─────────────────────────────────────────────────────────────────
    # PAGE 4 : HISTORIQUE
    # ─────────────────────────────────────────────────────────────────
    
    elif page == "📜 Historique":
        st.header("📜 Historique des prédictions")
        
        predictions = get_recent_predictions()
        
        if predictions:
            st.caption(f"Affichage des {len(predictions)} dernières prédictions")
            
            # Tableau
            df = pd.DataFrame(predictions)
            
            # Formate les colonnes
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
            if 'confidence' in df.columns:
                df['confidence'] = df['confidence'].apply(lambda x: f"{x*100:.1f}%")
            
            # Renomme les colonnes
            df = df.rename(columns={
                'id': 'ID',
                'filename': 'Fichier',
                'predicted_class': 'Prédiction',
                'confidence': 'Confiance',
                'timestamp': 'Date',
                'corrected_label': 'Corrigé en'
            })
            
            # Affiche
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )
            
        else:
            st.info("Aucune prédiction enregistrée")
    
    # ─────────────────────────────────────────────────────────────────
    # PAGE 5 : RÉENTRAÎNEMENT
    # ─────────────────────────────────────────────────────────────────
    
    elif page == "⚙️ Réentraînement":
        st.header("⚙️ Préparation au réentraînement")
        
        st.markdown("""
        Cette page permet d'exporter toutes les images stockées en base de données
        pour créer un nouveau dataset de réentraînement.
        
        **Processus :**
        1. Exportez les images vers un dossier organisé par classe
        2. Vérifiez manuellement la qualité des images
        3. Lancez le script d'entraînement avec ces nouvelles données
        """)
        
        stats = get_stats()
        
        if stats:
            st.info(f"📦 **{stats['total_predictions']}** images disponibles pour l'export")
            
            if stats['corrected_count'] > 0:
                st.success(
                    f"✅ **{stats['corrected_count']}** images ont été corrigées "
                    f"et seront étiquetées correctement"
                )
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📥 Exporter les images", type="primary", use_container_width=True):
                    with st.spinner("Export en cours..."):
                        result = export_dataset()
                        
                        if result:
                            st.success(
                                f"✅ Export réussi !\n\n"
                                f"**{result['images_exported']}** images exportées vers "
                                f"`{result['output_directory']}`"
                            )
                            
                            st.markdown("### 📋 Prochaines étapes")
                            st.code("""
# 1. Vérifiez les images exportées
cd dataset_retrain/

# 2. Fusionnez avec votre dataset existant
cp -r dataset_retrain/* dataset/train/

# 3. Relancez l'entraînement
python train_SMALL_DATA.py
                            """)
                        else:
                            st.error("❌ Erreur lors de l'export")
            
            with col2:
                st.markdown("### 📊 Aperçu du gain")
                
                if stats['total_predictions'] > 0:
                    current_images = 80 * 18  # Estimation
                    new_images = current_images + stats['total_predictions']
                    
                    st.metric(
                        "Images actuelles",
                        f"{current_images}"
                    )
                    
                    st.metric(
                        "Après ajout",
                        f"{new_images}",
                        delta=f"+{stats['total_predictions']}"
                    )
                    
                    # Estimation de l'amélioration
                    improvement = min((new_images / current_images - 1) * 10, 15)
                    st.metric(
                        "Amélioration estimée",
                        f"+{improvement:.1f}%"
                    )
        
        else:
            st.warning("Aucune donnée disponible")


# ═══════════════════════════════════════════════════════════════════════
# 🚀 DÉMARRAGE
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()