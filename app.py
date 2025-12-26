"""
Application Streamlit pour l'analyse de sentiment dans les tweets
Projet Data Mining - Sentiment140 Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
from PIL import Image

# Import des fonctions utilitaires
from utils import (
    preprocess_tweet,
    load_model,
    download_nltk_resources,
    get_sentiment_label
)


# Configuration de la page
st.set_page_config(
    page_title="Analyse de Sentiment - Tweets",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1DA1F2;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #0d8bd9;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Charge les modèles et le vectorizer"""
    download_nltk_resources()
    
    models_dir = 'models'
    
    # Charger le vectorizer
    vectorizer = load_model(os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
    
    # Charger le meilleur modèle
    best_model = load_model(os.path.join(models_dir, 'best_model.pkl'))
    
    # Charger tous les modèles pour comparaison
    all_models = {}
    model_files = {
        'Logistic Regression': 'logistic_regression.pkl',
        'Naive Bayes': 'naive_bayes.pkl',
        'Linear SVM': 'linear_svm.pkl'
    }
    
    for name, filename in model_files.items():
        model_path = os.path.join(models_dir, filename)
        if os.path.exists(model_path):
            all_models[name] = load_model(model_path)
    
    return vectorizer, best_model, all_models


def predict_sentiment(text, vectorizer, model):
    """
    Prédit le sentiment d'un tweet
    
    Args:
        text (str): Texte du tweet
        vectorizer: Vectorizer TF-IDF
        model: Modèle de classification
        
    Returns:
        tuple: (prédiction, probabilités)
    """
    # Prétraiter le texte
    processed_text = preprocess_tweet(text)
    
    # Vectoriser
    text_vectorized = vectorizer.transform([processed_text])
    
    # Prédire
    prediction = model.predict(text_vectorized)[0]
    
    # Obtenir les probabilités si disponibles
    try:
        probabilities = model.predict_proba(text_vectorized)[0]
    except:
        # Pour les modèles sans predict_proba (comme LinearSVC)
        probabilities = None
    
    return prediction, probabilities, processed_text


def display_prediction_card(prediction, probabilities):
    """Affiche le résultat de la prédiction dans une carte stylisée"""
    sentiment = get_sentiment_label(prediction)
    
    if prediction == 1:
        color = "#51cf66"
        emoji = "😊"
        message = "Ce tweet exprime un sentiment **POSITIF**"
    else:
        color = "#ff6b6b"
        emoji = "😞"
        message = "Ce tweet exprime un sentiment **NÉGATIF**"
    
    # Créer la carte
    st.markdown(f"""
        <div style='background-color: {color}; padding: 2rem; border-radius: 15px; text-align: center;'>
            <h1 style='color: white; margin: 0;'>{emoji} {sentiment}</h1>
            <p style='color: white; font-size: 1.2rem; margin-top: 1rem;'>{message}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Afficher les probabilités si disponibles
    if probabilities is not None:
        st.markdown("### 📊 Probabilités")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Négatif", 
                f"{probabilities[0]:.2%}",
                delta=None
            )
        
        with col2:
            st.metric(
                "Positif", 
                f"{probabilities[1]:.2%}",
                delta=None
            )
        
        # Graphique des probabilités
        fig = go.Figure(data=[
            go.Bar(
                x=['Négatif', 'Positif'],
                y=[probabilities[0], probabilities[1]],
                marker_color=['#ff6b6b', '#51cf66'],
                text=[f'{probabilities[0]:.2%}', f'{probabilities[1]:.2%}'],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Distribution des Probabilités",
            yaxis_title="Probabilité",
            yaxis_range=[0, 1],
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)


def compare_models(text, vectorizer, all_models):
    """Compare les prédictions de tous les modèles"""
    st.markdown("### 🔍 Comparaison des Modèles")
    
    # Prétraiter le texte
    processed_text = preprocess_tweet(text)
    text_vectorized = vectorizer.transform([processed_text])
    
    results = []
    
    for model_name, model in all_models.items():
        prediction = model.predict(text_vectorized)[0]
        sentiment = get_sentiment_label(prediction)
        
        try:
            probabilities = model.predict_proba(text_vectorized)[0]
            confidence = max(probabilities)
        except:
            confidence = None
        
        results.append({
            'Modèle': model_name,
            'Prédiction': sentiment,
            'Confiance': f"{confidence:.2%}" if confidence else "N/A"
        })
    
    df_results = pd.DataFrame(results)
    st.dataframe(df_results, use_container_width=True)


def show_visualizations():
    """Affiche les visualisations générées par evaluate.py"""
    st.markdown("## 📈 Visualisations des Performances")
    
    viz_dir = 'visualizations'
    
    if not os.path.exists(viz_dir):
        st.warning("⚠️ Les visualisations n'ont pas encore été générées. Exécutez: `python evaluate.py`")
        return
    
    # Liste des visualisations
    visualizations = {
        'Matrice de Confusion': 'confusion_matrix.png',
        'Distribution des Sentiments': 'sentiment_distribution.png',
        'WordClouds': 'wordclouds.png',
        'Comparaison des Modèles': 'metrics_comparison.png'
    }
    
    for title, filename in visualizations.items():
        filepath = os.path.join(viz_dir, filename)
        if os.path.exists(filepath):
            st.markdown(f"### {title}")
            image = Image.open(filepath)
            st.image(image, use_column_width=True)
        else:
            st.warning(f"⚠️ {filename} non trouvé")


def show_history():
    """Affiche l'historique des prédictions"""
    if 'history' not in st.session_state or len(st.session_state.history) == 0:
        st.info("📝 Aucune prédiction dans l'historique pour le moment.")
        return
    
    st.markdown("### 📜 Historique des Prédictions")
    
    df_history = pd.DataFrame(st.session_state.history)
    
    # Inverser pour afficher les plus récents en premier
    df_history = df_history.iloc[::-1].reset_index(drop=True)
    
    # Afficher sous forme de tableau
    st.dataframe(df_history, use_container_width=True)
    
    # Statistiques de l'historique
    st.markdown("#### 📊 Statistiques")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total de tweets analysés", len(df_history))
    
    with col2:
        positifs = (df_history['Sentiment'] == 'Positif').sum()
        st.metric("Tweets Positifs", positifs)
    
    with col3:
        negatifs = (df_history['Sentiment'] == 'Négatif').sum()
        st.metric("Tweets Négatifs", negatifs)
    
    # Bouton pour effacer l'historique
    if st.button("🗑️ Effacer l'historique"):
        st.session_state.history = []
        st.rerun()


def main():
    """Fonction principale de l'application"""
    
    # Titre principal
    st.title("🐦 Analyse de Sentiment dans les Tweets")
    st.markdown("### Projet Data Mining - Sentiment140")
    st.markdown("---")
    
    # Initialiser l'historique dans session_state
    if 'history' not in st.session_state:
        st.session_state.history = []
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/twitter--v1.png", width=80)
        st.markdown("## Navigation")
        
        page = st.radio(
            "Choisissez une page:",
            ["🏠 Prédiction", "📊 Visualisations", "📜 Historique", "ℹ️ À propos"]
        )
        
        st.markdown("---")
        st.markdown("### 🔧 Informations")
        st.info("""
        **Dataset:** Sentiment140
        
        **Modèles:**
        - Logistic Regression
        - Naive Bayes
        - Linear SVM
        
        **Features:** TF-IDF
        """)
    
    # Charger les modèles
    try:
        vectorizer, best_model, all_models = load_models()
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement des modèles: {e}")
        st.info("Assurez-vous d'avoir exécuté `python train_model.py` d'abord.")
        return
    
    # Page de prédiction
    if page == "🏠 Prédiction":
        st.markdown("## 🎯 Analyse de Tweet")
        
        # Zone de texte pour le tweet
        tweet_text = st.text_area(
            "✍️ Entrez un tweet à analyser:",
            placeholder="Exemple: I love this new feature! It's absolutely amazing!",
            height=120
        )
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            analyze_button = st.button("🔍 Analyser le Sentiment", type="primary")
        
        with col2:
            compare_button = st.button("📊 Comparer les Modèles")
        
        # Analyser le tweet
        if analyze_button and tweet_text.strip():
            with st.spinner("Analyse en cours..."):
                prediction, probabilities, processed_text = predict_sentiment(
                    tweet_text, vectorizer, best_model
                )
            
            # Afficher le résultat
            display_prediction_card(prediction, probabilities)
            
            # Afficher le texte prétraité
            with st.expander("🔎 Voir le texte prétraité"):
                st.text(f"Original: {tweet_text}")
                st.text(f"Traité: {processed_text}")
            
            # Ajouter à l'historique
            st.session_state.history.append({
                'Date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'Tweet': tweet_text[:50] + "..." if len(tweet_text) > 50 else tweet_text,
                'Sentiment': get_sentiment_label(prediction),
                'Confiance': f"{max(probabilities):.2%}" if probabilities is not None else "N/A"
            })
        
        elif analyze_button:
            st.warning("⚠️ Veuillez entrer un tweet à analyser.")
        
        # Comparer les modèles
        if compare_button and tweet_text.strip():
            compare_models(tweet_text, vectorizer, all_models)
        
        # Exemples de tweets
        st.markdown("---")
        st.markdown("### 💡 Exemples de Tweets")
        
        examples = [
            "I absolutely love this product! Best purchase ever! 😍",
            "This is the worst experience I've ever had. Terrible service.",
            "The weather is nice today.",
            "I'm so disappointed with the quality. Not worth the money.",
            "Amazing customer support! They helped me so quickly!"
        ]
        
        selected_example = st.selectbox("Choisir un exemple:", [""] + examples)
        
        if st.button("📋 Utiliser cet exemple") and selected_example:
            st.session_state.example_text = selected_example
            st.rerun()
        
        if 'example_text' in st.session_state:
            tweet_text = st.session_state.example_text
            del st.session_state.example_text
    
    # Page des visualisations
    elif page == "📊 Visualisations":
        show_visualizations()
    
    # Page de l'historique
    elif page == "📜 Historique":
        show_history()
    
    # Page À propos
    elif page == "ℹ️ À propos":
        st.markdown("## À propos du Projet")
        
        st.markdown("""
        ### 🎓 Projet Data Mining
        
        Ce projet implémente un système d'analyse de sentiment pour les tweets en utilisant
        le dataset **Sentiment140** de Kaggle.
        
        #### 📚 Méthodologie
        
        **1. Prétraitement des Données**
        - Suppression des URLs, mentions et hashtags
        - Nettoyage des caractères spéciaux
        - Tokenisation et lemmatisation
        - Suppression des stopwords
        - Vectorisation TF-IDF
        
        **2. Modélisation**
        - Logistic Regression
        - Naive Bayes (Multinomial)
        - Linear SVM
        
        **3. Évaluation**
        - Accuracy, Precision, Recall, F1-Score
        - Matrice de confusion
        - Visualisations (WordClouds, distributions)
        
        #### 🛠️ Technologies Utilisées
        - **Python 3.x**
        - **Scikit-learn** - Machine Learning
        - **NLTK** - Natural Language Processing
        - **Streamlit** - Interface Web
        - **Plotly** - Visualisations interactives
        - **Pandas & NumPy** - Manipulation de données
        
        #### 📖 Référence
        Bing Liu – *Sentiment Analysis and Opinion Mining*, 2012
        
        #### 👨‍💻 Structure du Projet
        ```
        Projet-Sentiment140/
        ├── data/                    # Dataset
        ├── models/                  # Modèles entraînés
        ├── visualizations/          # Graphiques
        ├── utils.py                 # Fonctions utilitaires
        ├── preprocessing.py         # Prétraitement
        ├── train_model.py          # Entraînement
        ├── evaluate.py             # Évaluation
        ├── app.py                  # Application Streamlit
        └── requirements.txt        # Dépendances
        ```
        
        #### 🚀 Comment Utiliser
        
        1. **Prétraiter les données:**
           ```bash
           python preprocessing.py
           ```
        
        2. **Entraîner les modèles:**
           ```bash
           python train_model.py
           ```
        
        3. **Évaluer les performances:**
           ```bash
           python evaluate.py
           ```
        
        4. **Lancer l'application:**
           ```bash
           streamlit run app.py
           ```
        """)
        
        st.markdown("---")
        st.success("✨ Développé dans le cadre du module Data Mining")


if __name__ == "__main__":
    main()
