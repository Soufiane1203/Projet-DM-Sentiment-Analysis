"""
Fonctions utilitaires pour le projet d'analyse de sentiment
Projet Data Mining - Sentiment140 Analysis
"""

import re
import pickle
import os
import numpy as np
import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Téléchargement des ressources NLTK nécessaires
def download_nltk_resources():
    """Télécharge toutes les ressources NLTK nécessaires pour le projet"""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        print("✓ Ressources NLTK téléchargées avec succès")
    except Exception as e:
        print(f"Erreur lors du téléchargement des ressources NLTK: {e}")


def clean_text(text):
    """
    Nettoie le texte d'un tweet en appliquant plusieurs transformations
    
    Args:
        text (str): Texte brut du tweet
        
    Returns:
        str: Texte nettoyé et prétraité
    """
    if not isinstance(text, str):
        return ""
    
    # Convertir en minuscules
    text = text.lower()
    
    # Supprimer les URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Supprimer les mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Supprimer les hashtags (garder le texte, enlever #)
    text = re.sub(r'#', '', text)
    
    # Supprimer les caractères spéciaux et nombres
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Supprimer les espaces multiples
    text = re.sub(r'\s+', ' ', text)
    
    # Supprimer les espaces en début et fin
    text = text.strip()
    
    return text


def tokenize_text(text):
    """
    Tokenise le texte en mots
    
    Args:
        text (str): Texte à tokeniser
        
    Returns:
        list: Liste de tokens
    """
    try:
        tokens = word_tokenize(text)
        return tokens
    except:
        return text.split()


def remove_stopwords(tokens, language='english'):
    """
    Supprime les stopwords de la liste de tokens
    
    Args:
        tokens (list): Liste de tokens
        language (str): Langue pour les stopwords
        
    Returns:
        list: Liste de tokens sans stopwords
    """
    stop_words = set(stopwords.words(language))
    filtered_tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
    return filtered_tokens


def lemmatize_tokens(tokens):
    """
    Applique la lemmatisation aux tokens
    
    Args:
        tokens (list): Liste de tokens
        
    Returns:
        list: Liste de tokens lemmatisés
    """
    lemmatizer = WordNetLemmatizer()
    lemmatized = [lemmatizer.lemmatize(token) for token in tokens]
    return lemmatized


def preprocess_tweet(text):
    """
    Pipeline complet de prétraitement d'un tweet
    
    Args:
        text (str): Texte brut du tweet
        
    Returns:
        str: Texte prétraité prêt pour la vectorisation
    """
    # 1. Nettoyage
    text = clean_text(text)
    
    # 2. Tokenisation
    tokens = tokenize_text(text)
    
    # 3. Suppression des stopwords
    tokens = remove_stopwords(tokens)
    
    # 4. Lemmatisation
    tokens = lemmatize_tokens(tokens)
    
    # 5. Rejoindre les tokens
    processed_text = ' '.join(tokens)
    
    return processed_text


def save_model(model, filepath):
    """
    Sauvegarde un modèle entraîné
    
    Args:
        model: Modèle à sauvegarder
        filepath (str): Chemin du fichier de sauvegarde
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"✓ Modèle sauvegardé: {filepath}")
    except Exception as e:
        print(f"✗ Erreur lors de la sauvegarde du modèle: {e}")


def load_model(filepath):
    """
    Charge un modèle sauvegardé
    
    Args:
        filepath (str): Chemin du fichier du modèle
        
    Returns:
        model: Modèle chargé
    """
    try:
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Modèle chargé: {filepath}")
        return model
    except Exception as e:
        print(f"✗ Erreur lors du chargement du modèle: {e}")
        return None


def load_dataset(filepath, sample_size=None):
    """
    Charge le dataset Sentiment140 de façon équilibrée
    
    Args:
        filepath (str): Chemin vers le fichier CSV
        sample_size (int): Nombre d'échantillons à charger (None = tous)
        
    Returns:
        pd.DataFrame: DataFrame avec les colonnes ['target', 'text']
    """
    try:
        # Les colonnes du dataset Sentiment140
        columns = ['target', 'ids', 'date', 'flag', 'user', 'text']
        
        # Charger le dataset
        if sample_size:
            # Charger un échantillon équilibré (moitié négatifs, moitié positifs)
            # Le dataset est organisé: 800k négatifs puis 800k positifs
            half_sample = sample_size // 2
            
            # Charger les tweets négatifs (début du fichier)
            df_neg = pd.read_csv(filepath, encoding='latin-1', names=columns, nrows=half_sample)
            
            # Charger les tweets positifs (fin du fichier)
            # Calculer le nombre de lignes à sauter
            total_rows = 1600000
            skip_rows = total_rows - half_sample
            df_pos = pd.read_csv(filepath, encoding='latin-1', names=columns, skiprows=range(1, skip_rows))
            
            # Combiner les deux DataFrames
            df = pd.concat([df_neg, df_pos], ignore_index=True)
        else:
            df = pd.read_csv(filepath, encoding='latin-1', names=columns)
        
        # Ne garder que les colonnes importantes
        df = df[['target', 'text']]
        
        # Convertir les labels (0 = négatif, 4 = positif) en (0, 1)
        df['target'] = df['target'].map({0: 0, 4: 1})
        
        # Mélanger le dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"✓ Dataset chargé: {len(df)} tweets")
        print(f"  - Sentiments négatifs: {(df['target'] == 0).sum()}")
        print(f"  - Sentiments positifs: {(df['target'] == 1).sum()}")
        
        return df
    
    except Exception as e:
        print(f"✗ Erreur lors du chargement du dataset: {e}")
        return None


def get_sentiment_label(prediction):
    """
    Convertit une prédiction numérique en label texte
    
    Args:
        prediction (int): 0 ou 1
        
    Returns:
        str: "Négatif" ou "Positif"
    """
    return "Positif" if prediction == 1 else "Négatif"


def format_tweet_for_display(text, max_length=100):
    """
    Formate un tweet pour l'affichage
    
    Args:
        text (str): Texte du tweet
        max_length (int): Longueur maximale
        
    Returns:
        str: Texte formaté
    """
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text
