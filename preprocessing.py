"""
Module de prétraitement des données pour l'analyse de sentiment
Projet Data Mining - Sentiment140 Analysis
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import sys
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import des fonctions utilitaires
from utils import (
    download_nltk_resources, 
    load_dataset, 
    preprocess_tweet,
    save_model
)


class DataPreprocessor:
    """
    Classe pour gérer le prétraitement complet du dataset Sentiment140
    """
    
    def __init__(self, data_path, sample_size=None):
        """
        Initialise le preprocesseur
        
        Args:
            data_path (str): Chemin vers le fichier de données
            sample_size (int): Nombre d'échantillons à utiliser (None = tous)
        """
        self.data_path = data_path
        self.sample_size = sample_size
        self.df = None
        self.df_processed = None
        self.vectorizer = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        print("="*60)
        print("PRÉTRAITEMENT DES DONNÉES - SENTIMENT140")
        print("="*60)
        
        # Télécharger les ressources NLTK
        download_nltk_resources()
    
    
    def load_data(self):
        """Charge les données brutes"""
        print("\n[1/5] Chargement des données...")
        self.df = load_dataset(self.data_path, self.sample_size)
        
        if self.df is None:
            raise Exception("Échec du chargement des données")
        
        # Afficher quelques statistiques
        print(f"\nStatistiques du dataset:")
        print(f"  - Nombre total de tweets: {len(self.df)}")
        print(f"  - Tweets négatifs (0): {(self.df['target'] == 0).sum()}")
        print(f"  - Tweets positifs (1): {(self.df['target'] == 1).sum()}")
        print(f"  - Équilibre: {(self.df['target'] == 1).sum() / len(self.df) * 100:.1f}% positifs")
        
        return self.df
    
    
    def clean_data(self):
        """Applique le prétraitement sur tous les tweets"""
        print("\n[2/5] Nettoyage et prétraitement des tweets...")
        print("  (suppression URLs, mentions, hashtags, stopwords, lemmatisation)")
        
        # Appliquer le prétraitement avec barre de progression
        tqdm.pandas(desc="  Progression")
        self.df['text_processed'] = self.df['text'].progress_apply(preprocess_tweet)
        
        # Supprimer les tweets vides après prétraitement
        initial_count = len(self.df)
        self.df = self.df[self.df['text_processed'].str.len() > 0].reset_index(drop=True)
        removed_count = initial_count - len(self.df)
        
        if removed_count > 0:
            print(f"  ⚠️  {removed_count} tweets vides supprimés après prétraitement")
        
        print(f"  ✓ {len(self.df)} tweets prétraités avec succès")
        
        # Afficher quelques exemples
        print("\n  Exemples de prétraitement:")
        for i in range(min(3, len(self.df))):
            print(f"\n  Original: {self.df['text'].iloc[i][:80]}...")
            print(f"  Traité:   {self.df['text_processed'].iloc[i][:80]}...")
        
        return self.df
    
    
    def split_data(self, test_size=0.2, random_state=42):
        """
        Sépare les données en ensembles d'entraînement et de test
        
        Args:
            test_size (float): Proportion des données de test
            random_state (int): Seed pour la reproductibilité
        """
        print(f"\n[3/5] Séparation des données (train: {int((1-test_size)*100)}%, test: {int(test_size*100)}%)...")
        
        X = self.df['text_processed']
        y = self.df['target']
        
        X_train_text, X_test_text, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"  ✓ Ensemble d'entraînement: {len(X_train_text)} tweets")
        print(f"  ✓ Ensemble de test: {len(X_test_text)} tweets")
        
        return X_train_text, X_test_text, self.y_train, self.y_test
    
    
    def vectorize_data(self, X_train_text, X_test_text, max_features=5000):
        """
        Vectorise les textes avec TF-IDF
        
        Args:
            X_train_text: Textes d'entraînement
            X_test_text: Textes de test
            max_features (int): Nombre maximum de features TF-IDF
        """
        print(f"\n[4/5] Vectorisation TF-IDF (max_features={max_features})...")
        
        # Créer et entraîner le vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),  # Unigrammes et bigrammes
            min_df=2,  # Ignorer les termes qui apparaissent dans moins de 2 documents
            max_df=0.95  # Ignorer les termes qui apparaissent dans plus de 95% des documents
        )
        
        self.X_train = self.vectorizer.fit_transform(X_train_text)
        self.X_test = self.vectorizer.transform(X_test_text)
        
        print(f"  ✓ Dimensions de X_train: {self.X_train.shape}")
        print(f"  ✓ Dimensions de X_test: {self.X_test.shape}")
        print(f"  ✓ Vocabulaire: {len(self.vectorizer.vocabulary_)} mots uniques")
        
        # Afficher les mots les plus importants
        feature_names = self.vectorizer.get_feature_names_out()
        print(f"\n  Exemples de features (mots/bigrammes):")
        print(f"  {', '.join(feature_names[:20])}...")
        
        return self.X_train, self.X_test
    
    
    def save_preprocessed_data(self, output_dir='models'):
        """
        Sauvegarde les données prétraitées et le vectorizer
        
        Args:
            output_dir (str): Répertoire de sauvegarde
        """
        print(f"\n[5/5] Sauvegarde des données prétraitées...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Sauvegarder le vectorizer
        save_model(self.vectorizer, os.path.join(output_dir, 'tfidf_vectorizer.pkl'))
        
        # Sauvegarder les données sous format numpy
        np.save(os.path.join(output_dir, 'X_train.npy'), self.X_train.toarray())
        np.save(os.path.join(output_dir, 'X_test.npy'), self.X_test.toarray())
        np.save(os.path.join(output_dir, 'y_train.npy'), self.y_train.values)
        np.save(os.path.join(output_dir, 'y_test.npy'), self.y_test.values)
        
        # Sauvegarder aussi le DataFrame prétraité
        self.df.to_csv(os.path.join(output_dir, 'processed_data.csv'), index=False)
        
        print(f"  ✓ Données sauvegardées dans '{output_dir}/'")
        print(f"  ✓ Fichiers créés:")
        print(f"    - tfidf_vectorizer.pkl")
        print(f"    - X_train.npy, X_test.npy")
        print(f"    - y_train.npy, y_test.npy")
        print(f"    - processed_data.csv")
    
    
    def run_pipeline(self, test_size=0.2, max_features=5000, output_dir='models'):
        """
        Exécute le pipeline complet de prétraitement
        
        Args:
            test_size (float): Proportion des données de test
            max_features (int): Nombre maximum de features TF-IDF
            output_dir (str): Répertoire de sauvegarde
        """
        try:
            # 1. Charger les données
            self.load_data()
            
            # 2. Nettoyer les données
            self.clean_data()
            
            # 3. Séparer les données
            X_train_text, X_test_text, _, _ = self.split_data(test_size=test_size)
            
            # 4. Vectoriser
            self.vectorize_data(X_train_text, X_test_text, max_features=max_features)
            
            # 5. Sauvegarder
            self.save_preprocessed_data(output_dir=output_dir)
            
            print("\n" + "="*60)
            print("✓ PRÉTRAITEMENT TERMINÉ AVEC SUCCÈS")
            print("="*60)
            
            return True
            
        except Exception as e:
            print(f"\n✗ Erreur pendant le prétraitement: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """
    Point d'entrée principal pour exécuter le prétraitement
    """
    # Configuration
    DATA_PATH = 'data/training.1600000.processed.noemoticon.csv'
    SAMPLE_SIZE = 100000  # Utiliser 100k tweets équilibrés (50k négatifs + 50k positifs)
    TEST_SIZE = 0.2
    MAX_FEATURES = 5000
    OUTPUT_DIR = 'models'
    
    print("\nConfiguration du prétraitement:")
    print(f"  - Fichier de données: {DATA_PATH}")
    print(f"  - Échantillon: {SAMPLE_SIZE if SAMPLE_SIZE else 'Tous les tweets'}")
    print(f"  - Test size: {TEST_SIZE}")
    print(f"  - Max features TF-IDF: {MAX_FEATURES}")
    print(f"  - Répertoire de sortie: {OUTPUT_DIR}")
    
    # Créer et exécuter le preprocesseur
    preprocessor = DataPreprocessor(DATA_PATH, sample_size=SAMPLE_SIZE)
    success = preprocessor.run_pipeline(
        test_size=TEST_SIZE,
        max_features=MAX_FEATURES,
        output_dir=OUTPUT_DIR
    )
    
    if success:
        print("\n🎉 Vous pouvez maintenant lancer l'entraînement avec: python train_model.py")
    else:
        print("\n❌ Le prétraitement a échoué. Vérifiez les erreurs ci-dessus.")
        sys.exit(1)


if __name__ == "__main__":
    main()
