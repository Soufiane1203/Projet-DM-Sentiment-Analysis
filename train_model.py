"""
Module d'entraînement des modèles de classification de sentiment
Projet Data Mining - Sentiment140 Analysis
"""

import numpy as np
import pandas as pd
import os
import time
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, f1_score
import warnings
warnings.filterwarnings('ignore')

from utils import save_model, load_model


class SentimentModelTrainer:
    """
    Classe pour entraîner et comparer plusieurs modèles de classification
    """
    
    def __init__(self, models_dir='models'):
        """
        Initialise le trainer
        
        Args:
            models_dir (str): Répertoire contenant les données prétraitées
        """
        self.models_dir = models_dir
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        
        print("="*60)
        print("ENTRAÎNEMENT DES MODÈLES - SENTIMENT140")
        print("="*60)
    
    
    def load_preprocessed_data(self):
        """Charge les données prétraitées"""
        print("\n[1/4] Chargement des données prétraitées...")
        
        try:
            self.X_train = np.load(os.path.join(self.models_dir, 'X_train.npy'))
            self.X_test = np.load(os.path.join(self.models_dir, 'X_test.npy'))
            self.y_train = np.load(os.path.join(self.models_dir, 'y_train.npy'))
            self.y_test = np.load(os.path.join(self.models_dir, 'y_test.npy'))
            
            print(f"  ✓ X_train: {self.X_train.shape}")
            print(f"  ✓ X_test: {self.X_test.shape}")
            print(f"  ✓ y_train: {self.y_train.shape}")
            print(f"  ✓ y_test: {self.y_test.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ✗ Erreur: {e}")
            print("\n  ⚠️  Exécutez d'abord: python preprocessing.py")
            return False
    
    
    def initialize_models(self):
        """Initialise les modèles à entraîner"""
        print("\n[2/4] Initialisation des modèles...")
        
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                C=1.0,
                solver='liblinear',
                random_state=42
            ),
            'Naive Bayes': MultinomialNB(
                alpha=1.0
            ),
            'Linear SVM': LinearSVC(
                max_iter=1000,
                C=1.0,
                random_state=42
            )
        }
        
        print(f"  ✓ {len(self.models)} modèles initialisés:")
        for model_name in self.models.keys():
            print(f"    - {model_name}")
    
    
    def train_models(self):
        """Entraîne tous les modèles"""
        print("\n[3/4] Entraînement des modèles...")
        print("  (Cela peut prendre quelques minutes)\n")
        
        for model_name, model in self.models.items():
            print(f"  ⏳ Entraînement: {model_name}...")
            start_time = time.time()
            
            try:
                # Entraîner le modèle
                model.fit(self.X_train, self.y_train)
                
                # Prédictions sur train et test
                y_train_pred = model.predict(self.X_train)
                y_test_pred = model.predict(self.X_test)
                
                # Calculer les métriques
                train_accuracy = accuracy_score(self.y_train, y_train_pred)
                test_accuracy = accuracy_score(self.y_test, y_test_pred)
                test_f1 = f1_score(self.y_test, y_test_pred, average='weighted')
                
                training_time = time.time() - start_time
                
                # Sauvegarder les résultats
                self.results[model_name] = {
                    'model': model,
                    'train_accuracy': train_accuracy,
                    'test_accuracy': test_accuracy,
                    'test_f1_score': test_f1,
                    'training_time': training_time,
                    'y_test_pred': y_test_pred
                }
                
                print(f"    ✓ {model_name} entraîné en {training_time:.2f}s")
                print(f"      - Accuracy (train): {train_accuracy:.4f}")
                print(f"      - Accuracy (test):  {test_accuracy:.4f}")
                print(f"      - F1-Score (test):  {test_f1:.4f}\n")
                
            except Exception as e:
                print(f"    ✗ Erreur avec {model_name}: {e}\n")
    
    
    def save_best_model(self):
        """Sauvegarde le meilleur modèle et tous les modèles"""
        print("[4/4] Sauvegarde des modèles...")
        
        if not self.results:
            print("  ✗ Aucun modèle à sauvegarder")
            return
        
        # Trouver le meilleur modèle basé sur F1-score
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['test_f1_score'])
        best_model = self.results[best_model_name]['model']
        best_f1 = self.results[best_model_name]['test_f1_score']
        
        # Sauvegarder tous les modèles
        for model_name, result in self.results.items():
            # Nom de fichier sans espaces
            filename = model_name.lower().replace(' ', '_') + '.pkl'
            filepath = os.path.join(self.models_dir, filename)
            save_model(result['model'], filepath)
        
        # Sauvegarder le meilleur modèle séparément
        best_model_path = os.path.join(self.models_dir, 'best_model.pkl')
        save_model(best_model, best_model_path)
        
        print(f"\n  🏆 Meilleur modèle: {best_model_name}")
        print(f"     F1-Score: {best_f1:.4f}")
        print(f"     Sauvegardé comme: best_model.pkl")
    
    
    def display_summary(self):
        """Affiche un résumé des performances"""
        print("\n" + "="*60)
        print("RÉSUMÉ DES PERFORMANCES")
        print("="*60)
        
        # Créer un DataFrame pour l'affichage
        summary_data = []
        for model_name, result in self.results.items():
            summary_data.append({
                'Modèle': model_name,
                'Accuracy (Train)': f"{result['train_accuracy']:.4f}",
                'Accuracy (Test)': f"{result['test_accuracy']:.4f}",
                'F1-Score (Test)': f"{result['test_f1_score']:.4f}",
                'Temps (s)': f"{result['training_time']:.2f}"
            })
        
        df_summary = pd.DataFrame(summary_data)
        print("\n", df_summary.to_string(index=False))
        
        # Identifier le meilleur modèle
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['test_f1_score'])
        
        print("\n" + "="*60)
        print(f"🥇 Meilleur modèle: {best_model_name}")
        print("="*60)
    
    
    def run_training_pipeline(self):
        """Exécute le pipeline complet d'entraînement"""
        try:
            # 1. Charger les données
            if not self.load_preprocessed_data():
                return False
            
            # 2. Initialiser les modèles
            self.initialize_models()
            
            # 3. Entraîner les modèles
            self.train_models()
            
            # 4. Sauvegarder le meilleur modèle
            self.save_best_model()
            
            # 5. Afficher le résumé
            self.display_summary()
            
            print("\n✓ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
            print("="*60)
            
            return True
            
        except Exception as e:
            print(f"\n✗ Erreur pendant l'entraînement: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """
    Point d'entrée principal pour l'entraînement
    """
    MODELS_DIR = 'models'
    
    # Vérifier que le dossier models existe
    if not os.path.exists(MODELS_DIR):
        print(f"✗ Le dossier '{MODELS_DIR}' n'existe pas.")
        print("  Exécutez d'abord: python preprocessing.py")
        return
    
    # Créer et exécuter le trainer
    trainer = SentimentModelTrainer(models_dir=MODELS_DIR)
    success = trainer.run_training_pipeline()
    
    if success:
        print("\n🎉 Vous pouvez maintenant:")
        print("  1. Évaluer les modèles: python evaluate.py")
        print("  2. Lancer l'application: streamlit run app.py")
    else:
        print("\n❌ L'entraînement a échoué. Vérifiez les erreurs ci-dessus.")


if __name__ == "__main__":
    main()
