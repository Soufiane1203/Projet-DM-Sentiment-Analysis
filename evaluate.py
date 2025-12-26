"""
Module d'évaluation et de visualisation des modèles
Projet Data Mining - Sentiment140 Analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
from wordcloud import WordCloud
import os
import warnings
warnings.filterwarnings('ignore')

from utils import load_model

# Configuration du style des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ModelEvaluator:
    """
    Classe pour évaluer et visualiser les performances des modèles
    """
    
    def __init__(self, models_dir='models', output_dir='visualizations'):
        """
        Initialise l'évaluateur
        
        Args:
            models_dir (str): Répertoire contenant les modèles
            output_dir (str): Répertoire pour sauvegarder les visualisations
        """
        self.models_dir = models_dir
        self.output_dir = output_dir
        self.X_test = None
        self.y_test = None
        self.df = None
        
        # Créer le dossier de visualisations
        os.makedirs(output_dir, exist_ok=True)
        
        print("="*60)
        print("ÉVALUATION ET VISUALISATION DES MODÈLES")
        print("="*60)
    
    
    def load_data(self):
        """Charge les données de test et le dataset prétraité"""
        print("\n[1/6] Chargement des données...")
        
        try:
            self.X_test = np.load(os.path.join(self.models_dir, 'X_test.npy'))
            self.y_test = np.load(os.path.join(self.models_dir, 'y_test.npy'))
            self.df = pd.read_csv(os.path.join(self.models_dir, 'processed_data.csv'))
            
            print(f"  ✓ X_test: {self.X_test.shape}")
            print(f"  ✓ y_test: {self.y_test.shape}")
            print(f"  ✓ Dataset prétraité: {len(self.df)} tweets")
            
            return True
            
        except Exception as e:
            print(f"  ✗ Erreur: {e}")
            return False
    
    
    def evaluate_model(self, model_name, model_filename):
        """
        Évalue un modèle spécifique
        
        Args:
            model_name (str): Nom du modèle pour l'affichage
            model_filename (str): Nom du fichier du modèle
        """
        print(f"\n[2/6] Évaluation du modèle: {model_name}")
        
        # Charger le modèle
        model_path = os.path.join(self.models_dir, model_filename)
        model = load_model(model_path)
        
        if model is None:
            print(f"  ✗ Impossible de charger le modèle")
            return None
        
        # Prédictions
        y_pred = model.predict(self.X_test)
        
        # Métriques
        accuracy = accuracy_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred, average='weighted')
        precision = precision_score(self.y_test, y_pred, average='weighted')
        recall = recall_score(self.y_test, y_pred, average='weighted')
        
        print(f"\n  📊 Métriques de performance:")
        print(f"    - Accuracy:  {accuracy:.4f}")
        print(f"    - Precision: {precision:.4f}")
        print(f"    - Recall:    {recall:.4f}")
        print(f"    - F1-Score:  {f1:.4f}")
        
        # Rapport de classification
        print(f"\n  📋 Rapport de classification détaillé:")
        print("\n" + classification_report(
            self.y_test, 
            y_pred, 
            target_names=['Négatif', 'Positif'],
            digits=4
        ))
        
        return {
            'model': model,
            'y_pred': y_pred,
            'accuracy': accuracy,
            'f1_score': f1,
            'precision': precision,
            'recall': recall
        }
    
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """
        Crée et sauvegarde la matrice de confusion
        
        Args:
            y_true: Vraies étiquettes
            y_pred: Prédictions
            model_name (str): Nom du modèle
        """
        print(f"\n[3/6] Génération de la matrice de confusion...")
        
        # Calculer la matrice de confusion
        cm = confusion_matrix(y_true, y_pred)
        
        # Créer la visualisation
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Négatif', 'Positif'],
                   yticklabels=['Négatif', 'Positif'],
                   cbar_kws={'label': 'Nombre de tweets'})
        
        plt.title(f'Matrice de Confusion - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Vraie étiquette', fontsize=12)
        plt.xlabel('Prédiction', fontsize=12)
        plt.tight_layout()
        
        # Sauvegarder
        output_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Matrice de confusion sauvegardée: {output_path}")
        plt.close()
    
    
    def plot_sentiment_distribution(self):
        """Visualise la distribution des sentiments dans le dataset"""
        print(f"\n[4/6] Génération du graphique de distribution...")
        
        # Compter les sentiments
        sentiment_counts = self.df['target'].value_counts().sort_index()
        labels = ['Négatif', 'Positif']
        colors = ['#ff6b6b', '#51cf66']
        
        # Créer le graphique
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Graphique en barres
        ax1.bar(labels, sentiment_counts.values, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_title('Distribution des Sentiments', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Nombre de tweets', fontsize=12)
        ax1.set_xlabel('Sentiment', fontsize=12)
        
        # Ajouter les valeurs sur les barres
        for i, v in enumerate(sentiment_counts.values):
            ax1.text(i, v + max(sentiment_counts.values) * 0.02, 
                    f'{v:,}', ha='center', fontweight='bold')
        
        # Graphique en camembert
        ax2.pie(sentiment_counts.values, labels=labels, colors=colors, 
               autopct='%1.1f%%', startangle=90, explode=(0.05, 0.05))
        ax2.set_title('Répartition des Sentiments', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # Sauvegarder
        output_path = os.path.join(self.output_dir, 'sentiment_distribution.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Distribution sauvegardée: {output_path}")
        plt.close()
    
    
    def generate_wordclouds(self):
        """Génère des wordclouds pour les tweets positifs et négatifs"""
        print(f"\n[5/6] Génération des WordClouds...")
        
        # Séparer les tweets par sentiment
        negative_tweets = ' '.join(self.df[self.df['target'] == 0]['text_processed'].values)
        positive_tweets = ' '.join(self.df[self.df['target'] == 1]['text_processed'].values)
        
        # Créer la figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # WordCloud pour les tweets négatifs
        wc_negative = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            colormap='Reds',
            max_words=100
        ).generate(negative_tweets)
        
        ax1.imshow(wc_negative, interpolation='bilinear')
        ax1.set_title('Mots Fréquents - Tweets Négatifs', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # WordCloud pour les tweets positifs
        wc_positive = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            colormap='Greens',
            max_words=100
        ).generate(positive_tweets)
        
        ax2.imshow(wc_positive, interpolation='bilinear')
        ax2.set_title('Mots Fréquents - Tweets Positifs', fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        plt.tight_layout()
        
        # Sauvegarder
        output_path = os.path.join(self.output_dir, 'wordclouds.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ WordClouds sauvegardés: {output_path}")
        plt.close()
    
    
    def plot_metrics_comparison(self):
        """Compare les métriques de tous les modèles entraînés"""
        print(f"\n[6/6] Génération du graphique de comparaison...")
        
        # Charger tous les modèles
        model_files = {
            'Logistic Regression': 'logistic_regression.pkl',
            'Naive Bayes': 'naive_bayes.pkl',
            'Linear SVM': 'linear_svm.pkl'
        }
        
        results = []
        for model_name, filename in model_files.items():
            model_path = os.path.join(self.models_dir, filename)
            if os.path.exists(model_path):
                model = load_model(model_path)
                if model is not None:
                    y_pred = model.predict(self.X_test)
                    results.append({
                        'Modèle': model_name,
                        'Accuracy': accuracy_score(self.y_test, y_pred),
                        'Precision': precision_score(self.y_test, y_pred, average='weighted'),
                        'Recall': recall_score(self.y_test, y_pred, average='weighted'),
                        'F1-Score': f1_score(self.y_test, y_pred, average='weighted')
                    })
        
        if not results:
            print("  ⚠️  Aucun modèle trouvé pour la comparaison")
            return
        
        df_results = pd.DataFrame(results)
        
        # Créer le graphique
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(df_results))
        width = 0.2
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
        
        for i, metric in enumerate(metrics):
            offset = width * (i - 1.5)
            ax.bar(x + offset, df_results[metric], width, 
                  label=metric, color=colors[i], alpha=0.8)
        
        ax.set_xlabel('Modèles', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Comparaison des Performances des Modèles', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_results['Modèle'], rotation=15, ha='right')
        ax.legend(loc='lower right')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0.5, 1.0])
        
        plt.tight_layout()
        
        # Sauvegarder
        output_path = os.path.join(self.output_dir, 'metrics_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Comparaison sauvegardée: {output_path}")
        plt.close()
    
    
    def run_evaluation_pipeline(self):
        """Exécute le pipeline complet d'évaluation"""
        try:
            # 1. Charger les données
            if not self.load_data():
                return False
            
            # 2. Évaluer le meilleur modèle
            best_model_result = self.evaluate_model(
                'Meilleur Modèle', 
                'best_model.pkl'
            )
            
            if best_model_result is None:
                return False
            
            # 3. Matrice de confusion
            self.plot_confusion_matrix(
                self.y_test, 
                best_model_result['y_pred'],
                'Meilleur Modèle'
            )
            
            # 4. Distribution des sentiments
            self.plot_sentiment_distribution()
            
            # 5. WordClouds
            self.generate_wordclouds()
            
            # 6. Comparaison des modèles
            self.plot_metrics_comparison()
            
            print("\n" + "="*60)
            print("✓ ÉVALUATION TERMINÉE AVEC SUCCÈS")
            print("="*60)
            print(f"\n📁 Visualisations sauvegardées dans: {self.output_dir}/")
            print("  - confusion_matrix.png")
            print("  - sentiment_distribution.png")
            print("  - wordclouds.png")
            print("  - metrics_comparison.png")
            
            return True
            
        except Exception as e:
            print(f"\n✗ Erreur pendant l'évaluation: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """
    Point d'entrée principal pour l'évaluation
    """
    MODELS_DIR = 'models'
    OUTPUT_DIR = 'visualizations'
    
    # Vérifier que les modèles existent
    if not os.path.exists(MODELS_DIR):
        print(f"✗ Le dossier '{MODELS_DIR}' n'existe pas.")
        print("  Exécutez d'abord: python train_model.py")
        return
    
    # Créer et exécuter l'évaluateur
    evaluator = ModelEvaluator(models_dir=MODELS_DIR, output_dir=OUTPUT_DIR)
    success = evaluator.run_evaluation_pipeline()
    
    if success:
        print("\n🎉 Vous pouvez maintenant lancer l'application: streamlit run app.py")
    else:
        print("\n❌ L'évaluation a échoué. Vérifiez les erreurs ci-dessus.")


if __name__ == "__main__":
    main()
