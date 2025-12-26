# 🐦 Analyse de Sentiment dans les Tweets - Sentiment140

## 📋 Description du Projet

Ce projet implémente un système complet d'analyse de sentiment pour les tweets en utilisant le dataset **Sentiment140** de Kaggle. Il s'agit d'un projet professionnel de Data Mining qui utilise des techniques de Natural Language Processing (NLP) et de Machine Learning pour classifier automatiquement les tweets en sentiments positifs ou négatifs.

### 🎯 Objectifs

- Prétraiter et nettoyer un large dataset de tweets
- Entraîner et comparer plusieurs modèles de classification
- Évaluer les performances avec des métriques appropriées
- Créer une application interactive pour la démonstration

## 🗂️ Structure du Projet

```
Projet-Sentiment140/
│
├── data/                                          # Données brutes
│   └── training.1600000.processed.noemoticon.csv
│
├── models/                                        # Modèles et données prétraitées (générés)
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   ├── naive_bayes.pkl
│   ├── linear_svm.pkl
│   ├── best_model.pkl
│   ├── X_train.npy
│   ├── X_test.npy
│   ├── y_train.npy
│   ├── y_test.npy
│   └── processed_data.csv
│
├── visualizations/                                # Graphiques (générés)
│   ├── confusion_matrix.png
│   ├── sentiment_distribution.png
│   ├── wordclouds.png
│   └── metrics_comparison.png
│
├── utils.py                                       # Fonctions utilitaires
├── preprocessing.py                               # Module de prétraitement
├── train_model.py                                # Module d'entraînement
├── evaluate.py                                   # Module d'évaluation
├── app.py                                        # Application Streamlit
├── requirements.txt                              # Dépendances Python
└── README.md                                     # Ce fichier
```

## 🔧 Installation

### Prérequis

- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)

### Étapes d'Installation

1. **Cloner ou télécharger le projet**

2. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```

3. **Vérifier que le dataset est présent**
   - Le fichier `training.1600000.processed.noemoticon.csv` doit être dans le dossier `data/`
   - Téléchargeable depuis: https://www.kaggle.com/datasets/kazanova/sentiment140

## 🚀 Utilisation

### Pipeline Complet

Exécutez les scripts dans cet ordre:

#### 1️⃣ Prétraitement des Données

```bash
python preprocessing.py
```

**Ce script effectue:**
- Chargement du dataset Sentiment140
- Nettoyage des tweets (URLs, mentions, hashtags)
- Tokenisation et lemmatisation
- Suppression des stopwords
- Vectorisation TF-IDF
- Sauvegarde des données prétraitées

**Résultats:** Crée le dossier `models/` avec les données vectorisées

#### 2️⃣ Entraînement des Modèles

```bash
python train_model.py
```

**Ce script entraîne:**
- Logistic Regression
- Naive Bayes (Multinomial)
- Linear SVM

**Résultats:** Sauvegarde tous les modèles dans `models/`

#### 3️⃣ Évaluation et Visualisation

```bash
python evaluate.py
```

**Ce script génère:**
- Matrice de confusion
- Distribution des sentiments
- WordClouds (positif/négatif)
- Comparaison des performances

**Résultats:** Crée le dossier `visualizations/` avec tous les graphiques

#### 4️⃣ Lancer l'Application Streamlit

```bash
streamlit run app.py
```

**L'application permet de:**
- ✍️ Analyser le sentiment de n'importe quel tweet
- 📊 Visualiser les probabilités de prédiction
- 🔍 Comparer les prédictions de tous les modèles
- 📈 Consulter les visualisations des performances
- 📜 Voir l'historique des analyses

## 📊 Méthodologie

### 1. Prétraitement

Le pipeline de prétraitement applique les étapes suivantes:

1. **Nettoyage du texte**
   - Suppression des URLs (`http://`, `https://`, `www.`)
   - Suppression des mentions (`@username`)
   - Suppression des symboles de hashtags (`#`)
   - Suppression des caractères spéciaux et nombres
   - Conversion en minuscules

2. **Tokenisation**
   - Découpage du texte en mots individuels

3. **Suppression des stopwords**
   - Élimination des mots vides (the, is, at, etc.)

4. **Lemmatisation**
   - Réduction des mots à leur forme de base (running → run)

5. **Vectorisation TF-IDF**
   - Conversion du texte en vecteurs numériques
   - Utilisation de unigrammes et bigrammes
   - 5000 features maximum

### 2. Modélisation

Trois modèles de classification sont entraînés et comparés:

| Modèle | Description | Avantages |
|--------|-------------|-----------|
| **Logistic Regression** | Modèle linéaire de classification binaire | Simple, rapide, interprétable |
| **Naive Bayes** | Classificateur probabiliste basé sur le théorème de Bayes | Efficace pour le texte, rapide |
| **Linear SVM** | Séparateur à vaste marge linéaire | Bon pour données haute dimension |

### 3. Évaluation

Les modèles sont évalués avec les métriques suivantes:

- **Accuracy**: Proportion de prédictions correctes
- **Precision**: Proportion de vrais positifs parmi les prédictions positives
- **Recall**: Proportion de vrais positifs identifiés
- **F1-Score**: Moyenne harmonique de Precision et Recall

## 📈 Résultats Attendus

Les modèles atteignent généralement:
- **Accuracy**: 75-80%
- **F1-Score**: 0.75-0.80

Les performances peuvent varier selon:
- La taille de l'échantillon utilisé
- Les hyperparamètres choisis
- La qualité du prétraitement

## 🎨 Interface Streamlit

L'application web offre 4 pages principales:

### 🏠 Page Prédiction
- Zone de saisie pour entrer un tweet
- Bouton d'analyse avec affichage du sentiment
- Visualisation des probabilités
- Exemples de tweets pré-définis

### 📊 Page Visualisations
- Matrice de confusion
- Distribution des sentiments du dataset
- WordClouds des tweets positifs et négatifs
- Comparaison des performances des modèles

### 📜 Page Historique
- Liste de toutes les analyses effectuées
- Statistiques des prédictions
- Option pour effacer l'historique

### ℹ️ Page À propos
- Description du projet
- Méthodologie détaillée
- Technologies utilisées
- Instructions d'utilisation

## 🛠️ Technologies Utilisées

### Bibliothèques Python

- **Scikit-learn**: Machine Learning et modélisation
- **NLTK**: Natural Language Processing
- **Pandas & NumPy**: Manipulation et analyse de données
- **Matplotlib & Seaborn**: Visualisations statiques
- **Plotly**: Visualisations interactives
- **Streamlit**: Développement d'application web
- **WordCloud**: Génération de nuages de mots

## 📚 Références

- **Dataset**: Sentiment140 - [Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140)
- **Article de référence**: Bing Liu – *Sentiment Analysis and Opinion Mining*, 2012
- **Documentation NLTK**: [https://www.nltk.org/](https://www.nltk.org/)
- **Documentation Scikit-learn**: [https://scikit-learn.org/](https://scikit-learn.org/)

## 💡 Conseils d'Utilisation

### Pour une Démonstration Rapide

Si vous voulez tester rapidement sans attendre le traitement complet:

```python
# Dans preprocessing.py, ligne ~305
SAMPLE_SIZE = 50000  # Au lieu de 100000 ou None
```

### Personnalisation

- **Modifier le nombre de features TF-IDF**: Éditez `MAX_FEATURES` dans `preprocessing.py`
- **Ajuster les hyperparamètres**: Modifiez les paramètres des modèles dans `train_model.py`
- **Changer la répartition train/test**: Modifiez `TEST_SIZE` dans `preprocessing.py`

## 🐛 Dépannage

### Erreur: "Resource 'punkt' not found"
```bash
python -c "import nltk; nltk.download('all')"
```

### Erreur: "No module named 'sklearn'"
```bash
pip install scikit-learn
```

### Erreur de mémoire lors du chargement
Réduisez `SAMPLE_SIZE` dans `preprocessing.py`

## 📝 Notes Importantes

- **Temps de traitement**: Le prétraitement et l'entraînement peuvent prendre plusieurs minutes selon la taille de l'échantillon
- **Espace disque**: Les modèles et données prétraitées occupent environ 500MB
- **RAM requise**: Minimum 4GB recommandé pour le dataset complet

## 🎓 Contexte Académique

Ce projet a été réalisé dans le cadre du module **Data Mining** et démontre:

✅ Maîtrise du pipeline complet de ML (prétraitement → modélisation → évaluation)
✅ Compétences en NLP et traitement du texte
✅ Capacité à comparer plusieurs algorithmes
✅ Création d'une application interactive
✅ Documentation professionnelle

## 📧 Support

Pour toute question ou problème:
1. Vérifiez que toutes les dépendances sont installées
2. Assurez-vous d'avoir exécuté les scripts dans l'ordre
3. Consultez les messages d'erreur dans la console

## 🏆 Fonctionnalités Avancées

- ✅ Pipeline entièrement automatisé
- ✅ Comparaison de 3 algorithmes de ML
- ✅ Visualisations professionnelles
- ✅ Interface utilisateur intuitive
- ✅ Historique des prédictions
- ✅ Mode comparaison de modèles
- ✅ Exemples de tweets intégrés

---

