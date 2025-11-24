# Prédiction de Prix de Taxi (Solution Finale)

Ce projet implémente un algorithme de **K-Plus Proches Voisins (KNN)** pondéré pour prédire le prix de courses de taxi, basé sur un jeu de données spécifique (`trajets_taxi.csv`).

## 📂 Fichiers Principaux (Solution Finale)

Ces fichiers, situés à la racine du projet, constituent la solution déployable et adaptée aux données réelles.

*   **`prediction_taxi.py`** : Script de prédiction principal en **Python pur**. Il est autonome et ne nécessite pas de librairies tierces complexes. Il utilise 15 variables explicatives (distance, durée, congestion, météo, etc.) pour estimer le prix.
*   **`prediction_taxi_numpy.py`** : Version optimisée de la prédiction utilisant la librairie **NumPy** pour des calculs vectorisés plus rapides. Recommandé pour de gros volumes de données.
*   **`calculate_weights_taxi.py`** : Script utilitaire qui analyse les données historiques (`trajets_taxi.csv`) via une régression linéaire pour calculer l'importance (poids) de chaque variable. Ces poids sont ensuite utilisés par les scripts de prédiction.
*   **`trajets_taxi.csv`** : Le jeu de données de référence contenant l'historique des courses.

## 🧪 Dossier de Développement (`test/`)

Le dossier `test/` contient l'historique du développement, les prototypes et les scripts de génération de données qui ont permis d'aboutir à la solution finale. Ces fichiers sont fonctionnels et peuvent être exécutés pour comprendre la genèse du projet.

Contenu du dossier `test/` :
*   **Génération de Données** : `generate_trajectories.py`, `generate_yaounde_trajectories.py` (Scripts ayant servi à créer des données synthétiques pour l'entraînement).
*   **Prototypes de Prédiction** :
    *   `prediction.py` : Première implémentation générique.
    *   `prediction_yaounde.py` & `prediction_yaounde_v2.py` : Versions intermédiaires adaptées à Yaoundé.
    *   `prediction_numpy.py` : Prototype de la version NumPy.
*   **Analyse** : `calculate_weights.py` (Ancien script de calcul de poids).
*   **Données** : `trajets.csv`, `trajets_yaounde.csv` (Anciens datasets).

## 🚀 Utilisation (Solution Finale)

### Prérequis
*   Python 3.x
*   NumPy (pour la version optimisée) : `pip install numpy`

### Lancer une prédiction

1.  **Version Standard (Python Pur)** :
    ```bash
    python prediction_taxi.py
    ```

2.  **Version Optimisée (NumPy)** :
    ```bash
    python prediction_taxi_numpy.py
    ```

3.  **Recalculer les Poids** (si le dataset change) :
    ```bash
    python calculate_weights_taxi.py
    ```

## 👥 Auteurs

Projet développé pour l'analyse et la prédiction de prix de transport urbain.
