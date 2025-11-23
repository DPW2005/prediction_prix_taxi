# Prédiction de Prix de Transport (Yaoundé & Générique)

Ce projet implémente un algorithme de **K-Plus Proches Voisins (KNN)** pondéré pour prédire le prix de courses de transport (taxi, VTC) en se basant sur des données historiques de trajets.

Il contient des scripts pour la génération de données synthétiques, le calcul de l'importance des fonctionnalités (features) via régression linéaire, et plusieurs versions de l'algorithme de prédiction (Python pur et NumPy).

## Structure du Projet

### 1. Génération de Données
*   **`generate_trajectories.py`** : Génère un fichier `trajets.csv` contenant des données de trajets synthétiques génériques (coordonnées approximatives en France).
*   **`generate_yaounde_trajectories.py`** : Génère un fichier `trajets_yaounde.csv` avec des données spécifiques à la ville de Yaoundé (Cameroun), incluant des lieux connus (Mvan, Poste Centrale, etc.) et des facteurs contextuels (Météo, Heure de pointe).

### 2. Analyse et Poids
*   **`calculate_weights.py`** : Analyse les données historiques (`trajets_yaounde.csv`) à l'aide d'une régression linéaire pour déterminer l'importance de chaque variable. Il calcule et propose des poids optimisés pour l'algorithme KNN.

### 3. Prédiction (Algorithmes)
Le projet propose plusieurs implémentations de la prédiction :

*   **`prediction.py`** : Implémentation de base de l'algorithme KNN pondéré en **Python pur** (sans NumPy). Contient la logique de standardisation, calcul de distance, et estimation de confiance.
*   **`prediction_from_csv.py`** : Utilise la logique de `prediction.py` pour prédire des prix à partir des données chargées depuis `trajets.csv`.
*   **`prediction_numpy.py`** : Version optimisée utilisant **NumPy** pour des calculs vectorisés plus rapides. Utilise les données génériques.
*   **`prediction_yaounde.py`** : Version **NumPy** adaptée spécifiquement aux données de Yaoundé (incluant météo et heure de pointe). Elle tente d'importer les poids calculés par `calculate_weights.py`.
*   **`prediction_yaounde_v2.py`** : Version **Python pur** adaptée aux données de Yaoundé.

## Fonctionnalités (Features)

L'algorithme prend en compte plusieurs variables pour estimer le prix :
*   **Coordonnées** : Latitude/Longitude (Départ et Arrivée)
*   **Trajet** : Distance (km), Durée (min)
*   **Qualité de la route** : Indice de sinuosité, Nombre de virages, Force des virages
*   **Contexte** : Congestion (%), Météo (Pluie/Beau temps), Heure de pointe

## Installation

Assurez-vous d'avoir Python installé. Pour les scripts utilisant NumPy, installez la librairie :

```bash
pip install numpy
```

## Utilisation

1.  **Générer les données** (Optionnel si les CSV existent déjà) :
    ```bash
    python generate_yaounde_trajectories.py
    ```

2.  **Calculer les poids optimaux** (Optionnel, les scripts de prédiction le font souvent automatiquement) :
    ```bash
    python calculate_weights.py
    ```

3.  **Lancer une prédiction** :
    *   Pour Yaoundé (recommandé) :
        ```bash
        python prediction_yaounde.py
        ```
    *   Pour les données génériques :
        ```bash
        python prediction_numpy.py
        ```

## Auteurs

Projet développé pour l'analyse et la prédiction de prix de transport urbain.
