import csv
import numpy as np

def charger_donnees(fichier_csv):
    """Charge les données du CSV et retourne un array numpy."""
    try:
        # Skip header, load as float
        data = np.genfromtxt(fichier_csv, delimiter=',', skip_header=1)
        return data
    except Exception as e:
        print(f"Erreur lors du chargement: {e}")
        return None

def generer_prix(X_data):
    """Génère des prix synthétiques (vectorisé)."""
    # Colonnes: 4=distance, 5=duree, 9=congestion
    distance = X_data[:, 4]
    duree = X_data[:, 5]
    congestion = X_data[:, 9]
    
    prix_base = 500
    prix = prix_base + (distance * 25) + (duree * 10) + (congestion * 5)
    
    # Bruit aléatoire (+/- 10%)
    variation = np.random.uniform(0.9, 1.1, size=prix.shape)
    prix = prix * variation
    
    return np.round(prix, 2)

def predict_knn(X_train, Y_train, X_new, W, k=3):
    """
    Effectue la prédiction k-NN avec pondération des features.
    Tout est vectorisé avec Numpy.
    """
    # 1. Standardisation (Z-score)
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1.0 # Éviter division par zéro
    
    X_train_std = (X_train - mean) / std
    X_new_std = (X_new - mean) / std # Utilise les params du train
    
    # 2. Normalisation des poids
    W = np.array(W)
    W_norm = W / np.sum(W)
    
    # 3. Calcul des distances pondérées pour chaque nouveau trajet
    predictions = []
    confiances = []
    
    # Si X_new est une seule ligne, on le reshape pour que la boucle fonctionne
    if X_new_std.ndim == 1:
        X_new_std = X_new_std.reshape(1, -1)
        
    for x_query in X_new_std:
        # Distance Euclidienne pondérée: sqrt(sum(w * (x - y)^2))
        # Broadcasting: (X_train_std - x_query) soustrait x_query à chaque ligne de X_train_std
        diff_sq = (X_train_std - x_query) ** 2
        weighted_dist_sq = np.sum(W_norm * diff_sq, axis=1)
        distances = np.sqrt(weighted_dist_sq)
        
        # 4. Sélection des k voisins
        # argsort retourne les indices triés
        k_indices = np.argsort(distances)[:k]
        k_distances = distances[k_indices]
        k_prix = Y_train[k_indices]
        
        # 5. Calcul du prix pondéré inverse de la distance
        epsilon = 1e-6
        weights_inv = 1.0 / (k_distances + epsilon)
        
        prix_estime = np.sum(k_prix * weights_inv) / np.sum(weights_inv)
        
        # 6. Calcul de la confiance
        # Confiance = k / (k + somme_distances) * 100
        confiance = (k / (k + np.sum(k_distances))) * 100
        
        predictions.append(prix_estime)
        confiances.append(confiance)
        
    return predictions, confiances

if __name__ == "__main__":
    print("--- Prédiction Simplifiée avec Numpy ---")
    
    # 1. Chargement
    fichier_csv = "trajets.csv"
    X_train = charger_donnees(fichier_csv)
    
    if X_train is None:
        exit()
        
    print(f"Données chargées: {X_train.shape}")
    
    # 2. Génération Prix
    Y_train = generer_prix(X_train)
    
    # 3. Paramètres
    # [lat_dep, lon_dep, lat_arr, lon_arr, distance, durée, sinusoite, nb_virage, force_virages, congestion]
    W = [1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.5, 1.0, 1.5, 5.0]
    
    # 4. Nouveaux trajets (Array numpy direct)
    nouveaux_trajets = np.array([
        [43.60, 1.44, 43.61, 1.45, 5.0, 10.0, 1.1, 10, 0.2, 15.0],
        [48.85, 2.35, 45.76, 4.83, 400.0, 300.0, 1.5, 50, 0.5, 80.0],
        [47.21, -1.55, 47.47, -0.56, 50.0, 45.0, 1.2, 20, 0.3, 30.0]
    ])
    
    print("\n--- Prédiction pour 3 nouveaux trajets ---")
    prix_estimes, confiances = predict_knn(X_train, Y_train, nouveaux_trajets, W, k=3)
    
    for i, (prix, conf) in enumerate(zip(prix_estimes, confiances)):
        print(f"\nTrajet {i+1}:")
        print(f"-> Prix Estimé : {prix:.2f} FCFA")
        print(f"-> Niveau de Confiance : {conf:.2f} %")
