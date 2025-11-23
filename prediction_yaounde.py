import numpy as np

def charger_donnees(fichier_csv):
    """
    Charge les données du CSV et retourne X_train et Y_train.
    Colonnes X: 
        1:latitude_depart, 2:longitude_depart, 
        4:latitude_arrivee, 5:longitude_arrivee, 
        6:distance_km, 7:duree_min, 
        8:indice_sinuosite, 9:nombre_virage, 10:force_virages_moyenne, 
        11:congestion_moyenne_percent, 
        13:meteo, 14:heure_de_pointe
    Colonne Y: 
        12:prix
    """
    try:
        # Indices des colonnes pour X (0-based dans le fichier, mais on saute le header)
        # CSV: nom_dep(0), lat_dep(1), lon_dep(2), nom_arr(3), lat_arr(4), lon_arr(5), 
        # dist(6), dur(7), sin(8), vir(9), force(10), cong(11), prix(12), meteo(13), peak(14)
        
        cols_X = (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14)
        col_Y = 12
        
        data_X = np.genfromtxt(fichier_csv, delimiter=',', skip_header=1, usecols=cols_X)
        data_Y = np.genfromtxt(fichier_csv, delimiter=',', skip_header=1, usecols=col_Y)
        
        return data_X, data_Y
    except Exception as e:
        print(f"Erreur lors du chargement: {e}")
        return None, None

def predict_knn(X_train, Y_train, X_new, W, k=3):
    """
    Effectue la prédiction k-NN avec pondération des features.
    """
    # 1. Standardisation (Z-score)
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1.0 # Éviter division par zéro
    
    X_train_std = (X_train - mean) / std
    X_new_std = (X_new - mean) / std 
    
    # 2. Normalisation des poids
    W = np.array(W)
    W_norm = W / np.sum(W)
    
    # 3. Calcul des distances pondérées
    predictions = []
    confiances = []
    
    if X_new_std.ndim == 1:
        X_new_std = X_new_std.reshape(1, -1)
        
    for x_query in X_new_std:
        diff_sq = (X_train_std - x_query) ** 2
        weighted_dist_sq = np.sum(W_norm * diff_sq, axis=1)
        distances = np.sqrt(weighted_dist_sq)
        
        # 4. Sélection des k voisins
        k_indices = np.argsort(distances)[:k]
        k_distances = distances[k_indices]
        k_prix = Y_train[k_indices]
        
        # 5. Calcul du prix pondéré inverse de la distance
        epsilon = 1e-6
        weights_inv = 1.0 / (k_distances + epsilon)
        
        prix_estime = np.sum(k_prix * weights_inv) / np.sum(weights_inv)
        
        # 6. Calcul de la confiance
        confiance = (k / (k + np.sum(k_distances))) * 100
        
        predictions.append(prix_estime)
        confiances.append(confiance)
        
    return predictions, confiances

if __name__ == "__main__":
    print("--- Prédiction de Prix de Transport (Yaoundé) ---")
    
    fichier_csv = "trajets_yaounde.csv"
    X_train, Y_train = charger_donnees(fichier_csv)
    
    if X_train is None:
        exit()
        
    print(f"Données chargées: {X_train.shape} trajets")
    
    # Importation des poids optimaux calculés par régression
    try:
        from calculate_weights import get_optimal_weights
        print("Calcul des poids optimaux via régression...")
        W = get_optimal_weights(fichier_csv)
    except ImportError:
        print("Module calculate_weights non trouvé, utilisation des poids par défaut.")
        # Poids par défaut (Logique métier)
        W = [
            1.0, 1.0, 1.0, 1.0,  # Coordonnées
            5.0, 5.0,            # Distance, Durée
            1.0, 1.0, 1.0,       # Sinuosité, Virages, Force
            3.0,                 # Congestion
            4.0, 4.0             # Météo, Heure de pointe
        ]
    
    print(f"Poids appliqués: {W}")
    
    # Exemple de nouveau trajet (Mvan -> Poste Centrale, conditions difficiles)
    # Approx: Dist=5km, Dur=30min, Cong=80%, Pluie=Oui, Pointe=Oui
    nouveau_trajet = np.array([
        3.8100, 11.5200, # Dep (Mvan)
        3.8600, 11.5200, # Arr (Poste)
        5.0, 30.0,       # Dist, Dur
        1.2, 10, 0.3,    # Sin, Vir, Force
        80.0,            # Congestion
        1, 1             # Météo (Pluie), Pointe (Oui)
    ])
    
    print("\n--- Prédiction pour un nouveau trajet (Mvan -> Poste Centrale, Pluie, Pointe) ---")
    prix_estimes, confiances = predict_knn(X_train, Y_train, nouveau_trajet, W, k=5)
    
    print(f"-> Prix Estimé : {prix_estimes[0]:.0f} FCFA")
    print(f"-> Niveau de Confiance : {confiances[0]:.2f} %")
