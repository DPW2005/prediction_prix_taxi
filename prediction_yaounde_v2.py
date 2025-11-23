import csv
import math

# --- FONCTIONS DU FICHIER ORIGINAL (prediction_from_csv.py) ---

def standardiser_donnees(data_X, params=None):
    """
    Standardise les données (Z-score) : (x - moyenne) / écart-type.
    """
    if not data_X:
        return [data_X, [], []]

    nb_features = len(data_X[0])
    nb_trajets = len(data_X)

    donnees_standardisees = []

    if params is None:
        # --- CALCUL DES PARAMÈTRES (Phase d'Entraînement) ---
        moyennes = []
        ecarts_types = []

        # Calculer la somme et les carrés pour chaque feature
        for j in range(nb_features):
            somme = 0.0
            for i in range(nb_trajets):
                somme += data_X[i][j]

            moyenne = somme / nb_trajets
            moyennes.append(moyenne)

            somme_carres_ecarts = 0.0
            for i in range(nb_trajets):
                somme_carres_ecarts += (data_X[i][j] - moyenne) ** 2

            # Écart-type d'échantillon
            ecart_type = math.sqrt(somme_carres_ecarts / nb_trajets)
            ecarts_types.append(ecart_type if ecart_type > 1e-6 else 1.0)

        # --- Standardisation avec les Nouveaux Paramètres ---
        for i in range(nb_trajets):
            trajet_standardise = []
            for j in range(nb_features):
                valeur_norm = (data_X[i][j] - moyennes[j]) / ecarts_types[j]
                trajet_standardise.append(valeur_norm)
            donnees_standardisees.append(trajet_standardise)

        return [donnees_standardisees, moyennes, ecarts_types]

    else:
        # --- APPLICATION DES PARAMÈTRES (Phase de Test/Prédiction) ---
        moyennes = params[0]
        ecarts_types = params[1]

        for i in range(nb_trajets):
            trajet_standardise = []
            for j in range(nb_features):
                valeur_norm = (data_X[i][j] - moyennes[j]) / ecarts_types[j]
                trajet_standardise.append(valeur_norm)
            donnees_standardisees.append(trajet_standardise)

        return [donnees_standardisees, None, None]


def selection_trajets_a_utiliser(k, matrice_historique_X_standardisee, vecteur_prix_Y, vecteur_poids_W,
                                 nouvelle_entree_X_standardisee):
    """
    Calcule les distances pondérées et sélectionne les k plus proches voisins.
    """
    somme_poids_W = sum(vecteur_poids_W)
    if somme_poids_W == 0:
        return []

    poids_normalises = [w / somme_poids_W for w in vecteur_poids_W]
    distances_et_prix = []

    for i, trajet_historique in enumerate(matrice_historique_X_standardisee):
        somme_carres_ponderee = 0.0

        for j, (q_j, d_j) in enumerate(zip(nouvelle_entree_X_standardisee, trajet_historique)):
            difference = q_j - d_j
            poids = poids_normalises[j]
            somme_carres_ponderee += poids * (difference ** 2)

        distance = math.sqrt(somme_carres_ponderee)
        distances_et_prix.append((distance, vecteur_prix_Y[i]))

    distances_et_prix.sort(key=lambda x: x[0])
    return distances_et_prix[:k]


def calcul_prix_et_incertitude(k_plus_proches, prix_reel_Y_test=None):
    """
    Calcule le prix estimé, le niveau de confiance et l'erreur.
    """
    erreur_absolue = -1.0
    erreur_relative = -1.0
    prix_estime = float('nan')
    niveau_confiance_pourcent = 0.0

    if not k_plus_proches:
        return [prix_estime, erreur_absolue, erreur_relative, niveau_confiance_pourcent]

    somme_prix_pondere = 0.0
    somme_poids_inverse = 0.0
    somme_distances = 0.0
    epsilon = 1e-6

    for distance, prix in k_plus_proches:
        somme_distances += distance
        if distance < epsilon:
            prix_estime = prix
            break
        poids_inverse = 1.0 / (distance + epsilon)
        somme_prix_pondere += prix * poids_inverse
        somme_poids_inverse += poids_inverse
    else:
        if somme_poids_inverse > 0:
            prix_estime = somme_prix_pondere / somme_poids_inverse

    k = len(k_plus_proches)
    if k > 0:
        niveau_confiance_pourcent = (k / (k + somme_distances)) * 100

    if prix_reel_Y_test is not None:
        if prix_estime is not float('nan'):
            erreur_absolue = abs(prix_estime - prix_reel_Y_test)
            if prix_reel_Y_test != 0:
                erreur_relative = (erreur_absolue / prix_reel_Y_test) * 100
            else:
                erreur_relative = float('inf')

    return [prix_estime, erreur_absolue, erreur_relative, niveau_confiance_pourcent]


# --- NOUVELLES FONCTIONS POUR YAOUNDÉ ---

def charger_donnees_yaounde(fichier_csv):
    """
    Charge les données de trajets_yaounde.csv et extrait X_train et Y_train.
    """
    X_data = []
    Y_data = []
    
    # Indices des colonnes (0-based dans le CSV):
    # 0:nom_dep, 1:lat_dep, 2:lon_dep, 3:nom_arr, 4:lat_arr, 5:lon_arr, 
    # 6:distance, 7:duree, 8:sinuosite, 9:virages, 10:force, 
    # 11:congestion, 12:prix, 13:meteo, 14:heure_de_pointe
    
    indices_X = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14]
    index_Y = 12
    
    try:
        with open(fichier_csv, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header
            for row in reader:
                try:
                    # Extraction des features X
                    features = [float(row[i]) for i in indices_X]
                    X_data.append(features)
                    
                    # Extraction du target Y (prix)
                    prix = float(row[index_Y])
                    Y_data.append(prix)
                except ValueError:
                    continue # Skip malformed rows
                    
    except FileNotFoundError:
        print(f"Erreur: Le fichier {fichier_csv} est introuvable.")
        return [], []
        
    return X_data, Y_data

# --- MAIN ---

if __name__ == "__main__":
    print("--- Prédiction de Prix de Transport (Yaoundé) - Version Pure Python ---")
    
    # 1. Chargement des données
    fichier_csv = "trajets_yaounde.csv"
    X_train, Y_train = charger_donnees_yaounde(fichier_csv)
    
    if not X_train:
        exit()
        
    print(f"Données chargées: {len(X_train)} trajets")
    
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
    
    k_voisins = 5
    
    # 3. Standardisation des données d'entraînement
    print("Standardisation des données d'entraînement...")
    resultats_std_train = standardiser_donnees(X_train)
    X_train_standardise = resultats_std_train[0]
    params_standardisation = [resultats_std_train[1], resultats_std_train[2]]
    
    # 4. Prédiction pour un nouveau trajet
    # Exemple: Mvan -> Poste Centrale, Pluie, Pointe (Même que V1)
    nouveau_trajet = [
        3.8100, 11.5200, # Dep (Mvan)
        3.8600, 11.5200, # Arr (Poste)
        5.0, 30.0,       # Dist, Dur
        1.2, 10, 0.3,    # Sin, Vir, Force
        80.0,            # Congestion
        1, 1             # Météo (Pluie), Pointe (Oui)
    ]
    
    print("\n--- Prédiction pour un nouveau trajet (Mvan -> Poste Centrale, Pluie, Pointe) ---")
    
    # Standardisation du nouveau trajet
    resultats_std_nouveau = standardiser_donnees([nouveau_trajet], params_standardisation)
    X_nouveau_standardise = resultats_std_nouveau[0][0]
    
    # Sélection des voisins
    k_plus_proches = selection_trajets_a_utiliser(
        k_voisins,
        X_train_standardise,
        Y_train,
        W,
        X_nouveau_standardise
    )
    
    # Calcul du prix
    resultats = calcul_prix_et_incertitude(k_plus_proches)
    prix_estime, niveau_confiance = resultats[0], resultats[3]
    
    print(f"-> Prix Estimé : {prix_estime:.0f} FCFA")
    print(f"-> Niveau de Confiance : {niveau_confiance:.2f} %")
