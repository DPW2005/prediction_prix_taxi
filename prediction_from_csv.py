import csv
import math
import random

# --- FONCTIONS DU FICHIER ORIGINAL (prediction.py) ---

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
        poids_inverse = 1.0 / distance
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


# --- NOUVELLES FONCTIONS ---

def charger_donnees_csv(fichier_csv):
    X_data = []
    try:
        with open(fichier_csv, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header
            for row in reader:
                # Convertir toutes les colonnes en float
                features = [float(x) for x in row]
                X_data.append(features)
    except FileNotFoundError:
        print(f"Erreur: Le fichier {fichier_csv} est introuvable.")
        return []
    return X_data

def generer_prix(X_data):
    """
    Génère des prix synthétiques basés sur la distance, la durée et la congestion.
    Formule arbitraire pour l'exemple :
    Prix = Base + (Distance * 100) + (Durée * 20) + (Congestion * 10) + Aléatoire
    """
    Y_prix = []
    for trajet in X_data:
        # Indices basés sur trajets.csv:
        # 4: distance_km, 5: duree_min, 9: congestion_moyenne_percent
        distance = trajet[4]
        duree = trajet[5]
        congestion = trajet[9]
        
        # Formule de prix fictive (en FCFA par exemple, comme dans prediction.py)
        prix_base = 500
        prix = prix_base + (distance * 25) + (duree * 10) + (congestion * 5)
        
        # Ajout d'un peu de bruit aléatoire (+/- 10%)
        variation = random.uniform(0.9, 1.1)
        prix = prix * variation
        
        Y_prix.append(round(prix, 2))
    return Y_prix

# --- MAIN ---

if __name__ == "__main__":
    print("--- Prédiction de prix à partir de trajets.csv ---")

    # 1. Chargement des données
    fichier_csv = "trajets.csv"
    X_train_brut = charger_donnees_csv(fichier_csv)
    
    if not X_train_brut:
        exit()
        
    print(f"Chargé {len(X_train_brut)} trajets depuis {fichier_csv}")

    # 2. Génération des prix (Y_train)
    Y_train = generer_prix(X_train_brut)
    print("Prix générés pour l'entraînement.")

    # 3. Poids (conservés de prediction.py)
    # [lat_dep, lon_dep, lat_arr, lon_arr, distance, durée, sinusoite, nb_virage, force_virages, congestion]
    W = [1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.5, 1.0, 1.5, 5.0]
    k_voisins = 3

    # 4. Standardisation des données d'entraînement
    print("Standardisation des données d'entraînement...")
    resultats_std_train = standardiser_donnees(X_train_brut)
    X_train_standardise = resultats_std_train[0]
    params_standardisation = [resultats_std_train[1], resultats_std_train[2]]

    # 5. Application à 3 nouveaux trajets
    print("\n--- Prédiction pour 3 nouveaux trajets ---")
    
    # Création de 3 trajets fictifs
    nouveaux_trajets = [
        # Trajet 1: Court et rapide
        [43.60, 1.44, 43.61, 1.45, 5.0, 10.0, 1.1, 10, 0.2, 15.0],
        # Trajet 2: Long et congestionné
        [48.85, 2.35, 45.76, 4.83, 400.0, 300.0, 1.5, 50, 0.5, 80.0],
        # Trajet 3: Moyen
        [47.21, -1.55, 47.47, -0.56, 50.0, 45.0, 1.2, 20, 0.3, 30.0]
    ]

    for i, nouveau_trajet in enumerate(nouveaux_trajets):
        print(f"\nNouveau Trajet {i+1}: {nouveau_trajet}")
        
        # Standardisation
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

        print(f"-> Prix Estimé : {prix_estime:.2f} FCFA")
        print(f"-> Niveau de Confiance : {niveau_confiance:.2f} %")
