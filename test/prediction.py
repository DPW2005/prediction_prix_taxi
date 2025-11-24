import math


# --- NOUVELLE FONCTION POUR LA GESTION DES ÉCHELLES ---
def standardiser_donnees(data_X, params=None):
    """
    Standardise les données (Z-score) : (x - moyenne) / écart-type.

    Arguments:
    ----------
    data_X : list
        Matrice des features brutes (liste de listes).
    params : list, optional
        Paramètres de standardisation [moyennes, écarts_types] calculés sur les données d'entraînement.
        Si None, la fonction calcule les paramètres sur data_X (pour l'entraînement).

    Retourne:
    ---------
    list:
        Liste contenant : [données_standardisées, moyennes, ecarts_types].
        Si les paramètres sont fournis, elle retourne uniquement [données_standardisées, None, None].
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

            # Écart-type d'échantillon (utilise nb_trajets - 1 si c'était un échantillon)
            ecart_type = math.sqrt(somme_carres_ecarts / nb_trajets)
            ecarts_types.append(ecart_type if ecart_type > 1e-6 else 1.0)  # Évite division par zéro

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
                # Utiliser les paramètres calculés sur l'ensemble d'entraînement
                valeur_norm = (data_X[i][j] - moyennes[j]) / ecarts_types[j]
                trajet_standardise.append(valeur_norm)
            donnees_standardisees.append(trajet_standardise)

        return [donnees_standardisees, None, None]


def selection_trajets_a_utiliser(k, matrice_historique_X_standardisee, vecteur_prix_Y, vecteur_poids_W,
                                 nouvelle_entree_X_standardisee):
    """
    Calcule les distances pondérées (Euclidienne) entre la nouvelle entrée standardisée
    et l'historique standardisé, et sélectionne les k plus proches voisins.

    Les données X DOIVENT ÊTRE STANDARDISÉES avant d'appeler cette fonction.
    La somme des poids W doit être égale à 1 (ou la fonction la normalise).
    """

    # --- 0. Normalisation des Poids ---
    somme_poids_W = sum(vecteur_poids_W)
    if somme_poids_W == 0:
        return []

    poids_normalises = [w / somme_poids_W for w in vecteur_poids_W]

    # Structure temporaire (liste de tuples) : (distance, prix)
    distances_et_prix = []

    # --- 1. Calcul des Distances Euclidiennes Pondérées ---
    for i, trajet_historique in enumerate(matrice_historique_X_standardisee):
        somme_carres_ponderee = 0.0

        for j, (q_j, d_j) in enumerate(zip(nouvelle_entree_X_standardisee, trajet_historique)):
            difference = q_j - d_j
            poids = poids_normalises[j]
            somme_carres_ponderee += poids * (difference ** 2)

        distance = math.sqrt(somme_carres_ponderee)
        distances_et_prix.append((distance, vecteur_prix_Y[i]))

    # --- 2. Sélection des k Plus Proches Voisins ---
    distances_et_prix.sort(key=lambda x: x[0])

    return distances_et_prix[:k]


def calcul_prix_et_incertitude(k_plus_proches, prix_reel_Y_test=None):
    """
    Calcule le prix estimé par moyenne pondérée inverse, le niveau de confiance
    basé sur les distances des voisins, et l'erreur d'estimation (si prix réel fourni).
    """

    erreur_absolue = -1.0
    erreur_relative = -1.0
    prix_estime = float('nan')
    niveau_confiance_pourcent = 0.0  # Initialisation du niveau de confiance

    if not k_plus_proches:
        return [prix_estime, erreur_absolue, erreur_relative, niveau_confiance_pourcent]

    # --- 1. Estimation du Prix et Calcul de la Somme des Distances ---
    somme_prix_pondere = 0.0
    somme_poids_inverse = 0.0
    somme_distances = 0.0  # Pour le calcul de la confiance
    epsilon = 1e-6

    for distance, prix in k_plus_proches:
        # Ajout de la distance pour le calcul de la confiance
        somme_distances += distance

        if distance < epsilon:
            print("ATTENTION: Match parfait trouvé (Distance ~ 0). Prix estimé = Prix du voisin.")
            prix_estime = prix
            break

        poids_inverse = 1.0 / distance

        somme_prix_pondere += prix * poids_inverse
        somme_poids_inverse += poids_inverse
    else:
        if somme_poids_inverse > 0:
            prix_estime = somme_prix_pondere / somme_poids_inverse

    # --- 2. Calcul du Niveau de Confiance ---
    k = len(k_plus_proches)
    if k > 0:
        # Formule simple de confiance: plus la somme des distances est petite, plus la confiance est haute.
        # k est ajouté au dénominateur pour éviter la division par zéro si somme_distances=0 et pour le capter à 100%.
        niveau_confiance_pourcent = (k / (k + somme_distances)) * 100

    # --- 3. Calcul de l'Erreur (Optionnel) ---
    if prix_reel_Y_test is not None:
        if prix_estime is not float('nan'):
            erreur_absolue = abs(prix_estime - prix_reel_Y_test)

            if prix_reel_Y_test != 0:
                erreur_relative = (erreur_absolue / prix_reel_Y_test) * 100
            else:
                erreur_relative = float('inf')

    # Retourne la liste simple [prix, erreur_abs, erreur_rel, confiance]
    return [prix_estime, erreur_absolue, erreur_relative, niveau_confiance_pourcent]


# --- EXEMPLE D'UTILISATION ET DE TEST AVEC DONNÉES BRUTES (10 FEATURES) ---

# 1. PRÉPARATION DES DONNÉES SIMULÉES (Historique)
# Features BRUTES (10 dimensions) :
# [lat_dep, lon_dep, lat_arr, lon_arr, distance(km), durée(min), indice_sinusoite, nombre_virage, force_virages, congestion_moyenne]
print("--- Démarrage de la simulation (Python Pur, 10 Features) ---")

X_train_brut = [
    [3.85, 11.50, 3.80, 11.45, 12.0, 15.0, 1.05, 10, 20.0, 0.2],  # Trajet 1: Long, Rapide (Autoroute)
    [3.87, 11.51, 3.86, 11.52, 3.0, 25.0, 1.50, 50, 70.0, 0.8],  # Trajet 2: Court, Lent (Centre-ville embouteillé)
    [3.90, 11.55, 3.88, 11.53, 7.5, 20.0, 1.30, 30, 45.0, 0.5],  # Trajet 3: Moyen, Normal (Routes sinueuses)
    [3.89, 11.54, 3.88, 11.54, 1.0, 5.0, 1.00, 5, 10.0, 0.1],  # Trajet 4: Très court, Direct
    [3.85, 11.53, 3.92, 11.50, 10.0, 40.0, 1.40, 60, 80.0, 0.9]  # Trajet 5: Long, Très Lent (Haute congestion)
]

Y_train = [2500.0, 2800.0, 1900.0, 800.0, 4000.0]

# Poids W (10 poids) :
# [lat_dep, lon_dep, lat_arr, lon_arr, distance, durée, sinusoite, nb_virage, force_virages, congestion]
# Note: Les coordonnées sont importantes, la durée et la congestion sont les plus critiques.
W = [1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.5, 1.0, 1.5, 5.0]
k_voisins = 3

# 2. DÉFINITION D'UN NOUVEAU TRAJET BRUT À ESTIMER
# Ce trajet ressemble au Trajet 5 (Long, Lent, Congestion)
X_nouveau_brut = [3.86, 11.52, 3.91, 11.51, 9.5, 38.0, 1.35, 55, 75.0, 0.85]
Y_reel_test = 3800.0  # Prix réel hypothétique pour le test

print(f"\n--- Estimation pour un nouveau trajet (k={k_voisins}) ---")

# --- ÉTAPE 0 : STANDARDISATION ---
print("Standardisation des données...")
# Standardisation de l'ensemble d'entraînement pour obtenir les paramètres (moyennes, écarts_types)
resultats_std_train = standardiser_donnees(X_train_brut)
X_train_standardise = resultats_std_train[0]
params_standardisation = [resultats_std_train[1], resultats_std_train[2]]

# Standardisation de la nouvelle entrée en utilisant les paramètres de l'entraînement
resultats_std_nouveau = standardiser_donnees([X_nouveau_brut], params_standardisation)
X_nouveau_standardise = resultats_std_nouveau[0][0]  # On prend le premier (et seul) élément

# 3. APPEL DES FONCTIONS EN SÉQUENCE
# Étape 1 : Sélection des trajets
k_plus_proches = selection_trajets_a_utiliser(
    k_voisins,
    X_train_standardise,
    Y_train,
    W,
    X_nouveau_standardise
)

# Étape 2 : Calcul du prix
resultats = calcul_prix_et_incertitude(k_plus_proches, Y_reel_test)

prix_estime, erreur_absolue, erreur_relative, niveau_confiance = resultats[0], resultats[1], resultats[2], resultats[3]

# 4. AFFICHAGE DES RÉSULTATS
print("\n--- RÉSULTATS ---")
print(f"Prix Réel (pour test) : {Y_reel_test:.2f} FCFA")
print(f"Prix Estimé (k-NN) : {prix_estime:.2f} FCFA")
print(f"Niveau de Confiance : {niveau_confiance:.2f} %")
if erreur_absolue != -1.0:
    print(f"Erreur Absolue : {erreur_absolue:.2f} FCFA")
    print(f"Erreur Relative : {erreur_relative:.2f} %")