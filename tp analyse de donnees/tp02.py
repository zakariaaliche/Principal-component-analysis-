# =============================================================
# TP 2 : Analyse en Composantes Principales (ACP Normée)
# Module : Analyse des données - M1 IA & SD
# Enseignant : N. Laiche | Février 2026
# =============================================================
# Organisation : chaque étape est encapsulée dans une fonction
# claire et documentée pour faciliter la lecture et le rapport.
# =============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# -------------------------------------------------------------
# DONNÉES BRUTES
# Lignes = 20 villes | Colonnes = 6 sports pratiqués
# -------------------------------------------------------------
VILLES = [
    "Ville1","Ville2","Ville3","Ville4","Ville5","Ville6","Ville7",
    "Ville8","Ville9","Ville10","Ville11","Ville12","Ville13","Ville14",
    "Ville15","Ville16","Ville17","Ville18","Ville19","Ville20"
]
SPORTS = ["Football","Basketball","Tennis","Natation","Athletisme","Cyclisme"]

X_brut = np.array([
    [1881.9, 96.8,  14.2, 25.2, 1135.5, 278.3],
    [3369.8, 96.8,  10.8, 51.6, 1331.7, 284.0],
    [4467.4, 138.2,  9.5, 34.2, 2346.1, 312.3],
    [1862.1, 83.2,   8.8, 27.6,  972.6, 203.4],
    [3499.8, 287.0, 11.5, 49.4, 2139.4, 358.0],
    [3903.2, 170.7,  6.3, 42.0, 1935.2, 292.9],
    [2620.7, 129.5,  4.2, 16.8, 1346.0, 131.8],
    [3678.4, 157.0,  6.0, 24.9, 1682.6, 194.2],
    [3840.5, 187.9, 10.2, 39.6, 1859.9, 449.1],
    [2170.2, 140.5, 11.7, 31.1, 1351.1, 256.5],
    [3920.4, 128.0,  7.2, 25.5, 1911.5,  64.1],
    [2599.6, 39.6,   5.5, 19.4, 1050.8, 172.5],
    [2828.5, 211.3,  9.9, 21.8, 1085.0, 209.0],
    [2498.7, 123.2,  7.4, 26.5, 1086.2, 153.5],
    [2685.1, 41.2,   2.3, 10.6,  812.5,  89.8],
    [2739.3, 100.7,  6.6, 22.0, 1270.4, 180.5],
    [1662.1, 81.1,  10.1, 19.1,  872.2, 123.3],
    [2469.9, 142.9, 15.5, 30.9, 1165.5, 335.5],
    [2350.7, 38.7,   2.4, 13.5, 1253.1, 170.0],
    [3177.7, 292.1,  8.0, 34.8, 1400.0, 358.9],
])


# =============================================================
# ÉTAPE 1 : Normalisation des données (Z-score)
# =============================================================
def normaliser_donnees(X):
    """
    Normalise la matrice X : moyenne=0 et écart-type=1 pour chaque variable.
    
    Pourquoi normaliser ?
    ─────────────────────
    Les variables ont des échelles très différentes :
      - Football : ~1600 à 4500  (grande échelle)
      - Tennis   : ~2  à 15      (petite échelle)
    Sans normalisation, les grandes variables domineraient l'ACP.
    La normalisation donne un poids égal à chaque variable.

    Retourne : Z (matrice normalisée), scaler (objet sklearn)
    """
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    return Z, scaler


# =============================================================
# ÉTAPE 2 : Matrice de corrélation
# =============================================================
def calculer_matrice_correlation(Z):
    """
    Calcule la matrice de corrélation R à partir de Z normalisé.
    
    Pourquoi R et pas la matrice de covariance ?
    ────────────────────────────────────────────
    Après normalisation, covariance = corrélation.
    R est la matrice utilisée pour l'ACP NORMÉE.
    C'est sur R que l'on calcule les valeurs propres et vecteurs propres.
    
    R est carrée (p×p), symétrique, avec des 1 sur la diagonale.
    p = nombre de variables (ici p=6).

    Retourne : R (matrice 6×6)
    """
    R = np.corrcoef(Z, rowvar=False)
    return R


# =============================================================
# ÉTAPE 3 : Valeurs propres et vecteurs propres
# =============================================================
def decomposition_spectrale(R):
    """
    Calcule les valeurs propres (λ) et vecteurs propres (u) de R.
    
    Explication mathématique :
    ──────────────────────────
    On cherche λ et u tels que :   R·u = λ·u
    
    - λ (valeur propre) : mesure la variance capturée par un axe
    - u (vecteur propre) : donne la direction de l'axe dans l'espace des variables
    
    np.linalg.eig(R) retourne :
      - valeurs_propres : vecteur de 6 valeurs
      - vecteurs_propres : matrice 6×6 (chaque colonne = 1 vecteur propre)
    
    ⚠️ Les valeurs propres ne sont pas triées → on les trie du plus grand au plus petit.

    Retourne : (valeurs_propres, vecteurs_propres) triés par ordre décroissant
    """
    valeurs, vecteurs = np.linalg.eig(R)

    # Tri par ordre décroissant (axe le plus informatif en premier)
    ordre = np.argsort(valeurs)[::-1]
    valeurs_triees  = valeurs[ordre]
    vecteurs_tries  = vecteurs[:, ordre]

    return valeurs_triees, vecteurs_tries


# =============================================================
# ÉTAPE 4 : Vérification Rv = λv
# =============================================================
def verifier_vecteur_propre(A, valeurs_propres, vecteurs_propres):
    """
    Vérifie que chaque vecteur propre v satisfait bien A·v = λ·v.
    
    Comment ça marche ?
    ───────────────────
    np.allclose(A @ v, λ * v) compare les deux membres avec une tolérance
    numérique (car les calculs flottants ne sont jamais exactement égaux).
    
    Retourne True si la vérification passe pour TOUS les axes.
    """
    print("\n📋 VÉRIFICATION A·v = λ·v :")
    print(f"{'Axe':<6} {'λ':>10} {'Vérifié ?':>12}")
    print("-" * 32)
    tous_valides = True
    for i in range(len(valeurs_propres)):
        v   = vecteurs_propres[:, i]
        lam = valeurs_propres[i]
        ok  = np.allclose(A @ v, lam * v)
        if not ok:
            tous_valides = False
        print(f"F{i+1:<5} {lam:>10.4f} {'✅ OK' if ok else '❌ ERREUR':>12}")
    print(f"\n→ Tous vecteurs valides : {'✅ OUI' if tous_valides else '❌ NON'}")
    return tous_valides


# =============================================================
# ÉTAPE 5 : Tableau des inerties (taux d'inertie)
# =============================================================
def tableau_inerties(valeurs_propres):
    """
    Construit le tableau : valeurs propres | taux d'inertie | taux cumulés.
    
    Définitions :
    ─────────────
    - Taux d'inertie de l'axe k  = λk / Σλ   → % de variance expliquée par Fk
    - Taux cumulé                = Σ(λ1..λk) / Σλ → % cumulé jusqu'à l'axe k
    
    np.cumsum([a, b, c]) = [a, a+b, a+b+c]
    → Très utile pour savoir combien d'axes retenir pour atteindre 70-80% de variance.

    Retourne : DataFrame pandas
    """
    total = np.sum(valeurs_propres)
    taux        = valeurs_propres / total
    taux_cumule = np.cumsum(taux)          # cumul progressif

    df = pd.DataFrame({
        "Valeurs propres" : np.round(valeurs_propres, 4),
        "Taux d'inertie" : np.round(taux * 100, 2),
        "Taux cumulés (%)" : np.round(taux_cumule * 100, 2)
    }, index=[f"F{i+1}" for i in range(len(valeurs_propres))])

    return df, taux, taux_cumule


# =============================================================
# ÉTAPE 6 : Choix du nombre d'axes (règles Kaiser + coude)
# =============================================================
def choisir_axes(valeurs_propres, taux_cumule, seuil=0.75):
    """
    Détermine le nombre d'axes à retenir selon deux critères :
    
    1️⃣  Règle de Kaiser     : retenir λ > 1  (axe plus informatif que 1 variable seule)
    2️⃣  Règle du seuil      : retenir les axes jusqu'à atteindre `seuil`% de variance cumulée
    
    Retourne : nombre d'axes recommandés
    """
    kaiser = np.sum(valeurs_propres >= 1.0)
    seuil_axes = np.argmax(taux_cumule >= seuil) + 1
    nb_axes = max(kaiser, seuil_axes, 2)   # au minimum 2 pour visualisation 2D
    print(f"\n🔍 Critère Kaiser (λ≥1)       → {kaiser} axes")
    print(f"🔍 Critère seuil {seuil*100:.0f}%          → {seuil_axes} axes")
    print(f"✅ Nombre d'axes retenus       → {nb_axes} axes")
    return nb_axes


# =============================================================
# ÉTAPE 7 : Axes factoriels (vecteurs propres retenus)
# =============================================================
def afficher_axes_factoriels(vecteurs_propres, nb_axes, sports):
    """
    Affiche les vecteurs propres (axes factoriels) dans un tableau.
    
    Interprétation :
    ─────────────────
    Chaque colonne = un axe factoriel Fk.
    Chaque valeur  = corrélation entre la variable (sport) et l'axe.
    Une valeur |proche de 1| → le sport est bien représenté sur cet axe.

    Retourne : DataFrame des axes factoriels
    """
    cols_toutes   = [f"F{i+1}" for i in range(vecteurs_propres.shape[1])]
    cols_retenues = [f"F{i+1}" for i in range(nb_axes)]

    df = pd.DataFrame(
        np.round(vecteurs_propres, 4),
        index=sports,
        columns=cols_toutes
    )
    # Mise en évidence des axes retenus
    print(f"\n📊 Axes factoriels (*** = axes retenus) :")
    print(df.to_string())
    print(f"\n→ Axes retenus pour l'analyse : {cols_retenues}")
    return df[cols_retenues]


# =============================================================
# ÉTAPE 8 : Projections des individus (coordonnées factorielles)
# =============================================================
def projeter_individus(Z, vecteurs_propres, nb_axes, villes):
    """
    Projette les individus (villes) sur les axes factoriels.
    
    Comment ?
    ─────────
    F = Z × U   où U = matrice des vecteurs propres (colonnes)
    
    Chaque ligne de F = coordonnées d'une ville dans le nouvel espace.
    On retient seulement les `nb_axes` premières colonnes.
    
    Retourne : DataFrame des projections (individus × axes retenus)
    """
    F_tous  = Z @ vecteurs_propres                    # toutes les projections
    F_reduit = F_tous[:, :nb_axes]                    # uniquement les axes retenus

    cols = [f"F{i+1}" for i in range(nb_axes)]
    df = pd.DataFrame(np.round(F_reduit, 4), index=villes, columns=cols)
    return df, F_reduit


# =============================================================
# ÉTAPE 9 : Graphe Scree Plot (coude)
# =============================================================
def tracer_scree_plot(valeurs_propres, nb_axes):
    """
    Représente graphiquement les valeurs propres (Scree Plot / graphe des éboulis).
    
    Analyse du graphe :
    ───────────────────
    - On cherche le "coude" : la cassure dans la courbe.
    - Les axes avant le coude capturent l'essentiel de l'information.
    - Les axes après le coude apportent peu (bruit).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("ACP Normée – Analyse des valeurs propres", fontsize=14, fontweight='bold')

    x = np.arange(1, len(valeurs_propres) + 1)

    # --- Graphe 1 : Scree Plot ---
    ax1 = axes[0]
    ax1.plot(x, valeurs_propres, marker='o', color='steelblue', linewidth=2, markersize=8)
    ax1.axhline(y=1, color='red', linestyle='--', linewidth=1.5, label='Seuil Kaiser (λ=1)')
    for i in range(nb_axes):
        ax1.scatter(x[i], valeurs_propres[i], color='orange', s=150, zorder=5)
    ax1.set_xlabel("Numéro de l'axe", fontsize=11)
    ax1.set_ylabel("Valeur propre (λ)", fontsize=11)
    ax1.set_title("Scree Plot (Graphe des éboulis)", fontsize=12)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"F{i}" for i in x])

    # --- Graphe 2 : Taux cumulés ---
    total = np.sum(valeurs_propres)
    taux_cum = np.cumsum(valeurs_propres / total) * 100
    ax2 = axes[1]
    ax2.bar(x, valeurs_propres / total * 100, color='steelblue', alpha=0.6, label="Taux individuel")
    ax2.plot(x, taux_cum, marker='s', color='darkorange', linewidth=2, markersize=8, label="Taux cumulé")
    ax2.axhline(y=75, color='green', linestyle='--', linewidth=1.5, label='Seuil 75%')
    ax2.set_xlabel("Numéro de l'axe", fontsize=11)
    ax2.set_ylabel("Variance expliquée (%)", fontsize=11)
    ax2.set_title("Taux d'inertie et cumulé", fontsize=12)
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"F{i}" for i in x])

    plt.tight_layout()
    plt.savefig("scree_plot.png", dpi=150, bbox_inches='tight')  # sauvegarde dans le dossier courant
    plt.show()
    print("✅ Graphe sauvegardé : scree_plot.png")


# =============================================================
# ÉTAPE 10 : Visualisation des individus dans le plan factoriel
# =============================================================
def tracer_plan_factoriel(F_df, villes, nb_axes):
    """
    Représente les individus (villes) dans le plan F1-F2.
    
    Interprétation :
    ─────────────────
    - Villes proches = profils sportifs similaires
    - Villes éloignées = profils très différents
    - Position par rapport aux axes → type de pratique dominante
    """
    if nb_axes < 2:
        print("⚠️ Besoin d'au moins 2 axes pour une visualisation 2D.")
        return

    fig, ax = plt.subplots(figsize=(11, 8))

    # Fond et titre
    ax.set_facecolor('#f8f9fa')
    ax.set_title("Plan factoriel F1 - F2\nProjection des villes", fontsize=14, fontweight='bold', pad=15)

    # Axes (lignes centrales)
    ax.axhline(0, color='gray', linewidth=1.2, linestyle='-')
    ax.axvline(0, color='gray', linewidth=1.2, linestyle='-')

    # Points et labels
    couleurs = plt.cm.tab20(np.linspace(0, 1, len(villes)))
    for i, ville in enumerate(villes):
        x_coord = F_df.iloc[i, 0]
        y_coord = F_df.iloc[i, 1]
        ax.scatter(x_coord, y_coord, color=couleurs[i], s=100, zorder=5)
        ax.annotate(
            ville,
            (x_coord, y_coord),
            textcoords="offset points",
            xytext=(8, 5),
            fontsize=9,
            color=couleurs[i],
            fontweight='bold'
        )

    ax.set_xlabel(f"F1 ({F_df.columns[0]})", fontsize=12)
    ax.set_ylabel(f"F2 ({F_df.columns[1]})", fontsize=12)
    ax.grid(alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig("plan_factoriel.png", dpi=150, bbox_inches='tight')  # sauvegarde dans le dossier courant
    plt.show()
    print("✅ Graphe sauvegardé : plan_factoriel.png")


# =============================================================
# ÉTAPE 11 : Cercle de corrélation
# =============================================================
def tracer_cercle_correlation(vecteurs_propres, valeurs_propres, sports):
    """
    Représente les VARIABLES (sports) dans le plan factoriel F1-F2.

    Comment on calcule les coordonnées ?
    ──────────────────────────────────────
    La corrélation entre la variable j et l'axe Fk est :
        coord(j, Fk) = vecteur_propre[j, k] × sqrt(λk)

    Pourquoi multiplier par sqrt(λk) ?
    → Pour ramener les vecteurs propres à l'échelle des corrélations (entre -1 et +1)
    → Un vecteur qui touche le cercle = variable parfaitement représentée

    Interprétation :
    ─────────────────
    - Variable proche du cercle   → bien représentée sur ce plan
    - Variable proche du centre   → mal représentée (regarder d'autres axes)
    - Variables proches entre elles → corrélées positivement
    - Variables opposées (180°)   → corrélées négativement
    - Variables perpendiculaires  → non corrélées
    """
    # Calcul des coordonnées de corrélation
    # coord_j_Fk = u[j,k] * sqrt(λk)
    coords = np.zeros((len(sports), 2))
    for k in range(2):
        coords[:, k] = vecteurs_propres[:, k] * np.sqrt(valeurs_propres[k])

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor('#f8f9fa')

    # Cercle unité
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), color='steelblue',
            linewidth=1.5, linestyle='--', alpha=0.6)

    # Cercle intérieur (50%)
    ax.plot(0.5 * np.cos(theta), 0.5 * np.sin(theta), color='lightgray',
            linewidth=1, linestyle=':', alpha=0.5)

    # Axes centraux
    ax.axhline(0, color='gray', linewidth=1)
    ax.axvline(0, color='gray', linewidth=1)

    # Flèches et labels pour chaque variable
    couleurs_sports = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    for j, sport in enumerate(sports):
        x_c = coords[j, 0]
        y_c = coords[j, 1]

        # Flèche depuis l'origine
        ax.annotate("",
            xy=(x_c, y_c),
            xytext=(0, 0),
            arrowprops=dict(
                arrowstyle="->",
                color=couleurs_sports[j],
                lw=2.2
            )
        )

        # Label avec décalage intelligent
        offset_x = 0.05 if x_c >= 0 else -0.05
        offset_y = 0.05 if y_c >= 0 else -0.05
        ax.text(x_c + offset_x, y_c + offset_y, sport,
                fontsize=11, fontweight='bold',
                color=couleurs_sports[j],
                ha='center', va='center')

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel(f"F1  ({valeurs_propres[0]/np.sum(valeurs_propres)*100:.1f}%)",
                  fontsize=12, fontweight='bold')
    ax.set_ylabel(f"F2  ({valeurs_propres[1]/np.sum(valeurs_propres)*100:.1f}%)",
                  fontsize=12, fontweight='bold')
    ax.set_title("Cercle de Corrélation\nVariables dans le plan F1-F2",
                 fontsize=13, fontweight='bold', pad=15)
    ax.grid(alpha=0.2, linestyle='--')
    ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig("cercle_correlation.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Graphe sauvegardé : cercle_correlation.png")

    # Afficher le tableau des coordonnées
    df_coords = pd.DataFrame(
        np.round(coords, 4),
        index=sports,
        columns=["Coord F1", "Coord F2"]
    )
    df_coords["Qualité (cos²)"] = np.round(coords[:, 0]**2 + coords[:, 1]**2, 4)
    print("\nCoordonnées des variables sur le cercle :")
    print(df_coords.to_string())
    return df_coords


# =============================================================
# ÉTAPE 12 : Graphe combiné (individus + cercle côte à côte)
# =============================================================
def tracer_graphe_combine(F_df, vecteurs_propres, valeurs_propres, villes, sports):
    """
    Affiche côte à côte :
    - Gauche : plan factoriel des INDIVIDUS (villes)
    - Droite : cercle de corrélation des VARIABLES (sports)

    Cela permet de lire les deux graphes ensemble pour interpréter
    quelles villes pratiquent quels sports.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle("ACP Normée — Plan Factoriel F1-F2",
                 fontsize=15, fontweight='bold', y=1.01)

    # ── GAUCHE : individus ────────────────────────────────────
    ax1.set_facecolor('#f8f9fa')
    ax1.set_title("Projection des Individus (Villes)", fontsize=12, fontweight='bold')
    ax1.axhline(0, color='gray', linewidth=1)
    ax1.axvline(0, color='gray', linewidth=1)

    couleurs_v = plt.cm.tab20(np.linspace(0, 1, len(villes)))
    for i, ville in enumerate(villes):
        xv = F_df.iloc[i, 0]
        yv = F_df.iloc[i, 1]
        ax1.scatter(xv, yv, color=couleurs_v[i], s=120, zorder=5)
        ax1.annotate(ville, (xv, yv),
                     textcoords="offset points", xytext=(7, 4),
                     fontsize=8.5, color=couleurs_v[i], fontweight='bold')

    ax1.set_xlabel(f"F1 ({valeurs_propres[0]/np.sum(valeurs_propres)*100:.1f}%)", fontsize=11)
    ax1.set_ylabel(f"F2 ({valeurs_propres[1]/np.sum(valeurs_propres)*100:.1f}%)", fontsize=11)
    ax1.grid(alpha=0.3, linestyle='--')

    # ── DROITE : cercle de corrélation ───────────────────────
    coords = np.zeros((len(sports), 2))
    for k in range(2):
        coords[:, k] = vecteurs_propres[:, k] * np.sqrt(valeurs_propres[k])

    theta = np.linspace(0, 2 * np.pi, 300)
    ax2.plot(np.cos(theta), np.sin(theta), color='steelblue',
             linewidth=1.5, linestyle='--', alpha=0.6)
    ax2.axhline(0, color='gray', linewidth=1)
    ax2.axvline(0, color='gray', linewidth=1)

    couleurs_s = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    for j, sport in enumerate(sports):
        xc = coords[j, 0]
        yc = coords[j, 1]
        ax2.annotate("", xy=(xc, yc), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="->", color=couleurs_s[j], lw=2.2))
        ox = 0.06 if xc >= 0 else -0.06
        oy = 0.06 if yc >= 0 else -0.06
        ax2.text(xc + ox, yc + oy, sport,
                 fontsize=10, fontweight='bold',
                 color=couleurs_s[j], ha='center', va='center')

    ax2.set_xlim(-1.25, 1.25)
    ax2.set_ylim(-1.25, 1.25)
    ax2.set_xlabel(f"F1 ({valeurs_propres[0]/np.sum(valeurs_propres)*100:.1f}%)", fontsize=11)
    ax2.set_ylabel(f"F2 ({valeurs_propres[1]/np.sum(valeurs_propres)*100:.1f}%)", fontsize=11)
    ax2.set_title("Cercle de Corrélation (Variables)", fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.2, linestyle='--')
    ax2.set_aspect('equal')

    plt.tight_layout()
    plt.savefig("graphe_combine.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Graphe sauvegardé : graphe_combine.png")


# =============================================================
# PROGRAMME PRINCIPAL
# =============================================================
def main():
    print("=" * 60)
    print("   ACP NORMÉE – TP2 Analyse des Données")
    print("=" * 60)

    # ── 1. Normalisation ─────────────────────────────────────
    print("\n📌 ÉTAPE 1 : Normalisation des données")
    Z, scaler = normaliser_donnees(X_brut)
    df_Z = pd.DataFrame(np.round(Z, 4), index=VILLES, columns=SPORTS)
    print(df_Z)

    # ── 2. Matrice de corrélation ─────────────────────────────
    print("\n📌 ÉTAPE 2 : Matrice de corrélation R")
    R = calculer_matrice_correlation(Z)
    df_R = pd.DataFrame(np.round(R, 4), index=SPORTS, columns=SPORTS)
    print(df_R)

    # ── 3. Valeurs & vecteurs propres ─────────────────────────
    print("\n📌 ÉTAPE 3 : Décomposition spectrale de R")
    valeurs_propres, vecteurs_propres = decomposition_spectrale(R)
    print(f"\nValeurs propres (triées) :\n{np.round(valeurs_propres, 4)}")
    print(f"\nVecteurs propres (colonnes) :\n{np.round(vecteurs_propres, 4)}")

    # ── 4. Vérification Rv = λv ───────────────────────────────
    print("\n📌 ÉTAPE 4 : Vérification Rv = λv")
    verifier_vecteur_propre(R, valeurs_propres, vecteurs_propres)

    # ── 5. Tableau des inerties ───────────────────────────────
    print("\n📌 ÉTAPE 5 : Tableau des inerties")
    df_inertie, taux, taux_cumule = tableau_inerties(valeurs_propres)
    print(df_inertie.to_string())

    # ── 6. Choix des axes ─────────────────────────────────────
    print("\n📌 ÉTAPE 6 : Choix du nombre d'axes")
    nb_axes = choisir_axes(valeurs_propres, taux_cumule, seuil=0.75)

    # ── 7. Scree Plot ─────────────────────────────────────────
    print("\n📌 ÉTAPE 7 : Scree Plot")
    tracer_scree_plot(valeurs_propres, nb_axes)

    # ── 8. Axes factoriels ────────────────────────────────────
    print("\n📌 ÉTAPE 8 : Axes factoriels retenus")
    df_axes = afficher_axes_factoriels(vecteurs_propres, nb_axes, SPORTS)
    print("\n→ Axes retenus :")
    print(df_axes.to_string())

    # ── 9. Projections des individus ──────────────────────────
    print("\n📌 ÉTAPE 9 : Coordonnées factorielles des villes")
    df_proj, F_reduit = projeter_individus(Z, vecteurs_propres, nb_axes, VILLES)
    print(df_proj.to_string())

    # ── 10. Plan factoriel ────────────────────────────────────
    print("\n📌 ÉTAPE 10 : Visualisation du plan factoriel F1-F2")
    tracer_plan_factoriel(df_proj, VILLES, nb_axes)

    # ── 11. Cercle de corrélation ─────────────────────────────
    print("\n📌 ÉTAPE 11 : Cercle de corrélation des variables")
    df_coords = tracer_cercle_correlation(vecteurs_propres, valeurs_propres, SPORTS)

    # ── 12. Graphe combiné (individus + cercle côte à côte) ───
    print("\n📌 ÉTAPE 12 : Graphe combiné")
    tracer_graphe_combine(df_proj, vecteurs_propres, valeurs_propres, VILLES, SPORTS)

    print("\n" + "=" * 60)
    print("   ✅ ACP terminée avec succès !")
    print("=" * 60)


if __name__ == "__main__":
    main()