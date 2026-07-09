import numpy as np
import pandas as pd
from itertools import combinations
import matplotlib.pyplot as plt

# =============================
# 1) Déclaration de la matrice X et sa transposée Xt
# =============================
sports = ["H_Ball", "B_Ball", "Tennis", "Gym", "Natation", "F_Ball"]
villes = ["V"+str(i) for i in range(1,21)]

X = np.array([
    [1881.9, 96.8, 14.2, 25.2, 1135.5, 278.3],
    [3369.8, 96.8, 10.8, 51.6, 1331.7, 284.0],
    [4467.4, 138.2, 9.5, 34.2, 2346.1, 312.3],
    [1862.1, 83.2, 8.8, 27.6, 972.6, 203.4],
    [3499.8, 287.0, 11.5, 49.4, 2139.4, 358.0],
    [3903.2, 170.7, 6.3, 42.0, 1935.2, 292.9],
    [2620.7, 129.5, 4.2, 16.8, 1346.0, 131.8],
    [3678.4, 157.0, 6.0, 24.9, 1682.6, 194.2],
    [3840.5, 187.9, 10.2, 39.6, 1859.9, 449.1],
    [2170.2, 140.5, 11.7, 31.1, 1351.1, 256.5],
    [3920.4, 128.0, 7.2, 25.5, 1911.5, 64.1],
    [2599.6, 39.6, 5.5, 19.4, 1050.8, 172.5],
    [2828.5, 211.3, 9.9, 21.8, 1085.0, 209.0],
    [2498.7, 123.2, 7.4, 26.5, 1086.2, 153.5],
    [2685.1, 41.2, 2.3, 10.6, 812.5, 89.8],
    [2739.3, 100.7, 6.6, 22.0, 1270.4, 180.5],
    [1662.1, 81.1, 10.1, 19.1, 872.2, 123.3],
    [2469.9, 142.9, 15.5, 30.9, 1165.5, 335.5],
    [2350.7, 38.7, 2.4, 13.5, 1253.1, 170.0],
    [3177.7, 292.1, 8.0, 34.8, 1400.0, 358.9]
])

df = pd.DataFrame(X, index=villes, columns=sports)
Xt = df.T

print("\n--- Matrice X ---")
print(df)

print("\n--- Matrice transposée Xt ---")
print(Xt)

# =============================
# 2) Liste des individus
# =============================
print("\n--- Liste des individus ---")
print(villes)

# =============================
# 3) Extraire les variables dans des vecteurs
# =============================
print("\n--- Variables extraites (vecteurs) ---")
variables = {sport: df[sport].values for sport in sports}
for sport, vect in variables.items():
    print(f"{sport}: {vect}")

# =============================
# 4) Accéder aux individus 3,11,15,19
# =============================
indices = [2,10,14,18]  # index Python commence à 0
print("\n--- Individus sélectionnés ---")
print(df.iloc[indices])

# =============================
# 5) Mesurer la proximité entre ces individus
# =============================
print("\n--- Distances Euclidiennes entre individus sélectionnés ---")
for i,j in combinations(indices,2):
    dist = np.linalg.norm(X[i] - X[j])
    print(f"Distance entre {villes[i]} et {villes[j]} = {dist:.4f}")

print("\nCommentaire: Les distances élevées indiquent que les pratiques sportives des villes comparées sont très différentes, tandis que les distances faibles indiquent des profils similaires.")

# =============================
# 6) Tableau X(j) avec moyenne, variance, écart-type
# =============================
mean = X.mean(axis=0)
var = X.var(axis=0)
std = X.std(axis=0)

Xj = pd.DataFrame({
    "Moyenne": np.round(mean,4),
    "Variance": np.round(var,4),
    "Ecart-type": np.round(std,4)
}, index=sports)

print("\n--- Tableau X(j) ---")
print(Xj)

# =============================
# 7) Individu moyen
# =============================
print("\n--- Individu moyen ---")
individu_moyen = np.round(mean,4)
print(individu_moyen)

# =============================
# 8) Matrice centrée
# =============================
Y = X - mean
print("\n--- Matrice centrée Y ---")
print(np.round(Y,4))

# =============================
# 9) Fonction calculant la variance
# =============================
def variance_variables(mat):
    return np.round(np.var(mat, axis=0),4)

print("\n--- Variances calculées par fonction ---")
print(variance_variables(X))

# =============================
# 10) Matrice de covariance V
# =============================
m = X.shape[0]
V = (1/m) * (Y.T @ Y)
V_df = pd.DataFrame(np.round(V,4), index=sports, columns=sports)
print("\n--- Matrice de covariance V ---")
print(V_df)

print("\nCommentaire: Les covariances positives montrent que certaines variables augmentent ensemble, les covariances proches de zéro montrent peu de relation.")

# =============================
# 12) Matrice de corrélation R
# =============================
Z = (X - mean)/std
R = (1/m) * (Z.T @ Z)
R_df = pd.DataFrame(np.round(R,4), index=sports, columns=sports)
print("\n--- Matrice de corrélation R ---")
print(R_df)

print("\nCommentaire: Les valeurs proches de 1 indiquent une forte corrélation positive, proches de -1 forte corrélation négative, proches de 0 pas de corrélation.")

# =============================
# 14) Graphiques de dispersion
# =============================
plt.figure(figsize=(10,8))

plt.subplot(221)
plt.scatter(X[:,0], X[:,3], color='b')
plt.xlabel("H_Ball")
plt.ylabel("Gym")
plt.title("X1 (H_Ball) vs X4 (Gym)")

plt.subplot(222)
plt.scatter(X[:,1], X[:,4], color='g')
plt.xlabel("B_Ball")
plt.ylabel("Natation")
plt.title("X2 (B_Ball) vs X5 (Natation)")

plt.subplot(223)
plt.scatter(X[:,2], X[:,5], color='r')
plt.xlabel("Tennis")
plt.ylabel("F_Ball")
plt.title("X3 (Tennis) vs X6 (F_Ball)")

plt.tight_layout()
plt.show()

print("\nCommentaire graphique: On observe la dispersion des villes selon les couples de variables. Des points proches indiquent des profils similaires, tandis que des points éloignés indiquent des différences significatives entre les pratiques sportives des villes.")