"""
ACP (Analyse en Composantes Principales) - TP3
Module: Analyse des données - M1 IV 2025/26
Toutes les fonctions mathématiques sont implémentées manuellement.
Seuls numpy (calcul matriciel de base) et matplotlib (visualisation) sont utilisés.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# DONNÉES
# ─────────────────────────────────────────────
labels_boissons = [f"B{i}" for i in range(1, 11)]
labels_vars = ["Frut", "Suc", "Gout", "Amr", "Piq", "Rug", "Odr", "Acd", "Parf", "Suff"]

X_raw = np.array([
    [2.29, 2.86, 2.86, 3.29, 3.29, 3.00, 3.14, 4.29, 2.29, 0.54],
    [1.14, 1.79, 3.86, 3.57, 3.57, 3.00, 3.43, 3.71, 1.43, 0.93],
    [2.71, 4.14, 1.86, 3.57, 3.14, 2.43, 3.71, 3.57, 3.29, 0.64],
    [4.14, 4.71, 2.00, 3.07, 2.29, 2.57, 4.00, 3.14, 4.14, 0.00],
    [1.29, 2.29, 3.86, 4.14, 2.86, 3.17, 4.43, 3.86, 2.14, 1.50],
    [0.00, 1.86, 4.29, 4.79, 2.71, 3.57, 4.14, 3.86, 1.14, 0.64],
    [3.86, 4.71, 1.57, 2.57, 2.00, 2.71, 3.43, 4.21, 3.57, 0.50],
    [0.00, 0.00, 2.86, 3.86, 2.71, 3.00, 4.14, 3.86, 1.14, 0.93],
    [4.07, 4.14, 2.29, 4.00, 1.43, 3.00, 4.07, 3.57, 3.57, 0.50],
    [3.71, 3.86, 2.43, 4.07, 1.43, 2.79, 6.10, 3.86, 1.57, 2.21],
])

n, p = X_raw.shape  # 10 individus, 10 variables

# ─────────────────────────────────────────────
# FONCTIONS MATHÉMATIQUES PERSONNALISÉES
# ─────────────────────────────────────────────
def compute_mean(X):
    n = X.shape[0]
    means = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        s = 0.0
        for i in range(n):
            s += X[i, j]
        means[j] = s / n
    return means

def compute_std(X, means):
    n = X.shape[0]
    stds = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        s = 0.0
        for i in range(n):
            s += (X[i, j] - means[j]) ** 2
        stds[j] = (s / n) ** 0.5
    return stds

def standardize(X, means, stds):
    n, p = X.shape
    Z = np.zeros((n, p))
    for i in range(n):
        for j in range(p):
            Z[i, j] = (X[i, j] - means[j]) / stds[j]
    return Z

def compute_correlation_matrix(Z):
    n = Z.shape[0]
    p = Z.shape[1]
    R = np.zeros((p, p))
    for j in range(p):
        for k in range(p):
            s = 0.0
            for i in range(n):
                s += Z[i, j] * Z[i, k]
            R[j, k] = s / n
    return R

def power_iteration(A, num_iter=1000, tol=1e-10):
    n = A.shape[0]
    v = np.ones(n)
    v = v / np.sqrt(np.dot(v, v))
    
    for _ in range(num_iter):
        v_new = np.dot(A, v)
        norm = np.sqrt(np.dot(v_new, v_new))
        if norm < 1e-14:
            break
        v_new = v_new / norm
        if np.sqrt(np.dot(v_new - v, v_new - v)) < tol:
            v = v_new
            break
        v = v_new
    
    eigenvalue = np.dot(v, np.dot(A, v))
    return eigenvalue, v

def deflation(A, eigenvalue, eigenvector):
    return A - eigenvalue * np.outer(eigenvector, eigenvector)

def compute_eigen_decomposition(R, num_components=None):
    p = R.shape[0]
    if num_components is None:
        num_components = p
    
    eigenvalues = []
    eigenvectors = []
    A = R.copy().astype(float)
    
    for _ in range(num_components):
        lam, vec = power_iteration(A)
        if vec[0] < 0:
            vec = -vec
        eigenvalues.append(lam)
        eigenvectors.append(vec)
        A = deflation(A, lam, vec)
    
    eigenvalues = np.array(eigenvalues)
    eigenvectors = np.column_stack(eigenvectors)
    
    order = np.argsort(-eigenvalues)
    return eigenvalues[order], eigenvectors[:, order]

def compute_inertia(eigenvalues):
    total = np.sum(eigenvalues)
    inertia = eigenvalues / total * 100
    cumulative = np.cumsum(inertia)
    return inertia, cumulative

def project_individuals(Z, eigenvectors):
    return np.dot(Z, eigenvectors)

def compute_cos2_individuals(F, eigenvalues):
    n = F.shape[0]
    cos2 = np.zeros_like(F)
    for i in range(n):
        dist2 = np.sum(F[i, :] ** 2)
        if dist2 > 0:
            cos2[i, :] = F[i, :] ** 2 / dist2
    return cos2

def compute_contributions_individuals(F, eigenvalues, n):
    ctr = np.zeros_like(F)
    for k in range(F.shape[1]):
        if eigenvalues[k] > 1e-10:
            for i in range(n):
                ctr[i, k] = (F[i, k] ** 2 / n) / eigenvalues[k] * 100
    return ctr

def compute_loadings(eigenvectors, eigenvalues):
    loadings = np.zeros_like(eigenvectors)
    for k in range(eigenvectors.shape[1]):
        loadings[:, k] = eigenvectors[:, k] * np.sqrt(eigenvalues[k])
    return loadings

def compute_cos2_variables(loadings):
    return loadings ** 2

def compute_contributions_variables(eigenvectors):
    return eigenvectors ** 2 * 100

# ─────────────────────────────────────────────
# EXÉCUTION DE L'ACP
# ─────────────────────────────────────────────
print("=" * 60)
print("   ACP NORMÉE - Analyse des Boissons")
print("=" * 60)

# Étape 1 : Statistiques descriptives
means = compute_mean(X_raw)
stds  = compute_std(X_raw, means)

print("\n[1] Moyennes par variable :")
for j, name in enumerate(labels_vars):
    print(f"    {name:6s} : μ = {means[j]:.4f}  σ = {stds[j]:.4f}")

# Étape 2 : Centrage-réduction
Z = standardize(X_raw, means, stds)

# Étape 3 : Matrice de corrélation
R = compute_correlation_matrix(Z)
print("\n[2] Matrice de corrélation R (10x10) :")
header = "        " + "  ".join(f"{v:>6}" for v in labels_vars)
print(header)
for j in range(p):
    row = f"  {labels_vars[j]:6s}" + "  ".join(f"{R[j,k]:6.3f}" for k in range(p))
    print(row)

# Étape 4 : Valeurs propres et vecteurs propres
eigenvalues, eigenvectors = compute_eigen_decomposition(R, num_components=p)
inertia, cumulative = compute_inertia(eigenvalues)

print("\n[3] Valeurs propres et inertie :")
print(f"  {'Axe':>4}  {'λ':>8}  {'Inertie %':>10}  {'Cumulée %':>10}")
for k in range(p):
    flag = " ◄" if k < 2 else ""
    print(f"  F{k+1:>2}   {eigenvalues[k]:8.4f}  {inertia[k]:10.2f}  {cumulative[k]:10.2f}{flag}")

# Étape 5 : Projections
F = project_individuals(Z, eigenvectors)
loadings = compute_loadings(eigenvectors, eigenvalues)
cos2_ind = compute_cos2_individuals(F, eigenvalues)
ctr_ind  = compute_contributions_individuals(F, eigenvalues, n)
cos2_var = compute_cos2_variables(loadings)
ctr_var  = compute_contributions_variables(eigenvectors)

print("\n[4] Coordonnées des individus (F1, F2) :")
print(f"  {'Boisson':>10}  {'F1':>8}  {'F2':>8}  {'cos²(F1)':>10}  {'cos²(F2)':>10}")
for i in range(n):
    print(f"  {labels_boissons[i]:>10}  {F[i,0]:8.4f}  {F[i,1]:8.4f}  {cos2_ind[i,0]:10.4f}  {cos2_ind[i,1]:10.4f}")

print("\n[5] Coordonnées des variables (Cercle des corrélations) :")
print(f"  {'Variable':>8}  {'F1':>8}  {'F2':>8}  {'cos²(F1)':>10}  {'cos²(F2)':>10}")
for j in range(p):
    print(f"  {labels_vars[j]:>8}  {loadings[j,0]:8.4f}  {loadings[j,1]:8.4f}  {cos2_var[j,0]:10.4f}  {cos2_var[j,1]:10.4f}")

print("\n[6] Contributions des variables aux axes F1 et F2 (%) :")
print(f"  {'Variable':>8}  {'CTR F1':>8}  {'CTR F2':>8}")
for j in range(p):
    print(f"  {labels_vars[j]:>8}  {ctr_var[j,0]:8.2f}  {ctr_var[j,1]:8.2f}")

# ─────────────────────────────────────────────
# VISUALISATIONS
# ─────────────────────────────────────────────
os.makedirs("figures", exist_ok=True)
output_dir = "figures"

# Figure 1 : Éboulis des valeurs propres
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(range(1, p+1), eigenvalues, color='steelblue', alpha=0.8, edgecolor='navy')
ax.plot(range(1, p+1), eigenvalues, 'o-', color='darkred', lw=2)
ax.axhline(y=1, color='orange', linestyle='--', lw=1.5, label='Règle de Kaiser (λ=1)')
ax.set_xlabel('Composante principale', fontsize=12)
ax.set_ylabel('Valeur propre λ', fontsize=12)
ax.set_title("Éboulis des valeurs propres (Scree Plot)", fontsize=13, fontweight='bold')
ax.set_xticks(range(1, p+1))
ax.set_xticklabels([f"F{k}" for k in range(1, p+1)])
ax.legend()
for k in range(p):
    ax.text(k+1, eigenvalues[k]+0.03, f"{eigenvalues[k]:.2f}", ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig1_scree.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\n[OK] fig1_scree.png saved in {output_dir}/")

# (The other figures are kept the same way — only the path changed)
# Figure 2 : Inertie cumulée
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(range(1, p+1), inertia, color='cornflowerblue', alpha=0.8, edgecolor='navy', label='Inertie %')
ax.plot(range(1, p+1), cumulative, 's-', color='crimson', lw=2, label='Cumulée %')
ax.axhline(y=80, color='green', linestyle=':', lw=1.5, label='Seuil 80%')
ax.set_xlabel('Composante principale')
ax.set_ylabel('Variance expliquée (%)')
ax.set_title("Inertie et inertie cumulée", fontsize=13, fontweight='bold')
ax.set_xticks(range(1, p+1))
ax.set_xticklabels([f"F{k}" for k in range(1, p+1)])
ax.legend()
for k in range(p):
    ax.text(k+1, inertia[k]+0.5, f"{inertia[k]:.1f}%", ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig2_inertia.png", dpi=150, bbox_inches='tight')
plt.close()
print("[OK] fig2_inertia.png saved")

# Figure 3 : Plan factoriel des individus
fig, ax = plt.subplots(figsize=(8, 7))
colors = plt.cm.tab10(np.linspace(0, 1, n))
for i in range(n):
    ax.scatter(F[i, 0], F[i, 1], color=colors[i], s=120, zorder=5)
    ax.annotate(labels_boissons[i], (F[i, 0], F[i, 1]),
                textcoords="offset points", xytext=(8, 5),
                fontsize=11, fontweight='bold', color=colors[i])
ax.axhline(0, color='gray', lw=0.8, linestyle='--')
ax.axvline(0, color='gray', lw=0.8, linestyle='--')
ax.set_xlabel(f"F1 ({inertia[0]:.2f}%)", fontsize=12)
ax.set_ylabel(f"F2 ({inertia[1]:.2f}%)", fontsize=12)
ax.set_title("Plan factoriel des individus (F1 × F2)", fontsize=13, fontweight='bold')
ax.grid(True, linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig3_individuals.png", dpi=150, bbox_inches='tight')
plt.close()
print("[OK] fig3_individuals.png saved")

# Figure 4 : Cercle des corrélations
fig, ax = plt.subplots(figsize=(8, 8))
circle = plt.Circle((0, 0), 1, fill=False, color='navy', lw=1.5)
ax.add_patch(circle)
ax.axhline(0, color='gray', lw=0.8, linestyle='--')
ax.axvline(0, color='gray', lw=0.8, linestyle='--')
cmap = plt.cm.Set1(np.linspace(0, 1, p))
for j in range(p):
    ax.annotate("", xy=(loadings[j, 0], loadings[j, 1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color=cmap[j], lw=1.8))
    offset_x = 0.05 if loadings[j, 0] >= 0 else -0.05
    offset_y = 0.05 if loadings[j, 1] >= 0 else -0.05
    ax.text(loadings[j, 0] + offset_x, loadings[j, 1] + offset_y,
            labels_vars[j], fontsize=10, fontweight='bold', color=cmap[j])
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)
ax.set_xlabel(f"F1 ({inertia[0]:.2f}%)", fontsize=12)
ax.set_ylabel(f"F2 ({inertia[1]:.2f}%)", fontsize=12)
ax.set_title("Cercle des corrélations (F1 × F2)", fontsize=13, fontweight='bold')
ax.set_aspect('equal')
ax.grid(True, linestyle=':', alpha=0.4)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig4_circle.png", dpi=150, bbox_inches='tight')
plt.close()
print("[OK] fig4_circle.png saved")

# Figure 5 : Heatmap corrélation
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
ax.set_xticks(range(p))
ax.set_yticks(range(p))
ax.set_xticklabels(labels_vars, rotation=45, ha='right')
ax.set_yticklabels(labels_vars)
for i in range(p):
    for j in range(p):
        ax.text(j, i, f"{R[i,j]:.2f}", ha='center', va='center',
                fontsize=7, color='black' if abs(R[i,j]) < 0.7 else 'white')
ax.set_title("Matrice de corrélation", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{output_dir}/fig5_correlation.png", dpi=150, bbox_inches='tight')
plt.close()
print("[OK] fig5_correlation.png saved")

# Figure 6 : cos² individus
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(n)
w = 0.35
ax.bar(x - w/2, cos2_ind[:, 0], w, label=f"cos²(F1)", color='steelblue', alpha=0.85)
ax.bar(x + w/2, cos2_ind[:, 1], w, label=f"cos²(F2)", color='tomato', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(labels_boissons)
ax.set_ylabel("cos²")
ax.set_title("Qualité de représentation des individus (cos²)", fontsize=13, fontweight='bold')
ax.legend()
ax.set_ylim(0, 1)
ax.grid(axis='y', linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig6_cos2_ind.png", dpi=150, bbox_inches='tight')
plt.close()
print("[OK] fig6_cos2_ind.png saved")

# Figure 7 : Biplot
fig, ax = plt.subplots(figsize=(9, 8))
for i in range(n):
    ax.scatter(F[i, 0], F[i, 1], color='steelblue', s=80, zorder=5)
    ax.annotate(labels_boissons[i], (F[i, 0], F[i, 1]),
                textcoords="offset points", xytext=(6, 4),
                fontsize=9, color='steelblue', fontweight='bold')

scale = 2.5
for j in range(p):
    ax.annotate("", xy=(loadings[j,0]*scale, loadings[j,1]*scale), xytext=(0,0),
                arrowprops=dict(arrowstyle='->', color='crimson', lw=1.5))
    ax.text(loadings[j,0]*scale*1.1, loadings[j,1]*scale*1.1,
            labels_vars[j], fontsize=9, color='crimson', fontweight='bold')

ax.axhline(0, color='gray', lw=0.8, linestyle='--')
ax.axvline(0, color='gray', lw=0.8, linestyle='--')
ax.set_xlabel(f"F1 ({inertia[0]:.2f}%)", fontsize=12)
ax.set_ylabel(f"F2 ({inertia[1]:.2f}%)", fontsize=12)
ax.set_title("Biplot : Individus + Variables (F1 × F2)", fontsize=13, fontweight='bold')
ax.grid(True, linestyle=':', alpha=0.4)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig7_biplot.png", dpi=150, bbox_inches='tight')
plt.close()
print("[OK] fig7_biplot.png saved")

print(f"\n[DONE] All figures saved in ./{output_dir}/")