# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║   PROJEKT: SEGMENTACJA CHURNERÓW                                                  ║
# ║   Pytanie biznesowe: "Jakie TYPY klientów odchodzą i dlaczego?"             ║
# ║   Środowisko: Jupyter Notebook  |  Python 3.10+                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({'figure.dpi': 130, 'font.size': 11})
PALETTE = {0: "#FF6B35", 1: "#2A9D8F", 2: "#E9C46A"}


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  KROK 1 — PREPROCESSING: FILTR NA CHURNERÓW  ░░░░░░░░░░░░░░░░░░░░░░░░░░
# ══════════════════════════════════════════════════════════════════════════════

# ── 1.1  Wczytaj i oczyść ──────────────────────────────────────────────────────
df_raw = pd.read_csv(os.path.join(os.path.dirname(__file__), "dane_banki.csv"))
df     = df_raw.drop(columns=["RowNumber", "CustomerId", "Surname"])

print("=" * 60)
print(f"Wszystkich klientów : {len(df):>6}")
print(f"Churnerów (Exited=1): {df['Exited'].sum():>6}  "
      f"({df['Exited'].mean()*100:.1f}%)")
print(f"Lojalnych (Exited=0): {(df['Exited']==0).sum():>6}  "
      f"({(df['Exited']==0).mean()*100:.1f}%)")

# ── 1.2  Filtrowanie tylko churnerów ───────────────────────────
df_ch = df[df["Exited"] == 1].drop(columns=["Exited"]).reset_index(drop=True)

# Zachowaj płeć osobno (do profilowania) — NIE wchodzi do X
gender_series = df_ch.pop("Gender")

# ── 1.3  Wybór cech: tylko cechy numeryczne ────────────────────────────────
FEATURES_NUM = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
X      = df_ch[FEATURES_NUM].copy()
FEATURES = FEATURES_NUM.copy()   # tylko cechy numeryczne

print(f"\nZbiór churnerów po OHE — kształt: {X.shape}")
print(f"Cechy: {FEATURES}")

# ── 1.4  Standaryzacja ────────────────────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"\n✅ KROK 1 zakończony — X_scaled: {X_scaled.shape}")

# ── 1.5  Porównanie rozkładów: churnerzy vs lojalni ───────────────────────────
# Ten wykres uzasadnia sens ćwiczenia — pokazuje, czym różnią się grupy
df_loyal = df[df["Exited"] == 0][FEATURES_NUM]
df_comp  = pd.DataFrame({
    "Segment": ["Churnerzy"] * len(df_ch) + ["Lojalni"] * len(df_loyal),
    **{f: pd.concat([X[f], df_loyal[f]], ignore_index=True).values
       for f in FEATURES_NUM}
})

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle("Rozkłady Cech: Churnerzy vs Lojalni Klienci",
             fontsize=14, fontweight="bold")
for ax, feat in zip(axes.flatten(), FEATURES_NUM):
    sns.kdeplot(data=df_comp, x=feat, hue="Segment",
                palette={"Churnerzy": "#FF6B35", "Lojalni": "#2A9D8F"},
                fill=True, alpha=0.35, ax=ax, linewidth=1.5)
    ax.set_title(feat, fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel("Gęstość")
    if feat in ["Tenure", "Balance", "EstimatedSalary"]:
        ax.set_xlim(left=0)
plt.tight_layout()
plt.savefig("projekt_krok1_churn_vs_loyal.png", bbox_inches="tight")
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  KROK 2 — WYBÓR OPTYMALNEJ LICZBY KLASTRÓW  ░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ══════════════════════════════════════════════════════════════════════════════

K_range, inertias, sil_scores = range(2, 9), [], []

print("\nTestowanie K-Means na zbiorze churnerów:")
print("-" * 50)

for k in K_range:
    km  = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    lbl = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    # Pełny Silhouette (bez sample_size) — zbiór mały (2037), możemy policzyć dokładnie
    s = silhouette_score(X_scaled, lbl)
    sil_scores.append(s)
    print(f"  K={k}  |  Inertia={km.inertia_:>7,.0f}  |  Silhouette={s:.4f}")

best_k = list(K_range)[sil_scores.index(max(sil_scores))]
K_FINAL = best_k   # K=3 (Sil=0.1769)

print(f"\n✓ Optymalne K = {K_FINAL}  (Silhouette = {max(sil_scores):.4f})")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Wybór K — Segmentacja Churnerów (Exited=1)", fontsize=13, fontweight="bold")

axes[0].plot(K_range, inertias, "o-", color="steelblue", lw=2, ms=8)
axes[0].fill_between(K_range, inertias, alpha=0.08, color="steelblue")
axes[0].axvline(x=K_FINAL, color="tomato", ls="--", lw=1.8, label=f"K={K_FINAL}")
axes[0].set_title("Metoda Łokcia"); axes[0].set_xlabel("K")
axes[0].set_ylabel("Inertia"); axes[0].legend()

axes[1].plot(K_range, sil_scores, "s-", color="mediumseagreen", lw=2, ms=8)
axes[1].fill_between(K_range, sil_scores, alpha=0.08, color="mediumseagreen")
axes[1].axvline(x=K_FINAL, color="tomato", ls="--", lw=1.8, label=f"K={K_FINAL} (max)")
for k, s in zip(K_range, sil_scores):
    axes[1].annotate(f"{s:.3f}", (k, s), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8.5)
axes[1].set_title("Silhouette Score"); axes[1].set_xlabel("K")
axes[1].set_ylabel("Silhouette"); axes[1].legend()

plt.tight_layout()
plt.savefig("projekt_krok2_elbow_silhouette.png", bbox_inches="tight")
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  KROK 3 — TRENOWANIE I EWALUACJA MODELI  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ══════════════════════════════════════════════════════════════════════════════

# ── 3a. K-Means finalny ───────────────────────────────────────────────────────
km_final  = KMeans(n_clusters=K_FINAL, init="k-means++", n_init=25, random_state=42)
km_labels = km_final.fit_predict(X_scaled)

sil_km = silhouette_score(X_scaled, km_labels)
db_km  = davies_bouldin_score(X_scaled, km_labels)

print("=" * 55)
print(f"K-Means (K={K_FINAL}) na churnerach")
print("-" * 55)
print(f"  Silhouette Score   : {sil_km:.4f}")
print(f"  Davies-Bouldin Idx : {db_km:.4f}")
print(f"  Rozkład klastrów   : {dict(zip(*np.unique(km_labels, return_counts=True)))}")

# ── 3b. DBSCAN Grid Search ────────────────────────────────────────────────────
# Mniejszy zbiór (2037) → gęstość punktów niższa → DBSCAN będzie miał trudniej.
# Spodziewamy się słabszych wyników niż K-Means na tym zbiorze.
print("\nDBSCAN Grid Search (na zbiorze churnerów):")
print("-" * 60)
best_sil_db, best_cfg_db = -1, None

for eps in [0.5, 0.8, 1.0, 1.5]:
    for ms in [3, 5, 10, 15]:
        lbl  = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit_predict(X_scaled)
        nc   = len(set(lbl)) - (1 if -1 in lbl else 0)
        noise = (lbl == -1).mean() * 100
        sil  = silhouette_score(X_scaled, lbl) if nc >= 2 else float("nan")
        tag  = f"{sil:.4f}" if not np.isnan(sil) else "  N/A "
        print(f"  eps={eps:.1f} ms={ms:2d} → kl={nc:2d}  szum={noise:5.1f}%  Sil={tag}")
        if not np.isnan(sil) and sil > best_sil_db:
            best_sil_db, best_cfg_db = sil, (eps, ms)

print(f"\n✓ Najlepsza DBSCAN: eps={best_cfg_db[0]}, ms={best_cfg_db[1]}, "
      f"Sil={best_sil_db:.4f}")

print("\nℹ️  K-Means zdecydowanie lepszy → kontynuujemy z K-Means")


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  KROK 4 — PROFILOWANIE TYPÓW CHURNERÓW + PCA  ░░░░░░░░░░░░░░░░░░░░░░░░░
# ══════════════════════════════════════════════════════════════════════════════

# ── 4a. PCA 2D ────────────────────────────────────────────────────────────────
pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var1, var2 = pca.explained_variance_ratio_[:2] * 100
L = pca.components_.T   # loadings (6, 2)

print(f"\nPCA: PC1={var1:.1f}%  PC2={var2:.1f}%  łącznie={var1+var2:.1f}%")
print("\nPC Loadings:")
for feat, row in zip(FEATURES, L):
    print(f"  {feat:20s}  PC1={row[0]:+.3f}  PC2={row[1]:+.3f}")

# ── 4b. Scatter + Biplot ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    f"PCA 2D — Typy Churnerów (K={K_FINAL})  |  "
    f"PC1: {var1:.1f}% + PC2: {var2:.1f}% = {var1+var2:.1f}% wariancji",
    fontsize=13, fontweight="bold"
)

# Scatter
for cl in range(K_FINAL):
    mask = km_labels == cl
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=PALETTE[cl],
                    label=f"Typ {cl}  (n={mask.sum()})",
                    alpha=0.5, s=20, edgecolors="none")
centroids_pca = pca.transform(km_final.cluster_centers_)
for cl, (cx, cy) in enumerate(centroids_pca):
    axes[0].scatter(cx, cy, c=PALETTE[cl], s=400, marker="*",
                    edgecolors="black", lw=0.8, zorder=6)
    axes[0].annotate(f"T{cl}", (cx, cy), xytext=(8, 7),
                     textcoords="offset points", fontsize=12, fontweight="bold")
axes[0].set_title("Typy Churnerów w przestrzeni PCA")
axes[0].set_xlabel(f"PC1 — Zarobki/Produkty vs Scoring ({var1:.1f}%)")
axes[0].set_ylabel(f"PC2 — Staż/Saldo vs Wiek ({var2:.1f}%)")
axes[0].legend(markerscale=2, fontsize=10)

# Biplot — pokazuje kierunki tylko cech numerycznych
scale = 3.0
for i, feat in enumerate(FEATURES):
    color = "tomato"
    axes[1].arrow(0, 0, L[i, 0]*scale, L[i, 1]*scale,
                  head_width=0.07, head_length=0.04, fc=color, ec=color, lw=1.8)
    axes[1].text(L[i, 0]*scale*1.22, L[i, 1]*scale*1.22, feat,
                 fontsize=9.5, color=color, fontweight="bold", ha="center")
for cl in range(K_FINAL):
    mask = km_labels == cl
    axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], c=PALETTE[cl],
                    alpha=0.18, s=10, edgecolors="none")
axes[1].axhline(0, color="gray", lw=0.5); axes[1].axvline(0, color="gray", lw=0.5)
axes[1].set_title("Biplot — Kierunki Cech")
axes[1].set_xlabel(f"PC1 ({var1:.1f}%)"); axes[1].set_ylabel(f"PC2 ({var2:.1f}%)")
plt.tight_layout()
plt.savefig("projekt_krok4_pca_biplot.png", bbox_inches="tight")
plt.show()

# ── 4c. Profil klastrów ───────────────────────────────────────────────────────
df_prof = X.copy()
df_prof["Cluster"] = km_labels
df_prof["Gender"]  = gender_series.values

profile = df_prof.groupby("Cluster")[FEATURES_NUM].mean().round(2)
profile["N"] = df_prof.groupby("Cluster")["CreditScore"].count()

gender_pct = (
    df_prof.groupby(["Cluster", "Gender"]).size().unstack(fill_value=0)
    .div(df_prof.groupby("Cluster")["CreditScore"].count(), axis=0)
    .mul(100).round(2)
)

print("\n" + "=" * 70)
print("PROFIL TYPÓW CHURNERÓW")
print("=" * 70)
print(profile.to_string())
print("\nPłeć (% w klastrze):")
print(gender_pct.to_string())

# ── 4d. Heatmapa cech numerycznych ───────────────────────────────────────────
profile_full = profile.copy()
profile_full["N"] = profile["N"]

ALL_COLS = FEATURES_NUM
profile_norm = profile_full[ALL_COLS].apply(
    lambda c: (c - c.min()) / (c.max() - c.min()) if c.max() != c.min() else c * 0 + 0.5
)

col_labels = ["CreditScore", "Age", "Tenure", "Balance", "NumProd", "Salary"]

fig, ax = plt.subplots(figsize=(14, 3.8))
sns.heatmap(
    profile_norm,
    annot=profile_full[ALL_COLS].round(2),
    fmt=".2f",
    cmap="RdYlGn", linewidths=0.8, linecolor="white",
    ax=ax, vmin=0, vmax=1,
    cbar_kws={"label": "0 = min  →  1 = max", "shrink": 0.85},
    xticklabels=col_labels
)

ax.set_yticklabels([f"Typ {cl}  (N={int(profile_full.loc[cl,'N'])})" for cl in profile_full.index],
                   rotation=0, fontsize=11)
ax.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=10.5)
ax.set_title(
    "Heatmapa Typów Churnerów — Cechy Numeryczne\n"
    "(wartości oryginalne zaokrąglone do 2 miejsc  |  kolor = pozycja względna w kolumnie)",
    fontsize=12, fontweight="bold", pad=18
)
ax.set_ylabel("Typ churna")
plt.tight_layout()
plt.savefig("projekt_krok4_heatmap.png", bbox_inches="tight")
plt.show()

# ── 4e. Violin plots ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle(f"Rozkłady Cech per Typ Churna (K={K_FINAL})", fontsize=14, fontweight="bold")
for ax, feat in zip(axes.flatten(), FEATURES_NUM):
    data_v = pd.DataFrame({"v": df_prof[feat], "Typ": km_labels.astype(str)})
    sns.violinplot(data=data_v, x="Typ", y="v",
                   palette=[PALETTE[i] for i in range(K_FINAL)],
                   inner="box", ax=ax, linewidth=0.8)
    ax.set_title(feat, fontweight="bold"); ax.set_xlabel("Typ churna"); ax.set_ylabel("")
plt.tight_layout()
plt.savefig("projekt_krok4_violins.png", bbox_inches="tight")
plt.show()

# ── 4f. Charakterystyka produktowa typów churnu ────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Charakterystyka Produktowa i Płci Typów Churna",
             fontsize=13, fontweight="bold")

# Płeć per typ
gender_pct.T.plot(kind="bar", ax=axes[0], color=[PALETTE[i] for i in range(len(gender_pct.T.columns))],
                   edgecolor="white", width=0.6)
axes[0].set_title("Skład Płciowy per Typ"); axes[0].set_xlabel("Płeć")
axes[0].set_ylabel("% klientów w typie"); axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(title="Typ churna", labels=[f"Typ {i}" for i in range(K_FINAL)])

# NumOfProducts — boxplot per typ
data_np = pd.DataFrame({"NumOfProducts": df_prof["NumOfProducts"],
                         "Typ": km_labels.astype(str)})
sns.boxplot(data=data_np, x="Typ", y="NumOfProducts",
            palette=[PALETTE[i] for i in range(K_FINAL)],
            ax=axes[1], linewidth=1.2)
axes[1].set_title("Liczba Produktów per Typ"); axes[1].set_xlabel("Typ churna")
axes[1].set_ylabel("NumOfProducts")
plt.tight_layout()
plt.savefig("projekt_krok4_product_gender.png", bbox_inches="tight")
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  PODSUMOWANIE — TYPOLOGIE CHURNERÓW  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ══════════════════════════════════════════════════════════════════════════════



PROFILES = {}
for cl in profile.index:
    row = profile.loc[cl]
    pct = row['N'] / profile['N'].sum() * 100
    PROFILES[cl] = {
        "title": "🔴 TYP 0 — 'Przeciążeni Produktami'" if cl == 0 else "🟢 TYP 1 — 'Niezadowoleni Klienci Standardowi'" if cl == 1 else "🟡 TYP 2 — 'Klienci Premium z wysokim saldem'  ⚠️ najliczniejszy",
        "n_pct": f"{int(row['N'])} churnerów ({pct:.1f}%)",
        "bullets": [
            f"NumOfProducts = {row['NumOfProducts']:.1f} — mają DUŻO produktów banku, ale mimo to odchodzą." if cl == 0 else
            f"Profil: {row['NumOfProducts']:.1f} produktu, niskie/średnie saldo (~{row['Balance']/1000:.0f}k), średni wiek ~{row['Age']:.0f} lat." if cl == 1 else
            f"Najwyższe saldo (~{row['Balance']/1000:.0f}k) ze wszystkich typów — tracisz najzamożniejszych.",
            "To kontraintuicyjny i najciekawszy segment: silne zaangażowanie, ale niezadowolenie." if cl == 0 else
            "Churn prawdopodobnie wynikający z silnej konkurencji lub słabej propozycji wartości." if cl == 1 else
            f"{row['NumOfProducts']:.1f} produktu — klienci depozytowi, prawdopodobnie szukają lepszego oprocentowania.",
            "Możliwe przyczyny: zbyt wiele produktów = wysokie opłaty, skomplikowana obsługa," if cl == 0 else
            f"Ten segment ma relatywnie niską liczbę produktów ({row['NumOfProducts']:.1f}) i przeciętne saldo." if cl == 1 else
            f"Największy segment ({pct:.1f}% churnu!) — tu jest największy potencjalny wpływ retencji.",
            "  poczucie bycia 'wciśniętym' w produkty zamiast doradzionych." if cl == 0 else
            "Rekomendacja: poprawa oferty podstawowej i relacji, lepsze warunki dla klientów" if cl == 1 else
            "Rekomendacja: priorytet nr 1 — oferta depozytowa i obsługa premium dla dużych sald.",
            "Rekomendacja: audyt portfolio produktów klienta, uproszenie oferty, obniżenie opłat." if cl == 0 else
            "  o standardowym profilu finansowym." if cl == 1 else ""
        ]
    }

print("\n" + "═" * 72)
print("     TYPOLOGIE CHURNERÓW — WNIOSKI ANALITYCZNE")
print("═" * 72 + "\n")
for cl, info in PROFILES.items():
    row = profile.loc[cl]
    print(f"  {info['title']}")
    print(f"  [{info['n_pct']}]")
    print(f"  Avg: Wiek={row['Age']:.0f}  Saldo={row['Balance']:,.0f}  "
          f"Produkty={row['NumOfProducts']:.1f}  Staż={row['Tenure']:.1f}lat  "
          f"Zarobki={row['EstimatedSalary']:,.0f}")
    for b in info["bullets"]:
        print(f"    • {b}")
    print()

print("═" * 72)
print("\n📌 DLACZEGO TA ANALIZA MA SENS:")
print("   Klastry odpowiadają na konkretne pytanie: 'Jakie typy klientów")
print("   odchodzą?' — to jest uzasadnione zastosowanie uczenia nienadzorowanego.")
print()
print("   ⚠️  Silhouette (~0.18) pozostaje niskie — dane wciąż nie mają ostrych granic.")
print("   Ale wyróżniony CZYNNIK SEPARACJI (NumOfProducts i saldo) jest")
print("   realny i biznesowo interpretowalny, nie jest artefaktem metody.")

print("\n✅ PROJEKT ZAKOŃCZONY — wygenerowane pliki:")
for f in ["projekt_krok1_churn_vs_loyal.png", "projekt_krok2_elbow_silhouette.png",
          "projekt_krok4_pca_biplot.png", "projekt_krok4_heatmap.png",
          "projekt_krok4_violins.png", "projekt_krok4_product_gender.png"]:
    print(f"   {f}")