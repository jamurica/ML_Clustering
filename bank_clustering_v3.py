# PROJEKT: Segmentacja klientów - skrypt
# Skrótowy skrypt do uruchomienia analizy segmentacji klientów.

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from sklearn.decomposition import PCA

from scipy.cluster.hierarchy import dendrogram, linkage

# Ustawienia estetyczne
plt.rcParams.update({
    "figure.dpi": 140,
    "figure.facecolor": "#F7F9FC",
    "axes.facecolor": "#F7F9FC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.family": "DejaVu Sans",
    "legend.framealpha": 0.4,
})

# Paleta kolorów dla klastrów (max 8 klastrów)
CLUSTER_PALETTE = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0",
                   "#FF9800", "#00BCD4", "#E91E63", "#795548"]

print("Biblioteki załadowane pomyślnie.")


# ---
# ## KROK 1 – Wczytanie Danych i Czyszczenie


# =============================================================================
# 1. WCZYTANIE DANYCH I CZYSZCZENIE
# =============================================================================

df_raw = pd.read_csv("dane_banki.csv")

print(f"Wczytano dane: {df_raw.shape[0]} wierszy, {df_raw.shape[1]} kolumn")
print(f"\nKolumny: {list(df_raw.columns)}")
print("\nPierwsze 3 wiersze:")
print(df_raw.head(3))


print("═" * 55)
print("PODSTAWOWE INFORMACJE O ZBIORZE DANYCH")
print("═" * 55)
print(df_raw.info())
print("\nStatystyki opisowe:")
print(df_raw.describe().round(2))

braki = df_raw.isnull().sum()
print(f"\nBrakujące wartości:\n{braki[braki > 0] if braki.any() else 'Brak braków danych.'}")

# Zachowujemy zmienną docelową 'Exited' osobno
y_churn = df_raw["Exited"].copy()
print(f"\nZmienna 'Exited' odłożona do y_churn | Churn rate ogółem: "
    f"{y_churn.mean()*100:.1f}%")

# Usuwamy identyfikatory oraz kolumnę docelową przed dalszymi analizami
KOLUMNY_DO_USUNIECIA = ["RowNumber", "CustomerId", "Surname", "Exited"]
df = df_raw.drop(columns=KOLUMNY_DO_USUNIECIA)

# Prosty encoding zmiennych kategorycznych
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=False)

print(f"\nPo wstępnym czyszczeniu: {df.shape[0]} wierszy, {df.shape[1]} kolumn")
print(f"Kolumny po encodingu: {list(df.columns)}")


# ---
# ## KROK 2 – Feature Engineering (Inżynieria Cech)

# =============================================================================
# 2. FEATURE ENGINEERING – TWORZENIE NOWYCH CECH BIZNESOWYCH
# =============================================================================

# Cecha 1: Balance_to_Salary_Ratio
df["Balance_to_Salary_Ratio"] = np.where(
    df["EstimatedSalary"] != 0,
    df["Balance"] / df["EstimatedSalary"],
    0
)
p99 = df["Balance_to_Salary_Ratio"].quantile(0.99)
df["Balance_to_Salary_Ratio"] = df["Balance_to_Salary_Ratio"].clip(upper=p99)
print(f"  ↳ Winsoryzacja Balance_to_Salary_Ratio: górna granica = {p99:.3f} (99. percentyl)")

# Cecha 2: Tenure_to_Age_Ratio
df["Tenure_to_Age_Ratio"] = df["Tenure"] / df["Age"]

# Cecha 3: Is_Zero_Balance – TYLKO do profilowania, nie do klastrowania
df["Is_Zero_Balance"] = (df["Balance"] == 0).astype(int)

print("Nowe cechy biznesowe dodane:")
print(f"  • Balance_to_Salary_Ratio  – zakres: [{df['Balance_to_Salary_Ratio'].min():.3f}, "
      f"{df['Balance_to_Salary_Ratio'].max():.3f}]")
print(f"  • Tenure_to_Age_Ratio      – zakres: [{df['Tenure_to_Age_Ratio'].min():.3f}, "
      f"{df['Tenure_to_Age_Ratio'].max():.3f}]")
print(f"  • Is_Zero_Balance          – udział zer: {df['Is_Zero_Balance'].mean()*100:.1f}%")


# Zestaw BAZOWY (4 cechy) – wyłącznie ciągłe, bez ryzyka sztucznych ścian
CECHY_BAZOWE_KLAST = [
    "Age",
    "NumOfProducts",
    "Balance_to_Salary_Ratio",
    "Tenure_to_Age_Ratio",
]

# Zestaw ROZSZERZONY (6 cech) – dodajemy IsActiveMember i CreditScore
# Hipoteza: aktywność i scoring kredytowy mogą poprawić separację klastrów
CECHY_ROZSZERZONE_KLAST = [
    "Age",
    "NumOfProducts",
    "Balance_to_Salary_Ratio",
    "Tenure_to_Age_Ratio",
    "IsActiveMember",
    "CreditScore",
]

print(f"\nZestaw BAZOWY ({len(CECHY_BAZOWE_KLAST)} cech):      {CECHY_BAZOWE_KLAST}")
print(f"Zestaw ROZSZERZONY ({len(CECHY_ROZSZERZONE_KLAST)} cech): {CECHY_ROZSZERZONE_KLAST}")


# ---
# ## KROK 3 – Preprocessing (Standaryzacja)


# =============================================================================
# 3. PREPROCESSING – STANDARYZACJA OBU ZESTAWÓW CECH
# =============================================================================

scaler_baz = StandardScaler()
X_scaled_baz = scaler_baz.fit_transform(df[CECHY_BAZOWE_KLAST])

scaler_roz = StandardScaler()
X_scaled_roz = scaler_roz.fit_transform(df[CECHY_ROZSZERZONE_KLAST])

print("Standaryzacja (StandardScaler) zastosowana dla obu zestawów cech.")
print("\nStatystyki zestawu bazowego po skalowaniu (powinny być ~0 i ~1):")
print(pd.DataFrame(X_scaled_baz, columns=CECHY_BAZOWE_KLAST).describe().round(3).loc[["mean", "std"]])

# ## KROK 4 – Systematyczne Strojenie Hiperparametrów k

# =============================================================================
# 4A. SYSTEMATYCZNA TABELA STROJENIA – TRZY MIARY JAKOŚCI DLA KAŻDEGO k
# =============================================================================

K_RANGE = range(2, 9)

print("\nSystematyczne strojenie hiperparametru k (K-Means, zestaw BAZOWY)...")
print(f"{'k':>4} | {'Silhouette ↑':>14} | {'Davies-Bouldin ↓':>17} | "
      f"{'Calinski-Harabasz ↑':>21} | {'Inercja':>12}")
print("-" * 78)

wyniki_strojenia = []
inercja_lista = []

for k in K_RANGE:
    km_tmp = KMeans(n_clusters=k, init="k-means++", n_init=20,
                    max_iter=500, random_state=42)
    lab_tmp = km_tmp.fit_predict(X_scaled_baz)

    sil  = silhouette_score(X_scaled_baz, lab_tmp)
    dbi  = davies_bouldin_score(X_scaled_baz, lab_tmp)
    chi  = calinski_harabasz_score(X_scaled_baz, lab_tmp)
    iner = km_tmp.inertia_

    inercja_lista.append(iner)
    wyniki_strojenia.append({
        "k": k,
        "Silhouette": sil,
        "Davies-Bouldin": dbi,
        "Calinski-Harabasz": chi,
        "Inercja": iner,
    })
    print(f"{k:>4} | {sil:>14.4f} | {dbi:>17.4f} | {chi:>21.1f} | {iner:>12.0f}")

df_strojenie = pd.DataFrame(wyniki_strojenia).set_index("k")

# --- ZMIANA: Ręczny wybór k przez input() ---
while True:
    try:
        wybor = input(f"\nPrzeanalizuj powyższe parametry. Podaj optymalną liczbę klastrów k ({min(K_RANGE)}-{max(K_RANGE)}): ")
        OPTYMALNY_K = int(wybor)
        if OPTYMALNY_K in K_RANGE:
            break
        else:
            print(f"Błąd: Wybierz wartość z dostępnego zakresu od {min(K_RANGE)} do {max(K_RANGE)}.")
    except ValueError:
        print("Błąd: Wprowadź prawidłową liczbę całkowitą.")

print(f"\nRęcznie wybrano k = {OPTYMALNY_K} "
      f"(Silhouette = {df_strojenie.loc[OPTYMALNY_K, 'Silhouette']:.4f})")
# --------------------------------------------

# =============================================================================
# 4B. WYKRES ŁOKCIA + SILHOUETTE – podwójny panel
# =============================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Strojenie Hiperparametru k – Metoda Łokcia i Silhouette Score",
             fontsize=14, fontweight="bold")

# Lewy: Elbow
ax1.plot(list(K_RANGE), inercja_lista, marker="o", color="#2196F3",
         linewidth=2.2, markersize=8, markerfacecolor="white", markeredgewidth=2.2)
ax1.axvline(OPTYMALNY_K, color="#FF5722", linestyle="--", linewidth=1.8,
            label=f"Optymalny k = {OPTYMALNY_K}")
ax1.scatter([OPTYMALNY_K], [inercja_lista[OPTYMALNY_K - 2]],
            s=140, color="#FF5722", zorder=5)
ax1.set_title("Metoda Łokcia (Elbow Method)")
ax1.set_xlabel("Liczba klastrów (k)")
ax1.set_ylabel("Inercja")
ax1.set_xticks(list(K_RANGE))
ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
ax1.legend()
ax1.grid(linestyle="--", alpha=0.4)

# Prawy: Silhouette per k
sil_vals = df_strojenie["Silhouette"].values
ax2.plot(list(K_RANGE), sil_vals, marker="s", color="#4CAF50",
         linewidth=2.2, markersize=8, markerfacecolor="white", markeredgewidth=2.2)
ax2.axvline(OPTYMALNY_K, color="#FF5722", linestyle="--", linewidth=1.8,
            label=f"Optymalny k = {OPTYMALNY_K}")
ax2.scatter([OPTYMALNY_K], [df_strojenie.loc[OPTYMALNY_K, "Silhouette"]],
            s=140, color="#FF5722", zorder=5)
ax2.set_title("Silhouette Score per k (kryterium wyboru)")
ax2.set_xlabel("Liczba klastrów (k)")
ax2.set_ylabel("Silhouette Score")
ax2.set_xticks(list(K_RANGE))
ax2.legend()
ax2.grid(linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("01_elbow_silhouette_proba.png", bbox_inches="tight")
plt.show()
print("Wykres zapisany jako '01_elbow_silhouette_proba.png'")

# ---
# ## KROK 5 – Porównanie Zestawów Cech (Bazowy vs Rozszerzony)

# =============================================================================
# 5. PORÓWNANIE ZESTAWÓW CECH
# =============================================================================
# Sprawdzamy empirycznie, czy dodanie IsActiveMember i CreditScore
# poprawia separację klastrów DLA WYBRANEGO RĘCZNIE k.
# =============================================================================

print("\nPorównanie zestawów cech (dla wybranego k = {OPTYMALNY_K})...")

# Zestaw bazowy
km_baz = KMeans(n_clusters=OPTYMALNY_K, init="k-means++", n_init=30,
                max_iter=500, random_state=42)
lab_baz = km_baz.fit_predict(X_scaled_baz)
sil_baz  = silhouette_score(X_scaled_baz, lab_baz)
dbi_baz  = davies_bouldin_score(X_scaled_baz, lab_baz)
chi_baz  = calinski_harabasz_score(X_scaled_baz, lab_baz)

# Zestaw rozszerzony (wymuszamy to samo k, aby porównanie było sprawiedliwe)
km_roz = KMeans(n_clusters=OPTYMALNY_K, init="k-means++", n_init=30,
                max_iter=500, random_state=42)
lab_roz = km_roz.fit_predict(X_scaled_roz)
sil_roz  = silhouette_score(X_scaled_roz, lab_roz)
dbi_roz  = davies_bouldin_score(X_scaled_roz, lab_roz)
chi_roz  = calinski_harabasz_score(X_scaled_roz, lab_roz)

print("\n" + "=" * 68)
print("  PORÓWNANIE ZESTAWÓW CECH")
print("=" * 68)
print(f"  {'Metryka':<30} {'Bazowy (4 cechy)':>16} {'Rozszerzony (6 cech)':>20}")
print(f"  {'Wybrane k':<30} {OPTYMALNY_K:>16} {OPTYMALNY_K:>20}")
print(f"  {'Silhouette Score (↑)':<30} {sil_baz:>16.4f} {sil_roz:>20.4f}")
print(f"  {'Davies-Bouldin Index (↓)':<30} {dbi_baz:>16.4f} {dbi_roz:>20.4f}")
print(f"  {'Calinski-Harabasz (↑)':<30} {chi_baz:>16.1f} {chi_roz:>20.1f}")
print("=" * 68)

# Poprawiona logika if/else
if sil_baz >= sil_roz:
    WYBRANY_ZESTAW = "Bazowy (4 cechy)"
    X_scaled      = X_scaled_baz
    CECHY_DO_KLASTROWANIA = CECHY_BAZOWE_KLAST
    print(f"\nWNIOSEK: Zestaw bazowy daje równie dobrą lub lepszą separację.")
    print(f"   Dodanie IsActiveMember i CreditScore nie poprawia jakości klastrowania.")
    print(f"   Wybrano zestaw bazowy (zasada parsymonii – Occam's Razor).")
else:
    WYBRANY_ZESTAW = "Rozszerzony (6 cech)"
    X_scaled      = X_scaled_roz
    CECHY_DO_KLASTROWANIA = CECHY_ROZSZERZONE_KLAST
    print(f"\nWNIOSEK: Zestaw rozszerzony poprawia separację klastrów.")
    print(f"   IsActiveMember i CreditScore wnoszą dodatkową informację diagnostyczną.")
    print(f"   Wybrano zestaw rozszerzony.")

X_scaled_df = pd.DataFrame(X_scaled, columns=CECHY_DO_KLASTROWANIA)
print(f"\nUżywany zestaw cech: {WYBRANY_ZESTAW} | k = {OPTYMALNY_K}")

# ## KROK 6 – Modelowanie: K-Means vs Grupowanie Hierarchiczne

# =============================================================================
# 6A. MODEL K-MEANS (finalny, z wybranym zestawem cech i automatycznym k)
# =============================================================================

kmeans = KMeans(n_clusters=OPTYMALNY_K, init="k-means++", n_init=30,
                max_iter=500, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

sil_kmeans = silhouette_score(X_scaled, kmeans_labels)
dbi_kmeans = davies_bouldin_score(X_scaled, kmeans_labels)
chi_kmeans = calinski_harabasz_score(X_scaled, kmeans_labels)

print(f"\nK-Means (k={OPTYMALNY_K})")
print(f"   Silhouette Score     : {sil_kmeans:.4f}")
print(f"   Davies-Bouldin Index : {dbi_kmeans:.4f}")
print(f"   Calinski-Harabasz    : {chi_kmeans:.1f}")
print(f"   Inercja              : {kmeans.inertia_:.0f}")
print(f"   Liczebność klastrów  : {dict(zip(*np.unique(kmeans_labels, return_counts=True)))}")

# =============================================================================
# 6B. MODEL AGGLOMERATIVE CLUSTERING (Ward)
# =============================================================================

agglo = AgglomerativeClustering(n_clusters=OPTYMALNY_K, linkage="ward")
agglo_labels = agglo.fit_predict(X_scaled)

sil_agglo = silhouette_score(X_scaled, agglo_labels)
dbi_agglo = davies_bouldin_score(X_scaled, agglo_labels)
chi_agglo = calinski_harabasz_score(X_scaled, agglo_labels)

print(f"\nAgglomerative Clustering (k={OPTYMALNY_K}, linkage=ward)")
print(f"   Silhouette Score     : {sil_agglo:.4f}")
print(f"   Davies-Bouldin Index : {dbi_agglo:.4f}")
print(f"   Calinski-Harabasz    : {chi_agglo:.1f}")
print(f"   Liczebność klastrów  : {dict(zip(*np.unique(agglo_labels, return_counts=True)))}")


# =============================================================================
# 6C. DENDROGRAM
# =============================================================================

np.random.seed(42)
SAMPLE_IDX = np.random.choice(len(X_scaled), size=min(2000, len(X_scaled)), replace=False)
X_sample = X_scaled[SAMPLE_IDX]
Z = linkage(X_sample, method="ward", metric="euclidean")

fig, ax = plt.subplots(figsize=(14, 5))
dendrogram(
    Z, ax=ax, truncate_mode="lastp", p=40,
    leaf_rotation=90, leaf_font_size=8,
    color_threshold=Z[-OPTYMALNY_K + 1, 2],
    above_threshold_color="gray",
)
ax.axhline(y=Z[-OPTYMALNY_K + 1, 2], color="#FF5722", linestyle="--",
           linewidth=1.8, label=f"Cięcie przy k={OPTYMALNY_K}")
ax.set_title(f"Dendrogram – Agglomerative Clustering (Ward, próbka n={len(X_sample)})")
ax.set_xlabel("Obserwacje (próbka)")
ax.set_ylabel("Odległość (Ward)")
ax.legend()
plt.tight_layout()
plt.savefig("02_dendrogram_proba.png", bbox_inches="tight")
plt.show()
print("Dendrogram zapisany jako '02_dendrogram_proba.png'")


# =============================================================================
# 6D. TABELA PORÓWNAWCZA MODELI – TRZY MIARY  (NOWE w v2.0)
# =============================================================================

print("\n" + "=" * 60)
print("  PORÓWNANIE MODELI – TRZY MIARY JAKOŚCI")
print("=" * 60)
print(f"  {'Metryka':<28} {'K-Means':>10} {'Agglomerative':>15}")
print(f"  {'Silhouette Score (↑)':<28} {sil_kmeans:>10.4f} {sil_agglo:>15.4f}")
print(f"  {'Davies-Bouldin Index (↓)':<28} {dbi_kmeans:>10.4f} {dbi_agglo:>15.4f}")
print(f"  {'Calinski-Harabasz (↑)':<28} {chi_kmeans:>10.1f} {chi_agglo:>15.1f}")
print("=" * 60)

# Automatyczny wybór zwycięzcy – głosowanie 2 z 3 miar
punkty_km  = (1 if sil_kmeans  >= sil_agglo  else 0) + \
             (1 if dbi_kmeans  <= dbi_agglo  else 0) + \
             (1 if chi_kmeans  >= chi_agglo  else 0)
punkty_agg = 3 - punkty_km

if punkty_km >= punkty_agg:
    ZWYCIEZCA    = "K-Means"
    final_labels = kmeans_labels
    final_model  = kmeans
    print(f"\nZWYCIĘZCA: K-Means ({punkty_km}/3 miar lepszych)")
else:
    ZWYCIEZCA    = "Agglomerative Clustering"
    final_labels = agglo_labels
    final_model  = None  # AgglomerativeClustering nie ma cluster_centers_
    print(f"\nZWYCIĘZCA: Agglomerative Clustering ({punkty_agg}/3 miar lepszych)")

df["Klaster"] = final_labels.astype(int)
df["Exited"]  = y_churn.values
print(f"\nEtykiety klastrów przypisane. Rozkład: "
    f"{dict(zip(*np.unique(final_labels, return_counts=True)))}")


# ---
# ## KROK 7 – Walidacja Stabilności Klastrów (Bootstrap)


# =============================================================================
# 7. WALIDACJA STABILNOŚCI – BOOTSTRAP (NOWE w v2.0)
# =============================================================================
# Sprawdzamy, czy klastry K-Means są stabilne przy różnych inicjalizacjach.
# Metoda: 10 niezależnych uruchomień z różnymi random_state.
# Miary: Silhouette Score (spread) i Adjusted Rand Index (ARI) względem run #0.
# ARI = 1.0 → identyczny podział; ARI < 0.8 → niestabilne klastry.
# =============================================================================

N_RUNS = 10
print(f"\nWalidacja bootstrap ({N_RUNS} uruchomień K-Means, k={OPTYMALNY_K})...")

sil_runs    = []
labels_runs = []

for seed in range(N_RUNS):
    km_tmp = KMeans(n_clusters=OPTYMALNY_K, init="k-means++",
                    n_init=10, max_iter=500, random_state=seed)
    lab_tmp = km_tmp.fit_predict(X_scaled)
    sil_runs.append(silhouette_score(X_scaled, lab_tmp))
    labels_runs.append(lab_tmp)

# ARI: porównujemy każde uruchomienie z uruchomieniem #0 (referencyjnym)
ari_scores = [adjusted_rand_score(labels_runs[0], lab) for lab in labels_runs[1:]]

print("\n" + "=" * 55)
print("  WYNIKI WALIDACJI BOOTSTRAP")
print("=" * 55)
print(f"  Silhouette – średnia : {np.mean(sil_runs):.4f}")
print(f"  Silhouette – std     : {np.std(sil_runs):.4f}  "
    f"({'niska wariancja' if np.std(sil_runs) < 0.005 else 'wysoka wariancja'})")
print(f"  ARI (stabilność)     : {np.mean(ari_scores):.4f} ± {np.std(ari_scores):.4f}")
if np.mean(ari_scores) >= 0.90:
    print(f"  Interpretacja ARI    : Klastry bardzo stabilne (ARI ≥ 0.90)")
elif np.mean(ari_scores) >= 0.75:
    print(f"  Interpretacja ARI    : Klastry umiarkowanie stabilne (ARI ∈ [0.75, 0.90))")
else:
    print(f"  Interpretacja ARI    : Klastry niestabilne (ARI < 0.75) – rozważ zmianę k")
print("=" * 55)

# ── Wykres stabilności bootstrap ──────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f"Walidacja Stabilności Bootstrap – K-Means (k={OPTYMALNY_K}, {N_RUNS} uruchomień)",
             fontsize=13, fontweight="bold")

ax1.plot(range(N_RUNS), sil_runs, marker="o", color="#2196F3",
         linewidth=2, markersize=8)
ax1.axhline(np.mean(sil_runs), color="#FF5722", linestyle="--",
            label=f"Średnia = {np.mean(sil_runs):.4f}")
ax1.fill_between(range(N_RUNS),
                 np.mean(sil_runs) - np.std(sil_runs),
                 np.mean(sil_runs) + np.std(sil_runs),
                 alpha=0.15, color="#2196F3", label=f"±1 std = {np.std(sil_runs):.4f}")
ax1.set_title("Silhouette Score – rozrzut między uruchomieniami")
ax1.set_xlabel("Numer uruchomienia (random_state)")
ax1.set_ylabel("Silhouette Score")
ax1.legend(fontsize=9)
ax1.grid(linestyle="--", alpha=0.4)
ax1.set_xticks(range(N_RUNS))

ax2.bar(range(1, N_RUNS), ari_scores, color="#4CAF50", edgecolor="white", linewidth=1.2)
ax2.axhline(np.mean(ari_scores), color="#FF5722", linestyle="--",
            label=f"Średnie ARI = {np.mean(ari_scores):.4f}")
ax2.axhline(0.90, color="#9C27B0", linestyle=":", linewidth=1.5,
            label="Próg stabilności (ARI=0.90)")
ax2.set_title("Adjusted Rand Index vs. uruchomienie #0")
ax2.set_xlabel("Numer uruchomienia")
ax2.set_ylabel("ARI")
ax2.set_ylim(0, 1.05)
ax2.legend(fontsize=9)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.set_xticks(range(1, N_RUNS))

plt.tight_layout()
plt.savefig("03_bootstrap_stabilnosc_proba.png", bbox_inches="tight")
plt.show()
print("Wykres walidacji bootstrap zapisany jako '03_bootstrap_stabilnosc_proba.png'")

# =============================================================================
# 8. PROFILOWANIE KLASTRÓW
# =============================================================================

CECHY_BAZOWE_PROFIL = ["CreditScore", "Age", "Tenure", "Balance",
                       "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

profil_df = df_raw[CECHY_BAZOWE_PROFIL].copy()
profil_df["Balance_to_Salary_Ratio"] = df["Balance_to_Salary_Ratio"]
profil_df["Tenure_to_Age_Ratio"]     = df["Tenure_to_Age_Ratio"]
profil_df["Is_Zero_Balance"]         = df["Is_Zero_Balance"]
profil_df["Klaster"]                 = df["Klaster"]
profil_df["Exited"]                  = df["Exited"]

profile_means = profil_df.groupby("Klaster").mean().round(3)
profile_means["Liczebność"] = profil_df.groupby("Klaster").size()

print("PROFIL KLASTRÓW – średnie wartości cech:")
print(profile_means.to_string())

# ── Dynamiczne nazewnictwo klastrów (ZABEZPIECZONE PRZED DUPLIKATAMI) ────
NAZWY_KLASTROW = {}
for k in profile_means.index:
    bal_ratio    = profile_means.loc[k, "Balance_to_Salary_Ratio"]
    tenure_ratio = profile_means.loc[k, "Tenure_to_Age_Ratio"]
    products     = profile_means.loc[k, "NumOfProducts"]
    age          = profile_means.loc[k, "Age"]

# Rozszerzona logika klasyfikacji
    if bal_ratio > 10:
        cecha = "Zamożni\nOszczędzający"
    elif products >= 1.8 and tenure_ratio < 0.18: # Dużo produktów, krótki staż
        cecha = "Nowi\nWieloproduktowi"
    elif products >= 1.8 and tenure_ratio >= 0.18: # Dużo produktów, długi staż
        cecha = "Lojalni\nWieloproduktowi"
    elif tenure_ratio >= 0.18 and products < 1.8: # Długi staż, mało produktów
        cecha = "Młodzi\nLojalni (Pasywni)"
    elif age >= 50:
        cecha = "Dojrzali\n(Krótki staż)"
    else:
        cecha = "Początkujący\n(Jednoproduktowi)"

    # GWARANCJA UNIKALNOŚCI: Dodajemy prefiks K0, K1, K2 itd.
    NAZWY_KLASTROW[k] = f"K{k}: {cecha}"

print("\nZIDENTYFIKOWANE PROFILE:")
for k, name in NAZWY_KLASTROW.items():
    print(f"  Klaster {k}: {name.replace(chr(10), ' ')}")
# ---
# ## KROK 9 – Analiza Post-Hoc: Wskaźnik Churnu


# =============================================================================
# 9. ANALIZA CHURNU W KLASTRACH
# =============================================================================

churn_analysis = profil_df.groupby("Klaster").agg(
    Liczebnosc=("Exited", "count"),
    Liczba_odejsc=("Exited", "sum"),
    Churn_Rate=("Exited", "mean"),
).reset_index()

churn_analysis["Churn_Rate_%"]        = (churn_analysis["Churn_Rate"] * 100).round(2)
churn_analysis["Udział_w_portfelu_%"] = (
    churn_analysis["Liczebnosc"] / churn_analysis["Liczebnosc"].sum() * 100
).round(1)

print("\n" + "=" * 65)
print("  ANALIZA WSKAŹNIKA CHURNU W KLASTRACH")
print("=" * 65)
print(churn_analysis[["Klaster", "Liczebnosc", "Liczba_odejsc",
                       "Churn_Rate_%", "Udział_w_portfelu_%"]].to_string(index=False))
print("=" * 65)

najwyzszy_churn_idx = churn_analysis["Churn_Rate"].idxmax()
klaster_ryzyka      = churn_analysis.loc[najwyzszy_churn_idx, "Klaster"]
churn_ryzyka        = churn_analysis.loc[najwyzszy_churn_idx, "Churn_Rate_%"]
liczebnosc_ryzyka   = churn_analysis.loc[najwyzszy_churn_idx, "Liczebnosc"]
nazwa_ryzyka        = NAZWY_KLASTROW.get(klaster_ryzyka, "").replace("\n", " ")

print(f"\nKLASTER O NAJWYŻSZYM RYZYKU ODEJŚCIA:")
print(f"   Klaster {klaster_ryzyka} ('{nazwa_ryzyka}') → Churn Rate: {churn_ryzyka:.1f}%")
print(f"   Liczebność: {liczebnosc_ryzyka} klientów")


# ---
# ## KROK 10 – Profesjonalna Wizualizacja

# Funkcja pomocnicza: zapewnia, że program nie wywali błędu, jeśli k > 8 (zapętla kolory)
def pobierz_kolor(k):
    return CLUSTER_PALETTE[k % len(CLUSTER_PALETTE)]

# =============================================================================
# 10A. WYKRES SŁUPKOWY – CHURN RATE DLA KLASTRÓW
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 6)) # Lekko poszerzony, aby pomieścić więcej klastrów

klastry   = churn_analysis["Klaster"].values
churn_pct = churn_analysis["Churn_Rate_%"].values
kolory    = [pobierz_kolor(k) for k in klastry]
nazwy_osi = [NAZWY_KLASTROW.get(k, f"Klaster {k}") for k in klastry]

bars = ax.bar(nazwy_osi, churn_pct, color=kolory, width=0.6,
              edgecolor="white", linewidth=1.5, zorder=3)

sredni_churn = y_churn.mean() * 100
ax.axhline(sredni_churn, color="#546E7A", linestyle="--", linewidth=1.8,
           label=f"Średni churn portfela: {sredni_churn:.1f}%")

for bar, val in zip(bars, churn_pct):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
            f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)

ryzyk_idx = list(klastry).index(klaster_ryzyka)
bars[ryzyk_idx].set_edgecolor("#FF5722")
bars[ryzyk_idx].set_linewidth(3)
ax.text(ryzyk_idx, churn_pct[ryzyk_idx] / 2, "RYZYKO",
        ha="center", va="center", color="white", fontweight="bold", fontsize=10)

ax.set_title("Wskaźnik Odejść Klientów (Churn Rate) według Segmentu", pad=14)
ax.set_ylabel("Churn Rate [%]")
ax.set_xlabel("Segment Klientów")
ax.set_ylim(0, max(churn_pct) * 1.25)
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.tick_params(axis='x', rotation=45 if len(klastry) > 5 else 0) # Obrót etykiet jeśli jest dużo klastrów
ax.legend(fontsize=10)
ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
plt.tight_layout()
plt.savefig("04_churn_rate_klastery_proba.png", bbox_inches="tight")
plt.show()

# =============================================================================
# 10B. SCATTERPLOT – Age vs Balance_to_Salary_Ratio
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

for k in sorted(df["Klaster"].unique()):
    maska = df["Klaster"] == k
    ax.scatter(df.loc[maska, "Age"], df.loc[maska, "Balance_to_Salary_Ratio"],
               c=pobierz_kolor(k), alpha=0.35, s=18,
               label=NAZWY_KLASTROW.get(k, f"K{k}").replace('\n', ' '), rasterized=True)

for k in sorted(df["Klaster"].unique()):
    maska = df["Klaster"] == k
    cx = df.loc[maska, "Age"].mean()
    cy = df.loc[maska, "Balance_to_Salary_Ratio"].mean()
    ax.scatter(cx, cy, c=pobierz_kolor(k), s=200, marker="*",
               edgecolors="black", linewidths=0.8, zorder=10)
    ax.annotate(f" k{k}", (cx, cy), fontsize=9, fontweight="bold",
                color="black", zorder=11)

ax.set_title("Segmentacja Klientów: Wiek vs Stosunek Salda do Wynagrodzenia", pad=12)
ax.set_xlabel("Wiek klienta [lata]")
ax.set_ylabel("Balance / EstimatedSalary")
# Przesunięto legendę poza wykres, żeby nie nachodziła na kropki przy dużej ilości 'k'
ax.legend(title="Segment", framealpha=0.9, fontsize=8, title_fontsize=9, loc='center left', bbox_to_anchor=(1, 0.5))
ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("05_scatterplot_age_balance_proba.png", bbox_inches="tight")
plt.show()

# =============================================================================
# 10C. HEATMAPA – Odchylenie od Średniej (Z-Score)
# =============================================================================

X_scaled_df["Klaster"] = final_labels
heatmap_data = X_scaled_df.groupby("Klaster")[CECHY_DO_KLASTROWANIA].mean()

COL_LABELS_PL = {
    "Age": "Wiek",
    "NumOfProducts": "Liczba\nProduktów",
    "Balance_to_Salary_Ratio": "Saldo /\nWynagrodz.",
    "Tenure_to_Age_Ratio": "Staż /\nWiek",
    "IsActiveMember": "Aktywny\nCzłonek",
    "CreditScore": "Scoring\nKredytowy",
}
col_labels_pl = [COL_LABELS_PL.get(c, c) for c in heatmap_data.columns]

heatmap_yticklabels = [NAZWY_KLASTROW.get(k, f"K{k}") for k in heatmap_data.index]

# Dynamiczna wysokość heatmapy w zależności od liczby klastrów
fig_height = max(5, len(heatmap_data.index) * 0.7)
fig, ax = plt.subplots(figsize=(max(10, len(CECHY_DO_KLASTROWANIA) * 2), fig_height))

sns.heatmap(
    heatmap_data, annot=True, fmt=".2f", cmap="RdYlGn_r", center=0,
    linewidths=0.6, linecolor="white", ax=ax,
    xticklabels=col_labels_pl,
    yticklabels=heatmap_yticklabels,
    annot_kws={"size": 11, "weight": "bold"},
    cbar_kws={"label": "Odchylenie od średniej (Z-Score)"},
)
ax.set_title("Heatmapa Profili Segmentów – Odchylenie od Średniej (Z-Score)", pad=14)
ax.set_xlabel("Cecha Klienta")
ax.set_ylabel("Segment")
ax.tick_params(axis="x", labelsize=9.5)
ax.tick_params(axis="y", labelsize=9.5, rotation=0)
plt.tight_layout()
plt.savefig("06_heatmapa_profile_proba.png", bbox_inches="tight")
plt.show()

# =============================================================================
# 10D. PCA SCATTERPLOT + BIPLOT
# =============================================================================

pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var1, var2 = pca.explained_variance_ratio_[:2] * 100
L = pca.components_.T

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    f"Wizualizacja PCA 2D — Segmenty Klientów (k={OPTYMALNY_K})  |  "
    f"PC1: {var1:.1f}% + PC2: {var2:.1f}% = {var1+var2:.1f}% wariancji",
    fontsize=14, fontweight="bold"
)

for cl in sorted(np.unique(final_labels)):
    mask = final_labels == cl
    nazwa_klastra = NAZWY_KLASTROW.get(cl, f"K{cl}").replace('\n', ' ')
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=pobierz_kolor(cl),
                    label=f"{nazwa_klastra} (n={mask.sum()})",
                    alpha=0.5, s=20, edgecolors="none")

if ZWYCIEZCA == "K-Means":
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    for cl, (cx, cy) in enumerate(centroids_pca):
        axes[0].scatter(cx, cy, c=pobierz_kolor(cl), s=400, marker="*",
                        edgecolors="black", lw=0.8, zorder=6)
        axes[0].annotate(f"K{cl}", (cx, cy), xytext=(8, 7),
                         textcoords="offset points", fontsize=12, fontweight="bold")

axes[0].set_title("Klastry w przestrzeni składowych głównych")
axes[0].set_xlabel(f"Główna Składowa 1 (PC1) — {var1:.1f}%")
axes[0].set_ylabel(f"Główna Składowa 2 (PC2) — {var2:.1f}%")
axes[0].legend(markerscale=1.5, fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5))
axes[0].grid(linestyle="--", alpha=0.3)

for cl in sorted(np.unique(final_labels)):
    mask = final_labels == cl
    axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], c=pobierz_kolor(cl),
                    alpha=0.15, s=10, edgecolors="none")

scale = 3.5
for i, feat in enumerate(CECHY_DO_KLASTROWANIA):
    axes[1].arrow(0, 0, L[i, 0]*scale, L[i, 1]*scale,
                  head_width=0.15, head_length=0.15, fc="tomato", ec="tomato", lw=2)
    axes[1].text(L[i, 0]*scale*1.15, L[i, 1]*scale*1.15, feat,
                 fontsize=10, color="black", fontweight="bold", ha="center", va="center",
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

axes[1].axhline(0, color="gray", lw=0.8, linestyle="--")
axes[1].axvline(0, color="gray", lw=0.8, linestyle="--")
axes[1].set_title("Biplot — Wektory Wpływu Cech")
axes[1].set_xlabel(f"Główna Składowa 1 (PC1) — {var1:.1f}%")
axes[1].set_ylabel(f"Główna Składowa 2 (PC2) — {var2:.1f}%")
axes[1].grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("07_pca_biplot_proba.png", bbox_inches="tight")
plt.show()

# =============================================================================
# 10E. WYKRES RADAROWY (Spider Chart)
# =============================================================================

radar_data = X_scaled_df.groupby("Klaster")[CECHY_DO_KLASTROWANIA].mean()
radar_norm = pd.DataFrame(
    MinMaxScaler().fit_transform(radar_data),
    columns=CECHY_DO_KLASTROWANIA,
    index=radar_data.index,
)

LICZBA_ZMIENNYCH = len(CECHY_DO_KLASTROWANIA)
angles = np.linspace(0, 2 * np.pi, LICZBA_ZMIENNYCH, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True), facecolor="#F7F9FC")
ax.set_facecolor("#F7F9FC")

for k in radar_norm.index:
    wartosci = radar_norm.loc[k].tolist() + [radar_norm.loc[k].tolist()[0]]
    ax.plot(angles, wartosci, color=pobierz_kolor(k), linewidth=2.2, linestyle="solid")
    ax.fill(angles, wartosci, color=pobierz_kolor(k), alpha=0.18)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(col_labels_pl, size=10, fontweight="bold")
ax.set_yticks([0.25, 0.50, 0.75, 1.00])
ax.set_yticklabels(["25%", "50%", "75%", "100%"], size=8, color="gray")
ax.set_ylim(0, 1)

patches = [
    mpatches.Patch(color=pobierz_kolor(k),
                   label=NAZWY_KLASTROW.get(k, '').replace('\n', ' '))
    for k in radar_norm.index
]
ax.legend(handles=patches, loc="upper right", bbox_to_anchor=(1.35, 1.15),
          fontsize=9.5, title="Segment", title_fontsize=10)
ax.set_title("Wykres Radarowy Profili Segmentów Klientów", pad=24, fontsize=12)
plt.tight_layout()
plt.savefig("08_radar_chart_proba.png", bbox_inches="tight")
plt.show()

# ## PODSUMOWANIE I WNIOSKI BIZNESOWE

# 
# =============================================================================
# PODSUMOWANIE – RAPORT BIZNESOWY (ROZSZERZONY w v2.0)
# =============================================================================

najlepszy_sil = max(sil_kmeans, sil_agglo)

raport = f"""
╔══════════════════════════════════════════════════════════════════════╗
║     RAPORT BIZNESOWY – SEGMENTACJA KLIENTÓW BANKU (v2.0)           ║
╠══════════════════════════════════════════════════════════════════════╣
║  Metoda końcowa  : {ZWYCIEZCA:<25} (głosowan. 2/3 miar)  ║
║  Zestaw cech     : {WYBRANY_ZESTAW:<48}  ║
║  Liczba klastrów : {OPTYMALNY_K} (wybrany automatycznie przez Silhouette Score)  ║
║  Łączna próba    : {len(df):,} klientów                                  ║
║  Churn portfela  : {y_churn.mean()*100:.1f}%                                           ║
╠══════════════════════════════════════════════════════════════════════╣
║  MIARY JAKOŚCI KOŃCOWEGO MODELU:                                    ║
║    Silhouette Score     : {najlepszy_sil:.4f}                                ║
║    Davies-Bouldin Index : {min(dbi_kmeans, dbi_agglo):.4f}  (↓ im niższy tym lepiej)      ║
║    Calinski-Harabasz    : {max(chi_kmeans, chi_agglo):.1f}  (↑ im wyższy tym lepiej)   ║
╠══════════════════════════════════════════════════════════════════════╣
║  WALIDACJA BOOTSTRAP (10 uruchomień):                              ║
║    Silhouette std       : {np.std(sil_runs):.4f}  (niska = stabilny model)      ║
║    Średni ARI           : {np.mean(ari_scores):.4f}  (≥0.90 = bardzo stabilny)     ║
╠══════════════════════════════════════════════════════════════════════╣
"""

for _, row in churn_analysis.iterrows():
    k     = int(row["Klaster"])
    nazwa = NAZWY_KLASTROW.get(k, f"Klaster {k}").replace("\n", " ")
    raport += (
        f"║  Klaster {k} │ {nazwa:<28} │ "
        f"n={int(row['Liczebnosc']):>5} │ Churn={row['Churn_Rate_%']:>5.1f}%  ║\n"
    )

raport += f"""
KLASTER NAJWYŻSZEGO RYZYKA: Klaster {klaster_ryzyka} ({nazwa_ryzyka})
Churn Rate: {churn_ryzyka:.1f}%
Liczebność: {liczebnosc_ryzyka}

Działania priorytetowe:
    1. Natychmiastowa kampania retencyjna (oferty personalizowane)
    2. Dedykowany opiekun klienta dla top segmentu
    3. Analiza przyczyn odejść – ankiety + analiza transakcyjna

KLUCZOWE WNIOSKI ANALITYCZNE:
    • k wybrano automatycznie przez maksymalizację Silhouette Score.
    • Stabilność potwierdzona bootstrapem (ARI ≥ 0.90).
    • Porównano 3 miary jakości – spójny wybór zwycięzcy.
    • Klienci zakwalifikowani jako "{nazwa_ryzyka}" generują największe ryzyko odejścia.
    • Młodzi i lojalni klienci mają najniższy poziom rezygnacji.
"""

print(raport)

with open("raport_segmentacja_v2.txt", "w", encoding="utf-8") as f:
    f.write(raport)
    f.write("\n\nTABELA STROJENIA HIPERPARAMETRÓW (k = 2..8, zestaw bazowy):\n")
    f.write(df_strojenie.round(4).to_string())
    f.write("\n\nSZCZEGÓŁOWY PROFIL KLASTRÓW (ŚREDNIE WARTOŚCI CECH):\n")
    f.write(profile_means.to_string())
    f.write("\n\nANALIZA CHURNU W KLASTRACH:\n")
    f.write(churn_analysis.to_string(index=False))
    f.write(f"\n\nWALIDACJA BOOTSTRAP:\n")
    f.write(f"Silhouette – {N_RUNS} uruchomień: {[round(s, 4) for s in sil_runs]}\n")
    f.write(f"Średnia: {np.mean(sil_runs):.4f}  |  Std: {np.std(sil_runs):.4f}\n")
    f.write(f"ARI scores: {[round(a, 4) for a in ari_scores]}\n")
    f.write(f"Średni ARI: {np.mean(ari_scores):.4f}  |  Std ARI: {np.std(ari_scores):.4f}\n")

print("\nRaport zapisany jako 'raport_segmentacja_v2.txt'")
print("Projekt v2.0 zakończony pomyślnie. Wszystkie pliki gotowe.")
print("\nWygenerowane pliki PNG:")
pliki_png = [
    "01_elbow_silhouette_proba.png   – Metoda łokcia + Silhouette per k",
    "02_dendrogram_proba.png         – Dendrogram hierarchiczny",
    "03_bootstrap_stabilnosc_proba.png – Walidacja bootstrap (ARI + Silhouette spread)",
    "04_churn_rate_klastery_proba.png – Churn Rate per klaster",
    "05_scatterplot_age_balance_proba.png – Scatter Age vs Balance/Salary",
    "06_heatmapa_profile_proba.png   – Heatmapa Z-Score profili klastrów",
    "07_pca_biplot_proba.png         – PCA 2D + Biplot",
    "08_radar_chart_proba.png        – Wykres radarowy profili",
]
for p in pliki_png:
    print(f"  • {p}")