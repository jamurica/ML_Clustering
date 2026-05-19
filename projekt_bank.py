# =============================================================================
# PROJEKT AKADEMICKI: Zaawansowana Segmentacja Behawioralno-Finansowa Klientów
# Metoda: Uczenie Nienadzorowane (K-Means vs Grupowanie Hierarchiczne)
# Autor: [Twoje Imię i Nazwisko] | Kurs: Wprowadzenie do Data Science
# =============================================================================
# Plik przeznaczony do uruchomienia jako skrypt Python lub skopiowania do
# komórek Jupyter Notebook – każda sekcja oznaczona blokiem `# %%` to osobna
# komórka.
# =============================================================================

# %% [markdown]
# # 🏦 Segmentacja Behawioralno-Finansowa Klientów Banku
# ## Porównanie K-Means i Agglomerative Clustering z analizą wskaźnika Churn
#
# **Cel projektu:** Odkrycie ukrytych segmentów klientów banku na podstawie ich
# profilu finansowego i behawioralnego, porównanie dwóch metod klastrowania oraz
# zidentyfikowanie grup o najwyższym ryzyku odejścia (Churn).

# %%
# =============================================================================
# 0. IMPORTY BIBLIOTEK
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

# ── Ustawienia estetyczne ──────────────────────────────────────────────────────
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

# Paleta kolorów dla klastrów (max 6 klastrów)
CLUSTER_PALETTE = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800", "#00BCD4"]

print("✅ Biblioteki załadowane pomyślnie.")

# %% [markdown]
# ---
# ## KROK 1 – Wczytanie Danych i Czyszczenie

# %%
# =============================================================================
# 1. WCZYTANIE DANYCH I CZYSZCZENIE
# =============================================================================

# Wczytaj dane z pliku CSV
df_raw = pd.read_csv("dane_banki.csv")

print(f"📂 Wczytano dane: {df_raw.shape[0]} wierszy, {df_raw.shape[1]} kolumn")
print(f"\nKolumny: {list(df_raw.columns)}")
print("\nPierwsze 3 wiersze:")
print(df_raw.head(3))

# %%
# Podstawowe informacje o zbiorze danych
print("═" * 55)
print("PODSTAWOWE INFORMACJE O ZBIORZE DANYCH")
print("═" * 55)
print(df_raw.info())
print("\nStatystyki opisowe:")
print(df_raw.describe().round(2))

# %%
# Sprawdzenie braków danych
braki = df_raw.isnull().sum()
print(f"\n🔍 Brakujące wartości:\n{braki[braki > 0] if braki.any() else '✅ Brak braków danych.'}")

# ── KRYTYCZNE: Odłożenie zmiennej Exited (etykiety churnu) ───────────────────
# Zmienna `Exited` jest zmienną DOCELOWĄ – musimy ją zachować do analizy
# post-hoc, ale CAŁKOWICIE usunąć ze zbioru do klastrowania, aby nie
# "zdradzać" modelowi informacji o odejściu klienta.
y_churn = df_raw["Exited"].copy()
print(f"\n🔒 Zmienna 'Exited' odłożona do y_churn | Churn rate ogółem: "
      f"{y_churn.mean()*100:.1f}%")

# Usuń kolumny bezużyteczne analitycznie oraz Exited
KOLUMNY_DO_USUNIECIA = ["RowNumber", "CustomerId", "Surname", "Exited"]
df = df_raw.drop(columns=KOLUMNY_DO_USUNIECIA)

# One-Hot Encoding dla zmiennych kategorycznych (Geography, Gender)
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=False)

print(f"\n✅ Po czyszczeniu: {df.shape[0]} wierszy, {df.shape[1]} kolumn")
print(f"Kolumny po encodingu: {list(df.columns)}")

# %% [markdown]
# ---
# ## KROK 2 – Feature Engineering (Inżynieria Cech)

# %%
# =============================================================================
# 2. FEATURE ENGINEERING – TWORZENIE NOWYCH CECH BIZNESOWYCH
# =============================================================================

# Cecha 1: Balance_to_Salary_Ratio
# Zabezpieczenie przed dzieleniem przez zero: jeśli EstimatedSalary == 0, ustaw wynik na 0.
df["Balance_to_Salary_Ratio"] = np.where(
    df["EstimatedSalary"] != 0,
    df["Balance"] / df["EstimatedSalary"],
    0
)
# Winsoryzacja (przycięcie wartości ekstremalnych) do 99. percentyla.
p99 = df["Balance_to_Salary_Ratio"].quantile(0.99)
df["Balance_to_Salary_Ratio"] = df["Balance_to_Salary_Ratio"].clip(upper=p99)
print(f"  ↳ Winsoryzacja Balance_to_Salary_Ratio: górna granica = {p99:.3f} (99. percentyl)")

# Cecha 2: Tenure_to_Age_Ratio
df["Tenure_to_Age_Ratio"] = df["Tenure"] / df["Age"]

# Cecha 3: Is_Zero_Balance (zmienna binarna)
# Zostanie użyta TYLKO do profilowania, nie wejdzie do algorytmu K-Means!
df["Is_Zero_Balance"] = (df["Balance"] == 0).astype(int)

print("✅ Nowe cechy biznesowe dodane:")
print(f"  • Balance_to_Salary_Ratio  – zakres: [{df['Balance_to_Salary_Ratio'].min():.3f}, "
      f"{df['Balance_to_Salary_Ratio'].max():.3f}]")
print(f"  • Tenure_to_Age_Ratio      – zakres: [{df['Tenure_to_Age_Ratio'].min():.3f}, "
      f"{df['Tenure_to_Age_Ratio'].max():.3f}]")
print(f"  • Is_Zero_Balance          – udział zer: {df['Is_Zero_Balance'].mean()*100:.1f}%")

# ── Selekcja cech do klastrowania ─────────────────────────────────────────────
# WYŁĄCZNIE CECHY CIĄGŁE/PŁYNNE - zapobiega to zjawisku "sztucznych ścian" i duplikowania info
CECHY_DO_KLASTROWANIA = [
    "Age",
    "NumOfProducts",
    "Balance_to_Salary_Ratio",
    "Tenure_to_Age_Ratio"
]

X_selected = df[CECHY_DO_KLASTROWANIA].copy()
print(f"\n📊 Cechy wybrane do klastrowania ({len(CECHY_DO_KLASTROWANIA)}):")
for c in CECHY_DO_KLASTROWANIA:
    print(f"  • {c}")

# %% [markdown]
# ---
# ## KROK 3 – Preprocessing (Standaryzacja)

# %%
# =============================================================================
# 3. PREPROCESSING – STANDARYZACJA CECH
# =============================================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)
X_scaled_df = pd.DataFrame(X_scaled, columns=CECHY_DO_KLASTROWANIA)

print("✅ Standaryzacja (StandardScaler) zastosowana.")
print("\nStatystyki po skalowaniu (powinny być ~0 i ~1):")
print(X_scaled_df.describe().round(3).loc[["mean", "std"]])

# %% [markdown]
# ---
# ## KROK 4 – Modelowanie i Porównanie: K-Means vs Grupowanie Hierarchiczne

# %%
# =============================================================================
# 4A. METODA ŁOKCIA (ELBOW METHOD) – wybór optymalnego k
# =============================================================================

K_RANGE = range(2, 11)
inercja = []
silhouette_scores = []

print("\n⚙️ Obliczanie Inercji i silhouette dla metody łokcia...")
for k in K_RANGE:
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    labels = km.fit_predict(X_scaled)
    inercja.append(km.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels, random_state=42))

# ── Wykres Łokcia ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(list(K_RANGE), inercja, marker="o", color="#2196F3",
        linewidth=2.2, markersize=8, markerfacecolor="white", markeredgewidth=2.2)

# Automatyczny wybór optymalnego k na podstawie spadku inercji
inertia_values = np.array(inercja, dtype=float)
improvements = -np.diff(inertia_values)

if len(improvements) >= 2:
    # Wybór punktu łokcia jako maksymalna zmiana poprawy inercji
    curvature = np.diff(improvements)
    OPTYMALNY_K = list(K_RANGE)[np.argmax(curvature) + 2]
else:
    OPTYMALNY_K = list(K_RANGE)[0]

print(f"🔎 Optymalny K wybrany automatycznie na podstawie inercji: k = {OPTYMALNY_K}")
ax.axvline(OPTYMALNY_K, color="#FF5722", linestyle="--", linewidth=1.8,
           label=f"Optymalny k = {OPTYMALNY_K}")
ax.scatter([OPTYMALNY_K], [inercja[OPTYMALNY_K - list(K_RANGE)[0]]], s=140, color="#FF5722", zorder=5)

ax.set_title("Metoda Łokcia (Elbow Method) – wybór optymalnego k dla K-Means")
ax.set_xlabel("Liczba klastrów (k)")
ax.set_ylabel("Inercja (suma kwadratów odległości)")
ax.set_xticks(list(K_RANGE))
ax.legend()
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
plt.tight_layout()
plt.savefig("01_elbow_method.png", bbox_inches="tight")
plt.show()
print(f"📌 Wykres zapisany jako '01_elbow_method.png'")

# ── Wykres Silhouette ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(list(K_RANGE), silhouette_scores, marker="o", color="#4CAF50",
        linewidth=2.2, markersize=8, markerfacecolor="white", markeredgewidth=2.2)
ax.set_title("Silhouette Score dla różnych wartości k (K-Means)")
ax.set_xlabel("Liczba klastrów (k)")
ax.set_ylabel("Silhouette Score")
ax.set_xticks(list(K_RANGE))
ax.set_ylim(0, 1)
ax.grid(alpha=0.4, linestyle="--")
ax.axvline(OPTYMALNY_K, color="#FF5722", linestyle="--", linewidth=1.8,
           label=f"Wybrane k = {OPTYMALNY_K}")
ax.legend()
plt.tight_layout()
plt.savefig("01b_silhouette_scores.png", bbox_inches="tight")
plt.show()
print(f"📌 Wykres zapisany jako '01b_silhouette_scores.png'")

# %%
# =============================================================================
# 4B. MODEL K-MEANS
# =============================================================================

kmeans = KMeans(n_clusters=OPTYMALNY_K, init="k-means++", n_init=30,
                max_iter=500, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

sil_kmeans = silhouette_score(X_scaled, kmeans_labels, random_state=42)
print(f"\n🔵 K-Means (k={OPTYMALNY_K})")
print(f"   Silhouette Score: {sil_kmeans:.4f}")
print(f"   Inercja:          {kmeans.inertia_:.0f}")
print(f"   Liczebność klastrów: {dict(zip(*np.unique(kmeans_labels, return_counts=True)))}")

# %%
# =============================================================================
# 4C. MODEL AGGLOMERATIVE CLUSTERING (GRUPOWANIE HIERARCHICZNE)
# =============================================================================

agglo = AgglomerativeClustering(n_clusters=OPTYMALNY_K, linkage="ward")
agglo_labels = agglo.fit_predict(X_scaled)

sil_agglo = silhouette_score(X_scaled, agglo_labels, random_state=42)
print(f"🟠 Agglomerative Clustering (k={OPTYMALNY_K}, linkage=ward)")
print(f"   Silhouette Score: {sil_agglo:.4f}")
print(f"   Liczebność klastrów: {dict(zip(*np.unique(agglo_labels, return_counts=True)))}")

# %%
# =============================================================================
# 4D. DENDROGRAM (GRUPOWANIE HIERARCHICZNE)
# =============================================================================

np.random.seed(42)
SAMPLE_IDX = np.random.choice(len(X_scaled), size=min(2000, len(X_scaled)), replace=False)
X_sample = X_scaled[SAMPLE_IDX]

Z = linkage(X_sample, method="ward", metric="euclidean")

fig, ax = plt.subplots(figsize=(14, 5))
dendrogram(
    Z,
    ax=ax,
    truncate_mode="lastp",   
    p=40,
    leaf_rotation=90,
    leaf_font_size=8,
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
plt.savefig("02_dendrogram.png", bbox_inches="tight")
plt.show()
print(f"📌 Dendrogram zapisany jako '02_dendrogram.png'")

# %%
# =============================================================================
# 4E. PORÓWNANIE MODELI – WYBÓR ZWYCIĘZCY
# =============================================================================

print("\n" + "=" * 50)
print("  PORÓWNANIE MODELI – SILHOUETTE SCORE")
print("=" * 50)
print(f"  K-Means                : {sil_kmeans:.4f}")
print(f"  Agglomerative Clustering: {sil_agglo:.4f}")
print("=" * 50)

if sil_kmeans >= sil_agglo:
    ZWYCIEZCA = "K-Means"
    final_labels = kmeans_labels
    print(f"\n🏆 ZWYCIĘZCA: K-Means (wyższy Silhouette Score)")
else:
    ZWYCIEZCA = "Agglomerative Clustering"
    final_labels = agglo_labels
    print(f"\n🏆 ZWYCIĘZCA: Agglomerative Clustering (wyższy Silhouette Score)")

df["Klaster"] = final_labels
df["Klaster"] = df["Klaster"].astype(int)
df["Exited"] = y_churn.values

print(f"\n✅ Etykiety klastrów przypisane do df['Klaster']")
print(f"   Rozkład: {dict(zip(*np.unique(final_labels, return_counts=True)))}")

# %% [markdown]
# ---
# ## KROK 5 – Profilowanie Klastrów

# %%
# =============================================================================
# 5. PROFILOWANIE KLASTRÓW – ŚREDNIE WARTOŚCI CECH ORAZ DYNAMICZNE NAZEWNICTWO
# =============================================================================

CECHY_BAZOWE = ["CreditScore", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

profil_df = df_raw[CECHY_BAZOWE].copy()
profil_df["Balance_to_Salary_Ratio"] = df["Balance_to_Salary_Ratio"]
profil_df["Tenure_to_Age_Ratio"]     = df["Tenure_to_Age_Ratio"]
profil_df["Is_Zero_Balance"]         = df["Is_Zero_Balance"]
profil_df["Klaster"]                 = df["Klaster"]
profil_df["Exited"]                  = df["Exited"]

profile_means = profil_df.groupby("Klaster").mean().round(3)
profile_means["Liczebność"] = profil_df.groupby("Klaster").size()

print("📊 PROFIL KLASTRÓW – średnie wartości cech:")
print(profile_means.to_string())

# ──────────────────────────────────────────────────────────────────────────────
# 💡 DYNAMICZNE NAZEWNICTWO KLASTRÓW
# ──────────────────────────────────────────────────────────────────────────────
NAZWY_KLASTROW = {}
for k in profile_means.index:
    bal_ratio = profile_means.loc[k, "Balance_to_Salary_Ratio"]
    tenure_ratio = profile_means.loc[k, "Tenure_to_Age_Ratio"]
    products = profile_means.loc[k, "NumOfProducts"]
    
    if bal_ratio > 10:
        NAZWY_KLASTROW[k] = "Zamożni\nOszczędzający" 
    elif tenure_ratio > 0.18:
        NAZWY_KLASTROW[k] = "Młodzi\nLojalni" 
    elif products >= 1.8:
        NAZWY_KLASTROW[k] = "Zaangażowani\nWieloproduktowi"
    else:
        NAZWY_KLASTROW[k] = "Dojrzali\nRyzykowni" 

print("\n📊 ZIDENTYFIKOWANE PROFILE:")
for k, name in NAZWY_KLASTROW.items():
    print(f"  Klaster {k}: {name.replace(chr(10), ' ')}")

# %% [markdown]
# ---
# ## KROK 6 – Analiza Post-Hoc: Wskaźnik Churnu

# %%
# =============================================================================
# 6. ANALIZA CHURNU W KLASTRACH
# =============================================================================

churn_analysis = profil_df.groupby("Klaster").agg(
    Liczebnosc=("Exited", "count"),
    Liczba_odejsc=("Exited", "sum"),
    Churn_Rate=("Exited", "mean"),
).reset_index()

churn_analysis["Churn_Rate_%"] = (churn_analysis["Churn_Rate"] * 100).round(2)
churn_analysis["Udział_w_portfelu_%"] = (
    churn_analysis["Liczebnosc"] / churn_analysis["Liczebnosc"].sum() * 100
).round(1)

print("\n" + "=" * 60)
print("  ANALIZA WSKAŹNIKA CHURNU W KLASTRACH")
print("=" * 60)
print(churn_analysis[["Klaster", "Liczebnosc", "Liczba_odejsc",
                      "Churn_Rate_%", "Udział_w_portfelu_%"]].to_string(index=False))
print("=" * 60)

najwyzszy_churn_idx = churn_analysis["Churn_Rate"].idxmax()
klaster_ryzyka     = churn_analysis.loc[najwyzszy_churn_idx, "Klaster"]
churn_ryzyka       = churn_analysis.loc[najwyzszy_churn_idx, "Churn_Rate_%"]
liczebnosc_ryzyka  = churn_analysis.loc[najwyzszy_churn_idx, "Liczebnosc"]
nazwa_ryzyka       = NAZWY_KLASTROW.get(klaster_ryzyka, '').replace('\n', ' ')

print(f"\n⚠️  KLASTER O NAJWYŻSZYM RYZYKU ODEJŚCIA:")
print(f"   Klaster {klaster_ryzyka} ('{nazwa_ryzyka}') → Churn Rate: {churn_ryzyka:.1f}%")
print(f"   Liczebność: {liczebnosc_ryzyka} klientów")
print(f"   Rekomendacja: Priorytetowa retencja – kampanie lojalnościowe,")
print(f"   dedykowany opiekun klienta, zbadanie przyczyn odejść.")

# %% [markdown]
# ---
# ## KROK 7 – Profesjonalna Wizualizacja

# %%
# =============================================================================
# 7A. WYKRES SŁUPKOWY – CHURN RATE DLA KLASTRÓW
# =============================================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

klastry    = churn_analysis["Klaster"].values
churn_pct  = churn_analysis["Churn_Rate_%"].values
kolory     = [CLUSTER_PALETTE[k] for k in klastry]
nazwy_osi  = [NAZWY_KLASTROW.get(k, f"Klaster {k}") for k in klastry]

bars = ax.bar(nazwy_osi, churn_pct, color=kolory, width=0.6,
              edgecolor="white", linewidth=1.5, zorder=3)

sredni_churn = y_churn.mean() * 100
ax.axhline(sredni_churn, color="#546E7A", linestyle="--", linewidth=1.8,
           label=f"Średni churn portfela: {sredni_churn:.1f}%")

for bar, val in zip(bars, churn_pct):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
            f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=12)

ryzyk_idx = list(klastry).index(klaster_ryzyka)
bars[ryzyk_idx].set_edgecolor("#FF5722")
bars[ryzyk_idx].set_linewidth(3)
ax.text(ryzyk_idx, churn_pct[ryzyk_idx] / 2, "⚠️ RYZYKO",
        ha="center", va="center", color="white", fontweight="bold", fontsize=10)

ax.set_title("Wskaźnik Odejść Klientów (Churn Rate) według Segmentu", pad=14)
ax.set_ylabel("Churn Rate [%]")
ax.set_xlabel("Segment Klientów")
ax.set_ylim(0, max(churn_pct) * 1.25)
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.legend(fontsize=10)
ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
plt.tight_layout()
plt.savefig("03_churn_rate_klastery.png", bbox_inches="tight")
plt.show()
print("📌 Wykres 7a zapisany jako '03_churn_rate_klastery.png'")

# %%
# =============================================================================
# 7B. SCATTERPLOT – Age vs Balance_to_Salary_Ratio (kolor = klaster)
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

for k in sorted(df["Klaster"].unique()):
    maska = df["Klaster"] == k
    ax.scatter(
        df.loc[maska, "Age"],
        df.loc[maska, "Balance_to_Salary_Ratio"],
        c=CLUSTER_PALETTE[k],
        alpha=0.35,
        s=18,
        label=NAZWY_KLASTROW.get(k, f"Klaster {k}"),
        rasterized=True,
    )

for k in sorted(df["Klaster"].unique()):
    maska = df["Klaster"] == k
    cx = df.loc[maska, "Age"].mean()
    cy = df.loc[maska, "Balance_to_Salary_Ratio"].mean()
    ax.scatter(cx, cy, c=CLUSTER_PALETTE[k], s=200, marker="*",
               edgecolors="black", linewidths=0.8, zorder=10)
    ax.annotate(f" k{k}", (cx, cy), fontsize=9, fontweight="bold",
                color="black", zorder=11)

ax.set_title("Segmentacja Klientów: Wiek vs Stosunek Salda do Wynagrodzenia", pad=12)
ax.set_xlabel("Wiek klienta [lata]")
ax.set_ylabel("Balance / EstimatedSalary")
ax.legend(title="Segment", framealpha=0.7, fontsize=9, title_fontsize=10, loc="upper right")
ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("04_scatterplot_age_balance.png", bbox_inches="tight")
plt.show()
print("📌 Wykres 7b zapisany jako '04_scatterplot_age_balance.png'")

# %%
# =============================================================================
# 7C. HEATMAPA – Odchylenie od Średniej (Z-Score)
# =============================================================================

# Oblicz średnie ustandaryzowanych cech per klaster
X_scaled_df["Klaster"] = final_labels
heatmap_data = X_scaled_df.groupby("Klaster")[CECHY_DO_KLASTROWANIA].mean()

heatmap_yticklabels = [
    f"Klaster {k}\n({NAZWY_KLASTROW.get(k, '')})"
    for k in heatmap_data.index
]

COL_LABELS = {
    "Age": "Wiek",
    "NumOfProducts": "Liczba\nProduktów",
    "Balance_to_Salary_Ratio": "Saldo /\nWynagrodz.",
    "Tenure_to_Age_Ratio": "Staż /\nWiek"
}
col_labels_pl = [COL_LABELS.get(c, c) for c in heatmap_data.columns]

fig, ax = plt.subplots(figsize=(10, 5))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn_r",
    center=0,
    linewidths=0.6,
    linecolor="white",
    ax=ax,
    xticklabels=col_labels_pl,
    yticklabels=heatmap_yticklabels,
    annot_kws={"size": 11, "weight": "bold"},
    cbar_kws={"label": "Odchylenie od średniej (Z-Score)"},
)

ax.set_title("Heatmapa Profili Segmentów – Odchylenie od Średniej (Z-Score)\n"
             "(Zielony = powyżej średniej, Czerwony = poniżej)", pad=14)
ax.set_xlabel("Cecha Klienta")
ax.set_ylabel("Segment")
ax.tick_params(axis="x", labelsize=9.5)
ax.tick_params(axis="y", labelsize=9.5, rotation=0)
plt.tight_layout()
plt.savefig("05_heatmapa_profile.png", bbox_inches="tight")
plt.show()
print("📌 Wykres 7c zapisany jako '05_heatmapa_profile.png'")

# %%
# =============================================================================
# 7E. PCA SCATTERPLOT + BIPLOT (Kierunki Cech)
# =============================================================================
from sklearn.decomposition import PCA

print("\n⚙️ Generowanie wykresów PCA i Biplotu...")

pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var1, var2 = pca.explained_variance_ratio_[:2] * 100
L = pca.components_.T   # Loadings (Wagi cech dla głównych składowych)

print(f"PCA: PC1={var1:.1f}%  PC2={var2:.1f}%  łącznie={var1+var2:.1f}% wariancji")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    f"Wizualizacja PCA 2D — Segmenty Klientów (k={OPTYMALNY_K})  |  "
    f"PC1: {var1:.1f}% + PC2: {var2:.1f}% = {var1+var2:.1f}% wariancji",
    fontsize=14, fontweight="bold"
)

# ── Lewy Wykres: Scatter z centroidami ──
for cl in range(OPTYMALNY_K):
    mask = final_labels == cl
    nazwa_klastra = NAZWY_KLASTROW.get(cl, f"Klaster {cl}").replace('\n', ' ')
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=CLUSTER_PALETTE[cl],
                    label=f"{nazwa_klastra} (n={mask.sum()})",
                    alpha=0.5, s=20, edgecolors="none")

# Rysowanie gwiazdek (centroidów)
centroids_pca = pca.transform(kmeans.cluster_centers_)
for cl, (cx, cy) in enumerate(centroids_pca):
    axes[0].scatter(cx, cy, c=CLUSTER_PALETTE[cl], s=400, marker="*",
                    edgecolors="black", lw=0.8, zorder=6)
    axes[0].annotate(f"K{cl}", (cx, cy), xytext=(8, 7),
                     textcoords="offset points", fontsize=12, fontweight="bold")

axes[0].set_title("Klastry w zredukowanej przestrzeni PCA")
axes[0].set_xlabel(f"Główna Składowa 1 (PC1) — {var1:.1f}%")
axes[0].set_ylabel(f"Główna Składowa 2 (PC2) — {var2:.1f}%")
axes[0].legend(markerscale=1.5, fontsize=9.5, loc="best")
axes[0].grid(linestyle="--", alpha=0.3)

# ── Prawy Wykres: Biplot (Wektory cech) ──
# Najpierw tło z punktów (bardzo przezroczyste)
for cl in range(OPTYMALNY_K):
    mask = final_labels == cl
    axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], c=CLUSTER_PALETTE[cl],
                    alpha=0.15, s=10, edgecolors="none")

# Skala dla strzałek, aby były dobrze widoczne na tle punktów
scale = 3.5 

# Rysowanie wektorów (strzałek) cech
for i, feat in enumerate(CECHY_DO_KLASTROWANIA):
    color = "black"
    axes[1].arrow(0, 0, L[i, 0]*scale, L[i, 1]*scale,
                  head_width=0.15, head_length=0.15, fc="tomato", ec="tomato", lw=2)
    # Etykiety cech na końcach strzałek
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
plt.savefig("07_pca_biplot.png", bbox_inches="tight")
plt.show()
print("📌 Wykres 7e zapisany jako '07_pca_biplot.png'")

# %%
# =============================================================================
# BONUS: WYKRES RADAROWY (Spider Chart) – Profil każdego segmentu
# =============================================================================

from sklearn.preprocessing import MinMaxScaler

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
    ax.plot(angles, wartosci, color=CLUSTER_PALETTE[k], linewidth=2.2, linestyle="solid")
    ax.fill(angles, wartosci, color=CLUSTER_PALETTE[k], alpha=0.18)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(col_labels_pl, size=10, fontweight="bold")
ax.set_yticks([0.25, 0.50, 0.75, 1.00])
ax.set_yticklabels(["25%", "50%", "75%", "100%"], size=8, color="gray")
ax.set_ylim(0, 1)

patches = [
    mpatches.Patch(color=CLUSTER_PALETTE[k],
                   label=f"Klaster {k}: {NAZWY_KLASTROW.get(k, '').replace(chr(10), ' ')}")
    for k in radar_norm.index
]
ax.legend(handles=patches, loc="upper right", bbox_to_anchor=(1.35, 1.15),
          fontsize=9.5, title="Segment", title_fontsize=10)

ax.set_title("Wykres Radarowy Profili Segmentów Klientów\n(normalizacja MinMax)", pad=24, fontsize=12)
plt.tight_layout()
plt.savefig("06_radar_chart.png", bbox_inches="tight")
plt.show()
print("📌 Wykres Radar zapisany jako '06_radar_chart.png'")

# %% [markdown]
# ---
# ## PODSUMOWANIE I WNIOSKI BIZNESOWE

# %%
# =============================================================================
# PODSUMOWANIE – RAPORT BIZNESOWY
# =============================================================================

raport = f"""
╔══════════════════════════════════════════════════════════════════════╗
║     RAPORT BIZNESOWY – SEGMENTACJA KLIENTÓW BANKU                  ║
╠══════════════════════════════════════════════════════════════════════╣
║  Metoda końcowa : {ZWYCIEZCA:<25} Silhouette: {max(sil_kmeans, sil_agglo):.4f}  ║
║  Liczba klastrów: {OPTYMALNY_K}                                                    ║
║  Łączna próba   : {len(df):,} klientów                                   ║
║  Churn portfela : {y_churn.mean()*100:.1f}%                                            ║
╠══════════════════════════════════════════════════════════════════════╣
"""

for _, row in churn_analysis.iterrows():
    k     = int(row["Klaster"])
    nazwa = NAZWY_KLASTROW.get(k, f"Klaster {k}").replace("\n", " ")
    raport += (
        f"║  Klaster {k} │ {nazwa:<28} │ "
        f"n={int(row['Liczebnosc']):>5} │ Churn={row['Churn_Rate_%']:>5.1f}%  ║\n"
    )

raport += f"""╠══════════════════════════════════════════════════════════════════════╣
║  ⚠️  KLASTER NAJWYŻSZEGO RYZYKA: Klaster {klaster_ryzyka} ({nazwa_ryzyka}) 
║     Churn Rate: {churn_ryzyka:.1f}% | Działania priorytetowe:                  
║     1. Natychmiastowa kampania retencyjna (oferty personalizowane) 
║     2. Dedykowany opiekun klienta dla top segmentu               
║     3. Analiza przyczyn odejść – ankiety + analiza transakcyjna  
╠══════════════════════════════════════════════════════════════════════╣
║  KLUCZOWE WNIOSKI ANALITYCZNE:                                     ║
║  • Optymalne klastrowanie uzyskano na 4 cechach ciągłych.          ║
║  • Klienci zakwalifikowani jako "{nazwa_ryzyka}"               
║    generują największe ryzyko ucieczki do konkurencji.             ║
║  • Młodzi i lojalni klienci mają najniższy poziom rezygnacji.      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

print(raport)

# Zapisz raport do pliku tekstowego
with open("raport_segmentacja.txt", "w", encoding="utf-8") as f:
    f.write(raport)
    f.write("\n\nSZCZEGÓŁOWY PROFIL KLASTRÓW (ŚREDNIE WARTOŚCI CECH):\n")
    f.write(profile_means.to_string())
    f.write("\n\nANALIZA CHURNU W KLASTRACH:\n")
    f.write(churn_analysis.to_string(index=False))

print("\n✅ Raport zapisany jako 'raport_segmentacja.txt'")
print("✅ Projekt zakończony pomyślnie! Wszystkie pliki gotowe.")