import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv('dane_banki.csv')
df = df.drop(columns=['RowNumber','CustomerId','Surname','Exited'])
df = pd.get_dummies(df, columns=['Geography','Gender'], drop_first=False)
df['Balance_to_Salary_Ratio'] = np.where(df['EstimatedSalary'] != 0, df['Balance'] / df['EstimatedSalary'], 0)
p99 = df['Balance_to_Salary_Ratio'].quantile(0.99)
df['Balance_to_Salary_Ratio'] = df['Balance_to_Salary_Ratio'].clip(upper=p99)
df['Tenure_to_Age_Ratio'] = df['Tenure'] / df['Age']

X = df[['Age','NumOfProducts','Balance_to_Salary_Ratio','Tenure_to_Age_Ratio']]
X_scaled = StandardScaler().fit_transform(X)

Ks = list(range(2, 11))
sil = []
inert = []
for k in Ks:
    km = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil.append(silhouette_score(X_scaled, labels, random_state=42))
    inert.append(km.inertia_)

opt = Ks[np.argmax(np.diff(-np.diff(inert))) + 1]
print('Ks:', Ks)
print('Silhouette:', [round(v, 4) for v in sil])
print('Optimal k:', opt)
print('Silhouette k=4:', round(sil[Ks.index(4)], 4))
