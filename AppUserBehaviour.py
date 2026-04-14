import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.cluster import KMeans

data = pd.read_csv(r"C:\Users\acer\OneDrive\python files\App User Behaviour\app_user_behavior_dataset.csv")
df = pd.DataFrame(data)

df['rating_given'] = df['rating_given'].fillna(df['rating_given'].median()).astype(int)

df_train = df.drop('user_id', axis=1)

num_cols = df_train.select_dtypes(include="number").columns

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower=lower, upper=upper)

le = LabelEncoder()

cat_cols = df_train.select_dtypes(include=["object", "category"]).columns

for col in cat_cols:
    df_train[col] = le.fit_transform(df_train[col].astype(str))


kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_train["Cluster"] = kmeans.fit_predict(df_train)

cluster_means = df_train.groupby("Cluster")[num_cols].mean().mean(axis=1).sort_values(ascending=False)
label_map = {
    cluster_means.index[0]: "High Engagement Users",
    cluster_means.index[1]: "Moderate Engagement Users",
    cluster_means.index[2]: "Occasional Users",
    cluster_means.index[3]: "Low Engagement / At-Risk Users"
}

df["User_Behaviour"] = df_train["Cluster"].map(label_map)

df.to_csv("output.csv", index=False)

features = df.select_dtypes(include=['int64','float64']).drop(columns=['cluster'])
labels = df['cluster']
X = features

inertia = kmeans.inertia_
sil_score = silhouette_score(features, labels)
db_index = davies_bouldin_score(features, labels)


wcss = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)


wcss_diff = np.diff(wcss)              
wcss_diff2 = np.diff(wcss_diff)        

optimal_k = K_range[np.argmax(wcss_diff2) + 2]  

print('inertia =',inertia)
print('silhouette_score =',sil_score)
print('davies_bouldin_score =', db_index)
print("Optimal K:", optimal_k)