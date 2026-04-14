import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA



st.set_page_config(page_title="User Segmentation Dashboard", layout="wide")

st.title("App User Behavior Segmentation Dashboard")

@st.cache_data
def load_data():
    return pd.read_csv(r"C:\Users\acer\OneDrive\python files\App User Behaviour\output.csv")

df = load_data()

cluster_map = {
    "High Engagement": 0,
    "Moderate Users": 1,
    "At-Risk Users": 2,
    "Occasional Users": 3
}

df['cluster'] = df['User_Behaviour'].map(cluster_map)


st.subheader("Elbow Method (Optimal K)")


st.sidebar.header("Filters")

cluster_options = df['User_Behaviour'].unique()
selected_cluster = st.sidebar.multiselect(
    "Select Cluster",
    cluster_options,
    default=cluster_options
)

filtered_df = df[df['User_Behaviour'].isin(selected_cluster)]

st.subheader("Key Metrics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Users", len(filtered_df))

with col2:
    st.metric("Avg Engagement Score", round(filtered_df['engagement_score'].mean(), 2))

with col3:
    st.metric("Avg Session Duration", round(filtered_df['daily_active_minutes'].mean(), 2))


st.subheader("Cluster Distribution")

fig1, ax1 = plt.subplots()
filtered_df['User_Behaviour'].value_counts().plot(kind='bar', ax=ax1)
ax1.set_ylabel("User Count")
ax1.set_xlabel("Cluster")
st.pyplot(fig1)



st.subheader("PCA Cluster Visualization")

features = df.select_dtypes(include=['int64','float64']).drop(columns=['cluster'])


features = features.replace([np.inf, -np.inf], np.nan)
features = features.fillna(features.mean())


pca = PCA(n_components=2)
pca_result = pca.fit_transform(features)


df['PCA1'] = pca_result[:, 0]
df['PCA2'] = pca_result[:, 1]


filtered_df = df[df['User_Behaviour'].isin(selected_cluster)]


fig, ax = plt.subplots(figsize=(8,6))

for cluster in filtered_df['User_Behaviour'].unique():
    subset = filtered_df[filtered_df['User_Behaviour'] == cluster]
    
    ax.scatter(
        subset['PCA1'],
        subset['PCA2'],
        label=f"Cluster {cluster}",
        s=10,        
        alpha=0.6     
    )


ax.legend(title="Clusters")
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_title("PCA Projection of Clusters")

st.pyplot(fig)

st.subheader("Feature Distribution")

feature = st.selectbox("Select Feature", features.columns)

fig4, ax4 = plt.subplots()
sns.boxplot(x='User_Behaviour', y=feature, data=filtered_df, ax=ax4)
st.pyplot(fig4)


st.subheader("User Data")

st.dataframe(filtered_df.head(100))


