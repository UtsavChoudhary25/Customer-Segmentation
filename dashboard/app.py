import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Segmentation Dashboard")
st.markdown("### Data Science Internship Project")

# -----------------------------------------------------
# PATHS
# -----------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "marketing_campaign.csv"
MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"

# -----------------------------------------------------
# LOAD DATA
# -----------------------------------------------------

df = pd.read_csv(DATA_PATH, sep="\t")

# -----------------------------------------------------
# PREPROCESSING
# -----------------------------------------------------

df["Income"] = df["Income"].fillna(df["Income"].median())

df["Age"] = 2026 - df["Year_Birth"]

df["Total_Spending"] = (
    df["MntWines"] +
    df["MntFruits"] +
    df["MntMeatProducts"] +
    df["MntFishProducts"] +
    df["MntSweetProducts"] +
    df["MntGoldProds"]
)

# -----------------------------------------------------
# LOAD MODEL
# -----------------------------------------------------

model = joblib.load(MODEL_PATH)

X = df[["Income", "Total_Spending"]]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

df["Cluster"] = model.predict(X_scaled)

# -----------------------------------------------------
# SIDEBAR
# -----------------------------------------------------

st.sidebar.title("Dashboard")

selected_cluster = st.sidebar.multiselect(
    "Select Cluster",
    sorted(df["Cluster"].unique()),
    default=sorted(df["Cluster"].unique())
)

filtered_df = df[df["Cluster"].isin(selected_cluster)]

# -----------------------------------------------------
# METRICS
# -----------------------------------------------------

st.header("Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Customers", len(filtered_df))
col2.metric("Average Income", f"${int(filtered_df['Income'].mean())}")
col3.metric("Average Spending", f"${int(filtered_df['Total_Spending'].mean())}")
col4.metric("Clusters", filtered_df["Cluster"].nunique())

# -----------------------------------------------------
# DATASET
# -----------------------------------------------------

st.header("Dataset Preview")

st.dataframe(filtered_df.head())

# -----------------------------------------------------
# AGE & INCOME
# -----------------------------------------------------

left, right = st.columns(2)

with left:

    st.subheader("Age Distribution")

    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(filtered_df["Age"], bins=20)

    ax.set_xlabel("Age")
    ax.set_ylabel("Customers")

    st.pyplot(fig)

with right:

    st.subheader("Income Distribution")

    fig, ax = plt.subplots(figsize=(6,4))

    ax.hist(filtered_df["Income"], bins=25)

    ax.set_xlabel("Income")

    st.pyplot(fig)

# -----------------------------------------------------
# PRODUCT SPENDING
# -----------------------------------------------------

st.header("Product Spending")

spending = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]

fig, ax = plt.subplots(figsize=(10,5))

filtered_df[spending].sum().sort_values().plot(
    kind="bar",
    ax=ax
)

ax.set_ylabel("Total Spending")

st.pyplot(fig)

# -----------------------------------------------------
# PURCHASE CHANNEL
# -----------------------------------------------------

st.header("Purchase Channels")

purchase = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases"
]

fig, ax = plt.subplots(figsize=(8,4))

filtered_df[purchase].sum().plot(
    kind="bar",
    ax=ax
)

st.pyplot(fig)

# -----------------------------------------------------
# CLUSTER DISTRIBUTION
# -----------------------------------------------------

st.header("Cluster Distribution")

fig, ax = plt.subplots(figsize=(7,4))

filtered_df["Cluster"].value_counts().sort_index().plot(
    kind="bar",
    ax=ax
)

ax.set_xlabel("Cluster")
ax.set_ylabel("Customers")

st.pyplot(fig)

# -----------------------------------------------------
# SEGMENTATION
# -----------------------------------------------------

st.header("Customer Segmentation")

fig, ax = plt.subplots(figsize=(9,6))

sns.scatterplot(
    data=filtered_df,
    x="Income",
    y="Total_Spending",
    hue="Cluster",
    palette="Set2",
    s=80,
    ax=ax
)

st.pyplot(fig)

# -----------------------------------------------------
# CORRELATION
# -----------------------------------------------------

st.header("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(11,8))

sns.heatmap(
    filtered_df.select_dtypes(include="number").corr(),
    cmap="coolwarm",
    linewidths=.5,
    ax=ax
)

st.pyplot(fig)

# -----------------------------------------------------
# CLUSTER SUMMARY
# -----------------------------------------------------

st.header("Cluster Summary")

summary = filtered_df.groupby("Cluster")[["Income","Total_Spending"]].mean()

st.dataframe(summary)

# -----------------------------------------------------
# DOWNLOAD
# -----------------------------------------------------

csv = filtered_df.to_csv(index=False)

st.download_button(
    "Download Filtered Dataset",
    csv,
    "customer_segments.csv",
    "text/csv"
)

st.success("Dashboard Loaded Successfully!")