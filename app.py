import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px

st.set_page_config(
    page_title="Dashboard Klastering",
    layout="wide"
)

st.title("📊 Dashboard Klastering Data")
st.write("Upload dataset CSV untuk melakukan clustering")

# Upload file
uploaded_file = st.file_uploader(
    "Upload Dataset CSV",
    type=["csv"]
)

# Pilih jumlah cluster
k = st.selectbox(
    "Jumlah Cluster",
    [2, 3, 4, 5]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Preview Dataset")
        st.dataframe(df)

        # Validasi kolom
        if df.shape[1] < 2:
            st.error("Dataset minimal 2 kolom")
            st.stop()

        fitur_kolom = df.columns[1:]

        for col in fitur_kolom:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        df_clean = df.dropna().copy()
        X = df_clean[fitur_kolom]

        # Normalisasi
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # KMeans
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        df_clean["Cluster"] = kmeans.fit_predict(X_scaled) + 1

        st.success("Clustering berhasil!")

        # Filter cluster
        cluster_filter = st.selectbox(
            "Filter Cluster",
            ["Semua"] + [f"Cluster {i}" for i in range(1, k+1)]
        )

        filtered_df = df_clean.copy()

        if cluster_filter != "Semua":
            selected_cluster = int(cluster_filter.split()[-1])
            filtered_df = df_clean[
                df_clean["Cluster"] == selected_cluster
            ]

        # Metric Cards
        col1, col2, col3 = st.columns(3)

        col1.metric("Total Data", len(filtered_df))
        col2.metric("Jumlah Cluster", k)
        col3.metric("Jumlah Fitur", len(fitur_kolom))

        # Scatter Plot
        if len(fitur_kolom) >= 2:
            fig = px.scatter(
                filtered_df,
                x=fitur_kolom[0],
                y=fitur_kolom[1],
                color=filtered_df["Cluster"].astype(str),
                hover_data=[df.columns[0]],
                title="Visualisasi Cluster"
            )

            st.plotly_chart(fig, use_container_width=True)

        # Tabel hasil
        st.subheader("Hasil Clustering")
        st.dataframe(filtered_df)

        # Ringkasan cluster
        st.subheader("Rata-rata Tiap Cluster")

        summary = (
            df_clean.groupby("Cluster")[fitur_kolom]
            .mean()
            .round(2)
            .reset_index()
        )

        st.dataframe(summary)

    except Exception as e:
        st.error(f"Error: {str(e)}")