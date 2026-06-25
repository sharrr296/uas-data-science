import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# =========================
# PAGE CONFIG & CSS
# =========================
st.set_page_config(
    page_title="Dashboard Klastering Provinsi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Background Utama */
.stApp {
    background-color: #F4F7F6;
}

/* Header Banner */
.custom-header {
    background: linear-gradient(135deg, #1E3C72 0%, #2A5298 100%);
    padding: 25px 30px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.1);
}
.custom-header h1 { margin: 0; color: #FFFFFF !important; font-size: 2.2rem; font-weight: 700; }
.custom-header p { color: #EAEAEA; font-size: 1.1rem; margin-top: 5px; margin-bottom: 0; }

/* Metric Cards */
div[data-testid="metric-container"] {
    background: white;
    border-radius: 12px;
    padding: 15px 20px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.04);
    border-left: 5px solid #2A5298;
}

/* Styling Tabs agar lebih tebal */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}
.stTabs [data-baseweb="tab"] {
    background-color: white;
    border-radius: 5px 5px 0px 0px;
    padding: 10px 20px;
    box-shadow: 0 -2px 5px rgba(0,0,0,0.02);
}
</style>
""", unsafe_allow_html=True)

COLOR_MAP = {
    "Cluster Tinggi": "#FF4B4B",
    "Cluster Sedang": "#FFAA00",
    "Cluster Rendah": "#00CC96"
}

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df_tpt = pd.read_csv("Tingkat Pengangguran Terbuka Menurut Provinsi, 2025.csv")
    df_miskin = pd.read_csv("Persentase Penduduk Miskin (P0) Menurut Provinsi dan Daerah, 2025.csv")
    df_ipm = pd.read_csv("Indeks Pembangunan Manusia Menurut Provinsi, 2025.csv")

    tpt = df_tpt.iloc[3:].copy()
    tpt.columns = ["Provinsi", "Februari", "Agustus", "Tahunan"]
    tpt = tpt[["Provinsi", "Februari", "Agustus"]]
    tpt.rename(columns={"Februari": "tpt_februari", "Agustus": "tpt_agustus"}, inplace=True)
    tpt["tpt_februari"] = pd.to_numeric(tpt["tpt_februari"], errors="coerce")
    tpt["tpt_agustus"] = pd.to_numeric(tpt["tpt_agustus"], errors="coerce")

    miskin = df_miskin.iloc[4:].copy()
    miskin.columns = [
        "Provinsi", "Kota_Maret", "Kota_Sep", "Kota_Tahunan",
        "Desa_Maret", "Desa_Sep", "Desa_Tahunan",
        "Total_Maret", "Total_Sep", "Total_Tahunan"
    ]
    miskin = miskin[["Provinsi", "Total_Maret", "Total_Sep"]]
    miskin.rename(columns={"Total_Maret": "total_kemiskinan_maret", "Total_Sep": "total_kemiskinan_september"}, inplace=True)
    miskin["total_kemiskinan_maret"] = pd.to_numeric(miskin["total_kemiskinan_maret"], errors="coerce")
    miskin["total_kemiskinan_september"] = pd.to_numeric(miskin["total_kemiskinan_september"], errors="coerce")

    ipm = df_ipm.copy()
    ipm.columns = ["Provinsi", "IPM"]

    tpt["Provinsi"] = tpt["Provinsi"].str.upper()
    miskin["Provinsi"] = miskin["Provinsi"].str.upper()
    ipm["Provinsi"] = ipm["Provinsi"].str.upper()

    df = pd.merge(tpt, miskin, on="Provinsi")
    df = pd.merge(df, ipm, on="Provinsi")
    return df

df = load_data()

# =========================
# CLUSTERING
# =========================
features = [
    "tpt_februari", "tpt_agustus",
    "total_kemiskinan_maret", "total_kemiskinan_september", "IPM"
]

df = df.dropna(subset=features).copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# Hitung WCSS untuk Elbow
wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=features)
sorted_clusters = centroids["IPM"].sort_values().index.tolist()

cluster_label = {
    sorted_clusters[0]: "Cluster Rendah",
    sorted_clusters[1]: "Cluster Sedang",
    sorted_clusters[2]: "Cluster Tinggi"
}

df["Kategori Cluster"] = df["Cluster"].map(cluster_label)

# Fungsi bantuan agar background grafik Plotly transparan
def apply_transparent_bg(fig):
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=40, l=20, r=20, b=20)
    )
    return fig

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown("### ⚙️ Filter Dashboard")
    selected = st.selectbox(
        "🎯 Tampilkan Cluster",
        ["Semua", "Cluster Tinggi", "Cluster Sedang", "Cluster Rendah"]
    )
    st.divider()
    st.info("**Informasi:**\nPenamaan cluster (Tinggi, Sedang, Rendah) diurutkan secara otomatis berdasarkan nilai Indeks Pembangunan Manusia (IPM).")

filtered_df = df.copy()
if selected != "Semua":
    filtered_df = df[df["Kategori Cluster"] == selected]

# =========================
# HEADER & METRICS
# =========================
st.markdown("""
<div class="custom-header">
    <h1>📊 Dashboard Klastering Provinsi Indonesia 2025</h1>
    <p>Segmentasi Wilayah Berdasarkan TPT, Kemiskinan, dan IPM menggunakan K-Means</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("📌 Total Provinsi", len(filtered_df))
c2.metric("🗂️ Jumlah Cluster", df["Cluster"].nunique())
c3.metric("📈 Rata-rata IPM", f"{filtered_df['IPM'].mean():.2f}")
c4.metric("📉 Rata-rata Kemiskinan", f"{filtered_df['total_kemiskinan_maret'].mean():.2f}%")
st.write("")

# =========================
# TABS CONTENT
# =========================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Ringkasan", 
    "📐 Evaluasi Model (Elbow)", 
    "📈 Analisis Hubungan (Scatter)", 
    "📦 Distribusi Data (Boxplot)", 
    "📋 Detail Tabel"
])

with tab1:
    col1, col2 = st.columns([2, 1.2])
    with col1:
        fig_scatter_main = px.scatter(
            filtered_df, x="IPM", y="total_kemiskinan_maret",
            color="Kategori Cluster", color_discrete_map=COLOR_MAP,
            hover_name="Provinsi", size="IPM",
            title="<b>Peta Sebaran: IPM vs Kemiskinan (Maret)</b>",
            labels={"total_kemiskinan_maret": "Kemiskinan (%)"}
        )
        st.plotly_chart(apply_transparent_bg(fig_scatter_main), use_container_width=True)

    with col2:
        if selected == "Semua":
            cluster_count = df["Kategori Cluster"].value_counts().reset_index()
            cluster_count.columns = ["Cluster", "Jumlah"]
            fig_pie = px.pie(
                cluster_count, names="Cluster", values="Jumlah",
                color="Cluster", color_discrete_map=COLOR_MAP,
                hole=0.4, title="<b>Proporsi Cluster</b>"
            )
            st.plotly_chart(apply_transparent_bg(fig_pie), use_container_width=True)
        else:
            st.info(f"Visualisasi proporsi disembunyikan karena Anda sedang memfilter **{selected}**.")

with tab2:
    st.markdown("### Metode Elbow untuk Menentukan K Optimal")
    fig_elbow = px.line(
        x=list(range(1, 11)), y=wcss, markers=True,
        labels={"x": "Jumlah Cluster (k)", "y": "WCSS (Inertia)"}
    )
    fig_elbow.add_vline(x=3, line_dash="dash", line_color="red", annotation_text="Titik Patahan (Elbow) di k=3")
    fig_elbow.update_traces(line_color="#2A5298", marker=dict(size=8, color="#EF553B"))
    st.plotly_chart(apply_transparent_bg(fig_elbow), use_container_width=True)

with tab3:
    st.markdown("### Hubungan Antar Variabel (Multivariat)")
    scatter_pairs = [
        ("tpt_februari", "tpt_agustus", "TPT Feb vs TPT Agu"),
        ("IPM", "tpt_februari", "IPM vs TPT Feb"),
        ("IPM", "total_kemiskinan_september", "IPM vs Kemiskinan (Sep)"),
        ("total_kemiskinan_maret", "tpt_februari", "Kemiskinan (Mar) vs TPT Feb")
    ]
    
    # Menggunakan grid 2x2 agar lebih rapi
    for i in range(0, len(scatter_pairs), 2):
        sc1, sc2 = st.columns(2)
        with sc1:
            x_col, y_col, title = scatter_pairs[i]
            fig = px.scatter(filtered_df, x=x_col, y=y_col, color="Kategori Cluster", color_discrete_map=COLOR_MAP, hover_name="Provinsi", title=f"<b>{title}</b>")
            st.plotly_chart(apply_transparent_bg(fig), use_container_width=True)
        with sc2:
            if i + 1 < len(scatter_pairs):
                x_col2, y_col2, title2 = scatter_pairs[i+1]
                fig2 = px.scatter(filtered_df, x=x_col2, y=y_col2, color="Kategori Cluster", color_discrete_map=COLOR_MAP, hover_name="Provinsi", title=f"<b>{title2}</b>")
                st.plotly_chart(apply_transparent_bg(fig2), use_container_width=True)

with tab4:
    st.markdown("### Distribusi dan Identifikasi Outlier")
    box_features = [
        ("tpt_februari", "TPT Februari"), ("tpt_agustus", "TPT Agustus"),
        ("total_kemiskinan_maret", "Kemiskinan Maret"), ("IPM", "Indeks Pembangunan Manusia")
    ]
    
    # Menggunakan grid 2x2
    for i in range(0, len(box_features), 2):
        bc1, bc2 = st.columns(2)
        with bc1:
            col, title = box_features[i]
            fig = px.box(filtered_df, y=col, color="Kategori Cluster", color_discrete_map=COLOR_MAP, title=f"<b>Boxplot {title}</b>")
            st.plotly_chart(apply_transparent_bg(fig), use_container_width=True)
        with bc2:
            if i + 1 < len(box_features):
                col2, title2 = box_features[i+1]
                fig2 = px.box(filtered_df, y=col2, color="Kategori Cluster", color_discrete_map=COLOR_MAP, title=f"<b>Boxplot {title2}</b>")
                st.plotly_chart(apply_transparent_bg(fig2), use_container_width=True)

with tab5:
    st.markdown("### 📋 Tabel Data Interaktif")
    
    # Menggunakan st.column_config untuk visualisasi BAR tanpa perlu Matplotlib!
    st.dataframe(
        filtered_df.drop(columns=["Cluster"]),
        column_config={
            "Provinsi": st.column_config.TextColumn("Nama Provinsi"),
            "IPM": st.column_config.ProgressColumn(
                "IPM",
                help="Indeks Pembangunan Manusia",
                format="%.2f",
                min_value=60, # Disesuaikan dengan batas bawah IPM Indonesia umumnya
                max_value=90
            ),
            "total_kemiskinan_maret": st.column_config.ProgressColumn(
                "Kemiskinan Maret (%)",
                format="%.2f",
                min_value=0,
                max_value=30
            ),
            "Kategori Cluster": st.column_config.TextColumn("Status Cluster")
        },
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 📈 Ringkasan Rata-rata per Cluster")
    summary = df.groupby("Kategori Cluster")[features].mean().round(2).reset_index()
    st.dataframe(summary, use_container_width=True, hide_index=True)