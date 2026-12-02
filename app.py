from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = Path("data/earthquake_clustered.parquet")
METRICS_PATH = Path("data/model_metrics.json")
FEATURES = ["magnitude", "depth", "phasecount", "azimuth_gap"]
FEATURE_LABELS = {
    "magnitude": "Magnitude",
    "depth": "Depth (km)",
    "phasecount": "Phase Count",
    "azimuth_gap": "Azimuth Gap (°)",
}

st.set_page_config(
    page_title="Earthquake Clustering Analytics",
    page_icon="🌏",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Memuat dataset gempa...")
def load_data(path: str, modified_time: float) -> pd.DataFrame:
    del modified_time  # included in cache key so an updated file is reloaded
    data = pd.read_parquet(path)
    data["datetime"] = pd.to_datetime(data["datetime"], utc=True, errors="coerce")
    for column in ["latitude", "longitude", *FEATURES, "Cluster"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(
        subset=["datetime", "latitude", "longitude", *FEATURES, "Cluster"]
    ).copy()
    data["Cluster"] = data["Cluster"].astype(int)
    if "location" in data:
        data["location"] = data["location"].fillna("Unknown").astype(str)
    else:
        data["location"] = "Unknown"
    return data


@st.cache_data(show_spinner=False)
def load_metrics(path: str, modified_time: float) -> dict:
    del modified_time
    metrics_path = Path(path)
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def make_spatial_composition(data: pd.DataFrame, grid_size: float) -> pd.DataFrame:
    """Aggregate cluster composition into geographic grid cells."""
    work = data[["latitude", "longitude", "Cluster"]].copy()
    work["lat_bin"] = np.floor(work["latitude"] / grid_size) * grid_size
    work["lon_bin"] = np.floor(work["longitude"] / grid_size) * grid_size

    counts = (
        work.groupby(["lat_bin", "lon_bin", "Cluster"])
        .size()
        .unstack(fill_value=0)
    )
    cluster_ids = sorted(int(c) for c in data["Cluster"].unique())
    for cluster_id in cluster_ids:
        if cluster_id not in counts.columns:
            counts[cluster_id] = 0

    # Plotly Express expects string column names for hover_data mappings.
    # Rename numeric cluster columns (e.g. 0, 1) to stable string names.
    count_columns = {
        cluster_id: f"cluster_{cluster_id}_count"
        for cluster_id in cluster_ids
    }
    counts = counts.rename(columns=count_columns)
    named_count_columns = [count_columns[c] for c in cluster_ids]

    counts["total"] = counts[named_count_columns].sum(axis=1)
    counts = counts.reset_index()
    counts["lat_center"] = counts["lat_bin"] + grid_size / 2
    counts["lon_center"] = counts["lon_bin"] + grid_size / 2

    # A composition map needs at least two clusters to compare proportions.
    if len(cluster_ids) >= 2:
        first_cluster = cluster_ids[0]
        first_count_column = count_columns[first_cluster]
        counts["first_cluster_pct"] = (
            counts[first_count_column] / counts["total"] * 100
        )
    return counts


def style_plot(fig, height: int = 420):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=55, b=10),
        legend_title_text="Cluster",
    )
    return fig


st.title("🌏 Earthquake Clustering Analytics")
st.caption(
    "Eksplorasi karakteristik seismik, tren kejadian, dan komposisi geografis "
    "berdasarkan hasil Hierarchical Clustering."
)

if not DATA_PATH.exists():
    st.error("Dataset hasil clustering belum ditemukan.")
    st.markdown(
        "Jalankan `build_dataset.py` terlebih dahulu untuk menghasilkan "
        "`data/earthquake_clustered.parquet` dan `data/model_metrics.json`."
    )
    st.code(
        'python build_dataset.py --input "data/katalog_gempa_v2.tsv"',
        language="bash",
    )
    st.stop()

try:
    data = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Gagal membaca dataset: {exc}")
    st.info("Pastikan file Parquet dibuat oleh build_dataset.py dan pyarrow terpasang.")
    st.stop()

if data.empty:
    st.warning("Dataset tidak memiliki baris valid untuk ditampilkan.")
    st.stop()

metrics = load_metrics(
    str(METRICS_PATH), METRICS_PATH.stat().st_mtime if METRICS_PATH.exists() else 0.0
)

# ------------------------------- Sidebar filters -------------------------------
st.sidebar.header("Filter analisis")
min_date = data["datetime"].min().date()
max_date = data["datetime"].max().date()
date_range = st.sidebar.date_input(
    "Periode kejadian",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

cluster_options = sorted(int(v) for v in data["Cluster"].unique())
selected_clusters = st.sidebar.multiselect(
    "Cluster",
    options=cluster_options,
    default=cluster_options,
    format_func=lambda value: f"Cluster {value}",
)

mag_min = float(data["magnitude"].min())
mag_max = float(data["magnitude"].max())
if mag_min < mag_max:
    selected_magnitude = st.sidebar.slider(
        "Rentang magnitude",
        min_value=mag_min,
        max_value=mag_max,
        value=(mag_min, mag_max),
    )
else:
    selected_magnitude = (mag_min, mag_max)
    st.sidebar.caption(f"Magnitude tersedia: {mag_min:.2f}")

location_options = sorted(data["location"].dropna().unique().tolist())
selected_locations = st.sidebar.multiselect(
    "Lokasi kejadian",
    options=location_options,
    default=[],
    help="Kosongkan pilihan untuk menampilkan semua lokasi.",
)

# Apply filters without modifying the cached source data.
filtered = data.copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)
    filtered = filtered.loc[
        (filtered["datetime"] >= start_ts)
        & (filtered["datetime"] < end_ts)
    ]
if selected_clusters:
    filtered = filtered.loc[filtered["Cluster"].isin(selected_clusters)]
else:
    filtered = filtered.iloc[0:0]
filtered = filtered.loc[
    filtered["magnitude"].between(selected_magnitude[0], selected_magnitude[1])
]
if selected_locations:
    filtered = filtered.loc[filtered["location"].isin(selected_locations)]

if filtered.empty:
    st.info("Tidak ada gempa yang sesuai dengan filter. Silakan ubah filter.")
    st.stop()

# -------------------------------- KPI section --------------------------------
st.subheader("Ringkasan kejadian")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total kejadian", f"{len(filtered):,}")
k2.metric("Rata-rata magnitude", f"{filtered['magnitude'].mean():.2f}")
k3.metric("Magnitude maksimum", f"{filtered['magnitude'].max():.2f}")
k4.metric("Median kedalaman", f"{filtered['depth'].median():.1f} km")

counts = filtered["Cluster"].value_counts().sort_index()
count_cols = st.columns(max(1, len(cluster_options)))
for col, cluster_id in zip(count_cols, cluster_options):
    col.metric(
        f"Gempa Cluster {cluster_id}",
        f"{int(counts.get(cluster_id, 0)):,}",
    )

# -------------------------------- Main tabs --------------------------------
tab_overview, tab_profile, tab_time, tab_map, tab_records = st.tabs(
    ["Ringkasan", "Profil Cluster", "Tren Waktu", "Analisis Geografis", "Data Gempa"]
)

with tab_overview:
    left, right = st.columns(2)
    with left:
        cluster_count_fig = px.bar(
            counts.rename("Jumlah gempa").reset_index(),
            x="Cluster",
            y="Jumlah gempa",
            color="Cluster",
            title="Jumlah anggota setiap cluster",
            text_auto=True,
        )
        st.plotly_chart(style_plot(cluster_count_fig), width="stretch")
    with right:
        magnitude_fig = px.histogram(
            filtered,
            x="magnitude",
            color=filtered["Cluster"].astype(str),
            nbins=35,
            barmode="overlay",
            opacity=0.65,
            title="Distribusi magnitude berdasarkan cluster",
        )
        magnitude_fig.update_layout(xaxis_title="Magnitude", yaxis_title="Jumlah kejadian")
        st.plotly_chart(style_plot(magnitude_fig), width="stretch")

    st.markdown("**Ringkasan model yang digunakan**")
    if metrics:
        a, b, c, d = st.columns(4)
        a.metric("Algoritma", metrics.get("algorithm", "AgglomerativeClustering"))
        b.metric("Jumlah cluster", str(metrics.get("n_clusters", len(cluster_options))))
        c.metric("n_neighbors", str(metrics.get("n_neighbors", 10)))
        d.metric("Linkage", str(metrics.get("linkage", "ward")).title())
        with st.expander("Detail preprocessing dan evaluasi model"):
            st.write("**Fitur clustering:**", ", ".join(metrics.get("features", FEATURES)))
            st.write("**Scaling:**", metrics.get("scaler", "MinMaxScaler"))
            st.write("**Reduksi dimensi:**", metrics.get("dimensionality_reduction", "Tidak digunakan"))
            st.write("**Metric:**", metrics.get("metric", "euclidean"))
            st.write("**Jumlah data saat build:**", f"{metrics.get('rows_after_cleaning', len(data)):,}")
            if "davies_bouldin_index" in metrics:
                st.write(f"**Davies-Bouldin Index:** {metrics['davies_bouldin_index']:.6f}")
            if "silhouette_score" in metrics:
                st.write(f"**Silhouette Score:** {metrics['silhouette_score']:.6f}")
                if metrics.get("silhouette_is_sampled"):
                    st.caption(
                        f"Silhouette dihitung dari sampel {metrics.get('silhouette_sample_size', 0):,} "
                        "baris, bukan seluruh dataset."
                    )
            st.caption(
                "Latitude dan longitude hanya digunakan untuk analisis geografis, "
                "bukan sebagai fitur pembentuk cluster."
            )
    else:
        st.info("Metadata model belum tersedia. Jalankan build_dataset.py kembali untuk membuat model_metrics.json.")

with tab_profile:
    st.subheader("Perbandingan karakteristik seismik")
    available_features = [feature for feature in FEATURES if feature in filtered.columns]
    profile = filtered.groupby("Cluster")[available_features].agg(["count", "mean", "median", "std"])
    st.dataframe(profile.round(3), width="stretch")

    means = filtered.groupby("Cluster")[available_features].mean()
    overall_means = filtered[available_features].mean().replace(0, np.nan)
    deviation = ((means - overall_means) / overall_means * 100).reset_index()
    deviation_long = deviation.melt(
        id_vars="Cluster", var_name="Variabel", value_name="Deviasi dari rata-rata (%)"
    )
    deviation_long["Variabel"] = deviation_long["Variabel"].map(FEATURE_LABELS)
    deviation_long["Cluster"] = deviation_long["Cluster"].astype(str)
    deviation_fig = px.bar(
        deviation_long,
        x="Variabel",
        y="Deviasi dari rata-rata (%)",
        color="Cluster",
        barmode="group",
        title="Karakteristik relatif setiap cluster",
    )
    deviation_fig.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(style_plot(deviation_fig), width="stretch")

    st.markdown("**Distribusi nilai asli per fitur**")
    # Limit points for responsive boxplots; all observations remain in KPIs and tables.
    box_parts = []
    for cluster_id, group in filtered.groupby("Cluster"):
        box_parts.append(group.sample(n=min(3000, len(group)), random_state=42))
    box_sample = pd.concat(box_parts, ignore_index=True)
    box_long = box_sample[available_features + ["Cluster"]].melt(
        id_vars="Cluster", var_name="Variabel", value_name="Nilai"
    )
    box_long["Variabel"] = box_long["Variabel"].map(FEATURE_LABELS)
    box_long["Cluster"] = box_long["Cluster"].astype(str)
    box_fig = px.box(
        box_long,
        x="Cluster",
        y="Nilai",
        color="Cluster",
        facet_col="Variabel",
        facet_col_wrap=2,
        title="Boxplot karakteristik seismik",
    )
    box_fig.update_yaxes(matches=None)
    st.plotly_chart(style_plot(box_fig, height=650), width="stretch")

with tab_time:
    st.subheader("Tren kejadian berdasarkan waktu")
    monthly = filtered.assign(
        Bulan=filtered["datetime"].dt.strftime("%Y-%m"),
        Cluster=filtered["Cluster"].astype(str),
    ).groupby(["Bulan", "Cluster"]).size().reset_index(name="Jumlah gempa")
    trend_fig = px.line(
        monthly,
        x="Bulan",
        y="Jumlah gempa",
        color="Cluster",
        markers=True,
        title="Jumlah gempa per bulan berdasarkan cluster",
    )
    trend_fig.update_layout(xaxis_title="Bulan (UTC)", yaxis_title="Jumlah kejadian")
    st.plotly_chart(style_plot(trend_fig, height=470), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        depth_fig = px.histogram(
            filtered,
            x="depth",
            color=filtered["Cluster"].astype(str),
            nbins=35,
            barmode="overlay",
            opacity=0.65,
            title="Distribusi kedalaman",
        )
        depth_fig.update_layout(xaxis_title="Depth (km)")
        st.plotly_chart(style_plot(depth_fig), width="stretch")
    with col2:
        phase_fig = px.histogram(
            filtered,
            x="phasecount",
            color=filtered["Cluster"].astype(str),
            nbins=35,
            barmode="overlay",
            opacity=0.65,
            title="Distribusi phase count",
        )
        st.plotly_chart(style_plot(phase_fig), width="stretch")

with tab_map:
    st.subheader("Komposisi cluster berdasarkan wilayah geografis")
    st.caption(
        "Wilayah dibagi menjadi grid berdasarkan latitude dan longitude. "
        "Warna menunjukkan persentase Cluster 0; ukuran titik menunjukkan jumlah gempa. "
        "Koordinat tidak digunakan sebagai fitur clustering."
    )
    map_col, info_col = st.columns([1, 2])
    with map_col:
        grid_size = st.select_slider(
            "Ukuran grid geografis (derajat)",
            options=[0.5, 1.0, 1.5, 2.0, 3.0],
            value=1.0,
        )
        min_events = st.number_input(
            "Minimal kejadian per grid",
            min_value=1,
            max_value=500,
            value=20,
            step=5,
        )
    with info_col:
        st.info(
            "Peta ini tidak mengklaim bahwa cluster memiliki batas geografis. "
            "Peta digunakan untuk melihat apakah proporsi karakteristik gempa "
            "antar-cluster berbeda di setiap sel wilayah."
        )

    actual_clusters = sorted(int(c) for c in filtered["Cluster"].unique())
    if len(actual_clusters) < 2:
        st.warning("Periode dan filter saat ini hanya menyisakan satu cluster. Pilih rentang/filter yang memuat minimal dua cluster untuk membandingkan komposisi geografis.")
    else:
        grid = make_spatial_composition(filtered, float(grid_size))
        grid = grid.loc[grid["total"] >= int(min_events)].copy()
        if grid.empty:
            st.warning("Tidak ada grid yang memenuhi jumlah kejadian minimum. Kurangi batas minimum atau perbesar ukuran grid.")
        else:
            first_cluster = actual_clusters[0]
            share_col = "first_cluster_pct"
            grid_fig = px.scatter_geo(
                grid,
                lat="lat_center",
                lon="lon_center",
                color=share_col,
                size="total",
                hover_data={
                    "total": ":,",
                    f"cluster_{first_cluster}_count": ":,",
                    "first_cluster_pct": ":.1f",
                    "lat_bin": False,
                    "lon_bin": False,
                    "lat_center": False,
                    "lon_center": False,
                },
                color_continuous_scale="RdYlBu",
                range_color=[0, 100],
                projection="natural earth",
                title=f"Komposisi Cluster {first_cluster} per grid (%)",
            )
            grid_fig.update_geos(
                scope="asia",
                fitbounds="locations",
                showland=True,
                showcountries=True,
                landcolor="rgb(235,235,235)",
            )
            grid_fig.update_layout(
                height=620,
                margin=dict(l=0, r=0, t=55, b=0),
                coloraxis_colorbar_title=f"Cluster {first_cluster} (%)",
            )
            st.plotly_chart(grid_fig, width="stretch")
            st.caption(f"Grid ditampilkan: {len(grid):,}. Total kejadian yang masuk filter: {len(filtered):,}.")

            with st.expander("Lihat tabel komposisi grid"):
                table_cols = [
                    "lat_bin",
                    "lon_bin",
                    "total",
                    *[f"cluster_{cluster_id}_count" for cluster_id in sorted(selected_clusters)],
                ]
                table_cols = [c for c in table_cols if c in grid.columns]
                table = grid[table_cols].copy()
                table = table.rename(columns={
                    "lat_bin": "Latitude grid",
                    "lon_bin": "Longitude grid",
                    "total": "Total gempa",
                    **{
                        f"cluster_{cluster_id}_count": f"Cluster {cluster_id}"
                        for cluster_id in sorted(selected_clusters)
                    },
                })
                st.dataframe(table, width="stretch", hide_index=True)

    with st.expander("Peta titik kejadian (sampel)"):
        st.caption("Hanya untuk melihat contoh lokasi kejadian. Titik penuh tidak ditampilkan agar peta tidak terlalu padat.")
        points_per_cluster = st.slider(
            "Maksimal titik per cluster",
            min_value=250,
            max_value=3000,
            value=1000,
            step=250,
        )
        point_parts = [
            group.sample(n=min(points_per_cluster, len(group)), random_state=42)
            for _, group in filtered.groupby("Cluster")
        ]
        points = pd.concat(point_parts, ignore_index=True)
        points["Cluster"] = points["Cluster"].astype(str)
        point_fig = px.scatter_geo(
            points,
            lat="latitude",
            lon="longitude",
            color="Cluster",
            hover_data=["magnitude", "depth", "phasecount", "azimuth_gap", "location"],
            projection="natural earth",
            opacity=0.4,
            title="Sampel lokasi kejadian gempa",
        )
        point_fig.update_traces(marker=dict(size=4))
        point_fig.update_geos(scope="asia", fitbounds="locations", showland=True, showcountries=True)
        st.plotly_chart(style_plot(point_fig, height=550), width="stretch")

with tab_records:
    st.subheader("Data kejadian gempa")
    preferred_columns = [
        column for column in [
            "datetime", "eventID", "location", "latitude", "longitude",
            *FEATURES, "Cluster"
        ] if column in filtered.columns
    ]
    sorted_data = filtered[preferred_columns].sort_values("datetime", ascending=False)
    display_limit = 10000
    st.dataframe(
        sorted_data.head(display_limit),
        width="stretch",
        hide_index=True,
    )
    if len(sorted_data) > display_limit:
        st.caption(f"Menampilkan {display_limit:,} baris terbaru dari {len(sorted_data):,} hasil filter. Unduh CSV untuk seluruh hasil.")
    csv_data = sorted_data.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Unduh seluruh data sesuai filter (CSV)",
        data=csv_data,
        file_name="earthquake_filtered.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Catatan metodologi: cluster dibentuk dari magnitude, depth, phasecount, dan azimuth_gap "
    "yang telah dinormalisasi dengan MinMaxScaler. Latitude dan longitude hanya untuk "
    "eksplorasi geografis. Cluster bukan kelas bahaya dan bukan prediksi gempa."
)
