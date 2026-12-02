"""Build the dashboard dataset by reproducing the latest BDDM_4274 notebook.

Notebook pipeline reproduced here:
- Use the complete available date range (no year filter).
- Keep latitude/longitude for mapping, but do not use them as clustering inputs.
- Cluster on MinMax-scaled magnitude, depth, phasecount, and azimuth_gap.
- Build a 10-nearest-neighbor connectivity graph.
- AgglomerativeClustering(n_clusters=2, metric='euclidean', linkage='ward').

Run this once locally. Streamlit only reads the resulting Parquet file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import MinMaxScaler

FEATURES = ["magnitude", "depth", "phasecount", "azimuth_gap"]
DASHBOARD_COLUMNS = [
    "eventID", "datetime", "location", "latitude", "longitude", *FEATURES
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="data/katalog_gempa_v2.tsv",
        help="Path to katalog_gempa_v2.tsv",
    )
    parser.add_argument(
        "--output",
        default="data/earthquake_clustered.parquet",
        help="Dashboard-ready Parquet output path",
    )
    # Defaults mirror the latest successfully executed model in the notebook.
    parser.add_argument("--n-clusters", type=int, default=2)
    parser.add_argument("--n-neighbors", type=int, default=10)
    parser.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=5000,
        help="Use 5000 for a practical estimate; set 0 to calculate on all rows (expensive).",
    )
    return parser.parse_args()


def read_source(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path}\n"
            "Letakkan katalog_gempa_v2.tsv di folder data/ atau gunakan --input."
        )

    # Match the notebook's source format: tab-separated, location as index.
    df = pd.read_csv(path, sep="\t", index_col="location").reset_index()

    # This is an export/index artifact, not an analytical feature.
    unnamed = [column for column in df.columns if str(column).startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)

    required = ["eventID", "datetime", "location", "latitude", "longitude", *FEATURES]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    # Latest notebook uses all years; it does not filter datetime by year.
    df["datetime"] = pd.to_datetime(
        df["datetime"], format="mixed", utc=True, errors="coerce"
    )
    for column in ["latitude", "longitude", *FEATURES]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    source_rows = len(df)
    before_cleaning = len(df)
    # Notebook drops rows missing any clustering feature. We also require
    # valid time and coordinates because the Streamlit app uses them.
    df = df.dropna(
        subset=["datetime", "latitude", "longitude", *FEATURES]
    ).copy()

    valid_coordinates = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )
    invalid_coordinates = int((~valid_coordinates).sum())
    df = df.loc[valid_coordinates].copy()

    df.attrs["source_rows"] = source_rows
    df.attrs["rows_dropped_cleaning"] = before_cleaning - len(df)
    df.attrs["invalid_coordinates"] = invalid_coordinates
    return df


def main() -> None:
    args = parse_args()
    if args.n_clusters < 2:
        raise ValueError("n_clusters harus minimal 2.")
    if args.n_neighbors < 1:
        raise ValueError("n_neighbors harus minimal 1.")
    if args.silhouette_sample_size < 0:
        raise ValueError("silhouette-sample-size tidak boleh negatif.")

    input_path = Path(args.input)
    output_path = Path(args.output)
    metrics_path = output_path.with_name("model_metrics.json")

    df = read_source(input_path)
    source_rows = int(df.attrs.get("source_rows", len(df)))
    rows_dropped = int(df.attrs.get("rows_dropped_cleaning", 0))
    invalid_coordinates = int(df.attrs.get("invalid_coordinates", 0))

    if len(df) <= max(args.n_clusters, args.n_neighbors):
        raise ValueError(
            f"Jumlah data bersih ({len(df)}) tidak cukup untuk konfigurasi model."
        )

    # Match notebook: MinMaxScaler over the four features, no PCA before model.
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    # Match the successfully executed latest notebook cell (n_neighbors=10).
    connectivity = kneighbors_graph(
        X_scaled,
        n_neighbors=args.n_neighbors,
        mode="connectivity",
        include_self=False,
    )

    model = AgglomerativeClustering(
        n_clusters=args.n_clusters,
        metric="euclidean",
        linkage="ward",
        connectivity=connectivity,
    )
    labels = model.fit_predict(X_scaled)

    # Store original-scale features for interpretation in the dashboard.
    result = df[DASHBOARD_COLUMNS].copy()
    result["Cluster"] = labels.astype(int)

    dbi = float(davies_bouldin_score(X_scaled, labels))
    if args.silhouette_sample_size == 0:
        # Full Silhouette Score is O(n^2); use only when RAM/time permit.
        silhouette_n = len(df)
        silhouette_is_sampled = False
        silhouette = float(silhouette_score(X_scaled, labels))
    else:
        silhouette_n = min(args.silhouette_sample_size, len(df))
        silhouette_is_sampled = silhouette_n < len(df)
        silhouette = float(
            silhouette_score(
                X_scaled,
                labels,
                sample_size=silhouette_n,
                random_state=42,
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)

    cluster_counts = {
        str(int(cluster)): int(count)
        for cluster, count in result["Cluster"].value_counts().sort_index().items()
    }
    metrics = {
        "source_file": input_path.name,
        "source_rows": source_rows,
        "rows_after_cleaning": int(len(result)),
        "rows_dropped_during_cleaning": rows_dropped,
        "invalid_coordinate_rows": invalid_coordinates,
        "date_start_utc": result["datetime"].min().isoformat(),
        "date_end_utc": result["datetime"].max().isoformat(),
        "features": FEATURES,
        "scaler": "MinMaxScaler",
        "dimensionality_reduction": "None (model uses the four scaled features directly)",
        "algorithm": "AgglomerativeClustering",
        "n_clusters": int(args.n_clusters),
        "n_neighbors": int(args.n_neighbors),
        "connectivity": "kneighbors_graph",
        "metric": "euclidean",
        "linkage": "ward",
        "davies_bouldin_index": dbi,
        "silhouette_score": silhouette,
        "silhouette_sample_size": int(silhouette_n),
        "silhouette_is_sampled": bool(silhouette_is_sampled),
        "cluster_counts": cluster_counts,
        "notebook_reference": {
            "davies_bouldin_index": 0.3143436368894029,
            "silhouette_score_full": 0.7860139030828063,
            "cluster_counts": {"0": 49822, "1": 59519},
            "note": (
                "Reference values recorded in the latest uploaded notebook. "
                "Rebuilt values may differ if package versions, source rows, or inputs differ."
            ),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Dataset berhasil dibuat:", output_path)
    print("Metadata model:", metrics_path)
    print(f"Baris sumber: {source_rows:,}")
    print(f"Baris setelah cleaning: {len(result):,}")
    print("Rentang tanggal:", metrics["date_start_utc"], "s/d", metrics["date_end_utc"])
    print("Distribusi cluster:", cluster_counts)
    print(f"Davies-Bouldin Index: {dbi:.6f}")
    print(
        f"Silhouette Score: {silhouette:.6f} "
        f"(sample={silhouette_n:,}; sampled={silhouette_is_sampled})"
    )


if __name__ == "__main__":
    main()
