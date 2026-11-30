"""CP4: cluster stability and anomaly screening on held-out UMAP views.

Run from the repository root:
    python CP4_U7_Q7_1/scripts/cp4_structure_analysis.py

The script reuses the fixed 5,000-row temporal test embeddings produced by CP3.
UMAP was fitted on the 2001-2017 training period; clustering and anomaly
screening are exploratory analyses of the unseen 2018-2021-11 test rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SEEDS = [11, 23, 37, 51, 79]
K_VALUES = range(2, 7)
BOOTSTRAPS = 30
CONTAMINATION = 0.01
SILHOUETTE_SAMPLE = 2000
KEYS = ["Hylak_id", "month"]
FEATURES = ["water_km2", "t2m_c", "precip_mm", "month_sin", "month_cos"]


def load_test_data(repo: Path, output: Path) -> pd.DataFrame:
    data_path = repo / "CP2_U7_Q7_1/data/U7_Q7_1_lac_luna_2001_2021.csv.gz"
    cp3 = repo / "CP3_U7_Q7_1/results/cp3"
    source = pd.read_csv(data_path)
    source["month"] = source["month"].astype(str)
    source = source.dropna(subset=FEATURES).copy()
    source = source[source["year"] >= 2018].copy()

    reference = pd.read_csv(cp3 / "embedding_Combinat_seed11.csv")
    reference["month"] = reference["month"].astype(str)
    keys = reference[KEYS].drop_duplicates()
    if len(keys) != 5000:
        raise ValueError(f"Expected 5,000 unique CP3 test keys, found {len(keys)}")

    data = keys.merge(source[KEYS + FEATURES], on=KEYS, how="left", validate="one_to_one")
    if data[FEATURES].isna().any().any():
        raise ValueError("Some CP3 embedding keys could not be matched to complete CP2 rows")

    for view in ["Combinat", "ERA5_Land"]:
        baseline_keys = None
        for seed in SEEDS:
            emb = pd.read_csv(cp3 / f"embedding_{view}_seed{seed}.csv")
            emb["month"] = emb["month"].astype(str)
            if len(emb) != 5000 or emb[KEYS].duplicated().any():
                raise ValueError(f"Invalid rows/keys in {view}, seed={seed}")
            current = set(map(tuple, emb[KEYS].to_numpy()))
            if baseline_keys is None:
                baseline_keys = current
            elif current != baseline_keys:
                raise ValueError(f"CP3 embeddings do not use the same test rows for {view}")
        if baseline_keys != set(map(tuple, keys.to_numpy())):
            raise ValueError(f"{view} embedding rows differ from the combined reference sample")

    # JRC has one numeric feature, so it has no meaningful dimensionality
    # reduction. Use a declared univariate baseline with log1p to limit the
    # strong right skew, then scale using the training period only.
    train = pd.read_csv(data_path, usecols=["year", "water_km2"])
    train = train[(train["year"] <= 2017) & train["water_km2"].notna()]
    scaler = StandardScaler().fit(np.log1p(train[["water_km2"]].clip(lower=0)))
    data["JRC1"] = scaler.transform(np.log1p(data[["water_km2"]].clip(lower=0)))[:, 0]
    return data


def metrics_for_view(
    view: str,
    embeddings: list[tuple[int, np.ndarray]],
    keys: pd.DataFrame,
    features: pd.DataFrame,
    outdir: Path,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    per_seed = {}
    for seed, x in embeddings:
        rng = np.random.default_rng(2026 + seed)
        n = len(x)
        sil_idx = rng.choice(n, size=min(SILHOUETTE_SAMPLE, n), replace=False)
        for k in K_VALUES:
            model = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = model.fit_predict(x)
            sil = silhouette_score(x[sil_idx], labels[sil_idx])

            boot_scores = []
            for b in range(BOOTSTRAPS):
                boot_rng = np.random.default_rng(100_000 + seed * 1000 + k * 100 + b)
                boot_idx = boot_rng.choice(n, size=n, replace=True)
                boot = KMeans(n_clusters=k, n_init=5, random_state=boot_rng.integers(0, 2**31 - 1))
                boot.fit(x[boot_idx])
                boot_labels = boot.predict(x)
                boot_scores.append(adjusted_rand_score(labels, boot_labels))

            rows.append({
                "view": view,
                "embedding_seed": seed,
                "k": k,
                "silhouette_sample_2000": sil,
                "bootstrap_ari_mean_30": float(np.mean(boot_scores)),
                "bootstrap_ari_sd_30": float(np.std(boot_scores, ddof=1)),
            })
            per_seed[(seed, k)] = {"model": model, "labels": labels, "silhouette": sil}

    df = pd.DataFrame(rows)
    summary = df.groupby(["view", "k"], as_index=False).agg(
        silhouette_mean=("silhouette_sample_2000", "mean"),
        silhouette_sd=("silhouette_sample_2000", "std"),
        bootstrap_ari_mean=("bootstrap_ari_mean_30", "mean"),
        bootstrap_ari_sd=("bootstrap_ari_sd_30", "mean"),
        bootstrap_ari_seed_sd=("bootstrap_ari_mean_30", "std"),
    )
    summary["silhouette_sd"] = summary["silhouette_sd"].fillna(0)
    summary["bootstrap_ari_sd"] = summary["bootstrap_ari_sd"].fillna(0)
    best_k = int(summary.loc[summary["silhouette_mean"].idxmax(), "k"])
    best = df[df["k"] == best_k]
    avg_sil = best["silhouette_sample_2000"].mean()
    selected_seed = int(best.iloc[(best["silhouette_sample_2000"] - avg_sil).abs().argmin()]["embedding_seed"])
    selected = per_seed[(selected_seed, best_k)]
    summary["selected_k"] = best_k
    summary["selected_seed"] = selected_seed
    summary.to_csv(outdir / f"cp4_k_sweep_{view}.csv", index=False)
    return summary, {"k": best_k, "seed": selected_seed, **selected}


def main() -> None:
    global BOOTSTRAPS
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bootstraps", type=int, default=BOOTSTRAPS)
    args = parser.parse_args()
    BOOTSTRAPS = args.bootstraps
    repo = args.repo_root.resolve()
    outdir = repo / "CP4_U7_Q7_1/results/cp4"
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_test_data(repo, outdir)
    cp3 = repo / "CP3_U7_Q7_1/results/cp3"
    views: dict[str, list[tuple[int, np.ndarray]]] = {}
    for view in ["ERA5_Land", "Combinat"]:
        arrays = []
        for seed in SEEDS:
            emb = pd.read_csv(cp3 / f"embedding_{view}_seed{seed}.csv")
            emb["month"] = emb["month"].astype(str)
            merged = data[KEYS].merge(emb[KEYS + ["UMAP1", "UMAP2"]], on=KEYS, how="left", validate="one_to_one")
            if merged[["UMAP1", "UMAP2"]].isna().any().any():
                raise ValueError(f"Missing coordinates in {view}, seed={seed}")
            arrays.append((seed, merged[["UMAP1", "UMAP2"]].to_numpy(dtype=float)))
        views[view] = arrays
    views["JRC"] = [(0, data[["JRC1"]].to_numpy(dtype=float))]

    selections = {}
    sweep_rows = []
    for view, arrays in views.items():
        summary, selected = metrics_for_view(view, arrays, data[KEYS], data[FEATURES], outdir)
        sweep_rows.append(summary)
        selections[view] = selected
    sweep = pd.concat(sweep_rows, ignore_index=True)
    sweep.to_csv(outdir / "cp4_k_sweep.csv", index=False)

    # Refit representative selected partitions and compare them on identical
    # held-out observations. ARI is label-invariant and accepts different k.
    label_map = {}
    anomaly_votes = {}
    representative_sil = {}
    profile_rows = []
    selected_outliers = []
    for view, arrays in views.items():
        chosen = selections[view]
        seed = chosen["seed"]
        x = dict(arrays)[seed]
        k = chosen["k"]
        model = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(x)
        labels = model.labels_
        label_map[view] = labels
        representative_sil[view] = silhouette_score(
            x, labels, sample_size=min(SILHOUETTE_SAMPLE, len(x)), random_state=2026
        )
        iso = IsolationForest(contamination=CONTAMINATION, random_state=2026 + seed, n_estimators=200)
        iso.fit(x)
        scores = -iso.decision_function(x)
        flagged = iso.predict(x) == -1
        anomaly_votes[view] = flagged.astype(int)

        prof = data[KEYS + FEATURES].copy()
        prof["cluster"] = labels
        prof["month_of_year"] = prof["month"].str[-2:].astype(int)
        for cluster, group in prof.groupby("cluster"):
            profile_rows.append({
                "view": view,
                "cluster": int(cluster),
                "n": len(group),
                "pct": 100 * len(group) / len(prof),
                "modal_month": int(group["month_of_year"].mode().iloc[0]),
                "median_water_km2": group["water_km2"].median(),
                "median_t2m_c": group["t2m_c"].median(),
                "median_precip_mm": group["precip_mm"].median(),
            })
        top = np.argsort(scores)[-20:][::-1]
        for rank, idx in enumerate(top, 1):
            rec = {"view": view, "rank": rank, "outlier_score": float(scores[idx]), "cluster": int(labels[idx])}
            rec.update(data.iloc[idx][KEYS + FEATURES].to_dict())
            selected_outliers.append(rec)

    summary_rows = []
    for view, labels in label_map.items():
        chosen = selections[view]
        sw = sweep[(sweep.view == view) & (sweep.k == chosen["k"])].iloc[0]
        summary_rows.append({
            "view": view,
            "features": "water_km2(log1p, z-train)" if view == "JRC" else ("t2m_c;precip_mm" if view == "ERA5_Land" else ";".join(FEATURES)),
            "representation": "1D univariate baseline" if view == "JRC" else "UMAP 2D",
            "selected_k_max_silhouette": chosen["k"],
            "representative_seed": chosen["seed"],
            "silhouette_mean": float(sw["silhouette_mean"]),
            "silhouette_seed_sd": float(sw["silhouette_sd"]),
            "bootstrap_ari_mean": float(sw["bootstrap_ari_mean"]),
            "bootstrap_ari_sd": float(sw["bootstrap_ari_sd"]),
            "bootstrap_ari_seed_sd": float(sw["bootstrap_ari_seed_sd"]),
            "isolation_forest_outlier_pct": 100 * anomaly_votes[view].mean(),
            "ari_vs_combined": adjusted_rand_score(label_map["Combinat"], labels),
        })
    comparison = pd.DataFrame(summary_rows)
    comparison.to_csv(outdir / "cp4_view_comparison.csv", index=False)

    label_frame = data[KEYS].copy()
    for view, labels in label_map.items():
        label_frame[f"cluster_{view}"] = labels
        label_frame[f"outlier_{view}"] = anomaly_votes[view]
    label_frame.to_csv(outdir / "cp4_test_assignments.csv", index=False)
    pd.DataFrame(selected_outliers).to_csv(outdir / "cp4_top_outliers.csv", index=False)

    profiles = pd.DataFrame(profile_rows)
    profiles.to_csv(outdir / "cp4_cluster_profiles.csv", index=False)
    profiles[profiles.view == "Combinat"].to_csv(outdir / "cp4_combined_cluster_profiles.csv", index=False)

    print("CP4 complete")
    print(comparison.to_string(index=False))
    print("Combined cluster profiles:")
    print(profiles[profiles.view == "Combinat"].to_string(index=False))
    print(f"Outputs: {outdir}")


if __name__ == "__main__":
    main()
