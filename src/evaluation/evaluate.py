"""Clustering evaluation, stability checks, data-driven profiling, and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def compute_clustering_metrics(
    X_scaled: np.ndarray,
    model: KMeans,
    stability_seeds: list[int] | None = None,
    n_init: int = 20,
    max_iter: int = 300,
) -> dict[str, Any]:
    """Compute unsupervised clustering quality, size distribution, and seed stability."""
    labels = model.labels_
    n_samples = len(labels)
    unique_labels, counts = np.unique(labels, return_counts=True)
    size_counts = {int(k): int(v) for k, v in zip(unique_labels, counts, strict=True)}
    size_pcts = {int(k): round(float(v / n_samples), 4) for k, v in size_counts.items()}

    sil = float(silhouette_score(X_scaled, labels))
    ch = float(calinski_harabasz_score(X_scaled, labels))
    db = float(davies_bouldin_score(X_scaled, labels))

    seeds = stability_seeds or [42, 7, 101, 2024, 999]
    ari_scores: list[float] = []
    for seed in seeds:
        if seed == model.random_state:
            continue
        alt_model = KMeans(
            n_clusters=model.n_clusters,
            n_init=n_init,
            max_iter=max_iter,
            random_state=seed,
        )
        alt_labels = alt_model.fit_predict(X_scaled)
        ari_scores.append(float(adjusted_rand_score(labels, alt_labels)))

    mean_stability_ari = float(np.mean(ari_scores)) if ari_scores else 1.0
    min_stability_ari = float(np.min(ari_scores)) if ari_scores else 1.0

    return {
        "n_clusters": int(model.n_clusters),
        "inertia": round(float(model.inertia_), 4),
        "silhouette_score": round(sil, 6),
        "calinski_harabasz_score": round(ch, 4),
        "davies_bouldin_score": round(db, 6),
        "cluster_sizes": size_counts,
        "cluster_size_pcts": size_pcts,
        "min_cluster_size": int(min(counts)),
        "max_cluster_size": int(max(counts)),
        "min_cluster_size_pct": round(float(min(counts) / n_samples), 4),
        "max_cluster_size_pct": round(float(max(counts) / n_samples), 4),
        "mean_stability_ari": round(mean_stability_ari, 6),
        "min_stability_ari": round(min_stability_ari, 6),
    }


def _describe_cluster_from_stats(
    mean_age: float | None,
    mean_income: float,
    mean_spending: float,
    income_q33: float,
    income_q67: float,
    spending_q33: float,
    spending_q67: float,
    age_median: float | None,
) -> tuple[str, str, str]:
    """Derive segment name, interpretation, and strategy from cluster stats."""
    if mean_income >= income_q67:
        income_tier = "High"
    elif mean_income <= income_q33:
        income_tier = "Low"
    else:
        income_tier = "Mid"

    if mean_spending >= spending_q67:
        spending_tier = "High"
    elif mean_spending <= spending_q33:
        spending_tier = "Low"
    else:
        spending_tier = "Mid"

    age_tier = ""
    if mean_age is not None and age_median is not None:
        if mean_age <= age_median - 6:
            age_tier = "Young"
        elif mean_age >= age_median + 6:
            age_tier = "Mature"
        else:
            age_tier = "Mid-Age"

    if income_tier == "High" and spending_tier == "High":
        base_name = "High-Value Prime Shoppers"
        interpretation = (
            "Customers with high annual income and high spending scores, representing top "
            "current revenue contributors."
        )
        strategy = (
            "Prioritize VIP retention, early access to premium launches, personalized "
            "concierge offers, and tiered loyalty rewards."
        )
    elif income_tier == "High" and spending_tier == "Low":
        base_name = "Affluent Conservative Savers"
        interpretation = (
            "Customers with high annual income but low mall spending scores, indicating "
            "untapped wallet share."
        )
        strategy = (
            "Target with quality-focused value propositions, curated premium bundles, "
            "and high-trust experiential promotions."
        )
    elif income_tier == "Low" and spending_tier == "High":
        base_name = "Value-Seeking High Spenders"
        interpretation = (
            "Customers with lower annual income yet high spending engagement, likely drawn "
            "to aspirational or promotional purchases."
        )
        strategy = (
            "Engage with seasonal flash deals, installment-friendly bundles, and points-based "
            "cashback incentives without overextending credit risk."
        )
    elif income_tier == "Low" and spending_tier == "Low":
        base_name = "Budget-Conscious Occasional Shoppers"
        interpretation = (
            "Customers with both lower annual income and conservative spending scores."
        )
        strategy = (
            "Use low-cost digital campaigns highlighting essential value packs, clearance "
            "events, and entry-level loyalty discounts."
        )
    else:
        if age_tier == "Young":
            base_name = "Young Mainstream Shoppers"
            interpretation = (
                "Younger customers with moderate income and balanced spending behaviour."
            )
            strategy = (
                "Drive engagement via mobile-first campaigns, social referrals, and trend-driven "
                "mid-tier product recommendations."
            )
        elif age_tier == "Mature":
            base_name = "Mature Balanced Regulars"
            interpretation = (
                "Older customers with moderate annual income and steady, predictable spending."
            )
            strategy = (
                "Focus on reliability, repeat-visit loyalty perks, comfort/utility categories, "
                "and seasonal appreciation campaigns."
            )
        else:
            base_name = f"{income_tier}-Income {spending_tier}-Spending Core"
            interpretation = (
                "Core mall customers exhibiting moderate income and balanced spending habits."
            )
            strategy = (
                "Encourage basket-size growth through cross-selling, bundle discounts, and "
                "milestone loyalty bonuses."
            )

    if age_tier and age_tier not in base_name and income_tier == "Mid" and spending_tier == "Mid":
        base_name = f"{age_tier} Balanced Shoppers"

    return base_name, interpretation, strategy


def generate_cluster_profiles(
    df_with_clusters: pd.DataFrame,
    cluster_col: str = "Cluster",
) -> pd.DataFrame:
    """Compute actual per-cluster statistics and assign non-hardcoded descriptive names."""
    total_customers = len(df_with_clusters)
    income_q33 = float(df_with_clusters["Annual Income (k$)"].quantile(0.33))
    income_q67 = float(df_with_clusters["Annual Income (k$)"].quantile(0.67))
    spending_q33 = float(df_with_clusters["Spending Score (1-100)"].quantile(0.33))
    spending_q67 = float(df_with_clusters["Spending Score (1-100)"].quantile(0.67))
    age_median = (
        float(df_with_clusters["Age"].median())
        if "Age" in df_with_clusters.columns
        else None
    )

    rows: list[dict[str, Any]] = []
    used_names: dict[str, int] = {}

    for cluster_id in sorted(df_with_clusters[cluster_col].unique()):
        subset = df_with_clusters[df_with_clusters[cluster_col] == cluster_id]
        count = int(len(subset))
        mean_age = round(float(subset["Age"].mean()), 2) if "Age" in subset.columns else None
        mean_income = round(float(subset["Annual Income (k$)"].mean()), 2)
        mean_spending = round(float(subset["Spending Score (1-100)"].mean()), 2)

        gender_counts = (
            subset["Gender"].value_counts().to_dict() if "Gender" in subset.columns else {}
        )
        female_count = int(gender_counts.get("Female", 0))
        male_count = int(gender_counts.get("Male", 0))
        female_pct = round(100.0 * female_count / count, 1) if count else 0.0
        male_pct = round(100.0 * male_count / count, 1) if count else 0.0

        name, interpretation, strategy = _describe_cluster_from_stats(
            mean_age=mean_age,
            mean_income=mean_income,
            mean_spending=mean_spending,
            income_q33=income_q33,
            income_q67=income_q67,
            spending_q33=spending_q33,
            spending_q67=spending_q67,
            age_median=age_median,
        )

        # Ensure unique descriptive segment names if two clusters fall in the same tier
        if name in used_names:
            used_names[name] += 1
            if mean_age is not None:
                qualifier = "Younger" if mean_age < (age_median or 36.0) else "Older"
                candidate = f"{name} ({qualifier})"
                if candidate in used_names:
                    candidate = f"{name} #{used_names[name]}"
                name = candidate
            else:
                name = f"{name} #{used_names[name]}"
            used_names[name] = 1
        else:
            used_names[name] = 1

        rows.append(
            {
                "cluster_id": int(cluster_id),
                "segment_name": name,
                "customer_count": count,
                "customer_share_pct": round(100.0 * count / total_customers, 2),
                "avg_age": mean_age,
                "min_age": int(subset["Age"].min()) if "Age" in subset.columns else None,
                "max_age": int(subset["Age"].max()) if "Age" in subset.columns else None,
                "avg_annual_income_k": mean_income,
                "avg_spending_score": mean_spending,
                "female_count": female_count,
                "male_count": male_count,
                "female_pct": female_pct,
                "male_pct": male_pct,
                "business_interpretation": interpretation,
                "marketing_strategy": strategy,
            }
        )

    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


def generate_evaluation_plots(
    grid_df: pd.DataFrame,
    segmented_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    selected_feature_set: str,
    selected_scaling: str,
    selected_k: int,
    plots_dir: str | Path,
) -> list[str]:
    """Generate all required Phase 3 diagnostic and profiling visualizations."""
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Elbow curve
    fig, ax = plt.subplots(figsize=(9, 5))
    for (fset, scaler), grp in grid_df.groupby(["feature_set", "scaling_method"]):
        grp_sorted = grp.sort_values("k")
        ax.plot(
            grp_sorted["k"],
            grp_sorted["inertia"],
            marker="o",
            linewidth=2,
            label=f"{fset} | {scaler}",
        )
    ax.axvline(selected_k, color="#D62728", linestyle="--", label=f"Selected K={selected_k}")
    ax.set_title("Elbow Method: Inertia vs Number of Clusters (K)")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Inertia (Within-Cluster SSE)")
    ax.legend(frameon=True)
    elbow_path = out_dir / "elbow_curve.png"
    fig.tight_layout()
    fig.savefig(elbow_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(elbow_path))

    # 2. Silhouette score comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    for (fset, scaler), grp in grid_df.groupby(["feature_set", "scaling_method"]):
        grp_sorted = grp.sort_values("k")
        ax.plot(
            grp_sorted["k"],
            grp_sorted["silhouette_score"],
            marker="s",
            linewidth=2,
            label=f"{fset} | {scaler}",
        )
    ax.axvline(selected_k, color="#D62728", linestyle="--", label=f"Selected K={selected_k}")
    ax.set_title("Silhouette Score Comparison Across Feature Sets & Scalers")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.legend(frameon=True)
    sil_path = out_dir / "silhouette_comparison.png"
    fig.tight_layout()
    fig.savefig(sil_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(sil_path))

    palette = plt.get_cmap("tab10")
    clusters = sorted(segmented_df["Cluster"].unique())
    name_map = dict(zip(profiles_df["cluster_id"], profiles_df["segment_name"], strict=True))

    # 3. Customer segmentation scatter plot (Income vs Spending + Age vs Spending)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for idx, cid in enumerate(clusters):
        sub = segmented_df[segmented_df["Cluster"] == cid]
        color = palette(idx % 10)
        label = f"C{cid}: {name_map[cid]}"
        axes[0].scatter(
            sub["Annual Income (k$)"],
            sub["Spending Score (1-100)"],
            color=color,
            s=55,
            alpha=0.85,
            label=label,
        )
        axes[1].scatter(
            sub["Age"],
            sub["Spending Score (1-100)"],
            color=color,
            s=55,
            alpha=0.85,
            label=label,
        )
    axes[0].set_title(
        f"Income vs Spending ({selected_feature_set}, {selected_scaling}, K={selected_k})"
    )
    axes[0].set_xlabel("Annual Income (k$)")
    axes[0].set_ylabel("Spending Score (1-100)")
    axes[1].set_title("Customer Segments: Age vs Spending Score")
    axes[1].set_xlabel("Age")
    axes[1].set_ylabel("Spending Score (1-100)")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    seg_scatter_path = out_dir / "customer_segmentation_scatter.png"
    fig.tight_layout()
    fig.savefig(seg_scatter_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(seg_scatter_path))

    # 4. Cluster centroid plot (in original feature units)
    fig, ax = plt.subplots(figsize=(10, 5))
    centroid_cols = ["avg_age", "avg_annual_income_k", "avg_spending_score"]
    x = np.arange(len(profiles_df))
    width = 0.25
    ax.bar(x - width, profiles_df[centroid_cols[0]], width, label="Avg Age")
    ax.bar(x, profiles_df[centroid_cols[1]], width, label="Avg Income (k$)")
    ax.bar(x + width, profiles_df[centroid_cols[2]], width, label="Avg Spending Score")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"C{row.cluster_id}\n{row.segment_name}" for row in profiles_df.itertuples()],
        rotation=15,
        ha="right",
        fontsize=8,
    )
    ax.set_title("Cluster Centroids in Original Feature Space")
    ax.set_ylabel("Mean Value")
    ax.legend()
    centroid_path = out_dir / "cluster_centroids.png"
    fig.tight_layout()
    fig.savefig(centroid_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(centroid_path))

    # 5. Cluster size distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        [f"C{row.cluster_id}: {row.segment_name}" for row in profiles_df.itertuples()],
        profiles_df["customer_count"],
        color=[palette(i % 10) for i in range(len(profiles_df))],
    )
    for bar, pct in zip(bars, profiles_df["customer_share_pct"], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{int(bar.get_height())} ({pct}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title("Customer Count & Share by Segment")
    ax.set_ylabel("Number of Customers")
    ax.tick_params(axis="x", rotation=18)
    size_path = out_dir / "cluster_size_distribution.png"
    fig.tight_layout()
    fig.savefig(size_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(size_path))

    # 6. Age vs Spending analysis
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for idx, cid in enumerate(clusters):
        sub = segmented_df[segmented_df["Cluster"] == cid]
        ax.scatter(
            sub["Age"],
            sub["Spending Score (1-100)"],
            color=palette(idx % 10),
            s=60,
            alpha=0.85,
            label=f"C{cid}: {name_map[cid]}",
        )
    ax.scatter(
        profiles_df["avg_age"],
        profiles_df["avg_spending_score"],
        color="black",
        marker="X",
        s=180,
        label="Cluster Centroids",
    )
    ax.set_title("Age vs Spending Score Analysis with Cluster Centroids")
    ax.set_xlabel("Age")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    age_spend_path = out_dir / "age_vs_spending_analysis.png"
    fig.tight_layout()
    fig.savefig(age_spend_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(age_spend_path))

    # 7. Income vs Spending analysis
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for idx, cid in enumerate(clusters):
        sub = segmented_df[segmented_df["Cluster"] == cid]
        ax.scatter(
            sub["Annual Income (k$)"],
            sub["Spending Score (1-100)"],
            color=palette(idx % 10),
            s=60,
            alpha=0.85,
            label=f"C{cid}: {name_map[cid]}",
        )
    ax.scatter(
        profiles_df["avg_annual_income_k"],
        profiles_df["avg_spending_score"],
        color="black",
        marker="X",
        s=180,
        label="Cluster Centroids",
    )
    ax.set_title("Annual Income vs Spending Score Analysis with Cluster Centroids")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    inc_spend_path = out_dir / "income_vs_spending_analysis.png"
    fig.tight_layout()
    fig.savefig(inc_spend_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(inc_spend_path))

    # 8. Cluster profile comparison (heatmap + gender split)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    heat_data = profiles_df[["avg_age", "avg_annual_income_k", "avg_spending_score"]].to_numpy(
        dtype=float
    )
    heat_norm = (heat_data - heat_data.mean(axis=0)) / (heat_data.std(axis=0) + 1e-9)
    im = axes[0].imshow(heat_norm, cmap="coolwarm", aspect="auto")
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_xticklabels(["Age", "Income (k$)", "Spending Score"])
    axes[0].set_yticks(range(len(profiles_df)))
    axes[0].set_yticklabels(
        [f"C{r.cluster_id}: {r.segment_name}" for r in profiles_df.itertuples()],
        fontsize=8,
    )
    axes[0].set_title("Standardized Cluster Profile Heatmap")
    for r_idx in range(heat_data.shape[0]):
        for c_idx in range(heat_data.shape[1]):
            axes[0].text(
                c_idx,
                r_idx,
                f"{heat_data[r_idx, c_idx]:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    y_pos = np.arange(len(profiles_df))
    axes[1].barh(y_pos, profiles_df["female_pct"], color="#E377C2", label="Female %")
    axes[1].barh(
        y_pos,
        profiles_df["male_pct"],
        left=profiles_df["female_pct"],
        color="#1F77B4",
        label="Male %",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"C{r.cluster_id}" for r in profiles_df.itertuples()])
    axes[1].set_xlabel("Percentage (%)")
    axes[1].set_title("Gender Composition Across Segments")
    axes[1].legend(loc="lower right")
    profile_cmp_path = out_dir / "cluster_profile_comparison.png"
    fig.tight_layout()
    fig.savefig(profile_cmp_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(profile_cmp_path))

    return saved_paths
