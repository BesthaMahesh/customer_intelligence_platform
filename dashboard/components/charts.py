"""Reusable Plotly chart builders for the Customer Intelligence Dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_cluster_distribution(profiles_df: pd.DataFrame) -> go.Figure:
    """Bar chart of customer counts and percentage share across segments."""
    fig = px.bar(
        profiles_df,
        x="segment_name",
        y="customer_count",
        color="segment_name",
        text=profiles_df.apply(
            lambda r: f"{int(r['customer_count'])} ({r['customer_share_pct']:.1f}%)",
            axis=1,
        ),
        title="Customer Segment Distribution",
        labels={"segment_name": "Segment", "customer_count": "Customers"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_tickangle=-20, height=420, margin=dict(t=55, b=80))
    return fig


def plot_segmentation_scatter(
    customers_df: pd.DataFrame,
    centroids: dict[str, Any],
    x_col: str = "Annual Income (k$)",
    y_col: str = "Spending Score (1-100)",
    show_centroids: bool = True,
) -> go.Figure:
    """Interactive 2D scatter plot of customer segments with optional centroids."""
    fig = px.scatter(
        customers_df,
        x=x_col,
        y=y_col,
        color="SegmentName",
        hover_data=["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"],
        title=f"{x_col} vs {y_col} by Customer Segment",
        opacity=0.85,
    )
    if show_centroids and centroids:
        cx = [float(vals[x_col]) for vals in centroids.values() if x_col in vals]
        cy = [float(vals[y_col]) for vals in centroids.values() if y_col in vals]
        labels = [f"Centroid {cid}" for cid in centroids]
        if cx and cy:
            fig.add_trace(
                go.Scatter(
                    x=cx,
                    y=cy,
                    mode="markers",
                    marker=dict(size=16, symbol="x", color="#111111", line=dict(width=2)),
                    text=labels,
                    name="Cluster Centroids",
                )
            )
    fig.update_layout(height=500, legend_title_text="Segment")
    return fig


def plot_3d_segmentation(customers_df: pd.DataFrame) -> go.Figure:
    """Interactive 3D scatter across Age, Annual Income, and Spending Score."""
    fig = px.scatter_3d(
        customers_df,
        x="Age",
        y="Annual Income (k$)",
        z="Spending Score (1-100)",
        color="SegmentName",
        hover_data=["CustomerID", "Gender"],
        title="3D Customer Segmentation View",
        opacity=0.85,
    )
    fig.update_layout(height=540, legend_title_text="Segment")
    return fig


def plot_feature_distribution(customers_df: pd.DataFrame, col: str, title: str) -> go.Figure:
    """Histogram + box marginals for numerical customer distributions."""
    fig = px.histogram(
        customers_df,
        x=col,
        nbins=20,
        marginal="box",
        title=title,
        color_discrete_sequence=["#2B5B84"],
    )
    fig.update_layout(height=360, showlegend=False)
    return fig


def plot_gender_distribution(customers_df: pd.DataFrame) -> go.Figure:
    """Gender breakdown overall and across segments."""
    grouped = (
        customers_df.groupby(["SegmentName", "Gender"], as_index=False)
        .size()
        .rename(columns={"size": "Customers"})
    )
    fig = px.bar(
        grouped,
        x="SegmentName",
        y="Customers",
        color="Gender",
        barmode="group",
        title="Gender-Wise Customer Segment Comparison",
    )
    fig.update_layout(height=420, xaxis_tickangle=-20)
    return fig
