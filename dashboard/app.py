"""Streamlit Customer Intelligence Dashboard communicating via FastAPI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import (
    plot_3d_segmentation,
    plot_cluster_distribution,
    plot_feature_distribution,
    plot_gender_distribution,
    plot_segmentation_scatter,
)
from dashboard.utils.api_client import SegmentationAPIClient, get_api_base_url

st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.75rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_api_client(base_url: str) -> SegmentationAPIClient:
    """Keep a single pooled HTTP client alive across Streamlit reruns."""
    return SegmentationAPIClient(base_url=base_url)


@st.cache_data(ttl=300)
def fetch_core_data(base_url: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Fetch static model info, segment profiles, and customer records once per 5 minutes."""
    client = get_api_client(base_url)
    model_info = client.get_model_info()
    segments_payload = client.get_segments()
    customers_payload = client.get_customers()
    profiles_df = pd.DataFrame(segments_payload["segments"])
    customers_df = pd.DataFrame(customers_payload["records"])
    return model_info, profiles_df, customers_df


@st.cache_data(ttl=10)
def fetch_monitoring_data(base_url: str) -> dict:
    """Fetch live telemetry and drift report only when viewing Model Monitoring."""
    client = get_api_client(base_url)
    return client.get_monitoring_summary()


def main() -> None:
    base_url = get_api_base_url()
    client = get_api_client(base_url)

    with st.sidebar:
        st.title("Customer Intelligence")
        st.caption(f"Backend API: `{client.base_url}`")
        page = st.radio(
            "Navigation",
            options=[
                "Executive Overview",
                "Customer Segmentation",
                "Customer Analytics",
                "Customer Profiling",
                "Customer Segment Prediction",
                "Model Monitoring",
            ],
        )
        if st.button("Refresh Data", width="stretch"):
            st.cache_data.clear()

    try:
        model_info, profiles_df, customers_df = fetch_core_data(base_url)
    except Exception as exc:
        st.error(
            f"Unable to reach FastAPI backend at `{client.base_url}`. "
            f"Start the API service first (`uvicorn api.main:app --port 8000`).\n\nDetails: {exc}"
        )
        return

    centroids = model_info.get("centroids_original", {})

    if page == "Executive Overview":
        st.header("Executive Overview")
        st.caption(
            "Unsupervised K-Means segmentation summary computed from validated customer records."
        )

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Customers", f"{len(customers_df):,}")
        col2.metric("Customer Segments", f"{model_info['n_clusters']}")
        col3.metric("Average Age", f"{customers_df['Age'].mean():.1f} yrs")
        col4.metric("Avg Annual Income", f"${customers_df['Annual Income (k$)'].mean():.1f}k")
        col5.metric("Avg Spending Score", f"{customers_df['Spending Score (1-100)'].mean():.1f}")

        st.plotly_chart(plot_cluster_distribution(profiles_df), width="stretch")

        st.subheader("Segment Snapshot")
        display_cols = [
            "cluster_id",
            "segment_name",
            "customer_count",
            "customer_share_pct",
            "avg_age",
            "avg_annual_income_k",
            "avg_spending_score",
        ]
        st.dataframe(profiles_df[display_cols], width="stretch", hide_index=True)

    elif page == "Customer Segmentation":
        st.header("Customer Segmentation Explorer")

        all_segments = sorted(customers_df["SegmentName"].unique().tolist())
        selected_segments = st.multiselect(
            "Filter Segments",
            options=all_segments,
            default=all_segments,
        )
        search_id = st.text_input("Search by CustomerID (optional)", value="")

        filtered_df = customers_df[customers_df["SegmentName"].isin(selected_segments)]
        if search_id.strip():
            filtered_df = filtered_df[
                filtered_df["CustomerID"].astype(str).str.contains(search_id.strip(), na=False)
            ]

        show_centroids = st.checkbox("Overlay Cluster Centroids", value=True)
        tab2d, tab3d = st.tabs(["2D Segment Views", "3D Feature Space"])
        with tab2d:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    plot_segmentation_scatter(
                        filtered_df,
                        centroids,
                        x_col="Annual Income (k$)",
                        y_col="Spending Score (1-100)",
                        show_centroids=show_centroids,
                    ),
                    width="stretch",
                )
            with c2:
                st.plotly_chart(
                    plot_segmentation_scatter(
                        filtered_df,
                        centroids,
                        x_col="Age",
                        y_col="Spending Score (1-100)",
                        show_centroids=show_centroids,
                    ),
                    width="stretch",
                )
        with tab3d:
            st.plotly_chart(plot_3d_segmentation(filtered_df), width="stretch")

        st.subheader(f"Customer Records ({len(filtered_df)})")
        st.dataframe(filtered_df, width="stretch", hide_index=True)

    elif page == "Customer Analytics":
        st.header("Customer Demographics & Spending Analytics")

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_feature_distribution(customers_df, "Age", "Age Distribution"),
                width="stretch",
            )
            st.plotly_chart(
                plot_feature_distribution(
                    customers_df, "Annual Income (k$)", "Annual Income Distribution (k$)"
                ),
                width="stretch",
            )
        with c2:
            gender_counts = customers_df["Gender"].value_counts().reset_index()
            gender_counts.columns = ["Gender", "Count"]
            fig_gender = px.pie(
                gender_counts,
                names="Gender",
                values="Count",
                hole=0.45,
                title="Gender Distribution",
            )
            fig_gender.update_layout(height=360)
            st.plotly_chart(fig_gender, width="stretch")

            st.plotly_chart(
                plot_feature_distribution(
                    customers_df, "Spending Score (1-100)", "Spending Score Distribution"
                ),
                width="stretch",
            )

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                plot_segmentation_scatter(
                    customers_df,
                    centroids={},
                    x_col="Annual Income (k$)",
                    y_col="Spending Score (1-100)",
                    show_centroids=False,
                ),
                width="stretch",
            )
        with c4:
            st.plotly_chart(plot_gender_distribution(customers_df), width="stretch")

    elif page == "Customer Profiling":
        st.header("Customer Segment Profiles & Marketing Guidance")
        st.caption(
            "Segment names and recommendations are derived strictly from observed cluster "
            "centroids and demographic composition."
        )

        for _, row in profiles_df.iterrows():
            with st.expander(
                f"Cluster {int(row['cluster_id'])}: {row['segment_name']} "
                f"({int(row['customer_count'])} customers — {row['customer_share_pct']:.1f}%)",
                expanded=True,
            ):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Customers", int(row["customer_count"]))
                m2.metric("Average Age", f"{row['avg_age']:.1f}")
                m3.metric("Average Income", f"${row['avg_annual_income_k']:.1f}k")
                m4.metric("Avg Spending Score", f"{row['avg_spending_score']:.1f}")

                st.write(
                    f"**Gender Split:** Female {row['female_pct']:.1f}% "
                    f"({int(row['female_count'])}) | Male {row['male_pct']:.1f}% "
                    f"({int(row['male_count'])})"
                )
                st.write(f"**Business Interpretation:** {row['business_interpretation']}")
                st.info(f"**Suggested Marketing Strategy:** {row['marketing_strategy']}")

    elif page == "Customer Segment Prediction":
        st.header("Live Customer Segment Prediction")
        st.caption(
            "Inputs are sent directly to FastAPI `/predict`, where the saved fitted preprocessor "
            "and K-Means model assign the matching customer segment."
        )

        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            age_in = c1.number_input("Age", min_value=18, max_value=100, value=25, step=1)
            income_in = c2.number_input(
                "Annual Income (k$)", min_value=0.0, max_value=500.0, value=40.0, step=1.0
            )
            spending_in = c3.number_input(
                "Spending Score (1-100)", min_value=1.0, max_value=100.0, value=75.0, step=1.0
            )
            submitted = st.form_submit_button("Predict Segment", type="primary")

        if submitted:
            try:
                pred = client.predict_customer(
                    age=float(age_in),
                    annual_income=float(income_in),
                    spending_score=float(spending_in),
                )
                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted Cluster", f"Cluster {pred['customer_segment']}")
                r2.metric("Segment Name", pred["segment_name"])
                r3.metric("Model Version", pred["model_version"])

                st.write("**Customer Feature Summary:**")
                st.json(
                    {
                        "Age": age_in,
                        "Annual Income (k$)": income_in,
                        "Spending Score (1-100)": spending_in,
                    }
                )
                st.success(f"**Suggested Marketing Action:** {pred['marketing_strategy']}")
                st.caption(f"Methodological Note: {pred['confidence_note']}")
            except Exception as exc:
                st.error(f"Prediction request failed: {exc}")

    elif page == "Model Monitoring":
        st.header("Model & Service Monitoring")

        try:
            monitoring_payload = fetch_monitoring_data(base_url)
        except Exception as exc:
            st.error(f"Failed to load live monitoring telemetry: {exc}")
            return

        api_health = monitoring_payload["api_health"]
        model_status = monitoring_payload["model_status"]
        metrics = model_status.get("metrics", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("API Status", api_health["status"].upper())
        c2.metric("Model Version", str(model_status.get("model_version") or "N/A"))
        c3.metric("Total API Requests", api_health["total_requests"])
        c4.metric("Total Predictions", api_health["total_predictions"])

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("API Errors", api_health["total_errors"])
        c6.metric("Avg Latency (ms)", f"{api_health['avg_latency_ms']:.2f}")
        c7.metric("Silhouette Score", f"{metrics.get('silhouette_score', 0.0):.4f}")
        c8.metric("Mean Stability ARI", f"{metrics.get('mean_stability_ari', 0.0):.4f}")

        st.write(f"**Last Training Timestamp (UTC):** `{model_status.get('trained_at_utc')}`")
        st.write(f"**Scaling Method:** `{model_info.get('scaling_method')}`")
        st.write(f"**Features:** `{model_info.get('feature_columns')}`")

        st.subheader("Data & Feature Drift Monitoring")
        if monitoring_payload["drift_report_available"]:
            drift_data = monitoring_payload["drift_report"]
            st.write(f"**Report Timestamp (UTC):** `{drift_data.get('generated_at_utc')}`")
            st.write(f"**Dataset Drift Detected:** `{drift_data.get('dataset_drift_detected')}`")
            feature_drift = drift_data.get("feature_drift", {})
            if feature_drift:
                drift_rows = [{"feature": k, **v} for k, v in feature_drift.items()]
                st.dataframe(pd.DataFrame(drift_rows), width="stretch", hide_index=True)
            else:
                st.json(drift_data)
        else:
            st.info(
                "No drift report has been generated yet. Run "
                "`python -m src.monitoring.drift_monitor` with a current batch dataset to "
                "populate measured drift metrics."
            )


if __name__ == "__main__":
    main()
