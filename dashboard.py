"""
Customer churn dashboard — run locally:
    streamlit run dashboard.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Telco_Cusomer_Churn.csv"

COLOR_STAY = "#4C72B0"
COLOR_CHURN = "#DD8452"
COLOR_ACCENT = "#55A868"


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data file: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn_binary"] = (df["Churn"] == "Yes").astype(int)
    df["Churn_label"] = df["Churn"].map({"Yes": "Churned", "No": "Stayed"})
    df["TenureBand"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"],
        include_lowest=True,
    ).astype(str)
    df["MonthlyBand"] = pd.cut(
        df["MonthlyCharges"],
        bins=[0, 45, 65, 85, 200],
        labels=["$0–45", "$45–65", "$65–85", "$85+"],
    ).astype(str)
    return df


def apply_filters(
    df: pd.DataFrame,
    contracts: list[str],
    internet: list[str],
    payment: list[str],
    tenure_range: tuple[int, int],
    monthly_range: tuple[float, float],
) -> pd.DataFrame:
    m = df["Contract"].isin(contracts)
    m &= df["InternetService"].isin(internet)
    m &= df["PaymentMethod"].isin(payment)
    m &= df["tenure"].between(tenure_range[0], tenure_range[1])
    m &= df["MonthlyCharges"].between(monthly_range[0], monthly_range[1])
    return df.loc[m].copy()


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    try:
        df = load_data()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    st.title("Customer churn dashboard")
    st.caption("Filter the base of customers and monitor churn mix, segments, and pricing-related patterns.")

    # —— Sidebar filters ——
    st.sidebar.header("Filters")
    contracts = st.sidebar.multiselect(
        "Contract",
        options=sorted(df["Contract"].unique()),
        default=sorted(df["Contract"].unique()),
    )
    internet = st.sidebar.multiselect(
        "Internet service",
        options=sorted(df["InternetService"].unique()),
        default=sorted(df["InternetService"].unique()),
    )
    payment = st.sidebar.multiselect(
        "Payment method",
        options=sorted(df["PaymentMethod"].unique()),
        default=sorted(df["PaymentMethod"].unique()),
    )
    t_min, t_max = int(df["tenure"].min()), int(df["tenure"].max())
    tenure_range = st.sidebar.slider("Tenure (months)", t_min, t_max, (t_min, t_max))
    m_min, m_max = float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max())
    monthly_range = st.sidebar.slider(
        "Monthly charges ($)",
        m_min,
        m_max,
        (m_min, m_max),
        step=1.0,
    )

    if not contracts or not internet or not payment:
        st.warning("Select at least one value in each filter category.")
        st.stop()

    d = apply_filters(df, contracts, internet, payment, tenure_range, monthly_range)
    if len(d) == 0:
        st.warning("No customers match these filters.")
        st.stop()

    n = len(d)
    n_churn = int(d["Churn_binary"].sum())
    n_stay = n - n_churn
    rate = d["Churn_binary"].mean()

    # —— KPI row ——
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers (filtered)", f"{n:,}")
    c2.metric("Churned", f"{n_churn:,}")
    c3.metric("Stayed", f"{n_stay:,}")
    c4.metric("Churn rate", f"{rate:.1%}", help="Share of filtered customers who churned")

    st.divider()

    # —— Row 1: mix + bar ——
    col_a, col_b = st.columns(2)

    pie = go.Figure(
        data=[
            go.Pie(
                labels=["Stayed", "Churned"],
                values=[n_stay, n_churn],
                hole=0.45,
                marker=dict(colors=[COLOR_STAY, COLOR_CHURN]),
                textinfo="percent+label",
                texttemplate="%{label}<br>%{percent:.1%}<br>(%{value:,} customers)",
                hovertemplate="%{label}<br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    pie.update_layout(
        title="Customer mix (filtered)",
        showlegend=True,
        height=400,
        margin=dict(t=50, b=20),
    )
    col_a.plotly_chart(pie, use_container_width=True)

    mix_bar = go.Figure(
        data=[
            go.Bar(
                x=["Stayed", "Churned"],
                y=[n_stay / n, n_churn / n],
                marker_color=[COLOR_STAY, COLOR_CHURN],
                text=[f"{n_stay / n:.1%}", f"{n_churn / n:.1%}"],
                textposition="outside",
                hovertemplate="%{x}<br>Share: %{y:.1%}<extra></extra>",
            )
        ]
    )
    mix_bar.update_yaxes(title="Share of customers", tickformat=".0%", range=[0, max(n_stay / n, n_churn / n) * 1.2])
    mix_bar.update_layout(title="Churn vs stay (share)", height=400, showlegend=False, margin=dict(t=50, b=20))
    col_b.plotly_chart(mix_bar, use_container_width=True)

    # —— Row 2: segments ——
    st.subheader("Churn rate by segment")
    c_seg1, c_seg2, c_seg3 = st.columns(3)

    def segment_bar(sub: pd.DataFrame, col_name: str, title: str) -> go.Figure:
        g = sub.groupby(col_name, observed=True)["Churn_binary"].agg(["mean", "count"]).reset_index()
        g = g.sort_values("mean", ascending=True)
        g["mean_pct"] = g["mean"] * 100
        fig = px.bar(
            g,
            x="mean_pct",
            y=col_name,
            orientation="h",
            labels={"mean_pct": "Churn rate (%)", col_name: title},
            text=g["count"].apply(lambda x: f"n={x:,}"),
            color="mean_pct",
            color_continuous_scale=["#f7fbff", "#08519c"],
        )
        fig.update_traces(textposition="outside", hovertemplate="Churn rate: %{x:.1f}%<br>%{text}<extra></extra>")
        fig.update_layout(title=f"Churn rate — {title}", height=320, coloraxis_showscale=False, margin=dict(l=20, r=20))
        return fig

    c_seg1.plotly_chart(segment_bar(d, "Contract", "Contract"), use_container_width=True)
    c_seg2.plotly_chart(segment_bar(d, "InternetService", "Internet"), use_container_width=True)
    c_seg3.plotly_chart(segment_bar(d, "PaymentMethod", "Payment"), use_container_width=True)

    # —— Heatmap: tenure × monthly band ——
    st.subheader("Churn rate: tenure × monthly charge")
    heat = (
        d.groupby(["TenureBand", "MonthlyBand"], observed=True)["Churn_binary"]
        .mean()
        .unstack(fill_value=0)
        .reindex(columns=["$0–45", "$45–65", "$65–85", "$85+"], fill_value=0)
    )
    fig_hm = px.imshow(
        heat.values * 100,
        x=heat.columns.tolist(),
        y=heat.index.tolist(),
        labels=dict(x="Monthly charge band", y="Tenure band", color="Churn %"),
        color_continuous_scale="YlOrRd",
        aspect="auto",
        text_auto=".1f",
    )
    fig_hm.update_traces(texttemplate="%{z:.1f}%", textfont={"size": 11})
    fig_hm.update_layout(height=380, margin=dict(t=40))
    st.plotly_chart(fig_hm, use_container_width=True)

    # —— Tenure / charges distribution ——
    st.subheader("Distributions by churn status")
    c_d1, c_d2 = st.columns(2)
    fig_t = px.histogram(
        d,
        x="tenure",
        color="Churn_label",
        nbins=24,
        color_discrete_map={"Stayed": COLOR_STAY, "Churned": COLOR_CHURN},
        opacity=0.75,
        labels={"tenure": "Tenure (months)", "count": "Customers"},
    )
    fig_t.update_layout(barmode="overlay", title="Tenure distribution", legend_title="")
    c_d1.plotly_chart(fig_t, use_container_width=True)

    fig_m = px.histogram(
        d,
        x="MonthlyCharges",
        color="Churn_label",
        nbins=30,
        color_discrete_map={"Stayed": COLOR_STAY, "Churned": COLOR_CHURN},
        opacity=0.75,
        labels={"MonthlyCharges": "Monthly charges ($)", "count": "Customers"},
    )
    fig_m.update_layout(barmode="overlay", title="Monthly charges distribution", legend_title="")
    c_d2.plotly_chart(fig_m, use_container_width=True)

    st.divider()
    dl = d.drop(columns=["Churn_binary"], errors="ignore")
    st.download_button(
        label="Download filtered customer list (CSV)",
        data=dl.to_csv(index=False).encode("utf-8"),
        file_name="churn_dashboard_filtered.csv",
        mime="text/csv",
    )
    st.caption("Data: Telco customer churn sample. Use sidebar filters to focus on segments (e.g. month-to-month + fiber).")


if __name__ == "__main__":
    main()
