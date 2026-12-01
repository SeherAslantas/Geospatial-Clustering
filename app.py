
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Geospatial Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
    border-right: 1px solid #26354d;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #17243b, #1e3150);
    border: 1px solid #334866;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
}

div[data-testid="stTabs"] button {
    color: #cbd5e1;
}

hr {
    border-color: #26354d;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")


@st.cache_resource
def load_model():
    return joblib.load("Geospatial_KMeans_Model.pkl")


try:
    train = load_data()
    kmeans = load_model()

except Exception as e:
    st.error(f"Dosyalar yüklenemedi: {e}")
    st.stop()


# ==========================================
# DATA PREPARATION
# ==========================================

lat = "Delivery_location_latitude"
lon = "Delivery_location_longitude"

required_columns = [lat, lon]

if not all(col in train.columns for col in required_columns):
    st.error("Gerekli koordinat sütunları veri setinde bulunamadı.")
    st.stop()

data = train.copy()

data[lat] = pd.to_numeric(data[lat], errors="coerce")
data[lon] = pd.to_numeric(data[lon], errors="coerce")

data = data.dropna(subset=[lat, lon])

data = data[
    data[lat].between(6, 38) &
    data[lon].between(68, 98) &
    (data[lat] != 0) &
    (data[lon] != 0)
].copy()

if data.empty:
    st.error("Geçerli koordinat bulunamadı.")
    st.stop()

X = data[[lat, lon]]

data["Cluster"] = kmeans.predict(X)

centroids = kmeans.cluster_centers_

cluster_count = len(centroids)

cluster_colors = {
    0: "#38bdf8",
    1: "#f97316",
    2: "#a78bfa",
    3: "#34d399",
    4: "#facc15"
}


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("# 🌍 GEO AI")
st.sidebar.caption("GEOSPATIAL INTELLIGENCE SYSTEM")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Cluster Analysis",
        "Geographic Map",
        "Data Explorer"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### MODEL INFORMATION")
st.sidebar.write("Algorithm: K-Means")
st.sidebar.write(f"Clusters: {cluster_count}")
st.sidebar.write("Random State: 42")

st.sidebar.markdown("---")

st.sidebar.success("Model Loaded Successfully")


# ==========================================
# HEADER
# ==========================================

st.markdown(
    """
    <div style="padding:10px 0 20px 0;">
        <h1 style="font-size:34px;">
            🌍 Geospatial Intelligence Dashboard
        </h1>
        <p style="color:#94a3b8; font-size:16px;">
            Geographic clustering and delivery location analysis
            using Machine Learning
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.subheader("System Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Locations",
        f"{len(data):,}"
    )

    c2.metric(
        "Number of Clusters",
        cluster_count
    )

    c3.metric(
        "Cluster 0",
        f"{(data['Cluster'] == 0).sum():,}"
    )

    c4.metric(
        "Cluster 1",
        f"{(data['Cluster'] == 1).sum():,}"
    )

    st.markdown("---")

    st.subheader("Geographic Cluster Visualization")

    fig = go.Figure()

    for i in sorted(data["Cluster"].unique()):

        cluster = data[data["Cluster"] == i]

        fig.add_trace(
            go.Scattergeo(
                lon=cluster[lon],
                lat=cluster[lat],
                mode="markers",
                name=f"Cluster {i}",
                marker=dict(
                    size=5,
                    color=cluster_colors.get(i, "#a78bfa"),
                    opacity=0.65
                ),
                text=[
                    f"Cluster: {i}<br>"
                    f"Latitude: {a:.4f}<br>"
                    f"Longitude: {b:.4f}"
                    for a, b in zip(cluster[lat], cluster[lon])
                ],
                hoverinfo="text"
            )
        )

    fig.add_trace(
        go.Scattergeo(
            lon=centroids[:, 1],
            lat=centroids[:, 0],
            mode="markers",
            name="Cluster Centers",
            marker=dict(
                size=17,
                color="#ef4444",
                symbol="star",
                line=dict(width=2, color="white")
            ),
            text=[
                f"Center {i}<br>"
                f"Latitude: {c[0]:.4f}<br>"
                f"Longitude: {c[1]:.4f}"
                for i, c in enumerate(centroids)
            ],
            hoverinfo="text"
        )
    )

    fig.update_layout(
        height=570,
        paper_bgcolor="#111c30",
        plot_bgcolor="#111c30",
        font=dict(color="#e2e8f0"),
        legend=dict(
            bgcolor="#17243b",
            bordercolor="#334866",
            borderwidth=1
        ),
        margin=dict(l=10, r=10, t=30, b=10),
        geo=dict(
            scope="asia",
            projection_type="natural earth",
            showland=True,
            landcolor="#24344b",
            showocean=True,
            oceancolor="#101d32",
            showcountries=True,
            countrycolor="#64748b",
            showcoastlines=True,
            coastlinecolor="#64748b",
            lonaxis=dict(range=[68, 98]),
            lataxis=dict(range=[6, 38]),
            bgcolor="#111c30"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Cluster Distribution")

    col1, col2 = st.columns(2)

    counts = data["Cluster"].value_counts().sort_index()

    with col1:

        fig = px.pie(
            values=counts.values,
            names=[f"Cluster {i}" for i in counts.index],
            hole=0.55,
            title="Cluster Proportions",
            color=[f"Cluster {i}" for i in counts.index],
            color_discrete_sequence=[
                cluster_colors.get(i, "#a78bfa")
                for i in counts.index
            ]
        )

        fig.update_layout(
            paper_bgcolor="#111c30",
            font_color="#e2e8f0",
            height=350
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            x=[f"Cluster {i}" for i in counts.index],
            y=counts.values,
            title="Number of Locations per Cluster",
            color=[f"Cluster {i}" for i in counts.index],
            color_discrete_sequence=[
                cluster_colors.get(i, "#a78bfa")
                for i in counts.index
            ],
            text_auto=True
        )

        fig.update_layout(
            paper_bgcolor="#111c30",
            plot_bgcolor="#111c30",
            font_color="#e2e8f0",
            showlegend=False,
            height=350,
            xaxis_title="Cluster",
            yaxis_title="Number of Locations"
        )

        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# CLUSTER ANALYSIS
# ==========================================

elif page == "Cluster Analysis":

    st.subheader("Cluster Analysis")

    counts = data["Cluster"].value_counts().sort_index()

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            x=counts.index.astype(str),
            y=counts.values,
            color=counts.index.astype(str),
            title="Cluster Size Comparison",
            text_auto=True
        )

        fig.update_layout(
            paper_bgcolor="#111c30",
            plot_bgcolor="#111c30",
            font_color="#e2e8f0",
            showlegend=False,
            xaxis_title="Cluster",
            yaxis_title="Number of Locations"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.scatter(
            data,
            x=lon,
            y=lat,
            color="Cluster",
            color_discrete_map={
                str(i): cluster_colors.get(i, "#a78bfa")
                for i in range(cluster_count)
            },
            title="Geographic Cluster Distribution",
            opacity=0.6
        )

        fig.update_layout(
            paper_bgcolor="#111c30",
            plot_bgcolor="#111c30",
            font_color="#e2e8f0"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Cluster Centers")

    center_df = pd.DataFrame(
        centroids,
        columns=["Latitude", "Longitude"]
    )

    center_df.index.name = "Cluster"

    st.dataframe(
        center_df.style.format("{:.5f}"),
        use_container_width=True
    )

    st.subheader("Cluster Statistics")

    stats = data.groupby("Cluster").agg(
        Total_Locations=(lat, "count"),
        Average_Latitude=(lat, "mean"),
        Average_Longitude=(lon, "mean"),
        Min_Latitude=(lat, "min"),
        Max_Latitude=(lat, "max")
    ).reset_index()

    st.dataframe(
        stats,
        use_container_width=True
    )


# ==========================================
# GEOGRAPHIC MAP
# ==========================================

elif page == "Geographic Map":

    st.subheader("Interactive Geographic Map")

    selected = st.multiselect(
        "Select clusters",
        options=sorted(data["Cluster"].unique()),
        default=sorted(data["Cluster"].unique())
    )

    map_data = data[data["Cluster"].isin(selected)]

    st.write(f"Displaying {len(map_data):,} locations")

    fig = go.Figure()

    for i in selected:

        cluster = map_data[map_data["Cluster"] == i]

        fig.add_trace(
            go.Scattergeo(
                lon=cluster[lon],
                lat=cluster[lat],
                mode="markers",
                name=f"Cluster {i}",
                marker=dict(
                    size=6,
                    color=cluster_colors.get(i, "#a78bfa"),
                    opacity=0.7
                )
            )
        )

        fig.add_trace(
            go.Scattergeo(
                lon=[centroids[i, 1]],
                lat=[centroids[i, 0]],
                mode="markers",
                name=f"Center {i}",
                marker=dict(
                    size=17,
                    symbol="star",
                    color="#ef4444"
                )
            )
        )

    fig.update_layout(
        height=650,
        paper_bgcolor="#111c30",
        font_color="#e2e8f0",
        geo=dict(
            scope="asia",
            showland=True,
            landcolor="#24344b",
            showcountries=True,
            countrycolor="#64748b",
            showocean=True,
            oceancolor="#101d32",
            lonaxis=dict(range=[68, 98]),
            lataxis=dict(range=[6, 38])
        )
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# DATA EXPLORER
# ==========================================

elif page == "Data Explorer":

    st.subheader("Delivery Location Data Explorer")

    selected_cluster = st.selectbox(
        "Filter by Cluster",
        ["All"] + sorted(data["Cluster"].unique().tolist())
    )

    if selected_cluster == "All":
        filtered = data.copy()
    else:
        filtered = data[
            data["Cluster"] == selected_cluster
        ]

    st.metric("Filtered Records", f"{len(filtered):,}")

    st.dataframe(
        filtered,
        use_container_width=True,
        height=450
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV",
        data=csv,
        file_name="geospatial_cluster_results.csv",
        mime="text/csv"
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:15px;">
        GEOSPATIAL INTELLIGENCE | K-MEANS MACHINE LEARNING
        <br>
        Geographic Data Analysis & Visualization
    </div>
    """,
    unsafe_allow_html=True
)
