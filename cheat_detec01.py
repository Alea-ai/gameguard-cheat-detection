import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GameGuard | Cheat Detection",
    page_icon="🎮",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@600;700&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Rajdhani', sans-serif; letter-spacing: 1px; }

.main { background-color: #0d1117; }

.metric-card {
    background: linear-gradient(135deg, #1a1f2e, #252b3b);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
}
.metric-value { font-size: 2.2rem; font-weight: 700; font-family: 'Rajdhani', sans-serif; }
.metric-label { font-size: 0.8rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }
.flagged { color: #ff4b6e; }
.normal  { color: #00e5a0; }
.neutral { color: #58a6ff; }

.section-header {
    border-left: 3px solid #58a6ff;
    padding-left: 12px;
    margin: 24px 0 12px;
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.3rem;
    color: #e6edf3;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎮 GameGuard Settings")
    st.markdown("---")

    data_source = st.radio("Data Source", ["Generate Demo Data", "Upload CSV"])

    st.markdown("### Model Settings")
    model_choice = st.radio("Detection Model", ["Isolation Forest", "Local Outlier Factor", "Both (Compare)"])
    contamination = st.slider("Contamination Rate", 0.01, 0.20, 0.05, 0.01,
                              help="Expected fraction of cheaters in the dataset")

    st.markdown("### Plot Settings")
    x_axis = st.selectbox("X Axis", ["accuracy", "reaction_time", "headshot_rate", "movement_speed"], index=0)
    y_axis = st.selectbox("Y Axis", ["accuracy", "reaction_time", "headshot_rate", "movement_speed"], index=1)

    st.markdown("---")
    st.caption("Built with Streamlit · sklearn · Plotly")

# ── Data ───────────────────────────────────────────────────────────────────────
@st.cache_data
def generate_data():
    np.random.seed(42)
    normal = pd.DataFrame({
        "player_id":      [f"P{i:04d}" for i in range(200)],
        "accuracy":       np.random.normal(45, 10, 200).clip(0, 100),
        "reaction_time":  np.random.normal(250, 50, 200).clip(50, 600),
        "headshot_rate":  np.random.normal(20, 5, 200).clip(0, 100),
        "movement_speed": np.random.normal(5, 1, 200).clip(0, 12),
        "true_label":     ["normal"] * 200,
    })
    cheaters = pd.DataFrame({
        "player_id":      [f"C{i:04d}" for i in range(20)],
        "accuracy":       np.random.normal(95, 2, 20).clip(0, 100),
        "reaction_time":  np.random.normal(70, 10, 20).clip(10, 200),
        "headshot_rate":  np.random.normal(88, 4, 20).clip(0, 100),
        "movement_speed": np.random.normal(9.5, 0.3, 20).clip(0, 12),
        "true_label":     ["cheater"] * 20,
    })
    return pd.concat([normal, cheaters], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

if data_source == "Upload CSV":
    uploaded = st.file_uploader(
        "Upload a CSV with columns: accuracy, reaction_time, headshot_rate, movement_speed",
        type="csv"
    )
    if uploaded:
        df = pd.read_csv(uploaded)
        if "player_id" not in df.columns:
            df.insert(0, "player_id", [f"P{i:04d}" for i in range(len(df))])
        if "true_label" not in df.columns:
            df["true_label"] = "unknown"
        st.success(f"Loaded {len(df)} players from CSV")
    else:
        st.info("Upload a CSV file or switch to demo data in the sidebar.")
        st.stop()
else:
    df = generate_data()

features = df[["accuracy", "reaction_time", "headshot_rate", "movement_speed"]]

# ── Run Models ─────────────────────────────────────────────────────────────────
def run_isolation_forest(features, contamination):
    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    preds = model.fit_predict(features)
    scores = model.decision_function(features)
    return preds, scores

def run_lof(features, contamination):
    n_neighbors = max(5, int(len(features) * 0.05))
    model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    preds = model.fit_predict(features)
    scores = model.negative_outlier_factor_
    return preds, scores

if model_choice == "Isolation Forest":
    preds, scores = run_isolation_forest(features, contamination)
    df["anomaly"] = preds
    df["score"]   = scores
elif model_choice == "Local Outlier Factor":
    preds, scores = run_lof(features, contamination)
    df["anomaly"] = preds
    df["score"]   = scores
else:
    preds_if, scores_if   = run_isolation_forest(features, contamination)
    preds_lof, scores_lof = run_lof(features, contamination)
    df["anomaly_IF"]  = preds_if
    df["anomaly_LOF"] = preds_lof
    df["score_IF"]    = scores_if
    df["score_LOF"]   = scores_lof
    df["anomaly"]     = np.where((preds_if == -1) | (preds_lof == -1), -1, 1)
    df["score"]       = (scores_if - scores_if.min()) / (scores_if.max() - scores_if.min())

df["status"] = df["anomaly"].map({1: "Normal", -1: "🚩 Suspicious"})

flagged_df = df[df["anomaly"] == -1]
normal_df  = df[df["anomaly"] == 1]
flag_rate  = len(flagged_df) / len(df) * 100

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-family:Rajdhani;font-size:2.8rem;margin-bottom:0'>
  🎮 GameGuard <span style='color:#58a6ff'>Cheat Detection</span>
</h1>
<p style='color:#8b949e;margin-top:4px'>
  ML-powered anomaly detection for in-game player behavior
</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ── KPI Metrics ────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value neutral">{len(df)}</div>
        <div class="metric-label">Total Players</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value normal">{len(normal_df)}</div>
        <div class="metric-label">Clean Players</div></div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value flagged">{len(flagged_df)}</div>
        <div class="metric-label">Flagged Players</div></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value flagged">{flag_rate:.1f}%</div>
        <div class="metric-label">Flag Rate</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Scatter Plot ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Player Behavior Analysis</div>', unsafe_allow_html=True)

color_map = {"Normal": "#00e5a0", "🚩 Suspicious": "#ff4b6e"}
fig_scatter = px.scatter(
    df, x=x_axis, y=y_axis,
    color="status",
    color_discrete_map=color_map,
    hover_data=["player_id", "accuracy", "reaction_time", "headshot_rate", "movement_speed"],
    title=f"{x_axis.replace('_',' ').title()} vs {y_axis.replace('_',' ').title()}",
    template="plotly_dark",
    opacity=0.85,
    size_max=10,
)
fig_scatter.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
fig_scatter.update_layout(
    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
    legend_title_text="Status",
    font=dict(family="Inter"),
    title_font=dict(family="Rajdhani", size=18),
)
st.plotly_chart(fig_scatter, use_container_width=True)

# ── Distribution Charts ────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Feature Distributions</div>', unsafe_allow_html=True)

cols = st.columns(2)
features_list = ["accuracy", "reaction_time", "headshot_rate", "movement_speed"]
for i, feat in enumerate(features_list):
    with cols[i % 2]:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=normal_df[feat], name="Normal",
            marker_color="#00e5a0", opacity=0.7, nbinsx=30
        ))
        fig_hist.add_trace(go.Histogram(
            x=flagged_df[feat], name="Suspicious",
            marker_color="#ff4b6e", opacity=0.9, nbinsx=20
        ))
        fig_hist.update_layout(
            barmode="overlay",
            title=feat.replace("_", " ").title(),
            template="plotly_dark",
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(family="Inter"),
            title_font=dict(family="Rajdhani", size=16),
            legend=dict(orientation="h", y=1.1),
            margin=dict(t=50, b=20),
            height=280,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# ── Model Comparison (if Both selected) ───────────────────────────────────────
if model_choice == "Both (Compare)":
    st.markdown('<div class="section-header">Model Agreement</div>', unsafe_allow_html=True)
    agree   = ((df["anomaly_IF"] == df["anomaly_LOF"])).sum()
    disagree = len(df) - agree
    only_if  = ((df["anomaly_IF"] == -1) & (df["anomaly_LOF"] == 1)).sum()
    only_lof = ((df["anomaly_IF"] == 1)  & (df["anomaly_LOF"] == -1)).sum()
    both_flag = ((df["anomaly_IF"] == -1) & (df["anomaly_LOF"] == -1)).sum()

    mc1, mc2, mc3, mc4 = st.columns(4)
    for col, label, val, color in [
        (mc1, "Agreement Rate", f"{agree/len(df)*100:.1f}%", "#58a6ff"),
        (mc2, "Both Flagged",   both_flag,  "#ff4b6e"),
        (mc3, "IF Only",        only_if,    "#ffa657"),
        (mc4, "LOF Only",       only_lof,   "#d2a8ff"),
    ]:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value" style="color:{color}">{val}</div>
                <div class="metric-label">{label}</div></div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# ── Flagged Players Table ──────────────────────────────────────────────────────
st.markdown('<div class="section-header">🚩 Flagged Players</div>', unsafe_allow_html=True)

display_cols = ["player_id", "accuracy", "reaction_time", "headshot_rate", "movement_speed", "status"]
if "true_label" in df.columns and df["true_label"].nunique() > 1:
    display_cols.append("true_label")

st.dataframe(
    flagged_df[display_cols].sort_values("accuracy", ascending=False).reset_index(drop=True),
    use_container_width=True,
    hide_index=True,
)

csv = flagged_df[display_cols].to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download Flagged Players CSV", csv, "flagged_players.csv", "text/csv")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("GameGuard · Built with Python, Streamlit, scikit-learn & Plotly · Model: Isolation Forest / LOF")