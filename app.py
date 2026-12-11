"""Interactive dashboard for the synthetic DrosophilaMushroomBody benchmark."""

from __future__ import annotations

import json
import copy
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from plotly.subplots import make_subplots

from edge_and_soar import (
    benchmark_cpu,
    generate_sigma_rule,
    generate_soar_payload,
    model_footprint,
)
from cyber_war_arena import APLPoisonFirewall, TACTIC_LABELS, run_campaign
from red_team_eval import inverse_numeric_features, pgd_evasion
from train_mushroom_body import (
    DATA_PATH,
    DrosophilaMushroomBody,
    calibration_split,
    chronological_split,
    prepare_features,
)


ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "drosophila_mushroom_body.pt"
FOREST_PATH = ROOT / "random_forest_baseline.joblib"
METRICS_PATH = ROOT / "red_team_metrics.json"
OLD_CURVE_PATH = ROOT / "evasion_curve.png"
WHITEBOX_CURVE_PATH = ROOT / "whitebox_evasion_curve.png"
ORANGE_COLOR_SCALE = [[0.0, "#FFF7ED"], [0.5, "#FB923C"], [1.0, "#C2410C"]]
ORANGE_COLORWAY = [stop[1] for stop in ORANGE_COLOR_SCALE] + ["#EA580C", "#9A3412", "#475569"]


def set_theme() -> None:
    st.markdown("""
    <style>
      :root { color-scheme: light; }
      .stApp { background: #FFFFFF; color: #1E293B; }
      [data-testid="stHeader"] { background: rgba(255,255,255,.96); }
      [data-testid="stSidebar"] { background: #FFF7ED; border-right: 1px solid #FED7AA; }
      [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
      [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] p,
      [data-testid="stMarkdownContainer"] li, label, .stCaption { color: #1E293B; }
      [data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #FED7AA; padding: 16px 18px; border-radius: 14px; box-shadow: 0 2px 8px rgba(124,45,18,.05); }
      [data-testid="stMetricLabel"] { color: #475569; }
      [data-testid="stMetricValue"] { color: #1E293B; }
      [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * { color: #1E293B !important; }
      [data-testid="stAlert"] { background: #FFF7ED; border: 1px solid #FED7AA; border-radius: 12px; color: #1E293B; }
      [data-testid="stAlert"] p, [data-testid="stAlert"] [data-testid="stMarkdownContainer"] { color: #1E293B; }
      .block-container { padding-top: 1.5rem; max-width: 1500px; }
      h1, h2, h3, h4 { color: #1E293B; letter-spacing: -.025em; }
      div[data-testid="stTabs"] button { color: #334155; }
      div[data-testid="stTabs"] button[aria-selected="true"] { color: #C2410C; border-bottom-color: #F97316; }
      div[data-testid="stTabs"] button:focus-visible,
      div.stButton > button:focus-visible { outline: 3px solid #C2410C; outline-offset: 2px; }
      .hero-kicker { color: #C2410C; text-transform: uppercase; letter-spacing: .14em; font-size: .76rem; font-weight: 750; }
      .subtle { color: #334155; font-size: .92rem; }
      .event-panel { border: 1px solid #FED7AA; border-radius: 14px; padding: 16px; background: #FFFFFF; }
      div.stButton > button { border-radius: 10px; border: 1px solid #EA580C; background: #FFF7ED; color: #1E293B; font-weight: 650; min-height: 42px; }
      div.stButton > button:hover { border-color: #C2410C; background: #FFEDD5; color: #1E293B; }
      div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"] { background: #F97316; border-color: #EA580C; color: #1E293B; }
      div.stButton > button[kind="primary"]:hover, div.stButton > button[data-testid="stBaseButton-primary"]:hover { background: #FB923C; border-color: #C2410C; color: #1E293B; }
      [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #FED7AA; border-radius: 10px; }
      [data-testid="stCode"] { background: #FFF7ED; border: 1px solid #FED7AA; border-radius: 10px; }
      [data-testid="stCode"] pre, [data-testid="stCode"] code { color: #1E293B !important; }
      [data-testid="stExpander"] { border-color: #FED7AA; border-radius: 10px; }
      [data-testid="stProgressBar"] > div > div { background-color: #F97316; }
      @media (max-width: 700px) {
        .block-container { padding: 1rem .75rem; }
        [data-testid="stMetric"] { padding: 12px; }
      }
    </style>
    """, unsafe_allow_html=True)


def light_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=8, t=32, b=8),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B"),
        colorway=ORANGE_COLORWAY,
        legend=dict(bgcolor="#FFFFFF", font=dict(color="#1E293B")),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E7E5E4", zerolinecolor="#D6D3D1",
                     linecolor="#D6D3D1", tickfont=dict(color="#334155"),
                     title=dict(font=dict(color="#1E293B")))
    fig.update_yaxes(showgrid=True, gridcolor="#E7E5E4", zerolinecolor="#D6D3D1",
                     linecolor="#D6D3D1", tickfont=dict(color="#334155"),
                     title=dict(font=dict(color="#1E293B")))
    return fig


@st.cache_resource(show_spinner="Loading feed, models, and chronological split…")
def load_assets():
    required_paths = [DATA_PATH, MODEL_PATH, FOREST_PATH]
    absent = [path.name for path in required_paths if not path.exists()]
    if absent:
        raise FileNotFoundError("Missing required files: " + ", ".join(absent) + ". Run the training script first.")

    data = pd.read_csv(DATA_PATH)
    data["event_date"] = pd.to_datetime(data["event_date"], errors="raise")
    data["re_exploited_30d"] = pd.to_numeric(data["re_exploited_30d"], errors="raise").astype(int)
    train_pool, test = chronological_split(data)
    fit, validation = calibration_split(train_pool)
    x_fit, x_test, feature_names = prepare_features(fit, test)
    _, x_validation, validation_features = prepare_features(fit, validation)
    if feature_names != validation_features:
        raise ValueError("Validation feature schema does not match the training feature schema.")

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if checkpoint["feature_names"] != feature_names or int(checkpoint["input_dim"]) != x_fit.shape[1]:
        raise ValueError("Saved Fruit Fly model feature schema is stale. Rerun train_mushroom_body.py.")
    fly = DrosophilaMushroomBody(int(checkpoint["input_dim"]), seed=int(checkpoint["seed"]))
    fly.load_state_dict(checkpoint["state_dict"])
    fly.eval()
    forest = joblib.load(FOREST_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fly = fly.to(device)
    tx_validation = torch.tensor(x_validation, dtype=torch.float32, device=device)
    with torch.no_grad():
        validation_fly = torch.sigmoid(fly(tx_validation)).cpu().numpy()
    validation_rf = forest.predict_proba(validation[feature_names])[:, 1]

    def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
        candidates = np.unique(np.concatenate(([0.0], p, [1.0])))
        scores = [f1_score(y, p >= threshold, zero_division=0) for threshold in candidates]
        maximum = max(scores)
        return float(max(candidates[i] for i, score in enumerate(scores) if score == maximum))

    y_val = validation["re_exploited_30d"].to_numpy(dtype=int)
    thresholds = {
        "Sparse Fruit Fly": best_f1_threshold(y_val, validation_fly),
        "Random Forest": best_f1_threshold(y_val, validation_rf),
    }
    with torch.no_grad():
        fit_tensor = torch.tensor(x_fit, dtype=torch.float32, device=next(fly.parameters()).device)
        train_hashes = fly.kenyon_mask(fit_tensor).to(torch.bool).cpu().numpy()
    return {
        "data": data, "fit": fit, "validation": validation, "test": test,
        "x_fit": x_fit, "x_test": x_test, "feature_names": feature_names,
        "fly": fly, "forest": forest, "thresholds": thresholds,
        "train_hashes": train_hashes,
    }


def activation_figure(model: DrosophilaMushroomBody, feature_vector: np.ndarray) -> go.Figure:
    device = next(model.parameters()).device
    tensor = torch.tensor(feature_vector.reshape(1, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        activation_tensor = (tensor @ model.projection)[0]
        activations = activation_tensor.cpu().numpy()
        top_ids = torch.topk(activation_tensor, k=model.wta_k).indices.cpu().numpy()
    fired = np.zeros(model.hidden_dim, dtype=int)
    fired[top_ids] = 1
    grid_cols = 20
    grid = fired.reshape(-1, grid_cols)
    raw = activations.reshape(-1, grid_cols)
    fig = go.Figure(go.Heatmap(
        z=grid, customdata=raw,
        colorscale=ORANGE_COLOR_SCALE,
        zmin=0, zmax=1, showscale=False,
        hovertemplate="KC %{x} · group %{y}<br>activation %{customdata:.3f}<br>fired %{z}<extra></extra>",
        xgap=2, ygap=2,
    ))
    fig.update_layout(title=f"Kenyon cell spark-grid · {model.wta_k}/{model.hidden_dim} fired",
                      xaxis_title="Cell within group", yaxis_title="KC group",
                      yaxis=dict(autorange="reversed", dtick=1), xaxis=dict(dtick=1))
    return light_layout(fig, max(270, min(480, 20 + 18 * len(grid))))


def connectome_figure(
    model: DrosophilaMushroomBody,
    feature_vector: np.ndarray,
    feature_names: list[str],
    fast_probability: float,
    slow_probability: float,
    threshold: float,
    apl_quarantined: bool,
    cve_id: str,
) -> go.Figure:
    """Show a 400-node sampled connectome with current WTA winners highlighted."""
    rng = np.random.default_rng(4407)
    input_dim = int(model.projection.shape[0])
    hidden_dim = int(model.hidden_dim)
    active_ids = active_kc_indices(model, feature_vector).detach().cpu().numpy()
    active_display_count = 20  # exactly 5% of the rendered 400-cell sample
    active_display = np.sort(rng.choice(400, size=active_display_count, replace=False))
    inactive_real = np.setdiff1d(np.arange(hidden_dim), active_ids)
    display_to_kc = rng.choice(inactive_real, size=400, replace=True)
    display_to_kc[active_display] = rng.choice(active_ids, size=active_display_count, replace=True)

    input_coords = np.column_stack([
        np.full(input_dim, -3.2),
        np.linspace(-1.8, 1.8, input_dim),
        np.zeros(input_dim),
    ])
    cloud = rng.normal(0.0, 1.0, size=(400, 3))
    cloud[:, 0] *= 0.62
    cloud[:, 1] *= 1.72
    cloud[:, 2] *= 1.48
    input_names = [feature_names[i] if i < len(feature_names) else f"input_{i}" for i in range(input_dim)]
    input_values = [float(feature_vector[i]) for i in range(input_dim)]
    input_hover = [f"Projection neuron · {name}<br>normalized value {value:.3f}" for name, value in zip(input_names, input_values)]

    projection = model.projection.detach().cpu().numpy()
    input_is_active: set[int] = set()
    input_to_kc_x, input_to_kc_y, input_to_kc_z, input_to_kc_scale = [], [], [], []
    for rendered_kc in active_display:
        real_kc = int(display_to_kc[rendered_kc])
        connected_inputs = np.flatnonzero(projection[:, real_kc] > 0)
        for source in connected_inputs:
            input_is_active.add(int(source))
            input_to_kc_x.extend([input_coords[source, 0], cloud[rendered_kc, 0], None])
            input_to_kc_y.extend([input_coords[source, 1], cloud[rendered_kc, 1], None])
            input_to_kc_z.extend([input_coords[source, 2], cloud[rendered_kc, 2], None])
            input_to_kc_scale.extend([0.15, 1.0, 0.5])

    fast_coord = np.array([3.15, -1.0, 0.9])
    slow_coord = np.array([3.15, 1.0, -0.9])
    hub_coord = np.array([0.0, 0.0, 3.0])
    fast_is_winner = fast_probability >= slow_probability
    winner_coord = fast_coord if fast_is_winner else slow_coord
    winner_name = "Fast Gamma-Lobe MBON" if fast_is_winner else "Slow Alpha/Beta-Lobe MBON"

    kc_to_mbon_x, kc_to_mbon_y, kc_to_mbon_z, kc_to_mbon_scale = [], [], [], []
    for rendered_kc in active_display:
        kc_to_mbon_x.extend([cloud[rendered_kc, 0], winner_coord[0], None])
        kc_to_mbon_y.extend([cloud[rendered_kc, 1], winner_coord[1], None])
        kc_to_mbon_z.extend([cloud[rendered_kc, 2], winner_coord[2], None])
        kc_to_mbon_scale.extend([0.5, 1.0, 0.5])

    hub_targets = np.unique(np.concatenate([active_display, rng.choice(400, size=24, replace=False)]))
    hub_x, hub_y, hub_z = [], [], []
    for rendered_kc in hub_targets:
        hub_x.extend([hub_coord[0], cloud[rendered_kc, 0], None])
        hub_y.extend([hub_coord[1], cloud[rendered_kc, 1], None])
        hub_z.extend([hub_coord[2], cloud[rendered_kc, 2], None])

    fig = go.Figure()
    # Projection-to-KC edges use a two-pass orange highlight for depth.
    if input_to_kc_x:
        fig.add_trace(go.Scatter3d(
            x=input_to_kc_x, y=input_to_kc_y, z=input_to_kc_z, mode="lines",
            line=dict(color="#FB923C", width=8), opacity=0.18, hoverinfo="skip",
            showlegend=False, name="Projection glow",
        ))
        fig.add_trace(go.Scatter3d(
            x=input_to_kc_x, y=input_to_kc_y, z=input_to_kc_z, mode="lines",
            line=dict(color=input_to_kc_scale, colorscale=ORANGE_COLOR_SCALE,
                      cmin=0, cmax=1, width=2), opacity=0.88, hoverinfo="skip",
            showlegend=False, name="Projection → active KCs",
        ))
    fig.add_trace(go.Scatter3d(
        x=hub_x, y=hub_y, z=hub_z, mode="lines",
        line=dict(color="#FB923C", width=1), opacity=0.38, hoverinfo="skip",
        showlegend=False, name="APL inhibition",
    ))
    fig.add_trace(go.Scatter3d(
        x=kc_to_mbon_x, y=kc_to_mbon_y, z=kc_to_mbon_z, mode="lines",
        line=dict(color="#F97316", width=10), opacity=0.2, hoverinfo="skip",
        showlegend=False, name="Winning path glow",
    ))
    fig.add_trace(go.Scatter3d(
        x=kc_to_mbon_x, y=kc_to_mbon_y, z=kc_to_mbon_z, mode="lines",
        line=dict(color=kc_to_mbon_scale, colorscale=ORANGE_COLOR_SCALE,
                  cmin=0, cmax=1, width=2.5), opacity=0.95, hoverinfo="skip",
        showlegend=True, name=f"Active KC → {winner_name}",
    ))

    input_colors = ["#EA580C" if i in input_is_active else "#64748B" for i in range(input_dim)]
    fig.add_trace(go.Scatter3d(
        x=input_coords[:, 0], y=input_coords[:, 1], z=input_coords[:, 2],
        mode="markers+text", text=input_names, textposition="middle left",
        marker=dict(size=7, color=input_colors, line=dict(color="#FFFFFF", width=0.7)),
        hovertext=input_hover, hoverinfo="text", name="Projection Neurons",
    ))

    active_mask = np.zeros(400, dtype=bool)
    active_mask[active_display] = True
    fig.add_trace(go.Scatter3d(
        x=cloud[:, 0], y=cloud[:, 1], z=cloud[:, 2], mode="markers",
        marker=dict(size=3.2, color=active_mask.astype(int), colorscale=ORANGE_COLOR_SCALE,
                    cmin=0, cmax=1, showscale=False, opacity=0.95,
                    line=dict(color=np.where(active_mask, "#9A3412", "#94A3B8"), width=0.7)),
        customdata=np.column_stack([np.arange(400), display_to_kc, active_mask.astype(int)]),
        hovertemplate="Kenyon cell sample %{customdata[0]}<br>model KC %{customdata[1]}<br>fired %{customdata[2]}<extra></extra>",
        name="Kenyon Cells · dormant / active",
    ))

    fast_alert = fast_probability >= threshold
    slow_alert = slow_probability >= threshold
    mbon_colors = ["#C2410C" if fast_alert else ("#F97316" if fast_is_winner else "#94A3B8"),
                   "#C2410C" if slow_alert else ("#F97316" if not fast_is_winner else "#94A3B8")]
    fig.add_trace(go.Scatter3d(
        x=[fast_coord[0], slow_coord[0]], y=[fast_coord[1], slow_coord[1]], z=[fast_coord[2], slow_coord[2]],
        mode="markers+text", text=["Fast Gamma-Lobe", "Slow Alpha/Beta-Lobe"],
        textposition="middle right", marker=dict(size=11, color=mbon_colors,
                                                  line=dict(color="#FFFFFF", width=1.2)),
        customdata=np.array([[fast_probability], [slow_probability]]),
        hovertemplate="%{text}<br>risk %{customdata[0]:.1%}<extra></extra>",
        name="MBON lobes",
    ))
    fig.add_trace(go.Scatter3d(
        x=[hub_coord[0]], y=[hub_coord[1]], z=[hub_coord[2]], mode="markers+text",
        text=["APL Inhibitory Hub"], textposition="top center",
        marker=dict(size=13, color="#F97316" if apl_quarantined else "#94A3B8",
                    symbol="diamond", line=dict(color="#FFFFFF", width=1.1)),
        hovertext=["APL Poison Quarantine Active" if apl_quarantined else "APL inhibitory monitor"],
        hoverinfo="text", name="APL Hub",
    ))
    fig.add_trace(go.Scatter3d(
        x=[-3.2, 0.0, 3.15], y=[2.45, -2.05, 2.0], z=[0.0, 1.7, 1.2],
        mode="text",
        text=["Layer 1 · Projection Neurons", "Layer 2 · 400 Kenyon Cells", "Layer 3 · MBON Lobes"],
        textfont=dict(size=11, color="#334155"), hoverinfo="skip", showlegend=False,
        name="Architecture layers",
    ))

    fig.update_layout(
        title=f"3D Drosophila Connectome · {cve_id} · winner: {winner_name}",
        scene=dict(
            bgcolor="#FFFFFF",
            xaxis=dict(visible=False, backgroundcolor="#FFFFFF", gridcolor="#E7E5E4", color="#334155"),
            yaxis=dict(visible=False, backgroundcolor="#FFFFFF", gridcolor="#E7E5E4", color="#334155"),
            zaxis=dict(visible=False, backgroundcolor="#FFFFFF", gridcolor="#E7E5E4", color="#334155"),
            aspectmode="manual",
            aspectratio=dict(x=1.5, y=1.35, z=1.0),
            camera=dict(eye=dict(x=1.7, y=1.65, z=1.35)),
        ),
        margin=dict(l=0, r=0, t=52, b=0), height=650,
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01),
    )
    return light_layout(fig, 650)


def active_kc_indices(model: DrosophilaMushroomBody, feature_vector: np.ndarray) -> torch.Tensor:
    device = next(model.parameters()).device
    tensor = torch.tensor(feature_vector.reshape(1, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        return torch.topk(model.kenyon_activations(tensor)[0], k=model.wta_k).indices


def model_input_labels(fit: pd.DataFrame) -> list[str]:
    """Match the numeric-then-one-hot column order used by prepare_features."""
    excluded = {"cve_id", "event_date", "re_exploited_30d"}
    columns = [column for column in fit.columns if column not in excluded]
    numeric = [column for column in columns if pd.api.types.is_numeric_dtype(fit[column])]
    categorical = [column for column in columns if column not in numeric]
    labels = list(numeric)
    for column in categorical:
        dummies = pd.get_dummies(fit[[column]].fillna("Unknown").astype(str), dtype=float)
        labels.extend(dummies.columns.tolist())
    return labels


def fruit_fly_probability(model: DrosophilaMushroomBody, feature_vector: np.ndarray) -> float:
    device = next(model.parameters()).device
    tensor = torch.tensor(feature_vector.reshape(1, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        return float(torch.sigmoid(model(tensor))[0].cpu())


def lobe_probabilities(
    model: DrosophilaMushroomBody, feature_vector: np.ndarray
) -> tuple[float, float]:
    """Return transient fast-lobe and persistent slow-lobe probabilities."""
    device = next(model.parameters()).device
    tensor = torch.tensor(feature_vector.reshape(1, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        fast_logits, slow_logits = model.forward_lobes(tensor)
        return float(torch.sigmoid(fast_logits)[0].cpu()), float(torch.sigmoid(slow_logits)[0].cpu())


def nearest_historical_twins(assets: dict, query_features: np.ndarray, top_n: int = 3) -> pd.DataFrame:
    model = assets["fly"]
    device = next(model.parameters()).device
    tensor = torch.tensor(query_features.reshape(1, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        query_hash = model.kenyon_mask(tensor)[0].to(torch.bool).cpu().numpy()
    hashes = assets["train_hashes"]
    intersection = np.logical_and(hashes, query_hash).sum(axis=1)
    union = np.logical_or(hashes, query_hash).sum(axis=1)
    similarities = intersection / np.maximum(union, 1)
    history = assets["fit"].reset_index(drop=True)
    order = np.argsort(-similarities, kind="stable")
    results, seen_cves = [], set()
    for index in order:
        row = history.iloc[int(index)]
        cve_id = str(row["cve_id"])
        if cve_id in seen_cves:
            continue
        seen_cves.add(cve_id)
        category = row.get("cwe_category", "Unknown")
        if pd.isna(category) or not str(category).strip():
            category = "Unknown"
        results.append({
            "CVE ID": cve_id,
            "CWE category": category,
            "Similarity": f"{similarities[index]:.1%}",
            "Repeat breach": "Yes" if int(row["re_exploited_30d"]) == 1 else "No",
        })
        if len(results) >= top_n:
            break
    return pd.DataFrame(results)


def neuro_threat_briefing(
    event: pd.Series,
    model: DrosophilaMushroomBody,
    feature_vector: np.ndarray,
    input_labels: list[str],
    twins: pd.DataFrame,
    fast_probability: float,
    slow_probability: float,
    threshold: float,
    training_history: pd.DataFrame,
) -> str:
    """Create a deterministic CISO briefing from live model and twin evidence."""
    active = active_kc_indices(model, feature_vector).detach().cpu().numpy()
    projection = model.projection.detach().cpu().numpy()
    # Positive input drive routed into the currently firing KC ensemble.
    routed = projection[:, active].sum(axis=1)
    contribution = np.maximum(np.asarray(feature_vector, dtype=float), 0.0) * routed
    top_indices = np.argsort(-contribution, kind="stable")
    top_features = [
        (input_labels[index], float(contribution[index]))
        for index in top_indices if contribution[index] > 0
    ][:4]
    total = sum(value for _, value in top_features)
    attributed = ", ".join(
        f"`{name}` ({value / total:.0%} of displayed drive)" if total else f"`{name}`"
        for name, value in top_features
    ) or "no single input dominated the active Kenyon Cell ensemble"

    twin = twins.iloc[0].to_dict() if not twins.empty else None
    if twin:
        similarity = float(str(twin["Similarity"]).rstrip("%")) / 100.0
        repeat_marker = str(twin["Repeat breach"]).strip().lower() == "yes"
        if repeat_marker and similarity >= 0.35:
            playbook = (
                f"FlyHash is **{similarity:.0%}** similar to {twin['CVE ID']} "
                f"({twin['CWE category']}); that historical twin led to a repeat breach. "
                f"The active KC pattern is driven most by {attributed}."
            )
        elif similarity >= 0.35:
            playbook = (
                f"FlyHash is **{similarity:.0%}** similar to {twin['CVE ID']} "
                f"({twin['CWE category']}), an analogous historical attack. Its recorded "
                f"repeat-breach label is No; the current lobe scores provide additional evidence. "
                f"Active KC drive: {attributed}."
            )
        else:
            playbook = (
                f"The closest training twin is {twin['CVE ID']} at **{similarity:.0%}** "
                f"similarity (weak match); this flag is supported primarily by live lobe risk. "
                f"Active KC drive: {attributed}."
            )
    else:
        similarity = 0.0
        playbook = f"No historical twin was available. The current active KC drive is {attributed}."

    positive = training_history.loc[training_history["re_exploited_30d"].astype(int) == 1]
    tamper_signals: list[str] = []
    days = pd.to_numeric(event.get("days_since_last_seen"), errors="coerce")
    count = pd.to_numeric(event.get("attack_frequency"), errors="coerce")
    epss = pd.to_numeric(event.get("epss"), errors="coerce")
    active_names = {name for name, _ in top_features}
    if (pd.notna(days) and "days_since_last_seen" in active_names and "days_since_last_seen" in positive
            and len(positive) and days >= positive["days_since_last_seen"].quantile(0.90)
            and pd.notna(count) and count > 1):
        tamper_signals.append(
            f"Recency/count mismatch: `days_since_last_seen` is in the repeat cohort's upper decile "
            f"while the observed count remains {int(count)}; this can indicate recency masking."
        )
    if (pd.notna(epss) and "epss" in active_names and "epss" in positive and len(positive)
            and epss <= positive["epss"].quantile(0.10) and similarity >= 0.35):
        tamper_signals.append(
            f"EPSS is low ({epss:.3f}) relative to the repeat cohort's lower decile despite a "
            f"{similarity:.0%} behavioral twin match; validate the score and source timestamp."
        )
    if (pd.notna(count) and "attack_frequency" in active_names and "attack_frequency" in positive
            and len(positive) and count <= positive["attack_frequency"].quantile(0.10)
            and similarity >= 0.50):
        tamper_signals.append(
            f"Observed `attack_frequency` ({int(count)}) is unusually low for a strong twin; "
            "confirm the event aggregation window and CVE-to-event linkage."
        )
    if not tamper_signals:
        tamper_signals.append(
            "No deterministic recency, count, or EPSS mismatch crossed the configured cohort "
            "rules. Treat this as a review cue, not proof of telemetry tampering."
        )

    dual = fast_probability >= threshold and slow_probability >= threshold
    priority = "P1 · Contain now" if dual else "P2 · Validate and monitor"
    mitigation = [
        f"**{priority}:** isolate or apply a virtual patch to the affected service; prioritize "
        f"the `{event.get('cwe_category', 'Unknown')}` exploit path and block known indicators at the edge.",
        "Hunt the matching FlyHash twin and related hosts for the same exploit behavior; preserve "
        "endpoint, identity, and application logs before remediation.",
        "Validate recurrence count, event timestamps, and EPSS provenance; keep the rule in "
        "heightened monitoring until the exposure is patched and the exploit path is retested.",
    ]
    return "\n".join([
        f"**CISO Security Briefing · {event.get('cve_id', 'Unknown CVE')}**",
        f"**Assessment:** Fast 7-day risk **{fast_probability:.1%}** · slow 30-day risk "
        f"**{slow_probability:.1%}** · calibrated flag threshold **{threshold:.1%}** "
        f"({'both lobes agree' if dual else 'one lobe is above threshold'}).",
        "**Why it matches a repeat-breach playbook:** " + playbook,
        "**Potential adversarial telemetry indicators:**\n" + "\n".join(f"- {item}" for item in tamper_signals),
        "**Prioritized mitigation:**\n" + "\n".join(f"{index}. {item}" for index, item in enumerate(mitigation, 1)),
        "_Rule-based triage from simulated event data; verify against primary telemetry before incident declaration._",
    ])


def get_session_fly(base_model: DrosophilaMushroomBody) -> DrosophilaMushroomBody:
    if ("adaptive_fly" not in st.session_state
            or st.session_state.get("model_structure_version") != 3):
        session_model = copy.deepcopy(base_model)
        st.session_state.adaptive_fly = session_model
        st.session_state.initial_slow_weight = session_model.slow_mbon.weight.detach().clone()
        st.session_state.initial_slow_bias = session_model.slow_mbon.bias.detach().clone()
        st.session_state.initial_fast_weight = session_model.fast_mbon.weight.detach().clone()
        st.session_state.initial_fast_bias = session_model.fast_mbon.bias.detach().clone()
        st.session_state.feedback_log = {}
        st.session_state.model_structure_version = 3
    elif "feedback_log" not in st.session_state:
        st.session_state.feedback_log = {}
    if st.session_state.get("apl_version") != 2 or "apl_firewall" not in st.session_state:
        st.session_state.apl_firewall = APLPoisonFirewall(st.session_state.adaptive_fly.hidden_dim)
        st.session_state.apl_version = 2
    return st.session_state.adaptive_fly


def cyber_war_figure(history: list[dict], threshold: float) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    rounds = [row["round"] for row in history]
    fig.add_trace(go.Scatter(
        x=rounds, y=[row["fused_risk"] for row in history], mode="lines+markers",
        line=dict(color="#C2410C", width=2.4), marker=dict(size=5, color="#C2410C"),
        name="Red attack pressure · fused risk",
        hovertemplate="Round %{x}<br>pre-feedback risk %{y:.1%}<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=rounds, y=[row["risk_after_blue_feedback"] for row in history], mode="lines+markers",
        line=dict(color="#FB923C", width=2.4), marker=dict(size=5, color="#FB923C"),
        name="Blue recovery · post-feedback risk",
        hovertemplate="Round %{x}<br>post-feedback risk %{y:.1%}<extra></extra>",
    ), secondary_y=False)
    breach_rows = [row for row in history if row["breach"]]
    if breach_rows:
        fig.add_trace(go.Scatter(
            x=[row["round"] for row in breach_rows], y=[row["fused_risk"] for row in breach_rows],
            mode="markers", marker=dict(color="#9A3412", size=10, symbol="x"),
            name="Red breach", hovertext=[row["cve_id"] for row in breach_rows],
            hovertemplate="Round %{x}<br>Breakthrough · %{hovertext}<extra></extra>",
        ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=rounds, y=[row["blocked_total"] for row in history], mode="lines",
        line=dict(color="#EA580C", width=1.8, dash="dot"), name="Attacks blocked · cumulative",
    ), secondary_y=True)
    fig.add_trace(go.Scatter(
        x=rounds, y=[row["breaches_total"] for row in history], mode="lines",
        line=dict(color="#9A3412", width=1.8, dash="dash"), name="Breaches · cumulative",
    ), secondary_y=True)
    fig.add_trace(go.Scatter(
        x=rounds, y=[row["poison_quarantines_total"] for row in history], mode="lines",
        line=dict(color="#FB923C", width=1.8, dash="dashdot"), name="Poison attempts quarantined",
    ), secondary_y=True)
    fig.add_hline(y=threshold, line_dash="dash", line_color="#7C2D12",
                  annotation_text=f"Calibrated threshold {threshold:.3f}", secondary_y=False)
    fig.update_layout(title="Red pressure vs. Blue adaptation · 50-round campaign",
                      hovermode="x unified", legend=dict(orientation="h", y=-0.25),
                      margin=dict(l=10, r=10, t=45, b=40))
    fig.update_xaxes(title_text="Campaign round")
    fig.update_yaxes(title_text="Fused probability", range=[0, 1.05], secondary_y=False)
    fig.update_yaxes(title_text="Cumulative outcomes", rangemode="tozero", secondary_y=True)
    return light_layout(fig, 440)


def main() -> None:
    st.set_page_config(page_title="Mushroom Body · Cyber Defense", page_icon="🪰", layout="wide")
    set_theme()
    st.markdown('<div class="hero-kicker">Synthetic threat intelligence · model observability</div>', unsafe_allow_html=True)
    st.title("Mushroom Body Defense Lab")
    st.markdown('<div class="subtle">A live replay, adversarial sandbox, and research bench for the sparse Fruit Fly classifier.</div>', unsafe_allow_html=True)

    try:
        assets = load_assets()
    except Exception as exc:
        st.error(f"Dashboard data could not be loaded: {exc}")
        st.info("Run `python train_mushroom_body.py` and `python red_team_eval.py` in this project folder, then restart Streamlit.")
        return

    fit, validation, test = assets["fit"], assets["validation"], assets["test"].sort_values("event_date").reset_index(drop=True)
    base_fly, forest = assets["fly"], assets["forest"]
    fly = get_session_fly(base_fly)
    feature_names, thresholds = assets["feature_names"], assets["thresholds"]
    connectome_inputs = model_input_labels(fit)
    # The test frame above is sorted; recompute using the same fit-only preprocessing.
    _, x_test, _ = prepare_features(fit, test)
    y_test = test["re_exploited_30d"].to_numpy(dtype=int)
    device = next(fly.parameters()).device
    with torch.no_grad():
        clean_fly_prob = torch.sigmoid(base_fly(torch.tensor(x_test, dtype=torch.float32, device=device))).cpu().numpy()
    clean_rf_prob = forest.predict_proba(test[feature_names])[:, 1]
    fly_prediction = clean_fly_prob >= thresholds["Sparse Fruit Fly"]
    rf_prediction = clean_rf_prob >= thresholds["Random Forest"]
    clean_metrics = {
        "Sparse Fruit Fly": {
            "f1": float(f1_score(y_test, fly_prediction, zero_division=0)),
            "precision": float(precision_score(y_test, fly_prediction, zero_division=0)),
            "recall": float(recall_score(y_test, fly_prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, clean_fly_prob)),
        },
        "Random Forest": {
            "f1": float(f1_score(y_test, rf_prediction, zero_division=0)),
            "precision": float(precision_score(y_test, rf_prediction, zero_division=0)),
            "recall": float(recall_score(y_test, rf_prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, clean_rf_prob)),
        },
    }
    episodes = test.loc[(test["re_exploited_30d"] == 1) & (test["attack_frequency"] > 1)].copy()

    stream_tab, sandbox_tab, bench_tab, edge_tab, arena_tab = st.tabs([
        "01 · Live attack stream", "02 · Red-team sandbox", "03 · Research benchmarks",
        "04 · System & Edge Profiler", "05 · Red vs. Blue Cyber War Arena",
    ])

    with stream_tab:
        control_col, state_col = st.columns([1.5, 2.5])
        with control_col:
            speed = st.slider("Replay speed · events/second", min_value=0.2, max_value=4.0,
                              value=1.0, step=0.2, key="stream_speed")
            learning_rate = st.slider("Dopamine learning rate", min_value=0.005, max_value=0.10,
                                      value=0.03, step=0.005, key="hebbian_lr")
            c1, c2 = st.columns(2)
            if c1.button("Simulate Live Feed", type="primary", use_container_width=True):
                if st.session_state.get("stream_cursor", 0) >= len(test):
                    st.session_state.stream_cursor = 0
                st.session_state.stream_active = True
            if c2.button("Pause", use_container_width=True):
                st.session_state.stream_active = False
        with state_col:
            st.markdown(f"**Chronological holdout** · {len(test):,} events · {int(y_test.sum()):,} positive labels")
            st.caption(f"Window {test.event_date.min().date()} — {test.event_date.max().date()} · source: simulated CSV replay")

        interval = 1.0 / float(speed)

        @st.fragment(run_every=interval)
        def live_stream():
            if not st.session_state.get("stream_active", False):
                st.info("Start the replay to advance through chronological test events.")
                return
            position = int(st.session_state.get("stream_cursor", 0))
            if position >= len(test):
                st.session_state.stream_active = False
                st.success("Replay complete. Start again to replay the holdout.")
                return
            event = test.iloc[position]
            event_features = x_test[position]
            event_key = f"{event.cve_id}:{event.event_date.date()}:{position}"
            if st.session_state.get("stream_event_key") != event_key:
                previous_date = st.session_state.get("fast_lobe_last_date")
                if previous_date is not None:
                    elapsed_days = max((event.event_date - previous_date).days, 0)
                    fly.decay_fast_lobe_(elapsed_days, time_constant_days=7.0)
                st.session_state.fast_lobe_last_date = event.event_date
                st.session_state.stream_event_key = event_key
                st.session_state.stream_event_started_at = time.monotonic()
            fast_p, slow_p = lobe_probabilities(fly, event_features)
            rf_p = float(clean_rf_prob[position])
            fused_probability = max(fast_p, slow_p)
            twins = nearest_historical_twins(assets, event_features, top_n=3)
            nearest_twin = twins.iloc[0].to_dict() if not twins.empty else None
            left, right = st.columns([1.1, 1.4])
            with left:
                st.markdown(f"### {event.cve_id}")
                st.caption(f"Event {position + 1:,} / {len(test):,} · {event.event_date.date()}")
                st.write(f"CWE: **{event.cwe_category or 'Unknown'}** · EPSS: **{float(event.epss):.4f}**" if pd.notna(event.epss) else f"CWE: **{event.cwe_category or 'Unknown'}** · EPSS: **Unavailable**")
                m1, m2, m3 = st.columns(3)
                m1.metric("Fast lobe · 7-day", f"{fast_p:.1%}", delta="FLAG" if fast_p >= thresholds["Sparse Fruit Fly"] else "below threshold", delta_color="inverse")
                m2.metric("Slow lobe · 30-day", f"{slow_p:.1%}", delta="FLAG" if slow_p >= thresholds["Sparse Fruit Fly"] else "below threshold", delta_color="inverse")
                m3.metric("Random Forest", f"{rf_p:.1%}", delta="FLAG" if rf_p >= thresholds["Random Forest"] else "below threshold", delta_color="inverse")
                st.caption("Fast memory is an event-time residual with a 7-day exponential decay; slow memory consolidates the 30-day repeat-breach signal.")
                if fused_probability > thresholds["Sparse Fruit Fly"]:
                    dual_agreement = fast_p > thresholds["Sparse Fruit Fly"] and slow_p > thresholds["Sparse Fruit Fly"]
                    priority = "P1_CRITICAL" if dual_agreement else "P2_HIGH"
                    with st.expander(f"Zero-Trust Containment Payload · {priority} · fused risk {fused_probability:.1%}", expanded=False):
                        st.markdown("**Sigma detection rule** · normalized application telemetry")
                        st.code(generate_sigma_rule(event.to_dict(), nearest_twin), language="yaml")
                        st.markdown("**SOAR virtual-patch / quarantine webhook**")
                        st.code(generate_soar_payload(
                            event.to_dict(), nearest_twin, fast_p, slow_p,
                            thresholds["Sparse Fruit Fly"],
                        ), language="json")
                    with st.container(border=True):
                        st.markdown(neuro_threat_briefing(
                            event=event,
                            model=fly,
                            feature_vector=event_features,
                            input_labels=connectome_inputs,
                            twins=twins,
                            fast_probability=fast_p,
                            slow_probability=slow_p,
                            threshold=float(thresholds["Sparse Fruit Fly"]),
                            training_history=fit,
                        ))
                st.caption(f"Observed count: {int(event.attack_frequency)} · days since prior: {int(event.days_since_last_seen)} · label: {int(event.re_exploited_30d)}")
                active_ids = active_kc_indices(fly, event_features)
                event_feedback = st.session_state.feedback_log.get(event_key)
                st.markdown("**Dopamine feedback · local MBON synapses**")
                st.caption("APL rule: quarantine bursty ≥85% Jaccard updates within 60s, or correlated centroid drift across 8 updates in the 60-minute adaptive window.")
                action_cols = st.columns(4)
                already_feedback = event_feedback is not None
                positive_feedback = action_cols[0].button(
                    "Confirm Repeat Attack (+Dopamine)", key=f"repeat_{position}",
                    disabled=already_feedback, use_container_width=True,
                )
                negative_feedback = action_cols[1].button(
                    "Mark False Alarm (-Dopamine)", key=f"false_alarm_{position}",
                    disabled=already_feedback, use_container_width=True,
                )
                simulate_poison = action_cols[2].button(
                    "Simulate Feedback Poisoning Attack", key=f"simulate_poison_{position}",
                    use_container_width=True,
                )
                reset_feedback = action_cols[3].button(
                    "Reset Synapses", key=f"reset_synapses_{position}",
                    use_container_width=True,
                )
                handled_feedback = False
                firewall = st.session_state.apl_firewall
                if firewall.quarantined:
                    st.error(f"APL Poison Quarantine Alert · {firewall.alert}")
                st.caption(
                    f"APL monitor · {'QUARANTINED' if firewall.quarantined else 'monitoring'} · "
                    f"{len(firewall.recent_false_updates)} similar-window signals / 60s · "
                    f"centroid {len(firewall.centroid_history)} / 60m · drift {firewall.centroid_drift:.0%} · "
                    f"{firewall.blocked_updates} blocked updates"
                )
                if positive_feedback or negative_feedback:
                    reward = 1 if positive_feedback else -1
                    before_fast, before_slow = lobe_probabilities(fly, event_features)
                    if firewall.quarantined:
                        allowed, similar_count, similarity = False, len(firewall.recent_false_updates), 1.0
                    elif reward < 0:
                        allowed, similar_count, similarity = firewall.submit_false_alarm(active_ids)
                    else:
                        allowed, similar_count, similarity = True, 0, 0.0
                    if allowed:
                        fly.hebbian_feedback_(
                            active_ids, reward=reward, learning_rate=learning_rate,
                            slow_learning_rate=learning_rate * 0.1,
                        )
                        action = "Confirmed repeat attack" if reward > 0 else "Marked false alarm"
                    else:
                        action = "APL quarantined feedback update"
                    after_fast, after_slow = lobe_probabilities(fly, event_features)
                    st.session_state.feedback_log[event_key] = {
                        "action": action, "before_fast": before_fast, "after_fast": after_fast,
                        "before_slow": before_slow, "after_slow": after_slow,
                        "active_cells": int(active_ids.numel()), "reward": reward,
                        "applied": allowed,
                    }
                    if not allowed and firewall.quarantined:
                        st.error(f"APL Poison Quarantine Alert · {firewall.alert}")
                    elif reward < 0:
                        st.caption(f"APL monitor: {similar_count} prior burst matches in 60s; combined Jaccard/centroid similarity {similarity:.0%}.")
                    event_feedback = st.session_state.feedback_log[event_key]
                    handled_feedback = True
                if simulate_poison:
                    before_fast, before_slow = lobe_probabilities(fly, event_features)
                    applied_count = 0
                    for _ in range(4):
                        allowed, _, _ = firewall.submit_false_alarm(active_ids)
                        if not allowed:
                            break
                        fly.hebbian_feedback_(
                            active_ids, reward=-1, learning_rate=learning_rate,
                            slow_learning_rate=learning_rate * 0.1,
                        )
                        applied_count += 1
                    after_fast, after_slow = lobe_probabilities(fly, event_features)
                    st.session_state.feedback_log[event_key] = {
                        "action": "Simulated feedback poisoning attack",
                        "before_fast": before_fast, "after_fast": after_fast,
                        "before_slow": before_slow, "after_slow": after_slow,
                        "active_cells": int(active_ids.numel()), "reward": -1,
                        "applied": applied_count > 0,
                    }
                    event_feedback = st.session_state.feedback_log[event_key]
                    if firewall.quarantined:
                        st.error(f"APL Poison Quarantine Alert · blocked after {applied_count} simulated updates. {firewall.alert}")
                    handled_feedback = True
                if reset_feedback:
                    with torch.no_grad():
                        fly.slow_mbon.weight.copy_(st.session_state.initial_slow_weight.to(fly.slow_mbon.weight.device))
                        fly.slow_mbon.bias.copy_(st.session_state.initial_slow_bias.to(fly.slow_mbon.bias.device))
                        fly.fast_mbon.weight.copy_(st.session_state.initial_fast_weight.to(fly.fast_mbon.weight.device))
                        fly.fast_mbon.bias.copy_(st.session_state.initial_fast_bias.to(fly.fast_mbon.bias.device))
                    st.session_state.feedback_log.clear()
                    firewall.reset()
                    event_feedback = None
                    st.success("Fast and slow MBON synapses restored; APL quarantine cleared.")
                    handled_feedback = True
                if event_feedback is not None:
                    fb1, fb2, fb3, note_col = st.columns([1, 1, 1, 1.5])
                    fb1.metric("Fast · before", f"{event_feedback['before_fast']:.1%}")
                    fb2.metric("Fast · after", f"{event_feedback['after_fast']:.1%}", delta=f"{event_feedback['after_fast'] - event_feedback['before_fast']:+.1%}")
                    fb3.metric("Slow · after", f"{event_feedback['after_slow']:.1%}", delta=f"{event_feedback['after_slow'] - event_feedback['before_slow']:+.1%}")
                    note_col.caption(f"{event_feedback['action']} · {event_feedback['active_cells']} active KCs · reward {event_feedback['reward']:+d} · {'applied' if event_feedback['applied'] else 'blocked'}")
                if already_feedback:
                    st.caption("Feedback has already been applied to this event. Reset Synapses clears the session adaptation history.")
            with right:
                st.plotly_chart(activation_figure(fly, event_features), use_container_width=True, key=f"stream_grid_{position}")
                with st.container(border=True):
                    st.markdown("**Nearest Historical Attack Twins**")
                    st.dataframe(twins, hide_index=True, use_container_width=True, height=160)
                display_fast, display_slow = lobe_probabilities(fly, event_features)
                st.markdown("**Drosophila Connectome · live neuron path**")
                st.plotly_chart(
                    connectome_figure(
                        fly, event_features, connectome_inputs,
                        display_fast, display_slow, thresholds["Sparse Fruit Fly"],
                        firewall.quarantined, str(event.cve_id),
                    ),
                    use_container_width=True,
                    key=f"connectome_{position}",
                )
            st.progress((position + 1) / len(test), text="Chronological test stream")
            # Hold each alert briefly so an operator can inspect it and submit feedback.
            hold_seconds = max(3.0, interval)
            if handled_feedback:
                st.session_state.stream_event_started_at = time.monotonic()
            event_age = time.monotonic() - st.session_state.stream_event_started_at
            if not handled_feedback and event_age >= hold_seconds:
                st.session_state.stream_cursor = position + 1
                st.session_state.stream_event_key = None
            if position + 1 >= len(test):
                st.session_state.stream_active = False

        live_stream()

    with sandbox_tab:
        if episodes.empty:
            st.warning("No recurring positive test events are available for the sandbox.")
        else:
            def event_label(position: int) -> str:
                row = episodes.iloc[position]
                return f"{row.event_date.date()} · {row.cve_id} · count {int(row.attack_frequency)} · EPSS {float(row.epss):.3f}"

            selected_position = st.selectbox("Recurring positive event", range(len(episodes)), format_func=event_label)
            selected = episodes.iloc[[selected_position]].copy()
            original_days = int(selected.iloc[0].days_since_last_seen)
            original_epss = float(selected.iloc[0].epss) if pd.notna(selected.iloc[0].epss) else 0.0
            left, controls = st.columns([1.25, 1])
            with controls:
                days_value = st.slider("days_since_last_seen", min_value=-1,
                                       max_value=max(30, original_days),
                                       value=max(-1, min(original_days, max(30, original_days))), step=1)
                epss_noise = st.slider("EPSS perturbation", min_value=-0.50, max_value=0.50,
                                       value=0.0, step=0.01, format="%+.2f")
                epsilon = st.slider("Epsilon PGD attack strength", min_value=0.0, max_value=0.5,
                                     value=0.0, step=0.01)
                st.caption(f"attack_frequency stays fixed at {int(selected.iloc[0].attack_frequency)}. CWE and simulation flags are immutable.")

            modified = selected.copy()
            modified["days_since_last_seen"] = float(days_value)
            modified["epss"] = float(np.clip(original_epss + epss_noise, 0.0, 1.0))
            _, x_modified, _ = prepare_features(fit, modified)
            numeric_columns = [c for c in fit.columns if c not in {"cve_id", "event_date", "re_exploited_30d"}
                               and pd.api.types.is_numeric_dtype(fit[c])]
            mutable_columns = [c for c in ("days_since_last_seen", "epss", "epss_percentile") if c in numeric_columns]
            mutable_indices = [numeric_columns.index(c) for c in mutable_columns]
            if epsilon > 0:
                lower, upper = assets["x_fit"].min(axis=0), assets["x_fit"].max(axis=0)
                x_modified = pgd_evasion(fly, x_modified, mutable_indices, lower, upper, float(epsilon))
                inverse_numeric_features(fit, x_modified, modified, np.array([0]), numeric_columns, mutable_columns)

            fast_sandbox_p, slow_sandbox_p = lobe_probabilities(fly, x_modified[0])
            rf_p = float(forest.predict_proba(modified[feature_names])[:, 1][0])
            fast_hit = fast_sandbox_p >= thresholds["Sparse Fruit Fly"]
            slow_hit = slow_sandbox_p >= thresholds["Sparse Fruit Fly"]
            rf_hit = rf_p >= thresholds["Random Forest"]
            with left:
                st.markdown(f"### {selected.iloc[0].cve_id} · attack perturbation")
                k1, k2, k3 = st.columns(3)
                k1.metric("Fast · 7-day", f"{fast_sandbox_p:.1%}", "CAUGHT" if fast_hit else "FOOLED", delta_color="normal" if fast_hit else "inverse")
                k2.metric("Slow · 30-day", f"{slow_sandbox_p:.1%}", "CAUGHT" if slow_hit else "FOOLED", delta_color="normal" if slow_hit else "inverse")
                k3.metric("Random Forest", f"{rf_p:.1%}", "CAUGHT" if rf_hit else "FOOLED", delta_color="normal" if rf_hit else "inverse")
                st.write(f"Calibrated cutoffs: Fruit Fly **{thresholds['Sparse Fruit Fly']:.3f}** · Forest **{thresholds['Random Forest']:.3f}**")
                st.write(f"Perturbed days since seen: **{modified.iloc[0].days_since_last_seen:g}** · EPSS: **{modified.iloc[0].epss:.3f}** · epsilon: **{epsilon:.2f}**")
                st.plotly_chart(activation_figure(fly, x_modified[0]), use_container_width=True, key="sandbox_spark_grid")
            st.caption("The sandbox is an offline perturbation of a synthetic test event; it does not send traffic or contact external systems.")

    with bench_tab:
        st.subheader("Clean test performance · calibrated thresholds")
        cards = st.columns(4)
        cards[0].metric("Fruit Fly · F1", f"{clean_metrics['Sparse Fruit Fly']['f1']:.3f}")
        cards[1].metric("Fruit Fly · ROC-AUC", f"{clean_metrics['Sparse Fruit Fly']['roc_auc']:.3f}")
        cards[2].metric("Random Forest · F1", f"{clean_metrics['Random Forest']['f1']:.3f}")
        cards[3].metric("Random Forest · ROC-AUC", f"{clean_metrics['Random Forest']['roc_auc']:.3f}")
        benchmark_frame = pd.DataFrame(clean_metrics).T.reset_index(names="Model")
        benchmark_frame["Threshold"] = [thresholds["Sparse Fruit Fly"], thresholds["Random Forest"]]
        st.dataframe(benchmark_frame, hide_index=True, use_container_width=True)

        try:
            red_team = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            poisoning = red_team["poisoning"]
            st.subheader("Adversarial resilience")
            poison_cols = st.columns(4)
            for col, name in zip(poison_cols, ("Sparse Fruit Fly", "Random Forest")):
                item = poisoning[name]
                col.metric(f"{name} · clean AUC", f"{item['clean_roc_auc']:.3f}")
                col.metric(f"{name} · poisoned AUC", f"{item['poisoned_roc_auc']:.3f}",
                           delta=f"{item['poisoned_roc_auc'] - item['clean_roc_auc']:+.3f}", delta_color="inverse")
            pgd = red_team["pgd"]
            curve = go.Figure()
            curve.add_trace(go.Scatter(x=pgd["epsilons"], y=pgd["Sparse Fruit Fly"], mode="lines+markers", name="Fruit Fly · white-box"))
            curve.add_trace(go.Scatter(x=pgd["epsilons"], y=pgd["Random Forest transfer"], mode="lines+markers", name="Forest · transfer"))
            curve.update_layout(title="PGD evasion recall", xaxis_title="Epsilon", yaxis_title="Recall", yaxis=dict(range=[0, 1.05]))
            st.plotly_chart(light_layout(curve), use_container_width=True)
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            st.info("Run `python red_team_eval.py` to generate poisoning and PGD benchmark results.")

        img_cols = st.columns(2)
        with img_cols[0]:
            st.markdown("**Feature-budget evasion benchmark**")
            if OLD_CURVE_PATH.exists():
                st.image(str(OLD_CURVE_PATH), use_container_width=True)
            else:
                st.caption("evasion_curve.png has not been generated yet.")
        with img_cols[1]:
            st.markdown("**White-box PGD benchmark**")
            if WHITEBOX_CURVE_PATH.exists():
                st.image(str(WHITEBOX_CURVE_PATH), use_container_width=True)
            else:
                st.caption("Run `python red_team_eval.py` to generate whitebox_evasion_curve.png.")

    with edge_tab:
        st.subheader("System & Edge Profiler")
        st.caption("Single-thread CPU measurements use the actual dual-lobe PyTorch forward path; memory also reports an exact compact sparse deployment layout.")
        footprint = model_footprint(base_fly)
        mem1, mem2, mem3, mem4 = st.columns(4)
        mem1.metric("Compact active footprint", f"{footprint['compact_active_total_kb']:.2f} KB")
        mem2.metric("PyTorch resident tensors", f"{footprint['resident_pytorch_tensor_kb']:.2f} KB")
        mem3.metric("Projection sparsity", f"{footprint['projection_density']:.1%}",
                    delta=f"{footprint['projection_nonzeros']:,} nonzeros")
        mem4.metric("Top-5% WTA cells", f"{footprint['wta_k']} / {footprint['hidden_dim']}")

        with st.expander("Memory accounting · compact single-event edge layout", expanded=False):
            memory_table = pd.DataFrame([
                {"Component": "Binary sparse projection (CSC offsets + uint16 input indexes)",
                 "Bytes": footprint["compressed_projection_bytes"]},
                {"Component": "Fast + slow MBON weights and biases (float32)",
                 "Bytes": footprint["two_lobe_parameter_bytes"]},
                {"Component": "WTA active-cell indexes", "Bytes": footprint["wta_index_bytes"]},
                {"Component": "Single-event scratch buffers", "Bytes": footprint["single_event_scratch_bytes"]},
                {"Component": "Compact total", "Bytes": footprint["compact_active_total_bytes"]},
            ])
            st.dataframe(memory_table, hide_index=True, use_container_width=True)
            st.caption("Compact total includes parameters plus one-event scratch (input, hidden activities, active indexes/values, and two logits). Current Python checkpoint buffers the projection as float32, shown separately above.")

        flops_table = pd.DataFrame([
            {"Model": "DrosophilaMushroomBody · sparse design estimate",
             "FLOPs / event": footprint["sparse_projection_flops_estimate"],
             "WTA comparisons (estimate)": footprint["wta_comparison_estimate"],
             "Active bytes / event": footprint["compact_active_total_bytes"]},
            {"Model": "Dense MLP · same 20× hidden width, 2 outputs",
             "FLOPs / event": footprint["dense_mlp_flops_estimate"],
             "WTA comparisons (estimate)": 0,
             "Active bytes / event": footprint["dense_mlp_active_bytes"]},
        ])
        st.markdown("**Compute estimate · sparse projection + indexed WTA vs. dense MLP**")
        st.dataframe(flops_table, hide_index=True, use_container_width=True)

        if st.button("Run CPU latency benchmark", type="primary", key="run_edge_benchmark"):
            with st.spinner("Warming up CPU kernels and measuring single-event and batch inference…"):
                st.session_state.edge_profile = benchmark_cpu(base_fly, footprint["input_dim"])
        profile = st.session_state.get("edge_profile")
        if profile:
            latency_table = pd.DataFrame([
                {"Model": "DrosophilaMushroomBody",
                 "Single event (µs)": profile["DrosophilaMushroomBody_single_us"],
                 "Batch total · 64 (µs)": profile["DrosophilaMushroomBody_batch_total_us"],
                 "Batch per event (µs)": profile["DrosophilaMushroomBody_batch_per_event_us"]},
                {"Model": "Dense MLP",
                 "Single event (µs)": profile["DenseMLP_single_us"],
                 "Batch total · 64 (µs)": profile["DenseMLP_batch_total_us"],
                 "Batch per event (µs)": profile["DenseMLP_batch_per_event_us"]},
            ])
            st.markdown(f"**Measured inference latency · {profile['device']} · median of repeated runs**")
            st.dataframe(latency_table, hide_index=True, use_container_width=True)
            if profile["DrosophilaMushroomBody_single_us"] < 1000:
                st.success(f"Sub-millisecond edge target met: single-event inference measured {profile['DrosophilaMushroomBody_single_us']:.1f} µs on this CPU.")
            else:
                st.warning("Single-event CPU inference exceeded 1 ms on this machine; consider a compact sparse kernel or target-specific optimization.")
            latency_chart = go.Figure()
            latency_chart.add_trace(go.Bar(
                name="Single event", x=["Fruit Fly", "Dense MLP"],
                y=[profile["DrosophilaMushroomBody_single_us"], profile["DenseMLP_single_us"]],
            ))
            latency_chart.add_trace(go.Bar(
                name="Batch 64 · per event", x=["Fruit Fly", "Dense MLP"],
                y=[profile["DrosophilaMushroomBody_batch_per_event_us"], profile["DenseMLP_batch_per_event_us"]],
            ))
            latency_chart.update_layout(title="CPU inference latency", yaxis_title="Microseconds (µs)", barmode="group")
            st.plotly_chart(light_layout(latency_chart, 360), use_container_width=True)
            st.caption(f"Dense-runtime FLOP estimate for the current Fruit Fly implementation: {footprint['dense_runtime_flops_estimate']:,} / event. The sparse FLOP row is the compact deployment estimate; measured latency reflects the current dense PyTorch projection buffer.")
        else:
            st.info("Run the profiler to measure this machine's CPU latency. Benchmarks are cached for this browser session.")

    with arena_tab:
        st.subheader("Red vs. Blue AI Cyber War Arena")
        st.caption(
            "A deterministic, offline 50-round campaign over the chronological test set. "
            "The attacker adapts among bounded PGD evasion, low-and-slow feedback poisoning, "
            "and zero-day CVE hopping. The campaign uses a private model copy and never sends traffic."
        )
        controls = st.columns([1.3, 1])
        with controls[0]:
            animation_delay = st.slider(
                "Round animation delay (seconds)", min_value=0.0, max_value=0.20,
                value=0.04, step=0.01, key="cyber_war_delay",
            )
        with controls[1]:
            st.write("")
            launch_campaign = st.button(
                "Launch 50-Round AI Cyber War", type="primary", key="launch_cyber_war"
            )

        if launch_campaign:
            mutable_features = [
                name for name in ("days_since_last_seen", "epss", "epss_percentile")
                if name in feature_names
            ]
            mutable_indices = [feature_names.index(name) for name in mutable_features]
            immutable_indices = [feature_names.index("attack_frequency")] if "attack_frequency" in feature_names else []
            benign_features = assets["x_fit"][fit["re_exploited_30d"].to_numpy(dtype=int) == 0]
            campaign = run_campaign(
                model=fly,
                attack_features=x_test,
                attack_labels=y_test,
                cve_ids=test["cve_id"].astype(str).tolist(),
                cwe_categories=test["cwe_category"].fillna("Unknown").astype(str).tolist(),
                benign_features=benign_features,
                threshold=float(thresholds["Sparse Fruit Fly"]),
                mutable_indices=mutable_indices,
                immutable_indices=immutable_indices,
                lower_bounds=assets["x_fit"].min(axis=0),
                upper_bounds=assets["x_fit"].max(axis=0),
                rounds=50,
            )
            scoreboard_slot = st.empty()
            progress_slot = st.empty()
            status_slot = st.empty()
            chart_slot = st.empty()
            final_state = None
            for state in campaign:
                final_state = state
                counts = state["scoreboard"]
                with scoreboard_slot.container():
                    metric_cols = st.columns(3)
                    metric_cols[0].metric("Attacks blocked", counts["attacks_blocked"])
                    metric_cols[1].metric("Breaches", counts["breaches"])
                    metric_cols[2].metric("Poison attempts quarantined", counts["poison_attempts_quarantined"])
                record = state["record"]
                progress_slot.progress(record["round"] / 50, text=f"Round {record['round']} / 50")
                status_slot.info(
                    f"**{TACTIC_LABELS[record['tactic']]}** · {record['cve_id']} · "
                    f"risk {record['fused_risk']:.1%} · "
                    f"{'BLOCKED' if record['blocked'] else 'BREACH'} · "
                    f"next tactic: {TACTIC_LABELS[state['tactic_next']]} · "
                    f"APL drift {record['apl_centroid_drift']:.1%}"
                )
                chart_slot.plotly_chart(
                    cyber_war_figure(state["history"], float(thresholds["Sparse Fruit Fly"])),
                    use_container_width=True, key=f"cyber_war_live_{record['round']}",
                )
                if animation_delay:
                    time.sleep(animation_delay)
            if final_state is not None:
                st.session_state.cyber_war_history = final_state["history"]
                st.session_state.cyber_war_scoreboard = final_state["scoreboard"]
                st.session_state.cyber_war_apl_alert = final_state["apl"].alert

        saved_history = st.session_state.get("cyber_war_history", [])
        if saved_history and not launch_campaign:
            counts = st.session_state.get("cyber_war_scoreboard", {})
            metric_cols = st.columns(3)
            metric_cols[0].metric("Attacks blocked", counts.get("attacks_blocked", 0))
            metric_cols[1].metric("Breaches", counts.get("breaches", 0))
            metric_cols[2].metric("Poison attempts quarantined", counts.get("poison_attempts_quarantined", 0))
            st.plotly_chart(
                cyber_war_figure(saved_history, float(thresholds["Sparse Fruit Fly"])),
                use_container_width=True, key="cyber_war_saved",
            )
            alert = st.session_state.get("cyber_war_apl_alert", "")
            if alert:
                st.warning(f"APL Poison Quarantine Alert · {alert}")
            with st.expander("Round-by-round campaign log"):
                log_frame = pd.DataFrame(saved_history)
                log_frame["tactic"] = log_frame["tactic"].map(TACTIC_LABELS)
                st.dataframe(log_frame, hide_index=True, use_container_width=True)

    st.divider()
    st.caption("Research note: the feed and labels are simulated from CISA KEV CVEs. Outputs are a reproducible model demonstration, not evidence of real attacks.")


if __name__ == "__main__":
    main()
