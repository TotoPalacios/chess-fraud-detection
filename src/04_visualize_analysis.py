import os
import json
import hashlib
import webbrowser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ==============================================================================
# CONFIGURATION
# ==============================================================================

RANKING_CSV = "data/processed/player_risk_ranking.csv"
MOVES_PARQUET = "data/processed/moves_dataset.parquet"
OUT_HTML = "reports/fraud_dashboard.html"

os.makedirs("reports", exist_ok=True)

PALETTE = {
    "control_0": "#6AA746",
    "suspect_0": "#F6B40E",
    "cheater_1": "#E2211C",
}

FILL_PALETTE = {
    "control_0": "rgba(106, 167, 70, 0.16)",
    "suspect_0": "rgba(246, 180, 14, 0.16)",
    "cheater_1": "rgba(226, 33, 28, 0.22)",
}

INTERACTION_COLOR = "#74ACDF"

LABELS = {
    "control_0": "Legit",
    "suspect_0": "Suspects (New +2000 / Spikes)",
    "cheater_1": "Confirmed Cheaters (ToS Closed)",
}


# ==============================================================================
# 1. DATA LOADING, ANONYMIZATION, TIME CURVES & COHORT METRICS
# ==============================================================================

def mask_username(username: str) -> str:
    """generate a deterministic anonymized identifier for PII protection."""
    digest = hashlib.sha256(str(username).strip().lower().encode("utf-8")).hexdigest()[:6].upper()
    return f"USR-{digest}"


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """load player risk rankings and move-level stockfish evaluations."""
    if not os.path.exists(RANKING_CSV) or not os.path.exists(MOVES_PARQUET):
        raise FileNotFoundError("missing processed datasets. run scripts 02 and 03 first.")

    df_players = pd.read_csv(RANKING_CSV)
    df_moves = pd.read_parquet(MOVES_PARQUET)

    # normalize cohort column name across datasets
    if "cohort" not in df_moves.columns and "group" in df_moves.columns:
        df_moves = df_moves.rename(columns={"group": "cohort"})

    # derive speed category from time_control if not explicitly stored
    if "speed" not in df_moves.columns:
        if "time_control" in df_moves.columns:
            base_secs = pd.to_numeric(
                df_moves["time_control"].astype(str).str.split("+").str[0],
                errors="coerce"
            )
            df_moves["speed"] = np.where(base_secs < 480, "blitz", "rapid")
        else:
            df_moves["speed"] = "rapid"

    return df_players, df_moves


def build_summary_kpis(df_players: pd.DataFrame, df_moves: pd.DataFrame) -> dict:
    """compute top-level sample volume and cohort detection KPIs."""
    if not df_moves.empty and "game_id" in df_moves.columns:
        total_games = int(df_moves["game_id"].nunique())
    elif "games_analyzed" in df_players.columns:
        total_games = int(df_players["games_analyzed"].fillna(0).sum())
    else:
        total_games = 0

    if not df_moves.empty:
        total_moves = int(len(df_moves))
    elif "moves_analyzed" in df_players.columns:
        total_moves = int(df_players["moves_analyzed"].fillna(0).sum())
    else:
        total_moves = 0

    total_profiles = int(len(df_players))
    unique_players = int(df_players["player"].nunique()) if "player" in df_players.columns else total_profiles

    # confirmed cheaters recall (cheater_1)
    cheaters = df_players[df_players["cohort"] == "cheater_1"]
    n_cheaters = int(len(cheaters))
    cheater_high = int((cheaters["risk_tier"] == "HIGH_RISK").sum())
    cheater_mod = int((cheaters["risk_tier"] == "MODERATE_SUSPICION").sum())
    cheater_flagged = cheater_high + cheater_mod
    cheater_recall_pct = (cheater_flagged / n_cheaters * 100.0) if n_cheaters > 0 else 0.0
    cheater_high_pct = (cheater_high / n_cheaters * 100.0) if n_cheaters > 0 else 0.0

    # active suspects flag rate (suspect_0)
    suspects = df_players[df_players["cohort"] == "suspect_0"]
    n_suspects = int(len(suspects))
    suspect_high = int((suspects["risk_tier"] == "HIGH_RISK").sum())
    suspect_mod = int((suspects["risk_tier"] == "MODERATE_SUSPICION").sum())
    suspect_high_pct = (suspect_high / n_suspects * 100.0) if n_suspects > 0 else 0.0

    # clean control false-positive rate (control_0)
    controls = df_players[df_players["cohort"] == "control_0"]
    n_controls = int(len(controls))
    control_high = int((controls["risk_tier"] == "HIGH_RISK").sum())
    control_mod = int((controls["risk_tier"] == "MODERATE_SUSPICION").sum())
    control_flagged = control_high + control_mod
    control_fpr_pct = (control_flagged / n_controls * 100.0) if n_controls > 0 else 0.0

    return {
        "total_games": f"{total_games:,}",
        "total_moves": f"{total_moves:,}",
        "total_profiles": total_profiles,
        "unique_players": unique_players,
        "cheater_recall_pct": f"{cheater_recall_pct:.1f}%",
        "cheater_sub": f"{cheater_flagged}/{n_cheaters} flagged ({cheater_high_pct:.1f}% High Risk)",
        "suspect_high_pct": f"{suspect_high_pct:.1f}%",
        "suspect_sub": f"{suspect_high}/{n_suspects} High Risk | {suspect_mod} Moderate",
        "control_fpr_pct": f"{control_fpr_pct:.1f}%",
        "control_sub": f"{control_flagged}/{n_controls} flagged ({control_high} High Risk | {control_mod} Moderate)",
    }


def _interpolated_median(times: pd.Series) -> float:
    """compute continuous interpolated median from 1-second integer clock bins."""
    if times.empty:
        return 0.0
    max_bin = max(int(times.max()) + 2, 36)
    counts, _ = np.histogram(times, bins=np.arange(0, max_bin, 1))
    probs = counts / counts.sum()
    cum = np.cumsum(probs)
    idx = int(np.searchsorted(cum, 0.5))
    cum_prev = float(cum[idx - 1]) if idx > 0 else 0.0
    p_bin = float(probs[idx]) if probs[idx] > 0 else 1.0
    # Center integer bin k on [k - 0.5, k + 0.5) (with bin 0 on [0, 0.5))
    left_edge = 0.0 if idx == 0 else (idx - 0.5)
    width = 0.5 if idx == 0 else 1.0
    return round(left_edge + ((0.5 - cum_prev) / p_bin) * width, 2)


def build_player_time_curves(df_moves: pd.DataFrame) -> dict:
    """precompute 0-35s move-time percentage curves and summary stats per (player, speed)."""
    bins = np.arange(0, 36, 1)
    centers = (bins[:-1] + 0.5).tolist()
    sub_moves = df_moves[df_moves["move_time"] <= 35]

    curves = {}
    for (player, speed), grp in sub_moves.groupby(["player", "speed"]):
        times = grp["move_time"].dropna()
        if times.empty:
            continue
        counts, _ = np.histogram(times, bins=bins)
        pct = np.round((counts / len(times)) * 100.0, 2).tolist()
        key = f"{str(player).lower()}|{str(speed).lower()}"
        curves[key] = {
            "x": centers,
            "y": pct,
            "median": _interpolated_median(times),
            "mean": round(float(times.mean()), 2),
            "instant_pct": round(float((times <= 1).mean() * 100.0), 1),
            "pause_pct": round(float(((times >= 4) & (times <= 8)).mean() * 100.0), 1),
            "n": int(len(times))
        }
    return curves


def build_speed_time_baselines(df_moves: pd.DataFrame) -> dict:
    """precompute separate move-time curves, interpolated medians, means, and tail rates per speed."""
    bins = np.arange(0, 36, 1)
    centers = (bins[:-1] + 0.5).tolist()
    sub_moves = df_moves[df_moves["move_time"] <= 35]
    result = {}

    for speed in ["rapid", "blitz"]:
        spd_df = sub_moves[sub_moves["speed"].str.lower() == speed]
        y_peak = 0.0
        cohorts_data = {}

        for cohort in ["control_0", "cheater_1"]:
            times = spd_df[spd_df["cohort"] == cohort]["move_time"].dropna()
            if times.empty:
                continue
            counts, edges = np.histogram(times, bins=bins)
            pct = np.round((counts / len(times)) * 100.0, 2).tolist()
            y_peak = max(y_peak, float(max(pct))) if pct else y_peak
            cohorts_data[cohort] = {
                "x": centers,
                "y": pct,
                "customdata": np.column_stack([edges[:-1], edges[1:]]).tolist(),
                "median": _interpolated_median(times),
                "mean": round(float(times.mean()), 2),
                "instant_pct": round(float((times <= 1).mean() * 100.0), 1),
                "pause_pct": round(float(((times >= 4) & (times <= 8)).mean() * 100.0), 1),
            }

        summary_lines = []
        ctrl = cohorts_data.get("control_0")
        cht = cohorts_data.get("cheater_1")
        if ctrl:
            summary_lines.append(
                f"<span style='color:#6AA746'><b>Legit ({speed.upper()}):</b></span> "
                f"Avg {ctrl['mean']:.2f}s | Med {ctrl['median']:.2f}s | ≤1s: {ctrl['instant_pct']:.1f}% | 4-8s: {ctrl['pause_pct']:.1f}%"
            )
        if cht:
            summary_lines.append(
                f"<span style='color:#E2211C'><b>Cheater ({speed.upper()}):</b></span> "
                f"Avg {cht['mean']:.2f}s | Med {cht['median']:.2f}s | ≤1s: {cht['instant_pct']:.1f}% | 4-8s: {cht['pause_pct']:.1f}%"
            )

        result[speed] = {
            "cohorts": cohorts_data,
            "x_max": 35 if speed == "rapid" else 20,
            "y_max": max(24.0, round(y_peak * 1.24, 1)) if y_peak > 0 else 24.0,
            "y_peak": round(y_peak, 2),
            "base_summary_html": "<br>".join(summary_lines),
        }

    return result


def build_cohort_game_accuracy(df_moves: pd.DataFrame, df_players: pd.DataFrame) -> dict:
    """compute mean top-1 accuracy aggregated at the game level per cohort."""
    result = {}
    if not df_moves.empty and "top1_match" in df_moves.columns and "game_id" in df_moves.columns:
        game_acc = (
            df_moves.groupby(["cohort", "player", "game_id"], dropna=False)["top1_match"]
            .mean()
            .mul(100.0)
            .reset_index(name="game_acc_pct")
        )
        cohort_means = game_acc.groupby("cohort")["game_acc_pct"].agg(["mean", "count"]).to_dict("index")
        for c in ["control_0", "suspect_0", "cheater_1"]:
            if c in cohort_means:
                result[c] = {
                    "avg_pct": round(float(cohort_means[c]["mean"]), 2),
                    "games_n": int(cohort_means[c]["count"])
                }

    for c in ["control_0", "suspect_0", "cheater_1"]:
        if c not in result and "cohort" in df_players.columns and "top1_pct" in df_players.columns:
            sub = df_players[df_players["cohort"] == c]["top1_pct"].dropna()
            if not sub.empty:
                result[c] = {
                    "avg_pct": round(float(sub.mean()), 2),
                    "games_n": int(len(sub))
                }
    return result


# ==============================================================================
# 2. PLOTLY CHARTS + INTERACTIVE DRILL-DOWN, PII MASKING & TABLE
# ==============================================================================

HTML_SHELL = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Chess Fair-Play Anomaly Detection</title>
<style>
  *, *::before, *::after {
    box-sizing: border-box;
  }
  html {
    font-size: 16px;
    -webkit-text-size-adjust: 100%;
  }
  body {
    margin: 0;
    padding: clamp(0.75rem, 1.8vw, 1.5rem) clamp(0.75rem, 2.2vw, 1.75rem) clamp(1.75rem, 3vw, 3rem);
    background-color: #111827;
    color: #F9FAFB;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    cursor: default;
    overflow-x: hidden;
    line-height: 1.4;
  }
  button, a, .exec-kpi-card, .updatemenu-button, .updatemenu-button * {
    cursor: pointer !important;
  }
  input[type="text"] {
    cursor: text;
  }
  .updatemenu-button rect {
    transition: fill 0.15s ease, stroke 0.15s ease;
  }
  .exec-kpi-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.65rem 1rem;
    margin-bottom: 0.65rem;
    min-width: 0;
  }
  .exec-kpi-caption {
    font-size: clamp(0.68rem, 0.85vw, 0.78rem);
    color: #9CA3AF;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
    min-width: 0;
    flex: 1 1 18rem;
  }
  .btn-mask {
    background-color: #1F2937;
    color: #F9FAFB;
    border: 1px solid #374151;
    border-radius: 0.375rem;
    padding: 0.4rem 0.75rem;
    font-size: clamp(0.72rem, 0.85vw, 0.8rem);
    font-weight: 600;
    white-space: nowrap;
    flex-shrink: 0;
    transition: border-color 0.15s, background-color 0.15s;
  }
  .btn-mask.active {
    border-color: #74ACDF;
    background-color: rgba(116, 172, 223, 0.16);
    color: #74ACDF;
  }
  .btn-mask:hover {
    border-color: #74ACDF;
  }
  .exec-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr));
    gap: clamp(0.625rem, 1.1vw, 0.875rem);
    margin-bottom: clamp(0.85rem, 1.5vw, 1.125rem);
    width: 100%;
    min-width: 0;
  }
  .exec-kpi-card {
    background-color: #1F2937;
    border: 1px solid #374151;
    border-top-width: 3px;
    border-radius: 0.625rem;
    padding: clamp(0.75rem, 1.2vw, 0.95rem) clamp(0.85rem, 1.4vw, 1.125rem);
    min-width: 0;
    overflow-wrap: break-word;
    transition: transform 0.12s, border-color 0.15s;
  }
  .exec-kpi-card:hover {
    transform: translateY(-1px);
    border-color: #74ACDF;
  }
  .exec-kpi-label {
    font-size: clamp(0.65rem, 0.78vw, 0.72rem);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #9CA3AF;
    margin-bottom: 0.35rem;
  }
  .exec-kpi-value {
    font-size: clamp(1.25rem, 2.0vw, 1.65rem);
    font-weight: 700;
    color: #F9FAFB;
    line-height: 1.15;
  }
  .exec-kpi-sub {
    font-size: clamp(0.7rem, 0.85vw, 0.78rem);
    color: #D1D5DB;
    margin-top: 0.35rem;
    line-height: 1.3;
  }
  .plot-shell {
    width: 100%;
    max-width: 100%;
    min-width: 0;
    overflow: hidden;
    border-radius: 0.625rem;
  }
  .plot-shell .js-plotly-plot,
  .plot-shell .plot-container,
  .plot-shell .svg-container {
    width: 100% !important;
    max-width: 100% !important;
  }
  .inspector-card {
    background-color: #1F2937;
    border: 1px solid #374151;
    border-radius: 0.625rem;
    padding: clamp(0.85rem, 1.4vw, 1.15rem) clamp(0.95rem, 1.6vw, 1.25rem);
    margin-top: 1rem;
    width: 100%;
    min-width: 0;
    transition: border-color 0.2s;
  }
  .inspector-card.active {
    border-color: #74ACDF;
    box-shadow: 0 0 0 1px rgba(116, 172, 223, 0.28);
  }
  .inspector-hint {
    color: #9CA3AF;
    font-size: clamp(0.78rem, 0.92vw, 0.85rem);
    display: flex;
    align-items: center;
    gap: 0.5rem;
    line-height: 1.4;
  }
  .inspector-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.65rem 0.85rem;
    margin-bottom: 0.85rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid #374151;
    min-width: 0;
  }
  .inspector-title {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem 0.625rem;
    font-size: clamp(0.9rem, 1.1vw, 1.05rem);
    font-weight: 700;
    min-width: 0;
  }
  .inspector-identity {
    font-size: clamp(1rem, 1.25vw, 1.15rem);
  }
  .btn-clear {
    background-color: #111827;
    color: #F9FAFB;
    border: 1px solid #374151;
    border-radius: 0.375rem;
    padding: 0.38rem 0.75rem;
    font-size: clamp(0.72rem, 0.85vw, 0.78rem);
    white-space: nowrap;
  }
  .btn-clear:hover {
    border-color: #74ACDF;
    color: #74ACDF;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 10.25rem), 1fr));
    gap: 0.625rem;
    width: 100%;
    min-width: 0;
  }
  .kpi-box {
    background-color: #111827;
    border: 1px solid #374151;
    border-radius: 0.5rem;
    padding: 0.625rem 0.75rem;
    min-width: 0;
    overflow-wrap: break-word;
  }
  .kpi-label {
    font-size: clamp(0.65rem, 0.75vw, 0.7rem);
    color: #9CA3AF;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
  }
  .kpi-val {
    font-size: clamp(0.92rem, 1.15vw, 1.05rem);
    font-weight: 700;
    color: #F9FAFB;
  }
  .kpi-sub {
    font-size: clamp(0.66rem, 0.78vw, 0.72rem);
    color: #9CA3AF;
    margin-top: 0.2rem;
    line-height: 1.3;
  }
  .table-card {
    background-color: #1F2937;
    border: 1px solid #374151;
    border-radius: 0.625rem;
    padding: clamp(0.85rem, 1.5vw, 1.25rem);
    margin-top: 1rem;
    width: 100%;
    min-width: 0;
  }
  .table-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem 1rem;
    margin-bottom: 0.95rem;
    min-width: 0;
  }
  .table-header h2 {
    margin: 0;
    font-size: clamp(0.92rem, 1.15vw, 1.05rem);
    font-weight: 600;
    color: #F9FAFB;
    min-width: 0;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    align-items: center;
    min-width: 0;
    max-width: 100%;
  }
  input, select {
    background-color: #111827;
    color: #F9FAFB;
    border: 1px solid #374151;
    border-radius: 0.375rem;
    padding: 0.42rem 0.65rem;
    font-size: clamp(0.75rem, 0.88vw, 0.82rem);
    outline: none;
    min-width: 0;
    max-width: 100%;
  }
  input:focus, select:focus {
    border-color: #74ACDF;
  }
  .count-badge {
    font-size: clamp(0.7rem, 0.82vw, 0.78rem);
    color: #9CA3AF;
    white-space: nowrap;
  }
  .table-wrap {
    width: 100%;
    max-width: 100%;
    min-width: 0;
    overflow-x: auto;
    max-height: min(62vh, 34rem);
    overflow-y: auto;
    border: 1px solid #374151;
    border-radius: 0.5rem;
    -webkit-overflow-scrolling: touch;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: clamp(0.75rem, 0.86vw, 0.82rem);
    text-align: left;
  }
  thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background-color: #273449;
    color: #F9FAFB;
    font-weight: 600;
    padding: 0.62rem 0.72rem;
    border-bottom: 1px solid #374151;
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }
  thead th:hover {
    color: #74ACDF;
  }
  tbody tr {
    border-bottom: 1px solid #374151;
    cursor: pointer;
    transition: background-color 0.12s;
  }
  tbody tr:hover {
    background-color: rgba(116, 172, 223, 0.10);
  }
  tbody tr.selected-row {
    background-color: rgba(116, 172, 223, 0.18);
    outline: 1px solid rgba(116, 172, 223, 0.65);
  }
  td {
    padding: 0.52rem 0.72rem;
    white-space: nowrap;
  }
  a.player-link {
    color: #74ACDF;
    text-decoration: none;
    font-weight: 600;
  }
  a.player-link:hover {
    text-decoration: underline;
  }
  .masked-id {
    color: #E5E7EB;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-weight: 600;
  }
  .pill {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    font-size: clamp(0.64rem, 0.74vw, 0.7rem);
    font-weight: 600;
    white-space: nowrap;
  }
  .tier-HIGH_RISK { background: rgba(226, 33, 28, 0.22); color: #F9FAFB; border: 1px solid #E2211C; }
  .tier-MODERATE_SUSPICION { background: rgba(246, 180, 14, 0.22); color: #F9FAFB; border: 1px solid #F6B40E; }
  .tier-NORMAL { background: rgba(106, 167, 70, 0.20); color: #F9FAFB; border: 1px solid #6AA746; }
  .pill-interaction { background: rgba(116, 172, 223, 0.20); color: #F9FAFB; border: 1px solid #74ACDF; }
  .pill-muted { background: rgba(156, 163, 175, 0.14); color: #9CA3AF; border: 1px solid #4B5563; }
  .cohort-cheater_1 { color: #E2211C; font-weight: 600; }
  .cohort-suspect_0 { color: #F6B40E; font-weight: 600; }
  .cohort-control_0 { color: #6AA746; font-weight: 600; }

  @media (max-width: 900px) {
    .controls {
      width: 100%;
    }
    .controls input,
    .controls select {
      flex: 1 1 9.5rem;
    }
  }
</style>
</head>
<body>

<div class="exec-kpi-bar">
  <span class="exec-kpi-caption">Executive Summary - Evaluated Sample & Cohort Detection Rates (Click Card to Filter Ranking)</span>
  <button class="btn-mask active" id="maskToggleBtn" onclick="toggleMask()">PII Masking: ON (Anonymized)</button>
</div>

<div class="exec-kpi-grid">
  <div class="exec-kpi-card" style="border-top-color: #74ACDF;" onclick="filterFromKpi('ALL', 'ALL')">
    <div class="exec-kpi-label">Evaluated Sample Volume</div>
    <div class="exec-kpi-value">__KPI_GAMES__ Games</div>
    <div class="exec-kpi-sub">__KPI_MOVES__ moves | __KPI_PROFILES__ profiles (__KPI_PLAYERS__ players)</div>
  </div>
  <div class="exec-kpi-card" style="border-top-color: #E2211C;" onclick="filterFromKpi('cheater_1', 'ALL')">
    <div class="exec-kpi-label">Confirmed Cheater Recall</div>
    <div class="exec-kpi-value">__KPI_CHEATER_RECALL__</div>
    <div class="exec-kpi-sub">__KPI_CHEATER_SUB__</div>
  </div>
  <div class="exec-kpi-card" style="border-top-color: #F6B40E;" onclick="filterFromKpi('suspect_0', 'HIGH_RISK')">
    <div class="exec-kpi-label">Active Suspect Flag Rate</div>
    <div class="exec-kpi-value">__KPI_SUSPECT_RATE__</div>
    <div class="exec-kpi-sub">__KPI_SUSPECT_SUB__</div>
  </div>
  <div class="exec-kpi-card" style="border-top-color: #6AA746;" onclick="filterFromKpi('control_0', 'ALL')">
    <div class="exec-kpi-label">Control False-Positive Rate</div>
    <div class="exec-kpi-value">__KPI_CONTROL_FPR__</div>
    <div class="exec-kpi-sub">__KPI_CONTROL_SUB__</div>
  </div>
</div>

<div class="plot-shell" id="plotShell">
__PLOTLY_DIV__
</div>

<div class="inspector-card" id="inspectorCard">
  <div class="inspector-hint" id="inspectorHint">
    Click any user dot in Charts 1 or 3 (or any row in the ranking below) to highlight their signature across all charts.
  </div>
  <div id="inspectorContent" style="display: none;"></div>
</div>

<div class="table-card" id="rankingCard">
  <div class="table-header">
    <h2>5. Player Risk Ranking (Click Headers to Sort / Filter Live)</h2>
    <div class="controls">
      <input type="text" id="searchInput" placeholder="Search masked ID (USR-...)..." oninput="renderTable()">
      <select id="cohortFilter" onchange="renderTable()">
        <option value="ALL">All Cohorts</option>
        <option value="suspect_0">Active Suspects</option>
        <option value="cheater_1">Confirmed Cheaters</option>
        <option value="control_0">Clean Control</option>
      </select>
      <select id="speedFilter" onchange="renderTable()">
        <option value="ALL">All Speeds</option>
        <option value="rapid">RAPID</option>
        <option value="blitz">BLITZ</option>
      </select>
      <select id="tierFilter" onchange="renderTable()">
        <option value="ALL">All Risk Tiers</option>
        <option value="HIGH_RISK">HIGH RISK</option>
        <option value="MODERATE_SUSPICION">MODERATE SUSPICION</option>
        <option value="NORMAL">NORMAL</option>
      </select>
      <span class="count-badge" id="rowCount"></span>
    </div>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th onclick="sortBy('player')">Player <span id="sort-player"></span></th>
          <th onclick="sortBy('cohort')">Cohort <span id="sort-cohort"></span></th>
          <th onclick="sortBy('speed')">Speed <span id="sort-speed"></span></th>
          <th onclick="sortBy('max_elo')">Max Elo <span id="sort-max_elo"></span></th>
          <th onclick="sortBy('moves_analyzed')">Moves <span id="sort-moves_analyzed"></span></th>
          <th onclick="sortBy('avg_cp_loss')">Avg CP Loss <span id="sort-avg_cp_loss"></span></th>
          <th onclick="sortBy('baseline_cp_loss')">Baseline CP <span id="sort-baseline_cp_loss"></span></th>
          <th onclick="sortBy('top1_pct')">Top-1 % <span id="sort-top1_pct"></span></th>
          <th onclick="sortBy('time_cv')">Time CV <span id="sort-time_cv"></span></th>
          <th onclick="sortBy('fraud_risk_score')">Risk Score <span id="sort-fraud_risk_score">DESC</span></th>
          <th onclick="sortBy('risk_tier')">Tier <span id="sort-risk_tier"></span></th>
        </tr>
      </thead>
      <tbody id="tableBody"></tbody>
    </table>
  </div>
</div>

<script>
  const RAW_DATA = __PLAYERS_JSON__;
  const HOVER_MAP = __HOVER_MAP_JSON__;
  const TIME_CURVES = __TIME_CURVES_JSON__;
  const COHORT_GAME_ACCURACY = __COHORT_ACC_JSON__;
  const BASE_Y2_MAX = __BASE_Y2_MAX__;
  const SPEED_BASELINES = __SPEED_BASELINES_JSON__;
  const P2_TRACES = __P2_TRACES_JSON__;
  const P2_SHAPES = __P2_SHAPES_JSON__;
  const P2_ANNS = __P2_ANNS_JSON__;

  const COHORT_LABELS = {
    suspect_0: "Suspect",
    cheater_1: "Cheater",
    control_0: "Legit"
  };

  const P2_TITLES = {
    rapid: "2. Move-Time Distribution: RAPID Baselines vs. Selected Player",
    blitz: "2. Move-Time Distribution: BLITZ Baselines vs. Selected Player"
  };

  let sortCol = "fraud_risk_score";
  let sortAsc = false;
  let selectedKey = null;
  let maskEnabled = true;
  let activeClockSpeed = "rapid";
  let clockBtnObservers = [];
  let rafScheduled = false;
  let resizeTimer = null;
  let lastAppliedWidth = 0;

  function getPlotDiv() {
    return document.querySelector(".plotly-graph-div");
  }

  function getDisplayName(record) {
    return maskEnabled ? record.masked_id : record.player;
  }

  function buildP2SummaryPatch(gd, speed, selectedRecord = null, curve = null) {
    const patch = {};
    if (!gd || !gd.layout || !gd.layout.annotations) return patch;

    ["rapid", "blitz"].forEach((spd) => {
      const idx = gd.layout.annotations.findIndex(a => a && a.name === `p2_stats_${spd}`);
      if (idx === -1) return;

      const baseHtml = (SPEED_BASELINES[spd] && SPEED_BASELINES[spd].base_summary_html) || "";
      if (spd === speed && selectedRecord && curve) {
        const disp = getDisplayName(selectedRecord);
        const selLine = `<br><span style='color:#74ACDF'><b>${disp}:</b></span> Avg ${curve.mean.toFixed(2)}s | Med ${curve.median.toFixed(2)}s | ≤1s: ${curve.instant_pct.toFixed(1)}% | 4-8s: ${curve.pause_pct.toFixed(1)}%`;
        patch[`annotations[${idx}].text`] = baseHtml + selLine;
      } else {
        patch[`annotations[${idx}].text`] = baseHtml;
      }
    });

    return patch;
  }

  function computeResponsivePatch(gd, containerWidth) {
    const w = Math.max(480, Math.round(containerWidth || 1280));
    const isNarrow = w < 860;
    const isMedium = w >= 860 && w < 1180;
    const isWide = w >= 1650;

    const mainTitleSize = isNarrow ? 16 : (isMedium ? 20 : (isWide ? 26 : 23));
    const subTitleSize = isNarrow ? 12.5 : (isMedium ? 14 : (isWide ? 17 : 15.5));
    const subTitleYShift = isNarrow ? 10 : 12;
    const axisTitleSize = isNarrow ? 10.5 : (isMedium ? 11.5 : (isWide ? 13 : 12));
    const tickSize = isNarrow ? 10 : (isMedium ? 11 : (isWide ? 12.5 : 11.5));
    const annSize = isNarrow ? 9.5 : (isMedium ? 10.5 : (isWide ? 12 : 11));
    const legendSize = isNarrow ? 10 : (isMedium ? 11 : (isWide ? 13 : 12));
    const menuFontSize = isNarrow ? 10.5 : (isMedium ? 11.5 : 12);

    const chartHeight = isNarrow
      ? Math.max(1140, Math.round(w * 1.50))
      : (isMedium ? Math.max(1280, Math.round(w * 1.25)) : (isWide ? 1580 : 1460));

    const stackHeader = w < 1180;
    const mainTitleText = isNarrow
      ? "<b>Chess Fair-Play Anomaly Detection:<br>Interactive Diagnostics</b>"
      : "<b>Chess Fair-Play Anomaly Detection: Interactive Diagnostics</b>";

    const marginTop = isNarrow ? 172 : (stackHeader ? 162 : (isWide ? 148 : 145));
    const marginLeft = isNarrow ? 44 : 52;
    const marginRight = isNarrow ? 18 : 28;
    const marginBottom = isNarrow ? 34 : 38;

    const patch = {
      autosize: true,
      height: chartHeight,
      "title.text": mainTitleText,
      "title.font.size": mainTitleSize,
      "title.x": 0.01,
      "title.y": 0.992,
      "margin.t": marginTop,
      "margin.l": marginLeft,
      "margin.r": marginRight,
      "margin.b": marginBottom,
      "font.size": tickSize,
      "legend.font.size": legendSize,
      "legend.x": stackHeader ? 0.0 : 1.0,
      "legend.xanchor": stackHeader ? "left" : "right",
      "legend.y": isNarrow ? 1.055 : (stackHeader ? 1.048 : 1.045),
      "legend.yanchor": "bottom",
      "updatemenus[0].font.size": menuFontSize,
      "updatemenus[0].x": 1.0,
      "updatemenus[0].xanchor": "right",
      "updatemenus[0].y": isNarrow ? 0.634 : 0.638,
      "updatemenus[0].active": activeClockSpeed === "blitz" ? 1 : 0,
      "xaxis.title.font.size": axisTitleSize,
      "xaxis.tickfont.size": tickSize,
      "yaxis.title.font.size": axisTitleSize,
      "yaxis.tickfont.size": tickSize,
      "xaxis2.title.font.size": axisTitleSize,
      "xaxis2.tickfont.size": tickSize,
      "yaxis2.title.font.size": axisTitleSize,
      "yaxis2.tickfont.size": tickSize,
      "xaxis3.title.font.size": axisTitleSize,
      "xaxis3.tickfont.size": tickSize,
      "yaxis3.title.font.size": axisTitleSize,
      "yaxis3.tickfont.size": tickSize,
      "xaxis4.title.font.size": axisTitleSize,
      "xaxis4.tickfont.size": tickSize,
      "yaxis4.title.font.size": axisTitleSize,
      "yaxis4.tickfont.size": tickSize,
      "hoverlabel.font.size": Math.max(11, tickSize)
    };

    const anns = (gd.layout && gd.layout.annotations) || [];
    anns.forEach((ann, idx) => {
      if (!ann) return;
      if (ann.xref === "paper") {
        patch[`annotations[${idx}].font.size`] = subTitleSize;
        patch[`annotations[${idx}].yshift`] = subTitleYShift;
      } else {
        patch[`annotations[${idx}].font.size`] = annSize;
      }
    });

    if (gd.data) {
      gd.data.forEach((trace, tIdx) => {
        if (trace && trace.type === "bar" && trace.textfont) {
          patch[`data[${tIdx}].textfont.size`] = tickSize;
        }
      });
    }

    return patch;
  }

  function applyResponsiveLayout(force = false) {
    const shell = document.getElementById("plotShell");
    const gd = getPlotDiv();
    if (!shell || !gd || !gd.layout) return;

    const currentWidth = Math.round(shell.getBoundingClientRect().width || shell.clientWidth || window.innerWidth);
    if (!currentWidth) return;
    if (!force && Math.abs(currentWidth - lastAppliedWidth) < 6) {
      Plotly.Plots.resize(gd);
      return;
    }

    lastAppliedWidth = currentWidth;
    const fullPatch = computeResponsivePatch(gd, currentWidth);
    const layoutPatch = {};
    const barUpdates = [];

    Object.entries(fullPatch).forEach(([k, v]) => {
      if (k.startsWith("data[")) {
        const match = k.match(/^data\[(\d+)\]\.(.+)$/);
        if (match) {
          barUpdates.push({ idx: Number(match[1]), prop: match[2], val: v });
        }
      } else {
        layoutPatch[k] = v;
      }
    });

    Plotly.relayout(gd, layoutPatch).then(() => {
      barUpdates.forEach(({ idx, prop, val }) => {
        Plotly.restyle(gd, { [prop]: val }, [idx]);
      });
      Plotly.Plots.resize(gd);
      syncClockButtonsUI(activeClockSpeed);
      setTimeout(() => syncClockButtonsUI(activeClockSpeed), 60);
    });
  }

  function scheduleResponsiveResize(force = false) {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      requestAnimationFrame(() => applyResponsiveLayout(force));
    }, 90);
  }

  function applyClockButtonStyles(target) {
    const gd = getPlotDiv();
    if (!gd) return;
    const mode = (target || activeClockSpeed || "rapid").toLowerCase();
    const isBlitz = mode === "blitz";
    const btns = gd.querySelectorAll(".updatemenu-button");

    btns.forEach((btn) => {
      const txt = btn.querySelector("text");
      const rect = btn.querySelector("rect");
      const label = (txt ? txt.textContent : "").trim().toLowerCase();
      const active = (label === "blitz" && isBlitz) || (label === "rapid" && !isBlitz);

      const bg = active ? "#273449" : "#1F2937";
      const bd = active ? "#74ACDF" : "#374151";
      const fg = active ? "#F9FAFB" : "#9CA3AF";

      if (rect) {
        rect.setAttribute("fill", bg);
        rect.setAttribute("stroke", bd);
        rect.setAttribute("stroke-width", active ? "2" : "1");
        rect.style.setProperty("fill", bg, "important");
        rect.style.setProperty("stroke", bd, "important");
      }
      if (txt) {
        txt.setAttribute("fill", fg);
        txt.style.setProperty("fill", fg, "important");
        txt.style.setProperty("color", fg, "important");
        txt.style.fontWeight = active ? "700" : "500";
      }
    });
  }

  function syncClockButtonsUI(target) {
    if (target) {
      activeClockSpeed = String(target).toLowerCase();
    }
    if (rafScheduled) return;
    rafScheduled = true;
    requestAnimationFrame(() => {
      rafScheduled = false;
      applyClockButtonStyles(activeClockSpeed);
    });
  }

  function startClockButtonsObserver() {
    const gd = getPlotDiv();
    if (!gd || clockBtnObservers.length > 0) return;

    gd.querySelectorAll(".updatemenu-button").forEach((btn) => {
      const obs = new MutationObserver(() => {
        syncClockButtonsUI(activeClockSpeed);
      });
      obs.observe(btn, {
        attributes: true,
        subtree: true,
        attributeFilter: ["fill", "stroke", "style"]
      });
      clockBtnObservers.push(obs);

      btn.addEventListener("mouseout", () => {
        syncClockButtonsUI(activeClockSpeed);
        setTimeout(() => syncClockButtonsUI(activeClockSpeed), 80);
      });
      btn.addEventListener("mouseup", () => {
        syncClockButtonsUI(activeClockSpeed);
        setTimeout(() => syncClockButtonsUI(activeClockSpeed), 80);
      });
    });
  }

  function setClockSpeed(speed) {
    const target = (String(speed).toLowerCase() === "blitz") ? "blitz" : "rapid";
    activeClockSpeed = target;

    const gd = getPlotDiv();
    if (!gd || !gd.data) return;

    const allTraceIdx = Object.values(P2_TRACES).flatMap(m => Object.values(m));
    const activeTraceIdx = Object.values(P2_TRACES[target] || {});
    allTraceIdx.forEach(idx => {
      Plotly.restyle(gd, { visible: [activeTraceIdx.includes(idx)] }, [idx]);
    });

    const shapeUpdates = {};
    Object.entries(P2_SHAPES).forEach(([spd, idxs]) => {
      idxs.forEach(i => { shapeUpdates[`shapes[${i}].visible`] = (spd === target); });
    });

    const annUpdates = {};
    Object.entries(P2_ANNS).forEach(([spd, idxs]) => {
      idxs.forEach(i => { annUpdates[`annotations[${i}].visible`] = (spd === target); });
    });

    const spdBase = SPEED_BASELINES[target] || { x_max: 35, y_max: BASE_Y2_MAX };
    let yMax = spdBase.y_max || BASE_Y2_MAX;

    if (selectedKey) {
      const curve = TIME_CURVES[selectedKey];
      if (curve && curve.y && curve.y.length) {
        yMax = Math.max(yMax, Math.ceil(Math.max(...curve.y) * 1.12));
      }
    }

    const annList = (gd.layout && gd.layout.annotations) || [];
    const titleIdx = annList.findIndex(a => a && a.name === "p2_title");
    const layoutPatch = {
      ...shapeUpdates,
      ...annUpdates,
      "xaxis2.range": [0, spdBase.x_max || 35],
      "yaxis2.range": [0, yMax],
      "updatemenus[0].active": target === "blitz" ? 1 : 0
    };
    if (titleIdx !== -1) {
      layoutPatch[`annotations[${titleIdx}].text`] = P2_TITLES[target];
    }

    Plotly.relayout(gd, layoutPatch).then(() => {
      syncClockButtonsUI(target);
      setTimeout(() => syncClockButtonsUI(target), 80);
    });
  }

  function updatePlotlyHoverText() {
    const gd = getPlotDiv();
    if (!gd || !gd.data) return;

    gd.data.forEach((trace, idx) => {
      if (!trace.customdata || !Array.isArray(trace.customdata) || !trace.customdata.length) return;
      const first = trace.customdata[0];
      if (!Array.isArray(first) || first.length < 2) return;

      const isPanel1 = (!trace.xaxis || trace.xaxis === "x") && (!trace.yaxis || trace.yaxis === "y");
      const isPanel3 = trace.xaxis === "x3" && trace.yaxis === "y3";
      if (!isPanel1 && !isPanel3) return;

      const field = isPanel1
        ? (maskEnabled ? "p1_masked" : "p1_unmasked")
        : (maskEnabled ? "p3_masked" : "p3_unmasked");

      const newTexts = trace.customdata.map(cd => {
        const key = `${String(cd[0]).toLowerCase()}|${String(cd[1]).toLowerCase()}`;
        return HOVER_MAP[key] ? HOVER_MAP[key][field] : "";
      });

      Plotly.restyle(gd, { text: [newTexts] }, [idx]);
    });
  }

  function toggleMask() {
    maskEnabled = !maskEnabled;
    const btn = document.getElementById("maskToggleBtn");
    const searchInput = document.getElementById("searchInput");

    if (maskEnabled) {
      btn.textContent = "PII Masking: ON (Anonymized)";
      btn.classList.add("active");
      searchInput.placeholder = "Search masked ID (USR-...)...";
    } else {
      btn.textContent = "PII Masking: OFF (Handles Visible)";
      btn.classList.remove("active");
      searchInput.placeholder = "Search player handle...";
    }

    searchInput.value = "";
    updatePlotlyHoverText();

    if (selectedKey) {
      const [pLower, sLower] = selectedKey.split("|");
      selectPlayer(pLower, sLower);
    } else {
      renderTable();
    }
  }

  function filterFromKpi(cohort, tier) {
    document.getElementById("searchInput").value = "";
    document.getElementById("cohortFilter").value = cohort;
    document.getElementById("speedFilter").value = "ALL";
    document.getElementById("tierFilter").value = tier;
    renderTable();
    document.getElementById("rankingCard").scrollIntoView({ behavior: "smooth" });
  }

  function selectPlayer(player, speed) {
    const pLower = String(player).toLowerCase();
    const sLower = String(speed).toLowerCase();
    if (sLower === "rapid" || sLower === "blitz") {
      setClockSpeed(sLower);
    }

    const record = RAW_DATA.find(
      r => String(r.player).toLowerCase() === pLower && String(r.speed).toLowerCase() === sLower
    );
    if (!record) return;

    selectedKey = `${pLower}|${sLower}`;
    const curve = TIME_CURVES[selectedKey];
    const displayName = getDisplayName(record);
    const spdObj = SPEED_BASELINES[activeClockSpeed] || { x_max: 35, y_max: BASE_Y2_MAX };
    const baseY2 = spdObj.y_max || BASE_Y2_MAX;

    const gd = getPlotDiv();
    if (gd && gd.data) {
      const idxScatter = gd.data.findIndex(t => t.name === "Selected Player (Scatter)");
      const idxTime = gd.data.findIndex(t => t.name === "Selected Player (Clock)");
      const idxBox = gd.data.findIndex(t => t.name === "Selected Player (Box)");
      const idxAcc = gd.data.findIndex(t => t.name === "Selected Player (Game Acc)");

      if (idxScatter !== -1) {
        const scatterX = Number(record.peak3_cp_loss ?? record.avg_cp_loss);
        Plotly.restyle(gd, {
          x: [[scatterX]],
          y: [[record.time_cv]],
          text: [[`<b>${displayName}</b> (${sLower.toUpperCase()})<br>Risk Score: ${Number(record.fraud_risk_score).toFixed(1)}`]],
          "marker.size": [[Number(record.fraud_risk_score) * 0.25 + 22]]
        }, [idxScatter]);
      }

      const summaryPatch = buildP2SummaryPatch(gd, activeClockSpeed, record, curve);

      if (idxTime !== -1) {
        if (curve) {
          const maxCurveY = Math.max(...curve.y, baseY2);
          Plotly.restyle(gd, {
            x: [curve.x],
            y: [curve.y],
            visible: [true]
          }, [idxTime]);
          Plotly.relayout(gd, {
            ...summaryPatch,
            "xaxis2.range": [0, spdObj.x_max || 35],
            "yaxis2.range": [0, Math.ceil(maxCurveY * 1.12)]
          });
        } else {
          Plotly.restyle(gd, { x: [[]], y: [[]], visible: [false] }, [idxTime]);
          Plotly.relayout(gd, {
            ...summaryPatch,
            "xaxis2.range": [0, spdObj.x_max || 35],
            "yaxis2.range": [0, baseY2]
          });
        }
      }

      if (idxBox !== -1 && record.box_x != null) {
        Plotly.restyle(gd, {
          x: [[Number(record.box_x)]],
          y: [[Number(record.fraud_risk_score)]]
        }, [idxBox]);
      }

      if (idxAcc !== -1) {
        const cohortLabel = COHORT_LABELS[record.cohort] || record.cohort;
        const playerAcc = Number(record.top1_pct ?? 0);
        const badgeText = `Player: <b>${displayName}</b> | <b>${playerAcc.toFixed(1)}%</b>`;
        Plotly.restyle(gd, {
          x: [[cohortLabel]],
          y: [[playerAcc]],
          text: [[badgeText]],
          visible: [true]
        }, [idxAcc]);

        const annIdx = (gd.layout.annotations || []).findIndex(a => a.name === "player_acc_badge");
        if (annIdx !== -1) {
          Plotly.relayout(gd, {
            [`annotations[${annIdx}].x`]: cohortLabel,
            [`annotations[${annIdx}].y`]: playerAcc,
            [`annotations[${annIdx}].text`]: badgeText,
            [`annotations[${annIdx}].visible`]: true
          });
        }
      }
    }

    const card = document.getElementById("inspectorCard");
    const hint = document.getElementById("inspectorHint");
    const content = document.getElementById("inspectorContent");
    card.classList.add("active");
    hint.style.display = "none";
    content.style.display = "block";

    const critTop1 = record.critical_top1_pct != null ? `${Number(record.critical_top1_pct).toFixed(1)}%` : "-";
    const zAcc = record.z_accuracy_cp != null ? Number(record.z_accuracy_cp).toFixed(2) : "-";
    const zTop1 = record.z_top1_match != null ? Number(record.z_top1_match).toFixed(2) : "-";
    const medText = curve
      ? `Med ${curve.median.toFixed(2)}s | Avg ${curve.mean.toFixed(2)}s | ≤1s ${curve.instant_pct.toFixed(1)}% | 4-8s ${curve.pause_pct.toFixed(1)}%`
      : `Avg: ${Number(record.avg_move_time ?? 0).toFixed(2)}s`;
    const tierClean = String(record.risk_tier).replace(/_/g, " ");
    const cohortAvgObj = COHORT_GAME_ACCURACY[record.cohort];
    const cohortAvgText = cohortAvgObj ? `${Number(cohortAvgObj.avg_pct).toFixed(1)}%` : "-";

    const identityHtml = maskEnabled
      ? `<span class="masked-id inspector-identity">${record.masked_id}</span><span class="pill pill-muted">PII Masked</span>`
      : `<a class="player-link inspector-identity" href="https://lichess.org/@/${encodeURIComponent(record.player)}" target="_blank" rel="noopener">${record.player}</a>`;

    content.innerHTML = `
      <div class="inspector-top">
        <div class="inspector-title">
          ${identityHtml}
          <span class="cohort-${record.cohort}">(${COHORT_LABELS[record.cohort] || record.cohort})</span>
          <span class="pill pill-interaction">${sLower.toUpperCase()}</span>
          <span class="pill tier-${record.risk_tier}">${tierClean}</span>
        </div>
        <button class="btn-clear" onclick="clearSelection()">Clear Selection</button>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Fraud Risk Score</div>
          <div class="kpi-val">${Number(record.fraud_risk_score).toFixed(1)} / 100</div>
          <div class="kpi-sub">Z-Acc: ${zAcc} | Z-Top1: ${zTop1}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Max Elo & Sample</div>
          <div class="kpi-val">${record.max_elo}</div>
          <div class="kpi-sub">${record.games_analyzed ?? "-"} games (${record.moves_analyzed ?? "-"} moves)</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Avg CP Loss</div>
          <div class="kpi-val">${Number(record.avg_cp_loss).toFixed(2)}</div>
          <div class="kpi-sub">Expected Baseline: ${Number(record.baseline_cp_loss).toFixed(2)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Top-1 Engine Match</div>
          <div class="kpi-val">${Number(record.top1_pct).toFixed(1)}%</div>
          <div class="kpi-sub">Cohort Game Avg: ${cohortAvgText} | Crit: ${critTop1}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Clock Variability (CV)</div>
          <div class="kpi-val">${Number(record.time_cv).toFixed(3)}</div>
          <div class="kpi-sub">${medText}</div>
        </div>
      </div>
    `;

    renderTable();
  }

  function clearSelection() {
    selectedKey = null;
    const spdObj = SPEED_BASELINES[activeClockSpeed] || { x_max: 35, y_max: BASE_Y2_MAX };
    const gd = getPlotDiv();
    if (gd && gd.data) {
      const idxScatter = gd.data.findIndex(t => t.name === "Selected Player (Scatter)");
      const idxTime = gd.data.findIndex(t => t.name === "Selected Player (Clock)");
      const idxBox = gd.data.findIndex(t => t.name === "Selected Player (Box)");
      const idxAcc = gd.data.findIndex(t => t.name === "Selected Player (Game Acc)");
      const summaryPatch = buildP2SummaryPatch(gd, activeClockSpeed, null, null);

      if (idxScatter !== -1) Plotly.restyle(gd, { x: [[]], y: [[]] }, [idxScatter]);
      if (idxTime !== -1) {
        Plotly.restyle(gd, { x: [[]], y: [[]], visible: [false] }, [idxTime]);
        Plotly.relayout(gd, {
          ...summaryPatch,
          "xaxis2.range": [0, spdObj.x_max || 35],
          "yaxis2.range": [0, spdObj.y_max || BASE_Y2_MAX]
        });
      }
      if (idxBox !== -1) Plotly.restyle(gd, { x: [[]], y: [[]] }, [idxBox]);
      if (idxAcc !== -1) {
        Plotly.restyle(gd, { x: [[]], y: [[]], visible: [false] }, [idxAcc]);
        const annIdx = (gd.layout.annotations || []).findIndex(a => a.name === "player_acc_badge");
        if (annIdx !== -1) {
          Plotly.relayout(gd, { [`annotations[${annIdx}].visible`]: false });
        }
      }
    }

    const card = document.getElementById("inspectorCard");
    card.classList.remove("active");
    document.getElementById("inspectorHint").style.display = "flex";
    document.getElementById("inspectorContent").style.display = "none";
    renderTable();
  }

  function sortBy(col) {
    if (sortCol === col) {
      sortAsc = !sortAsc;
    } else {
      sortCol = col;
      sortAsc = (col === "player" || col === "cohort" || col === "speed" || col === "avg_cp_loss" || col === "time_cv");
    }
    document.querySelectorAll("thead th span").forEach(el => el.textContent = "");
    const indicator = document.getElementById("sort-" + col);
    if (indicator) indicator.textContent = sortAsc ? "ASC" : "DESC";
    renderTable();
  }

  function renderTable() {
    const query = document.getElementById("searchInput").value.trim().toLowerCase();
    const cohort = document.getElementById("cohortFilter").value;
    const speed = document.getElementById("speedFilter").value;
    const tier = document.getElementById("tierFilter").value;

    let filtered = RAW_DATA.filter(r => {
      const targetName = getDisplayName(r).toLowerCase();
      if (query && !targetName.includes(query)) return false;
      if (cohort !== "ALL" && r.cohort !== cohort) return false;
      if (speed !== "ALL" && String(r.speed).toLowerCase() !== speed) return false;
      if (tier !== "ALL" && r.risk_tier !== tier) return false;
      return true;
    });

    const activeSortCol = (sortCol === "player" && maskEnabled) ? "masked_id" : sortCol;

    filtered.sort((a, b) => {
      let va = a[activeSortCol];
      let vb = b[activeSortCol];
      if (typeof va === "string") {
        return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      va = Number(va ?? 0);
      vb = Number(vb ?? 0);
      return sortAsc ? va - vb : vb - va;
    });

    document.getElementById("rowCount").textContent = `Showing ${filtered.length} of ${RAW_DATA.length} profiles`;

    const tbody = document.getElementById("tableBody");
    tbody.innerHTML = filtered.map(r => {
      const rowKey = `${String(r.player).toLowerCase()}|${String(r.speed).toLowerCase()}`;
      const isSelected = rowKey === selectedKey ? "selected-row" : "";
      const safePlayer = String(r.player).replace(/'/g, "\\'");
      const safeSpeed = String(r.speed).replace(/'/g, "\\'");
      const playerCell = maskEnabled
        ? `<span class="masked-id">${r.masked_id}</span>`
        : `<a class="player-link" href="https://lichess.org/@/${encodeURIComponent(r.player)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">${r.player}</a>`;

      return `
        <tr class="${isSelected}" onclick="selectPlayer('${safePlayer}', '${safeSpeed}')">
          <td>${playerCell}</td>
          <td class="cohort-${r.cohort}">${COHORT_LABELS[r.cohort] || r.cohort}</td>
          <td>${String(r.speed).toUpperCase()}</td>
          <td>${r.max_elo}</td>
          <td>${r.moves_analyzed ?? "-"}</td>
          <td>${Number(r.avg_cp_loss).toFixed(2)}</td>
          <td>${Number(r.baseline_cp_loss).toFixed(2)}</td>
          <td>${Number(r.top1_pct).toFixed(1)}%</td>
          <td>${Number(r.time_cv).toFixed(3)}</td>
          <td><b>${Number(r.fraud_risk_score).toFixed(1)}</b></td>
          <td><span class="pill tier-${r.risk_tier}">${String(r.risk_tier).replace(/_/g, " ")}</span></td>
        </tr>
      `;
    }).join("");
  }

  window.addEventListener("load", () => {
    renderTable();
    applyClockButtonStyles(activeClockSpeed);
    startClockButtonsObserver();

    const shell = document.getElementById("plotShell");
    const gd = getPlotDiv();

    if (shell && typeof ResizeObserver !== "undefined") {
      const shellObserver = new ResizeObserver(() => {
        scheduleResponsiveResize(false);
      });
      shellObserver.observe(shell);
    }

    window.addEventListener("resize", () => scheduleResponsiveResize(false), { passive: true });
    if (window.visualViewport) {
      window.visualViewport.addEventListener("resize", () => scheduleResponsiveResize(false), { passive: true });
    }

    if (gd && gd.on) {
      gd.on("plotly_click", function(data) {
        if (!data || !data.points || !data.points.length) return;
        const pt = data.points[0];
        if (pt.customdata && Array.isArray(pt.customdata) && pt.customdata.length >= 2) {
          selectPlayer(pt.customdata[0], pt.customdata[1]);
        }
      });

      gd.on("plotly_buttonclicked", function(e) {
        if (!e || !e.button) return;
        const lbl = String(e.button.label || "").toLowerCase();
        if (lbl === "rapid" || lbl === "blitz") {
          activeClockSpeed = lbl;
          const annList = (gd.layout && gd.layout.annotations) || [];
          const titleIdx = annList.findIndex(a => a && a.name === "p2_title");
          const patch = {};
          if (titleIdx !== -1) {
            patch[`annotations[${titleIdx}].text`] = P2_TITLES[lbl];
          }
          if (selectedKey && TIME_CURVES[selectedKey]) {
            const spdBase = SPEED_BASELINES[lbl] || { y_max: BASE_Y2_MAX };
            const maxCurveY = Math.max(...TIME_CURVES[selectedKey].y, spdBase.y_max || BASE_Y2_MAX);
            patch["yaxis2.range"] = [0, Math.ceil(maxCurveY * 1.12)];
          }
          const finishSync = () => {
            syncClockButtonsUI(lbl);
            setTimeout(() => syncClockButtonsUI(lbl), 80);
          };
          if (Object.keys(patch).length > 0) {
            Plotly.relayout(gd, patch).then(finishSync);
          } else {
            finishSync();
          }
        }
      });
    }

    scheduleResponsiveResize(true);
  });
</script>
</body>
</html>
"""


def build_interactive_dashboard(df_players: pd.DataFrame, df_moves: pd.DataFrame):
    """build and export an interactive multi-panel html dashboard with cross-chart drill-down."""
    df_players = df_players.copy()
    df_players["masked_id"] = df_players["player"].apply(mask_username)

    scatter_cp_col = "peak3_cp_loss" if "peak3_cp_loss" in df_players.columns else "avg_cp_loss"
    df_players["scatter_cp_loss"] = pd.to_numeric(df_players[scatter_cp_col], errors="coerce").fillna(df_players["avg_cp_loss"])

    hover_map = {}
    for r in df_players.itertuples():
        key = f"{str(r.player).lower()}|{str(r.speed).lower()}"
        cohort_label = LABELS.get(r.cohort, r.cohort)
        tier_label = str(r.risk_tier).replace("_", " ")
        peak3_line = f"Best-3 CP Loss: {r.scatter_cp_loss:.2f}<br>" if scatter_cp_col == "peak3_cp_loss" else ""
        hover_map[key] = {
            "p1_masked": (
                f"<b>{r.masked_id}</b> ({r.speed.upper()})<br>"
                f"Cohort: {cohort_label}<br>"
                f"Max Elo: {r.max_elo}<br>"
                f"{peak3_line}"
                f"Avg CP Loss: {r.avg_cp_loss:.2f} (Baseline: {r.baseline_cp_loss:.2f})<br>"
                f"Top-1 Match: {r.top1_pct:.1f}%<br>"
                f"Clock CV: {r.time_cv:.3f}<br>"
                f"<b>Risk Score: {r.fraud_risk_score:.1f} ({tier_label})</b><br>"
                f"<i>Click dot to inspect across all charts</i>"
            ),
            "p1_unmasked": (
                f"<b>{r.player}</b> ({r.speed.upper()})<br>"
                f"Cohort: {cohort_label}<br>"
                f"Max Elo: {r.max_elo}<br>"
                f"{peak3_line}"
                f"Avg CP Loss: {r.avg_cp_loss:.2f} (Baseline: {r.baseline_cp_loss:.2f})<br>"
                f"Top-1 Match: {r.top1_pct:.1f}%<br>"
                f"Clock CV: {r.time_cv:.3f}<br>"
                f"<b>Risk Score: {r.fraud_risk_score:.1f} ({tier_label})</b><br>"
                f"<i>Click dot to inspect across all charts</i>"
            ),
            "p3_masked": f"<b>{r.masked_id}</b> ({r.speed.upper()})<br>Elo: {r.max_elo}<br>Risk Score: <b>{r.fraud_risk_score:.1f}</b>",
            "p3_unmasked": f"<b>{r.player}</b> ({r.speed.upper()})<br>Elo: {r.max_elo}<br>Risk Score: <b>{r.fraud_risk_score:.1f}</b>",
        }

    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[
            [{"colspan": 2}, None],
            [{"colspan": 2}, None],
            [{"type": "xy"}, {"type": "xy"}],
        ],
        column_widths=[0.62, 0.38],
        row_heights=[0.35, 0.28, 0.37],
        vertical_spacing=0.105,
        horizontal_spacing=0.07,
        subplot_titles=(
            "1. Engine Signature Detection: Move Accuracy vs. Clock Variability (Click a Dot)",
            "2. Move-Time Distribution: Baselines vs. Selected Player (Rapid / Blitz)",
            "3. Fraud Risk Score by Cohort & Speed",
            "4. Total Game Accuracy Average by Cohort"
        )
    )

    fig.update_annotations(
        yshift=12,
        font=dict(size=15.5, color="#F9FAFB"),
        selector=dict(xref="paper")
    )

    for ann in fig.layout.annotations:
        if ann.text == "2. Move-Time Distribution: Baselines vs. Selected Player (Rapid / Blitz)":
            ann.name = "p2_title"
            ann.text = "2. Move-Time Distribution: RAPID Baselines vs. Selected Player"

    fig.add_annotation(
        name="player_acc_badge",
        xref="x4",
        yref="y4",
        x=0,
        y=0,
        text="",
        visible=False,
        showarrow=True,
        arrowhead=2,
        arrowsize=1.1,
        arrowwidth=1.8,
        arrowcolor=INTERACTION_COLOR,
        ax=0,
        ay=-32,
        bgcolor="#111827",
        bordercolor=INTERACTION_COLOR,
        borderwidth=1.8,
        borderpad=5,
        font=dict(size=11.5, color="#F9FAFB")
    )

    cp_cutoff = 35.0
    cv_cutoff = 0.75
    x_max = max(120.0, float(df_players["scatter_cp_loss"].max()) * 1.08)
    max_cv_val = float(df_players["time_cv"].max()) if "time_cv" in df_players.columns and not df_players.empty else 2.5
    y_max = max(2.55, round(max_cv_val * 1.05, 2))

    zones = [
        dict(
            x0=0, x1=cp_cutoff, y0=0, y1=cv_cutoff,
            fill="rgba(226, 33, 28, 0.16)",
            label="ENGINE SIGNATURE ZONE<br>(Low CP Loss + Flat Clock)",
            tx=cp_cutoff / 2, ty=0.14, color="#F9FAFB"
        ),
        dict(
            x0=0, x1=cp_cutoff, y0=cv_cutoff, y1=y_max,
            fill="rgba(246, 180, 14, 0.11)",
            label="SELECTIVE ENGINE / DEEP CALC<br>(High Accuracy + Time Spikes)",
            tx=cp_cutoff / 2, ty=y_max * 0.91, color="#F6B40E"
        ),
        dict(
            x0=cp_cutoff, x1=x_max, y0=0, y1=cv_cutoff,
            fill="rgba(116, 172, 223, 0.11)",
            label="MECHANICAL / IMPULSIVE PACING<br>(Flat Clock + Human Error Rate)",
            tx=(cp_cutoff + x_max) / 2, ty=0.14, color="#74ACDF"
        ),
        dict(
            x0=cp_cutoff, x1=x_max, y0=cv_cutoff, y1=y_max,
            fill="rgba(106, 167, 70, 0.09)",
            label="ORGANIC HUMAN ZONE<br>(Natural Accuracy + Adaptive Clock)",
            tx=(cp_cutoff + x_max) / 2, ty=y_max * 0.91, color="#6AA746"
        ),
    ]

    for z in zones:
        fig.add_shape(
            type="rect",
            x0=z["x0"], x1=z["x1"], y0=z["y0"], y1=z["y1"],
            fillcolor=z["fill"],
            line=dict(width=0),
            layer="below",
            row=1, col=1
        )
        fig.add_annotation(
            x=z["tx"], y=z["ty"],
            text=z["label"],
            showarrow=False,
            font=dict(size=11.5, color=z["color"]),
            row=1, col=1
        )

    fig.add_shape(
        type="line",
        x0=cp_cutoff, x1=cp_cutoff, y0=0, y1=y_max,
        line=dict(color="rgba(249, 250, 251, 0.25)", width=1.2, dash="dash"),
        layer="below",
        row=1, col=1
    )
    fig.add_shape(
        type="line",
        x0=0, x1=x_max, y0=cv_cutoff, y1=cv_cutoff,
        line=dict(color="rgba(249, 250, 251, 0.25)", width=1.2, dash="dash"),
        layer="below",
        row=1, col=1
    )

    # panel 1 (row 1, full width): engine signature scatter
    for cohort in ["control_0", "suspect_0", "cheater_1"]:
        sub = df_players[df_players["cohort"] == cohort]
        if sub.empty:
            continue

        hover_text = [
            hover_map[f"{str(r.player).lower()}|{str(r.speed).lower()}"]["p1_masked"]
            for r in sub.itertuples()
        ]

        fig.add_trace(
            go.Scatter(
                x=sub["scatter_cp_loss"],
                y=sub["time_cv"],
                mode="markers",
                name=LABELS[cohort],
                legendgroup=cohort,
                customdata=np.column_stack([sub["player"], sub["speed"], sub["masked_id"]]),
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(
                    size=sub["fraud_risk_score"] * 0.25 + 10,
                    color=PALETTE[cohort],
                    opacity=0.90,
                    line=dict(width=1.1, color="#111827")
                )
            ),
            row=1, col=1
        )

    p1_x_title = (
        "Best-3 Games Avg CP Loss (Lower = Engine-Like)"
        if scatter_cp_col == "peak3_cp_loss"
        else "Average CP Loss (Lower = Engine-Like)"
    )
    fig.update_xaxes(
        title_text=p1_x_title,
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        automargin=True,
        range=[0, x_max],
        row=1, col=1,
        gridcolor="#374151"
    )

    # panel 2 (row 2, full width): separate move-time distributions for rapid and blitz
    speed_baselines = build_speed_time_baselines(df_moves)
    p2_trace_indices = {}
    p2_shape_indices = {}
    p2_ann_indices = {}

    for speed in ["rapid", "blitz"]:
        is_default = (speed == "rapid")
        spd_info = speed_baselines.get(
            speed,
            {"cohorts": {}, "x_max": 35, "y_max": 24.0, "y_peak": 0.0, "base_summary_html": ""}
        )
        y_max_s = spd_info["y_max"]
        y_peak_s = spd_info["y_peak"]
        p2_trace_indices[speed] = {}

        for cohort in ["control_0", "cheater_1"]:
            c_data = spd_info["cohorts"].get(cohort)
            if not c_data:
                continue
            fig.add_trace(
                go.Scatter(
                    x=c_data["x"],
                    y=c_data["y"],
                    mode="lines",
                    name=f"{LABELS[cohort]} ({speed.upper()})",
                    legendgroup=cohort,
                    showlegend=False,
                    visible=is_default,
                    customdata=c_data["customdata"],
                    line=dict(color=PALETTE[cohort], width=2.8, shape="spline", smoothing=0.55),
                    fill="tozeroy",
                    fillcolor=FILL_PALETTE[cohort],
                    hovertemplate=(
                        f"<b>{LABELS[cohort]} ({speed.upper()})</b><br>"
                        "Window: %{customdata[0]:.0f}-%{customdata[1]:.0f}s<br>"
                        "Share of Moves: <b>%{y:.1f}%</b><extra></extra>"
                    )
                ),
                row=2, col=1
            )
            p2_trace_indices[speed][cohort] = len(fig.data) - 1

        ctrl_info = spd_info["cohorts"].get("control_0", {})
        cht_info = spd_info["cohorts"].get("cheater_1", {})
        ctrl_med = ctrl_info.get("median")
        cht_med = cht_info.get("median")

        meds_equal = (
            ctrl_med is not None
            and cht_med is not None
            and abs(ctrl_med - cht_med) < 0.25
        )

        shape_ids = []
        ann_ids = []

        if meds_equal and y_peak_s > 0:
            y_shared_top = y_max_s * 0.84
            fig.add_shape(
                type="line",
                x0=ctrl_med, x1=ctrl_med, y0=0, y1=y_shared_top,
                visible=is_default,
                line=dict(color="rgba(249, 250, 251, 0.42)", width=1.6, dash="dash"),
                row=2, col=1
            )
            shape_ids.append(len(fig.layout.shapes) - 1)

            fig.add_annotation(
                x=ctrl_med, y=y_shared_top,
                text=f"Shared Med: {ctrl_med:.2f}s",
                visible=is_default,
                showarrow=False,
                xanchor="left",
                xshift=6,
                bgcolor="rgba(17, 24, 39, 0.92)",
                bordercolor="#4B5563",
                borderwidth=1,
                borderpad=3,
                font=dict(size=11, color="#E5E7EB"),
                row=2, col=1
            )
            ann_ids.append(len(fig.layout.annotations) - 1)
        else:
            if ctrl_med is not None and y_peak_s > 0:
                y_ctrl_top = y_max_s * 0.82
                fig.add_shape(
                    type="line",
                    x0=ctrl_med, x1=ctrl_med, y0=0, y1=y_ctrl_top,
                    visible=is_default,
                    line=dict(color=PALETTE["control_0"], width=1.6, dash="dash"),
                    row=2, col=1
                )
                shape_ids.append(len(fig.layout.shapes) - 1)

                fig.add_annotation(
                    x=ctrl_med, y=y_ctrl_top,
                    text=f"Legit Med: {ctrl_med:.2f}s",
                    visible=is_default,
                    showarrow=False,
                    xanchor="left",
                    xshift=6,
                    bgcolor="rgba(17, 24, 39, 0.92)",
                    bordercolor=PALETTE["control_0"],
                    borderwidth=1,
                    borderpad=3,
                    font=dict(size=11, color="#6AA746"),
                    row=2, col=1
                )
                ann_ids.append(len(fig.layout.annotations) - 1)

            if cht_med is not None and y_peak_s > 0:
                y_cht_top = y_max_s * 0.64
                fig.add_shape(
                    type="line",
                    x0=cht_med, x1=cht_med, y0=0, y1=y_cht_top,
                    visible=is_default,
                    line=dict(color=PALETTE["cheater_1"], width=1.6, dash="dash"),
                    row=2, col=1
                )
                shape_ids.append(len(fig.layout.shapes) - 1)

                fig.add_annotation(
                    x=cht_med, y=y_cht_top,
                    text=f"Cheater Med: {cht_med:.2f}s",
                    visible=is_default,
                    showarrow=False,
                    xanchor="left",
                    xshift=6,
                    bgcolor="rgba(17, 24, 39, 0.92)",
                    bordercolor=PALETTE["cheater_1"],
                    borderwidth=1,
                    borderpad=3,
                    font=dict(size=11, color="#E2211C"),
                    row=2, col=1
                )
                ann_ids.append(len(fig.layout.annotations) - 1)

        if spd_info.get("base_summary_html"):
            fig.add_annotation(
                name=f"p2_stats_{speed}",
                xref="x2 domain",
                yref="y2 domain",
                x=0.985,
                y=0.93,
                xanchor="right",
                yanchor="top",
                align="left",
                text=spd_info["base_summary_html"],
                visible=is_default,
                showarrow=False,
                bgcolor="rgba(17, 24, 39, 0.92)",
                bordercolor="#374151",
                borderwidth=1,
                borderpad=6,
                font=dict(size=11, color="#F9FAFB")
            )
            ann_ids.append(len(fig.layout.annotations) - 1)

        p2_shape_indices[speed] = shape_ids
        p2_ann_indices[speed] = ann_ids

    y_max_p2 = speed_baselines.get("rapid", {}).get("y_max", 24.0)

    # panel 3 (row 3, left): fraud risk score by cohort & speed
    active_cohorts = [c for c in ["control_0", "suspect_0", "cheater_1"] if not df_players[df_players["cohort"] == c].empty]
    offsets = np.linspace(-0.22, 0.22, len(active_cohorts)) if len(active_cohorts) > 1 else [0.0]
    cohort_offset_map = dict(zip(active_cohorts, offsets))
    speed_base_map = {"rapid": 1.0, "blitz": 2.0}

    rng = np.random.default_rng(42)
    df_players["box_x"] = (
        df_players["speed"].str.lower().map(speed_base_map)
        + df_players["cohort"].map(cohort_offset_map)
        + rng.uniform(-0.04, 0.04, size=len(df_players))
    )

    fig.add_vline(
        x=1.5,
        line_dash="solid",
        line_width=1.5,
        line_color="#4B5563",
        row=3, col=1
    )
    fig.add_annotation(
        x=1.0, y=105,
        text="<b>RAPID</b>",
        showarrow=False,
        font=dict(size=11.5, color="#F9FAFB"),
        bgcolor="#273449",
        bordercolor="#374151",
        borderwidth=1,
        borderpad=3,
        row=3, col=1
    )
    fig.add_annotation(
        x=2.0, y=105,
        text="<b>BLITZ</b>",
        showarrow=False,
        font=dict(size=11.5, color="#F9FAFB"),
        bgcolor="#273449",
        bordercolor="#374151",
        borderwidth=1,
        borderpad=3,
        row=3, col=1
    )

    for cohort in active_cohorts:
        sub = df_players[df_players["cohort"] == cohort]
        base_x = sub["speed"].str.lower().map(speed_base_map) + cohort_offset_map[cohort]

        fig.add_trace(
            go.Box(
                x=base_x,
                y=sub["fraud_risk_score"],
                name=LABELS[cohort],
                legendgroup=cohort,
                showlegend=False,
                width=0.16 if len(active_cohorts) == 3 else 0.22,
                boxpoints=False,
                hoverinfo="skip",
                fillcolor=FILL_PALETTE[cohort],
                line=dict(color=PALETTE[cohort], width=1.6)
            ),
            row=3, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=sub["box_x"],
                y=sub["fraud_risk_score"],
                mode="markers",
                name=LABELS[cohort],
                legendgroup=cohort,
                showlegend=False,
                customdata=np.column_stack([sub["player"], sub["speed"], sub["masked_id"]]),
                text=[
                    hover_map[f"{str(r.player).lower()}|{str(r.speed).lower()}"]["p3_masked"]
                    for r in sub.itertuples()
                ],
                hovertemplate="%{text}<extra></extra>",
                marker=dict(color=PALETTE[cohort], size=7, opacity=0.9, line=dict(width=0.8, color="#111827"))
            ),
            row=3, col=1
        )

    fig.add_hline(y=75, line_dash="dash", line_color="#E2211C", annotation_text="HIGH RISK (75)", row=3, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#F6B40E", annotation_text="SUSPICIOUS (50)", row=3, col=1)

    fig.add_shape(
        type="line",
        x0=1.5, x1=1.5,
        y0=0, y1=1,
        yref="y3 domain",
        line=dict(color="#111827", width=6),
        row=3, col=1
    )

    # panel 4 (row 3, right): game-level accuracy average across cohorts
    cohort_acc_map = build_cohort_game_accuracy(df_moves, df_players)
    cohort_counts_map = (
        df_players.groupby("cohort")["player"].nunique().to_dict()
        if "cohort" in df_players.columns and "player" in df_players.columns
        else {}
    )
    short_labels = {"control_0": "Legit", "suspect_0": "Suspect", "cheater_1": "Cheater"}
    bar_cohorts = [c for c in ["control_0", "suspect_0", "cheater_1"] if cohort_acc_map.get(c, {}).get("games_n", 0) > 0]
    if not bar_cohorts:
        bar_cohorts = ["control_0", "cheater_1"]

    bar_x = [short_labels[c] for c in bar_cohorts]
    bar_y = [cohort_acc_map.get(c, {}).get("avg_pct", 0.0) for c in bar_cohorts]
    bar_games = [cohort_acc_map.get(c, {}).get("games_n", 0) for c in bar_cohorts]
    bar_players = [cohort_counts_map.get(c, 0) for c in bar_cohorts]
    bar_colors = [PALETTE[c] for c in bar_cohorts]

    fig.add_trace(
        go.Bar(
            x=bar_x,
            y=bar_y,
            width=0.46,
            name="Cohort Game Accuracy Avg",
            showlegend=False,
            customdata=np.column_stack([bar_games, bar_players]),
            text=[f"<b>{v:.1f}%</b>" for v in bar_y],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(size=12, color="#F9FAFB"),
            marker=dict(color=bar_colors, line=dict(width=1.2, color="#111827")),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Game Accuracy Avg: <b>%{y:.2f}%</b><br>"
                "Sample: <b>%{customdata[0]} Games</b> (%{customdata[1]} players)"
                "<extra></extra>"
            )
        ),
        row=3, col=2
    )

    for x_val, y_val, g_val, p_val in zip(bar_x, bar_y, bar_games, bar_players):
        player_word = "Player" if p_val == 1 else "Players"
        fig.add_annotation(
            x=x_val,
            y=y_val,
            text=f"{g_val} Games | {p_val} {player_word}",
            showarrow=False,
            yshift=8,
            font=dict(size=11.5, color="#D1D5DB"),
            row=3, col=2
        )

    # dedicated highlight traces updated dynamically via JS on click
    fig.add_trace(
        go.Scatter(
            x=[], y=[],
            mode="markers",
            name="Selected Player (Scatter)",
            showlegend=False,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                size=24,
                color="rgba(116, 172, 223, 0.22)",
                line=dict(width=3, color=INTERACTION_COLOR)
            )
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=[], y=[],
            mode="lines",
            name="Selected Player (Clock)",
            visible=False,
            showlegend=False,
            line=dict(color=INTERACTION_COLOR, width=3.2, shape="spline", smoothing=0.55),
            hovertemplate="<b>Selected Player</b><br>Second: %{x:.1f}s<br>Share: <b>%{y:.1f}%</b><extra></extra>"
        ),
        row=2, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=[], y=[],
            mode="markers",
            name="Selected Player (Box)",
            showlegend=False,
            hoverinfo="skip",
            marker=dict(
                symbol="circle-open",
                size=16,
                line=dict(width=3, color=INTERACTION_COLOR)
            )
        ),
        row=3, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=[], y=[],
            mode="markers",
            name="Selected Player (Game Acc)",
            visible=False,
            showlegend=False,
            marker=dict(
                symbol="diamond",
                size=18,
                color=INTERACTION_COLOR,
                line=dict(width=2.5, color="#111827")
            ),
            hovertemplate="%{text}<extra></extra>"
        ),
        row=3, col=2
    )

    # native Rapid / Blitz toggle positioned cleanly above Chart 2
    rapid_trace_ids = [p2_trace_indices["rapid"][c] for c in ["control_0", "cheater_1"] if c in p2_trace_indices["rapid"]]
    blitz_trace_ids = [p2_trace_indices["blitz"][c] for c in ["control_0", "cheater_1"] if c in p2_trace_indices["blitz"]]
    all_p2_trace_ids = rapid_trace_ids + blitz_trace_ids

    rapid_vis = [True] * len(rapid_trace_ids) + [False] * len(blitz_trace_ids)
    blitz_vis = [False] * len(rapid_trace_ids) + [True] * len(blitz_trace_ids)

    rapid_layout_args = {
        "xaxis2.range": [0, speed_baselines.get("rapid", {}).get("x_max", 35)],
        "yaxis2.range": [0, speed_baselines.get("rapid", {}).get("y_max", 24.0)],
    }
    blitz_layout_args = {
        "xaxis2.range": [0, speed_baselines.get("blitz", {}).get("x_max", 20)],
        "yaxis2.range": [0, speed_baselines.get("blitz", {}).get("y_max", 24.0)],
    }

    p2_title_idx = next(
        (i for i, a in enumerate(fig.layout.annotations) if getattr(a, "name", None) == "p2_title"),
        None
    )
    if p2_title_idx is not None:
        rapid_layout_args[f"annotations[{p2_title_idx}].text"] = (
            "2. Move-Time Distribution: RAPID Baselines vs. Selected Player"
        )
        blitz_layout_args[f"annotations[{p2_title_idx}].text"] = (
            "2. Move-Time Distribution: BLITZ Baselines vs. Selected Player"
        )

    for i in p2_shape_indices.get("rapid", []):
        rapid_layout_args[f"shapes[{i}].visible"] = True
        blitz_layout_args[f"shapes[{i}].visible"] = False
    for i in p2_shape_indices.get("blitz", []):
        rapid_layout_args[f"shapes[{i}].visible"] = False
        blitz_layout_args[f"shapes[{i}].visible"] = True

    for i in p2_ann_indices.get("rapid", []):
        rapid_layout_args[f"annotations[{i}].visible"] = True
        blitz_layout_args[f"annotations[{i}].visible"] = False
    for i in p2_ann_indices.get("blitz", []):
        rapid_layout_args[f"annotations[{i}].visible"] = False
        blitz_layout_args[f"annotations[{i}].visible"] = True

    fig.update_layout(
        template="plotly_dark",
        autosize=True,
        paper_bgcolor="#111827",
        plot_bgcolor="#253244",
        font=dict(size=12, color="#F9FAFB"),
        title=dict(
            text="<b>Chess Fair-Play Anomaly Detection: Interactive Diagnostics</b>",
            font=dict(size=23, color="#F9FAFB"),
            x=0.01,
            y=0.992,
            yanchor="top"
        ),
        height=1460,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.045,
            xanchor="right",
            x=1.0,
            font=dict(size=12, color="#F9FAFB"),
            bgcolor="rgba(39, 52, 73, 0.9)",
            bordercolor="#374151",
            borderwidth=1
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                active=0,
                x=1.0,
                xanchor="right",
                y=0.638,
                yanchor="bottom",
                bgcolor="#1F2937",
                bordercolor="#74ACDF",
                borderwidth=1.2,
                font=dict(size=12, color="#F9FAFB"),
                buttons=[
                    dict(label="Rapid", method="update", args=[{"visible": rapid_vis}, rapid_layout_args, all_p2_trace_ids]),
                    dict(label="Blitz", method="update", args=[{"visible": blitz_vis}, blitz_layout_args, all_p2_trace_ids]),
                ]
            )
        ],
        margin=dict(t=145, b=38, l=52, r=28)
    )

    fig.update_xaxes(
        title_text="Best-3 Games Avg CP Loss (Lower = Engine-Like)",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        automargin=True,
        range=[0, x_max],
        row=1, col=1,
        gridcolor="#374151"
    )
    fig.update_yaxes(
        title_text="Move-Time CV (Lower = Robotic Pacing)",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        automargin=True,
        range=[0, y_max],
        row=1, col=1,
        gridcolor="#374151"
    )

    fig.update_xaxes(
        title_text="Move Time (Seconds)",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        automargin=True,
        range=[0, speed_baselines.get("rapid", {}).get("x_max", 35)],
        row=2, col=1,
        gridcolor="#374151"
    )
    fig.update_yaxes(
        title_text="Move Share (%)",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        ticksuffix="%",
        automargin=True,
        range=[0, y_max_p2],
        row=2, col=1,
        gridcolor="#374151"
    )

    fig.update_xaxes(
        title_text="Cohort & Speed",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        automargin=True,
        showticklabels=False,
        row=3, col=1,
        gridcolor="#374151"
    )
    fig.update_yaxes(
        title_text="Fraud Risk Score (0-100)",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        automargin=True,
        range=[0, 114],
        row=3, col=1,
        gridcolor="#374151"
    )

    max_player_acc = float(df_players["top1_pct"].max()) if "top1_pct" in df_players.columns and not df_players.empty else 0.0
    reference_max = max(bar_y + [max_player_acc, 65.0])

    if reference_max >= 85.0:
        y_max_p4 = min(103.0, reference_max * 1.03)
    else:
        y_max_p4 = max(80.0, reference_max * 1.20)

    fig.update_xaxes(
        title_text="Cohort",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        automargin=True,
        row=3, col=2,
        gridcolor="#374151",
        gridwidth=2.5,
        showline=True,
        linewidth=2.5,
        linecolor="#4B5563"
    )
    fig.update_yaxes(
        title_text="Game Accuracy Avg (%)",
        title_font=dict(size=12),
        tickfont=dict(size=11.5),
        ticksuffix="%",
        automargin=True,
        range=[0, y_max_p4],
        dtick=20 if y_max_p4 >= 80 else None,
        row=3, col=2,
        gridcolor="#374151",
        gridwidth=2.5,
        showline=True,
        linewidth=2.5,
        linecolor="#4B5563"
    )

    kpis = build_summary_kpis(df_players, df_moves)
    plotly_div = fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        config={
            "responsive": True,
            "displaylogo": False,
        }
    )
    players_json = df_players.sort_values(by="fraud_risk_score", ascending=False).to_json(orient="records")
    hover_map_json = json.dumps(hover_map)
    time_curves_json = json.dumps(build_player_time_curves(df_moves))
    cohort_acc_json = json.dumps(cohort_acc_map)

    final_html = (
        HTML_SHELL
        .replace("__KPI_GAMES__", kpis["total_games"])
        .replace("__KPI_MOVES__", kpis["total_moves"])
        .replace("__KPI_PROFILES__", str(kpis["total_profiles"]))
        .replace("__KPI_PLAYERS__", str(kpis["unique_players"]))
        .replace("__KPI_CHEATER_RECALL__", kpis["cheater_recall_pct"])
        .replace("__KPI_CHEATER_SUB__", kpis["cheater_sub"])
        .replace("__KPI_SUSPECT_RATE__", kpis["suspect_high_pct"])
        .replace("__KPI_SUSPECT_SUB__", kpis["suspect_sub"])
        .replace("__KPI_CONTROL_FPR__", kpis["control_fpr_pct"])
        .replace("__KPI_CONTROL_SUB__", kpis["control_sub"])
        .replace("__PLOTLY_DIV__", plotly_div)
        .replace("__PLAYERS_JSON__", players_json)
        .replace("__HOVER_MAP_JSON__", hover_map_json)
        .replace("__TIME_CURVES_JSON__", time_curves_json)
        .replace("__COHORT_ACC_JSON__", cohort_acc_json)
        .replace("__BASE_Y2_MAX__", str(y_max_p2))
        .replace("__SPEED_BASELINES_JSON__", json.dumps(speed_baselines))
        .replace("__P2_TRACES_JSON__", json.dumps(p2_trace_indices))
        .replace("__P2_SHAPES_JSON__", json.dumps(p2_shape_indices))
        .replace("__P2_ANNS_JSON__", json.dumps(p2_ann_indices))
    )

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(final_html)

    print(f"[OK] Interactive dashboard saved to {OUT_HTML}")
    webbrowser.open(f"file://{os.path.abspath(OUT_HTML)}")


# ==============================================================================
# 3. MAIN
# ==============================================================================

def main():
    df_players, df_moves = load_datasets()
    build_interactive_dashboard(df_players, df_moves)


if __name__ == "__main__":
    main()