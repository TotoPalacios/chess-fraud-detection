import os
import sys
import html
import json
import hashlib
import argparse
import webbrowser
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import (
    DASHBOARD_HTML as _DASHBOARD_HTML,
    MOVES_PARQUET as _MOVES_PARQUET,
    RANKING_CSV as _RANKING_CSV,
    REPORTS_DIR,
)
from chess_fairplay.scoring import (
    extract_top_anomalous_games,
    format_ml_calibration_note,
)


# ==============================================================================
# CONFIGURATION
# ==============================================================================

RANKING_CSV = str(_RANKING_CSV)
MOVES_PARQUET = str(_MOVES_PARQUET)
OUT_HTML = str(_DASHBOARD_HTML)

os.makedirs(REPORTS_DIR, exist_ok=True)

# Unified design system palette
BG_COLOR = "#231F20"
CARD_COLOR = "#231F20"
SEC_SURFACE = "#2E2A2B"
TEXT_PRIMARY = "#F9FAFB"
TEXT_SECONDARY = "#E5E7EB"
BORDER_COLOR = "#374151"
GRID_COLOR = "rgba(55, 65, 81, 0.45)"
INTERACTION_COLOR = "#74ACDF"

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

LABELS = {
    "control_0": "Legit",
    "suspect_0": "Suspects (New +2000 / Spikes)",
    "cheater_1": "Confirmed Cheaters (ToS Closed)",
}

SHORT_LABELS = {
    "control_0": "Legit",
    "suspect_0": "Suspect",
    "cheater_1": "Cheater",
}

CLUSTER_X_MAX = 65.0
CLUSTER_Y_MAX = 2.6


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
        "n_controls": n_controls,
        "n_suspects": n_suspects,
        "n_cheaters": n_cheaters,
        "cheater_recall_pct": f"{cheater_recall_pct:.1f}%",
        "cheater_sub": f"{cheater_flagged}/{n_cheaters} flagged ({cheater_high_pct:.1f}% High Risk)",
        "suspect_high_pct": f"{suspect_high_pct:.1f}%",
        "suspect_sub": f"{suspect_high}/{n_suspects} High Risk | {suspect_mod} Moderate",
        "control_fpr_pct": f"{control_fpr_pct:.1f}%",
        "control_sub": f"{control_flagged}/{n_controls} flagged ({control_high} High Risk | {control_mod} Moderate)",
    }


def build_top_games_map(df_moves: pd.DataFrame, df_players: pd.DataFrame, top_n: int = 5) -> dict:
    """Precompute top-N most anomalous games per (player, speed) using shared scoring logic."""
    if df_moves.empty or "game_id" not in df_moves.columns or "wp_loss" not in df_moves.columns:
        return {}

    work = df_moves.copy()
    if "is_scorable" not in work.columns:
        work["is_scorable"] = 1
    if "is_critical" not in work.columns:
        work["is_critical"] = 0

    if "ref_wp_loss_mean" not in work.columns or "ref_top1_mean" not in work.columns:
        wp_map = {}
        top1_map = {}
        for row in df_players.itertuples(index=False):
            k = (str(row.player).lower(), str(row.speed).lower())
            wp_map[k] = float(getattr(row, "baseline_wp_loss", np.nan))
            top1_map[k] = float(getattr(row, "baseline_top1_pct", np.nan)) / 100.0
        keys = list(zip(work["player"].astype(str).str.lower(), work["speed"].astype(str).str.lower()))
        if "ref_wp_loss_mean" not in work.columns:
            work["ref_wp_loss_mean"] = [wp_map.get(k, np.nan) for k in keys]
        if "ref_top1_mean" not in work.columns:
            work["ref_top1_mean"] = [top1_map.get(k, np.nan) for k in keys]

    top_df = extract_top_anomalous_games(work, top_n=top_n, min_game_moves=6)
    if top_df.empty:
        return {}

    grouped_games: dict[str, list[dict]] = {}
    for row in top_df.itertuples(index=False):
        key = f"{str(row.player).lower()}|{str(row.speed).lower()}"
        grouped_games.setdefault(key, []).append({
            "game_id": str(row.game_id),
            "url": str(row.lichess_url),
            "moves": int(row.scorable_moves),
            "wp": float(row.game_wp_loss),
            "exp_wp": float(row.exp_wp_loss),
            "delta": float(row.wp_loss_delta),
            "top1": float(row.game_top1_pct),
            "exp_top1": float(row.exp_top1_pct),
            "flagged": str(row.flagged_moves),
        })
    return grouped_games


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
            "n": int(len(times)),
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
                f"Avg {ctrl['mean']:.2f}s | Med {ctrl['median']:.2f}s | <=1s: {ctrl['instant_pct']:.1f}% | 4-8s: {ctrl['pause_pct']:.1f}%"
            )
        if cht:
            summary_lines.append(
                f"<span style='color:#E2211C'><b>Cheater ({speed.upper()}):</b></span> "
                f"Avg {cht['mean']:.2f}s | Med {cht['median']:.2f}s | <=1s: {cht['instant_pct']:.1f}% | 4-8s: {cht['pause_pct']:.1f}%"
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
                    "games_n": int(cohort_means[c]["count"]),
                }

    for c in ["control_0", "suspect_0", "cheater_1"]:
        if c not in result and "cohort" in df_players.columns and "top1_pct" in df_players.columns:
            sub = df_players[df_players["cohort"] == c]["top1_pct"].dropna()
            if not sub.empty:
                result[c] = {
                    "avg_pct": round(float(sub.mean()), 2),
                    "games_n": int(len(sub)),
                }
    return result


# ==============================================================================
# 2. SHARED CHART STYLING & HTML APPLICATION SHELL
# ==============================================================================

def _escape_plotly_text(value) -> str:
    """Escape only XML characters (&, <, >) for Plotly SVG hover text and annotations."""
    return html.escape(str(value if value is not None else ""), quote=False)


def _safe_json_for_script(json_str: str) -> str:
    """Escape closing script sequences before injecting JSON into an inline <script> tag."""
    return json_str.replace("</", "<\\/")


def _base_chart_layout(height: int, margin: dict | None = None) -> dict:
    """Return consistent Plotly layout defaults matching the unified dark palette."""
    return dict(
        template="plotly_dark",
        autosize=True,
        height=height,
        paper_bgcolor=CARD_COLOR,
        plot_bgcolor=CARD_COLOR,
        hovermode="closest",
        font=dict(
            family='-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
            size=12,
            color=TEXT_PRIMARY,
        ),
        hoverlabel=dict(
            bgcolor=SEC_SURFACE,
            bordercolor=BORDER_COLOR,
            align="left",
            font=dict(color=TEXT_PRIMARY, size=11.5),
        ),
        margin=margin or dict(t=18, b=48, l=56, r=24),
    )


HTML_SHELL = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Chess Fair-Play Anomaly Detection</title>
<style>
  :root {
    --bg: #231F20;
    --surface: #231F20;
    --surface-2: #2E2A2B;
    --border: #374151;
    --text-primary: #F9FAFB;
    --text-secondary: #E5E7EB;
    --accent: #74ACDF;
    --cheater: #E2211C;
    --suspicious: #F6B40E;
    --legit: #6AA746;
  }

  *, *::before, *::after {
    box-sizing: border-box;
  }

  html {
    font-size: 16px;
    -webkit-text-size-adjust: 100%;
  }

  body {
    margin: 0;
    padding: 0;
    background-color: var(--bg);
    color: var(--text-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.45;
    overflow-x: hidden;
    -webkit-font-smoothing: antialiased;
  }

  button, a, select, .kpi-card {
    cursor: pointer;
  }

  input[type="text"] {
    cursor: text;
  }

  .app-shell {
    max-width: 1580px;
    margin: 0 auto;
    padding: clamp(1rem, 2vw, 1.75rem) clamp(0.9rem, 2.4vw, 2rem) 3rem;
  }

  /* Top Application Header */
  .app-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem 1.5rem;
    padding-bottom: 1.15rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--border);
  }

  .brand-block {
    min-width: 0;
    flex: 1 1 22rem;
  }

  .brand-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent);
    margin-bottom: 0.25rem;
  }

  .brand-title {
    margin: 0;
    font-size: clamp(1.35rem, 2.2vw, 1.8rem);
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--text-primary);
    line-height: 1.2;
  }

  .brand-subtitle {
    margin: 0.3rem 0 0;
    font-size: 0.86rem;
    color: var(--text-secondary);
  }

  .header-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem 0.9rem;
  }

  .btn-control {
    background-color: var(--surface-2);
    color: var(--text-primary);
    border: 1px solid var(--border);
    border-radius: 0.45rem;
    padding: 0.48rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
    transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
  }

  .btn-control:hover {
    border-color: var(--accent);
    color: var(--accent);
  }

  .btn-control.active {
    border-color: var(--accent);
    background-color: rgba(116, 172, 223, 0.16);
    color: var(--accent);
  }

  /* Executive KPI Strip */
  .section-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.65rem;
  }

  .section-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--text-secondary);
  }

  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 15.5rem), 1fr));
    gap: 0.9rem;
    margin-bottom: 1.25rem;
  }

  .kpi-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-top-width: 3px;
    border-radius: 0.65rem;
    padding: 1rem 1.15rem;
    min-width: 0;
    transition: transform 0.14s ease, border-color 0.15s ease, background-color 0.15s ease;
  }

  .kpi-card:hover {
    transform: translateY(-2px);
    border-color: var(--accent);
    background-color: var(--surface-2);
  }

  .kpi-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
  }

  .kpi-card-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
  }

  .kpi-card-hint {
    font-size: 0.68rem;
    color: var(--text-secondary);
    opacity: 0.85;
  }

  .kpi-card-value {
    font-size: clamp(1.4rem, 2.1vw, 1.75rem);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }

  .kpi-card-sub {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.4rem;
    line-height: 1.35;
  }

  /* Chart Cards Grid */
  .charts-stack {
    display: flex;
    flex-direction: column;
    gap: 1.15rem;
  }

  .charts-split {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
    gap: 1.15rem;
    align-items: stretch;
  }

  .chart-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 0.65rem;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    min-width: 0;
  }

  .chart-card-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.65rem 1rem;
    padding: 0.88rem 1.15rem;
    background-color: var(--surface-2);
    border-bottom: 1px solid var(--border);
  }

  .chart-card-titles {
    min-width: 0;
  }

  .chart-card-title {
    margin: 0;
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.3;
  }

  .chart-card-sub {
    margin: 0.18rem 0 0;
    font-size: 0.76rem;
    color: var(--text-secondary);
  }

  .chart-card-body {
    padding: 0.55rem 0.75rem 0.7rem;
    flex: 1 1 auto;
    min-width: 0;
  }

  .plotly-mount {
    width: 100%;
    min-width: 0;
  }

  /* Segmented Switchers (View & Speed) */
  .segmented-toggle {
    display: inline-flex;
    background-color: var(--bg);
    border: 1px solid var(--border);
    border-radius: 0.45rem;
    padding: 0.18rem;
    gap: 0.18rem;
    flex-shrink: 0;
  }

  .seg-btn {
    background: transparent;
    color: var(--text-secondary);
    border: 1px solid transparent;
    border-radius: 0.34rem;
    padding: 0.34rem 0.82rem;
    font-size: 0.76rem;
    font-weight: 600;
    transition: all 0.14s ease;
    white-space: nowrap;
  }

  .seg-btn:hover {
    color: var(--text-primary);
  }

  .seg-btn.active {
    background-color: var(--surface-2);
    color: var(--text-primary);
    border-color: var(--accent);
  }

  /* Chart 1 Interactive Cohort & Outlier Toolbar */
  .p1-toolbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem 1rem;
    padding: 0.62rem 1.15rem;
    background-color: rgba(46, 42, 43, 0.45);
    border-bottom: 1px solid var(--border);
  }

  .cohort-toggle-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.48rem;
  }

  .toolbar-caption {
    font-size: 0.71rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-right: 0.15rem;
  }

  .cohort-pill-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    background-color: var(--surface-2);
    color: var(--text-primary);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.28rem 0.72rem;
    font-size: 0.75rem;
    font-weight: 600;
    transition: opacity 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
    font-variant-numeric: tabular-nums;
  }

  .cohort-pill-btn:hover {
    border-color: var(--accent);
  }

  .cohort-pill-btn.inactive {
    opacity: 0.42;
    background-color: var(--bg);
    text-decoration: line-through;
  }

  .cohort-dot {
    width: 0.56rem;
    height: 0.56rem;
    border-radius: 999px;
    flex-shrink: 0;
  }

  .cohort-count {
    color: var(--text-secondary);
    font-weight: 500;
  }

  .btn-reset-cohorts {
    background: transparent;
    color: var(--accent);
    border: 1px solid rgba(116, 172, 223, 0.55);
    border-radius: 999px;
    padding: 0.25rem 0.65rem;
    font-size: 0.72rem;
    font-weight: 600;
  }

  .btn-reset-cohorts:hover {
    background-color: rgba(116, 172, 223, 0.14);
  }

  .outlier-notice {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background-color: rgba(116, 172, 223, 0.12);
    color: var(--text-primary);
    border: 1px solid rgba(116, 172, 223, 0.45);
    border-radius: 0.4rem;
    padding: 0.28rem 0.7rem;
    font-size: 0.74rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }

  .outlier-notice:hover {
    border-color: var(--accent);
    background-color: rgba(116, 172, 223, 0.20);
  }

  .outlier-notice.neutral {
    background-color: var(--surface-2);
    border-color: var(--border);
    color: var(--text-secondary);
    cursor: default;
  }

  .outlier-notice.neutral:hover {
    border-color: var(--border);
    background-color: var(--surface-2);
  }

  /* Chart 2 Inline Stats Bar */
  .p2-stats-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1.1rem;
    padding: 0.6rem 1.15rem;
    background-color: rgba(46, 42, 43, 0.45);
    border-bottom: 1px solid var(--border);
    font-size: 0.76rem;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
  }

  .p2-stat-chip {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
  }

  .p2-stat-chip strong {
    font-weight: 700;
  }

  /* Player Inspector Panel */
  .inspector-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 0.65rem;
    padding: 1rem 1.2rem;
    margin-top: 1.15rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }

  .inspector-card.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 1px rgba(116, 172, 223, 0.32);
  }

  .inspector-hint {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    color: var(--text-secondary);
    font-size: 0.84rem;
  }

  .hint-dot {
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 999px;
    background-color: var(--accent);
    flex-shrink: 0;
  }

  .inspector-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem 1rem;
    padding-bottom: 0.85rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid var(--border);
  }

  .inspector-title {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem 0.65rem;
    font-size: 0.95rem;
    font-weight: 700;
  }

  .inspector-identity {
    font-size: 1.12rem;
  }

  .inspector-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 11.5rem), 1fr));
    gap: 0.7rem;
  }

  .inspector-kpi-box {
    background-color: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 0.5rem;
    padding: 0.72rem 0.85rem;
    min-width: 0;
  }

  .inspector-kpi-label {
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.28rem;
  }

  .inspector-kpi-val {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
  }

  .inspector-kpi-sub {
    font-size: 0.73rem;
    color: var(--text-secondary);
    margin-top: 0.25rem;
    line-height: 1.35;
  }

  /* Ranking Table Card */
  .table-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 0.65rem;
    margin-top: 1.15rem;
    overflow: hidden;
  }

  .table-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem 1rem;
    padding: 0.95rem 1.2rem;
    background-color: var(--surface-2);
    border-bottom: 1px solid var(--border);
  }

  .table-header-titles h2 {
    margin: 0;
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text-primary);
  }

  .table-header-titles p {
    margin: 0.15rem 0 0;
    font-size: 0.76rem;
    color: var(--text-secondary);
  }

  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
    max-width: 100%;
  }

  input, select {
    background-color: var(--bg);
    color: var(--text-primary);
    border: 1px solid var(--border);
    border-radius: 0.4rem;
    padding: 0.44rem 0.7rem;
    font-size: 0.8rem;
    outline: none;
    transition: border-color 0.15s ease;
  }

  input::placeholder {
    color: var(--text-secondary);
  }

  input:focus, select:focus {
    border-color: var(--accent);
  }

  .count-badge {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text-secondary);
    white-space: nowrap;
    padding-left: 0.25rem;
  }

  .table-wrap {
    width: 100%;
    overflow-x: auto;
    max-height: min(62vh, 36rem);
    overflow-y: auto;
    -webkit-overflow-scrolling: touch;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.81rem;
    text-align: left;
    font-variant-numeric: tabular-nums;
  }

  thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background-color: var(--surface-2);
    color: var(--text-secondary);
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 0.72rem 0.85rem;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }

  thead th:hover {
    color: var(--accent);
  }

  thead th .sort-arrow {
    color: var(--accent);
    margin-left: 0.25rem;
    font-size: 0.68rem;
  }

  tbody tr {
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    transition: background-color 0.12s ease;
  }

  tbody tr:hover {
    background-color: rgba(116, 172, 223, 0.10);
  }

  tbody tr.selected-row {
    background-color: rgba(116, 172, 223, 0.18);
    box-shadow: inset 3px 0 0 var(--accent);
  }

  td {
    padding: 0.58rem 0.85rem;
    white-space: nowrap;
    color: var(--text-primary);
  }

  .score-cell {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
  }

  .score-bar-track {
    width: 3.1rem;
    height: 0.36rem;
    background-color: var(--bg);
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
    flex-shrink: 0;
  }

  .score-bar-fill {
    height: 100%;
    border-radius: 999px;
  }

  a.player-link {
    color: var(--accent);
    text-decoration: none;
    font-weight: 600;
  }

  a.player-link:hover {
    text-decoration: underline;
  }

  .masked-id {
    color: var(--text-primary);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-weight: 600;
  }

  /* Semantic Pills & Cohort Text */
  .pill {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }

  .tier-HIGH_RISK {
    background: rgba(226, 33, 28, 0.20);
    color: var(--text-primary);
    border: 1px solid var(--cheater);
  }

  .tier-MODERATE_SUSPICION {
    background: rgba(246, 180, 14, 0.20);
    color: var(--text-primary);
    border: 1px solid var(--suspicious);
  }

  .tier-NORMAL {
    background: rgba(106, 167, 70, 0.18);
    color: var(--text-primary);
    border: 1px solid var(--legit);
  }

  .pill-interaction {
    background: rgba(116, 172, 223, 0.18);
    color: var(--text-primary);
    border: 1px solid var(--accent);
  }

  .pill-muted {
    background: rgba(229, 231, 235, 0.14);
    color: var(--text-secondary);
    border: 1px solid var(--border);
  }

  .cohort-cheater_1 { color: var(--cheater); font-weight: 600; }
  .cohort-suspect_0 { color: var(--suspicious); font-weight: 600; }
  .cohort-control_0 { color: var(--legit); font-weight: 600; }

  @media (max-width: 1120px) {
    .charts-split {
      grid-template-columns: 1fr;
    }
  }

  @media (max-width: 820px) {
    .controls {
      width: 100%;
    }
    .controls input,
    .controls select {
      flex: 1 1 9.5rem;
    }
  }
</style>
<script>__PLOTLY_JS__</script>
</head>
<body>

<div class="app-shell" id="appShell">
  <header class="app-header">
    <div class="brand-block">
      <div class="brand-eyebrow">Fair-Play Analytics Platform</div>
      <h1 class="brand-title">Chess Fair-Play Anomaly Detection</h1>
      <p class="brand-subtitle">Cross-sectional Stockfish accuracy, move-time consistency, and cohort risk diagnostics</p>
    </div>
    <div class="header-actions">
      <button class="btn-control active" id="maskToggleBtn" onclick="toggleMask()">PII Masking: ON (Anonymized)</button>
    </div>
  </header>

  <div class="section-bar">
    <span class="section-label">Executive Summary - Click Any KPI Card to Filter the Ranking Table</span>
  </div>

  <section class="kpi-strip">
    <div class="kpi-card" style="border-top-color: #74ACDF;" onclick="filterFromKpi('ALL', 'ALL')">
      <div class="kpi-card-top">
        <span class="kpi-card-label">Evaluated Sample Volume</span>
        <span class="kpi-card-hint">Show All</span>
      </div>
      <div class="kpi-card-value">__KPI_GAMES__ Games</div>
      <div class="kpi-card-sub">__KPI_MOVES__ moves | __KPI_PROFILES__ profiles (__KPI_PLAYERS__ players)</div>
    </div>

    <div class="kpi-card" style="border-top-color: #E2211C;" onclick="filterFromKpi('cheater_1', 'ALL')">
      <div class="kpi-card-top">
        <span class="kpi-card-label">Confirmed Cheater Recall</span>
        <span class="kpi-card-hint">Filter Cheaters</span>
      </div>
      <div class="kpi-card-value">__KPI_CHEATER_RECALL__</div>
      <div class="kpi-card-sub">__KPI_CHEATER_SUB__</div>
    </div>

    <div class="kpi-card" style="border-top-color: #F6B40E;" onclick="filterFromKpi('suspect_0', 'HIGH_RISK')">
      <div class="kpi-card-top">
        <span class="kpi-card-label">Active Suspect Flag Rate</span>
        <span class="kpi-card-hint">Filter High Risk</span>
      </div>
      <div class="kpi-card-value">__KPI_SUSPECT_RATE__</div>
      <div class="kpi-card-sub">__KPI_SUSPECT_SUB__</div>
    </div>

    <div class="kpi-card" style="border-top-color: #6AA746;" onclick="filterFromKpi('control_0', 'ALL')">
      <div class="kpi-card-top">
        <span class="kpi-card-label">Control False-Positive Rate</span>
        <span class="kpi-card-hint">Filter Controls</span>
      </div>
      <div class="kpi-card-value">__KPI_CONTROL_FPR__</div>
      <div class="kpi-card-sub">__KPI_CONTROL_SUB__</div>
    </div>
  </section>

  <main class="charts-stack">
    <section class="chart-card">
      <div class="chart-card-header">
        <div class="chart-card-titles">
          <h2 class="chart-card-title">1. Engine Signature Detection: Move Accuracy vs. Clock Variability</h2>
          <p class="chart-card-sub">Click any player dot to inspect across all charts; marker size scales with risk score</p>
        </div>
        <div class="segmented-toggle" role="group" aria-label="Scatter viewport selector">
          <button type="button" class="seg-btn active" id="btnViewCluster" onclick="setScatterView('cluster')">Dense Cluster</button>
          <button type="button" class="seg-btn" id="btnViewFull" onclick="setScatterView('full')">Full View</button>
        </div>
      </div>
      <div class="p1-toolbar">
        <div class="cohort-toggle-group" role="group" aria-label="Toggle cohort visibility in Charts 1 and 3">
          <span class="toolbar-caption">Cohorts (Charts 1 &amp; 3):</span>
          <button type="button" class="cohort-pill-btn" id="toggleCohort-control_0" onclick="toggleCohort('control_0')" aria-pressed="true">
            <span class="cohort-dot" style="background:#6AA746;"></span>
            <span>Legit</span>
            <span class="cohort-count">(__KPI_N_CONTROLS__)</span>
          </button>
          <button type="button" class="cohort-pill-btn" id="toggleCohort-suspect_0" onclick="toggleCohort('suspect_0')" aria-pressed="true">
            <span class="cohort-dot" style="background:#F6B40E;"></span>
            <span>Suspects</span>
            <span class="cohort-count">(__KPI_N_SUSPECTS__)</span>
          </button>
          <button type="button" class="cohort-pill-btn" id="toggleCohort-cheater_1" onclick="toggleCohort('cheater_1')" aria-pressed="true">
            <span class="cohort-dot" style="background:#E2211C;"></span>
            <span>Confirmed Cheaters</span>
            <span class="cohort-count">(__KPI_N_CHEATERS__)</span>
          </button>
          <button type="button" class="btn-reset-cohorts" id="btnResetCohorts" onclick="resetCohorts()" style="display:none;">Show All</button>
        </div>
        <button type="button" class="outlier-notice" id="outlierNotice" onclick="handleOutlierNoticeClick()">__INITIAL_OUTLIER_TEXT__</button>
      </div>
      <div class="chart-card-body">
        <div id="chart1" class="plotly-mount"></div>
      </div>
    </section>

    <section class="chart-card">
      <div class="chart-card-header">
        <div class="chart-card-titles">
          <h2 class="chart-card-title" id="chart2Title">2. Move-Time Distribution: RAPID Baselines vs. Selected Player</h2>
          <p class="chart-card-sub">Comparing per-second decision distributions and median move timing by time control</p>
        </div>
        <div class="segmented-toggle" role="group" aria-label="Time control selector">
          <button type="button" class="seg-btn active" id="btnSpeedRapid" onclick="setClockSpeed('rapid')">Rapid</button>
          <button type="button" class="seg-btn" id="btnSpeedBlitz" onclick="setClockSpeed('blitz')">Blitz</button>
        </div>
      </div>
      <div class="p2-stats-bar" id="p2StatsBar"></div>
      <div class="chart-card-body">
        <div id="chart2" class="plotly-mount"></div>
      </div>
    </section>

    <div class="charts-split">
      <section class="chart-card">
        <div class="chart-card-header">
          <div class="chart-card-titles">
            <h2 class="chart-card-title">3. Fraud Risk Score by Cohort &amp; Speed</h2>
            <p class="chart-card-sub">Distribution quartiles and individual player scores against 50 and 75 risk thresholds</p>
          </div>
        </div>
        <div class="chart-card-body">
          <div id="chart3" class="plotly-mount"></div>
        </div>
      </section>

      <section class="chart-card">
        <div class="chart-card-header">
          <div class="chart-card-titles">
            <h2 class="chart-card-title">4. Total Game Accuracy Average by Cohort</h2>
            <p class="chart-card-sub">Mean game-level Stockfish Top-1 agreement across cohorts</p>
          </div>
        </div>
        <div class="chart-card-body">
          <div id="chart4" class="plotly-mount"></div>
        </div>
      </section>
    </div>
  </main>

  <section class="inspector-card" id="inspectorCard">
    <div class="inspector-hint" id="inspectorHint">
      <span class="hint-dot"></span>
      <span>Click any player dot in Charts 1 or 3 (or any row in the ranking table below) to inspect their signature across all charts.</span>
    </div>
    <div id="inspectorContent" style="display: none;"></div>
  </section>

  <section class="table-card" id="rankingCard">
    <div class="table-header">
      <div class="table-header-titles">
        <h2>5. Player Risk Ranking</h2>
        <p>Click column headers to sort, filter live, or select a row to synchronize charts</p>
      </div>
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
        <button type="button" class="btn-control" onclick="resetFilters()">Reset</button>
        <span class="count-badge" id="rowCount"></span>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th onclick="sortBy('player')">Player <span class="sort-arrow" id="sort-player"></span></th>
            <th onclick="sortBy('cohort')">Cohort <span class="sort-arrow" id="sort-cohort"></span></th>
            <th onclick="sortBy('speed')">Speed <span class="sort-arrow" id="sort-speed"></span></th>
            <th onclick="sortBy('max_elo')">Max Elo <span class="sort-arrow" id="sort-max_elo"></span></th>
            <th onclick="sortBy('moves_analyzed')">Moves <span class="sort-arrow" id="sort-moves_analyzed"></span></th>
            <th onclick="sortBy('avg_cp_loss')">Avg CP Loss <span class="sort-arrow" id="sort-avg_cp_loss"></span></th>
            <th onclick="sortBy('baseline_cp_loss')">Baseline CP <span class="sort-arrow" id="sort-baseline_cp_loss"></span></th>
            <th onclick="sortBy('top1_pct')">Top-1 % <span class="sort-arrow" id="sort-top1_pct"></span></th>
            <th onclick="sortBy('time_cv')">Time CV <span class="sort-arrow" id="sort-time_cv"></span></th>
            <th onclick="sortBy('fraud_risk_score')">Risk Score <span class="sort-arrow" id="sort-fraud_risk_score">&#9660;</span></th>
            <th onclick="sortBy('ml_cheating_prob')" title="__ML_CALIBRATION_NOTE__">ML Prob (50/50) <span class="sort-arrow" id="sort-ml_cheating_prob"></span></th>
            <th onclick="sortBy('risk_tier')">Tier <span class="sort-arrow" id="sort-risk_tier"></span></th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>
  </section>
</div>

<script>
  const FIG1_SPEC = __FIG1_JSON__;
  const FIG2_SPEC = __FIG2_JSON__;
  const FIG3_SPEC = __FIG3_JSON__;
  const FIG4_SPEC = __FIG4_JSON__;

  const RAW_DATA = __PLAYERS_JSON__;
  const HOVER_MAP = __HOVER_MAP_JSON__;
  const TIME_CURVES = __TIME_CURVES_JSON__;
  const TOP_GAMES = __TOP_GAMES_JSON__;
  const COHORT_GAME_ACCURACY = __COHORT_ACC_JSON__;
  const BASE_Y2_MAX = __BASE_Y2_MAX__;
  const SPEED_BASELINES = __SPEED_BASELINES_JSON__;
  const P1_VIEWS = __P1_VIEWS_JSON__;
  const P1_COHORT_TRACES = __P1_COHORT_TRACES_JSON__;
  const P1_ZONE_ANNS = __P1_ZONE_ANNS_JSON__;
  const P2_TRACES = __P2_TRACES_JSON__;
  const P2_SHAPES = __P2_SHAPES_JSON__;
  const P2_ANNS = __P2_ANNS_JSON__;
  const P3_COHORT_TRACES = __P3_COHORT_TRACES_JSON__;
  const ML_CALIBRATION_NOTE = __ML_CALIBRATION_NOTE_JSON__;

  const PLOT_CONFIG = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d"]
  };

  const COHORT_LABELS = {
    suspect_0: "Suspect",
    cheater_1: "Cheater",
    control_0: "Legit"
  };

  const TIER_COLORS = {
    HIGH_RISK: "#E2211C",
    MODERATE_SUSPICION: "#F6B40E",
    NORMAL: "#6AA746"
  };

  const P2_TITLES = {
    rapid: "2. Move-Time Distribution: RAPID Baselines vs. Selected Player",
    blitz: "2. Move-Time Distribution: BLITZ Baselines vs. Selected Player"
  };

  let sortCol = "fraud_risk_score";
  let sortAsc = false;
  let selectedKey = null;
  let maskEnabled = true;
  let activeScatterView = "cluster";
  let activeClockSpeed = "rapid";
  let resizeTimer = null;

  const visibleCohorts = {
    control_0: true,
    suspect_0: true,
    cheater_1: true
  };

  function fmtNum(val, digits) {
    if (val == null || val === "") return "-";
    const n = Number(val);
    return Number.isFinite(n) ? n.toFixed(digits) : "-";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function escapePlotlyText(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function getDisplayName(record) {
    return maskEnabled ? record.masked_id : record.player;
  }

  function getSelectedRecord() {
    if (!selectedKey) return null;
    const [pLower, sLower] = selectedKey.split("|");
    return RAW_DATA.find(
      r => String(r.player).toLowerCase() === pLower && String(r.speed).toLowerCase() === sLower
    ) || null;
  }

  function isOutsideCluster(record) {
    const xBound = P1_VIEWS.cluster.x_range[1];
    const yBound = P1_VIEWS.cluster.y_range[1];
    const xVal = Number(record.scatter_cp_loss ?? record.avg_cp_loss ?? 0);
    const yVal = Number(record.time_cv ?? 0);
    return xVal > xBound || yVal > yBound;
  }

  function updateOutlierNotice() {
    const notice = document.getElementById("outlierNotice");
    if (!notice) return;

    const visibleOutliers = RAW_DATA.filter(r => visibleCohorts[r.cohort] && isOutsideCluster(r));
    const selRec = getSelectedRecord();
    const selOutside = Boolean(selRec && isOutsideCluster(selRec));

    if (activeScatterView === "cluster") {
      const count = visibleOutliers.length;
      if (count > 0 || selOutside) {
        notice.classList.remove("neutral");
        const noun = count === 1 ? "outlier" : "outliers";
        const selNote = selOutside ? " (incl. selected)" : "";
        notice.textContent = `${count} ${noun} outside zoom${selNote} - Switch to Full View`;
      } else {
        notice.classList.add("neutral");
        notice.textContent = "All visible points within Dense Cluster view";
      }
    } else {
      notice.classList.add("neutral");
      notice.textContent = "Showing Full View (all visible points)";
    }
  }

  function handleOutlierNoticeClick() {
    if (activeScatterView === "cluster") {
      setScatterView("full");
    }
  }

  function setScatterView(mode) {
    const target = (mode === "full") ? "full" : "cluster";
    activeScatterView = target;

    const btnCluster = document.getElementById("btnViewCluster");
    const btnFull = document.getElementById("btnViewFull");
    if (btnCluster) btnCluster.classList.toggle("active", target === "cluster");
    if (btnFull) btnFull.classList.toggle("active", target === "full");

    const gd1 = document.getElementById("chart1");
    const viewSpec = P1_VIEWS[target];
    if (gd1 && gd1.data && viewSpec) {
      const patch = {
        "xaxis.range": viewSpec.x_range,
        "yaxis.range": viewSpec.y_range,
        "xaxis.dtick": viewSpec.x_dtick,
        "yaxis.dtick": viewSpec.y_dtick
      };
      Object.entries(P1_ZONE_ANNS).forEach(([zoneKey, annIdx]) => {
        const pos = viewSpec.ann_pos && viewSpec.ann_pos[zoneKey];
        if (pos) {
          patch[`annotations[${annIdx}].x`] = pos[0];
          patch[`annotations[${annIdx}].y`] = pos[1];
        }
      });
      Plotly.relayout(gd1, patch);
    }

    updateOutlierNotice();
  }

  function syncCohortVisibilityUI() {
    let anyHidden = false;
    ["control_0", "suspect_0", "cheater_1"].forEach(cohort => {
      const isVis = Boolean(visibleCohorts[cohort]);
      if (!isVis) anyHidden = true;
      const btn = document.getElementById(`toggleCohort-${cohort}`);
      if (btn) {
        btn.classList.toggle("inactive", !isVis);
        btn.setAttribute("aria-pressed", isVis ? "true" : "false");
      }
    });

    const resetBtn = document.getElementById("btnResetCohorts");
    if (resetBtn) {
      resetBtn.style.display = anyHidden ? "inline-flex" : "none";
    }
  }

  function applyCohortVisibilityToCharts(cohort) {
    const isVis = Boolean(visibleCohorts[cohort]);

    const gd1 = document.getElementById("chart1");
    if (gd1 && gd1.data && P1_COHORT_TRACES[cohort] != null) {
      Plotly.restyle(gd1, { visible: [isVis] }, [P1_COHORT_TRACES[cohort]]);
    }

    const gd3 = document.getElementById("chart3");
    if (gd3 && gd3.data && Array.isArray(P3_COHORT_TRACES[cohort]) && P3_COHORT_TRACES[cohort].length) {
      const traceIds = P3_COHORT_TRACES[cohort];
      Plotly.restyle(gd3, { visible: traceIds.map(() => isVis) }, traceIds);
    }
  }

  function toggleCohort(cohort) {
    if (!(cohort in visibleCohorts)) return;
    visibleCohorts[cohort] = !visibleCohorts[cohort];
    syncCohortVisibilityUI();
    applyCohortVisibilityToCharts(cohort);
    updateOutlierNotice();
  }

  function resetCohorts() {
    ["control_0", "suspect_0", "cheater_1"].forEach(cohort => {
      visibleCohorts[cohort] = true;
      applyCohortVisibilityToCharts(cohort);
    });
    syncCohortVisibilityUI();
    updateOutlierNotice();
  }

  function renderP2StatsBar(speed, selectedRecord = null, curve = null) {
    const bar = document.getElementById("p2StatsBar");
    if (!bar) return;

    const spd = SPEED_BASELINES[speed] || { cohorts: {} };
    const ctrl = spd.cohorts ? spd.cohorts.control_0 : null;
    const cht = spd.cohorts ? spd.cohorts.cheater_1 : null;
    const chips = [];

    if (ctrl) {
      chips.push(
        `<span class="p2-stat-chip"><strong style="color:#6AA746;">Legit (${speed.toUpperCase()}):</strong> ` +
        `Avg ${ctrl.mean.toFixed(2)}s | Med ${ctrl.median.toFixed(2)}s | &le;1s: ${ctrl.instant_pct.toFixed(1)}% | 4-8s: ${ctrl.pause_pct.toFixed(1)}%</span>`
      );
    }
    if (cht) {
      chips.push(
        `<span class="p2-stat-chip"><strong style="color:#E2211C;">Cheater (${speed.toUpperCase()}):</strong> ` +
        `Avg ${cht.mean.toFixed(2)}s | Med ${cht.median.toFixed(2)}s | &le;1s: ${cht.instant_pct.toFixed(1)}% | 4-8s: ${cht.pause_pct.toFixed(1)}%</span>`
      );
    }
    if (selectedRecord && curve) {
      const disp = escapeHtml(getDisplayName(selectedRecord));
      chips.push(
        `<span class="p2-stat-chip"><strong style="color:#74ACDF;">${disp}:</strong> ` +
        `Avg ${curve.mean.toFixed(2)}s | Med ${curve.median.toFixed(2)}s | &le;1s: ${curve.instant_pct.toFixed(1)}% | 4-8s: ${curve.pause_pct.toFixed(1)}%</span>`
      );
    }

    bar.innerHTML = chips.join("");
  }

  function setClockSpeed(speed) {
    const target = (String(speed).toLowerCase() === "blitz") ? "blitz" : "rapid";
    activeClockSpeed = target;

    const btnRapid = document.getElementById("btnSpeedRapid");
    const btnBlitz = document.getElementById("btnSpeedBlitz");
    if (btnRapid) btnRapid.classList.toggle("active", target === "rapid");
    if (btnBlitz) btnBlitz.classList.toggle("active", target === "blitz");

    const titleEl = document.getElementById("chart2Title");
    if (titleEl) titleEl.textContent = P2_TITLES[target];

    const gd2 = document.getElementById("chart2");
    if (!gd2 || !gd2.data) return;

    const allTraceIdx = Object.values(P2_TRACES).flatMap(m => Object.values(m));
    const activeTraceIdx = Object.values(P2_TRACES[target] || {});
    allTraceIdx.forEach(idx => {
      Plotly.restyle(gd2, { visible: [activeTraceIdx.includes(idx)] }, [idx]);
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

    const selRec = getSelectedRecord();
    const selCurve = selectedKey ? TIME_CURVES[selectedKey] : null;
    if (selCurve && selCurve.y && selCurve.y.length) {
      yMax = Math.max(yMax, Math.ceil(Math.max(...selCurve.y) * 1.12));
    }

    renderP2StatsBar(target, selRec, selCurve);

    Plotly.relayout(gd2, {
      ...shapeUpdates,
      ...annUpdates,
      "xaxis.range": [0, spdBase.x_max || 35],
      "yaxis.range": [0, yMax]
    });
  }

  function updatePlotlyHoverText() {
    const pairs = [
      { id: "chart1", field: maskEnabled ? "p1_masked" : "p1_unmasked" },
      { id: "chart3", field: maskEnabled ? "p3_masked" : "p3_unmasked" }
    ];

    pairs.forEach(({ id, field }) => {
      const gd = document.getElementById(id);
      if (!gd || !gd.data) return;

      gd.data.forEach((trace, idx) => {
        if (!trace.customdata || !Array.isArray(trace.customdata) || !trace.customdata.length) return;
        const first = trace.customdata[0];
        if (!Array.isArray(first) || first.length < 2) return;

        const newTexts = trace.customdata.map(cd => {
          const key = `${String(cd[0]).toLowerCase()}|${String(cd[1]).toLowerCase()}`;
          return HOVER_MAP[key] ? HOVER_MAP[key][field] : "";
        });
        Plotly.restyle(gd, { text: [newTexts] }, [idx]);
      });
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

  function resetFilters() {
    document.getElementById("searchInput").value = "";
    document.getElementById("cohortFilter").value = "ALL";
    document.getElementById("speedFilter").value = "ALL";
    document.getElementById("tierFilter").value = "ALL";
    renderTable();
  }

  function selectPlayer(player, speed) {
    const pLower = String(player).toLowerCase();
    const sLower = String(speed).toLowerCase();
    const record = RAW_DATA.find(
      r => String(r.player).toLowerCase() === pLower && String(r.speed).toLowerCase() === sLower
    );
    if (!record) return;

    selectedKey = `${pLower}|${sLower}`;
    if (sLower === "rapid" || sLower === "blitz") {
      setClockSpeed(sLower);
    }

    const curve = TIME_CURVES[selectedKey];
    const displayName = getDisplayName(record);
    const safePlotlyDisplay = escapePlotlyText(displayName);
    const spdObj = SPEED_BASELINES[activeClockSpeed] || { x_max: 35, y_max: BASE_Y2_MAX };
    const baseY2 = spdObj.y_max || BASE_Y2_MAX;

    // Chart 1 highlight (scales proportionally with recalibrated 7-17 px markers)
    const gd1 = document.getElementById("chart1");
    if (gd1 && gd1.data) {
      const idxScatter = gd1.data.findIndex(t => t.name === "Selected Player (Scatter)");
      if (idxScatter !== -1) {
        const scatterX = Number(record.scatter_cp_loss ?? record.peak3_cp_loss ?? record.avg_cp_loss);
        const haloSize = Number(record.fraud_risk_score) * 0.10 + 16;
        Plotly.restyle(gd1, {
          x: [[scatterX]],
          y: [[record.time_cv]],
          text: [[`<b>${safePlotlyDisplay}</b> · ${sLower.toUpperCase()}<br>Risk Score: <b>${Number(record.fraud_risk_score).toFixed(1)}</b>`]],
          "marker.size": [[haloSize]]
        }, [idxScatter]);
      }
    }
    updateOutlierNotice();

    // Chart 2 highlight + stats strip
    renderP2StatsBar(activeClockSpeed, record, curve);
    const gd2 = document.getElementById("chart2");
    if (gd2 && gd2.data) {
      const idxTime = gd2.data.findIndex(t => t.name === "Selected Player (Clock)");
      if (idxTime !== -1) {
        if (curve) {
          const maxCurveY = Math.max(...curve.y, baseY2);
          Plotly.restyle(gd2, {
            x: [curve.x],
            y: [curve.y],
            visible: [true]
          }, [idxTime]);
          Plotly.relayout(gd2, {
            "xaxis.range": [0, spdObj.x_max || 35],
            "yaxis.range": [0, Math.ceil(maxCurveY * 1.12)]
          });
        } else {
          Plotly.restyle(gd2, { x: [[]], y: [[]], visible: [false] }, [idxTime]);
          Plotly.relayout(gd2, {
            "xaxis.range": [0, spdObj.x_max || 35],
            "yaxis.range": [0, baseY2]
          });
        }
      }
    }

    // Chart 3 highlight
    const gd3 = document.getElementById("chart3");
    if (gd3 && gd3.data && record.box_x != null) {
      const idxBox = gd3.data.findIndex(t => t.name === "Selected Player (Box)");
      if (idxBox !== -1) {
        Plotly.restyle(gd3, {
          x: [[Number(record.box_x)]],
          y: [[Number(record.fraud_risk_score)]]
        }, [idxBox]);
      }
    }

    // Chart 4 highlight
    const gd4 = document.getElementById("chart4");
    if (gd4 && gd4.data) {
      const idxAcc = gd4.data.findIndex(t => t.name === "Selected Player (Game Acc)");
      if (idxAcc !== -1) {
        const cohortLabel = COHORT_LABELS[record.cohort] || record.cohort;
        const playerAcc = Number(record.top1_pct ?? 0);
        const badgeText = `Player: <b>${safePlotlyDisplay}</b> | <b>${playerAcc.toFixed(1)}%</b>`;
        Plotly.restyle(gd4, {
          x: [[cohortLabel]],
          y: [[playerAcc]],
          text: [[badgeText]],
          visible: [true]
        }, [idxAcc]);

        const annIdx = (gd4.layout.annotations || []).findIndex(a => a && a.name === "player_acc_badge");
        if (annIdx !== -1) {
          Plotly.relayout(gd4, {
            [`annotations[${annIdx}].x`]: cohortLabel,
            [`annotations[${annIdx}].y`]: playerAcc,
            [`annotations[${annIdx}].text`]: badgeText,
            [`annotations[${annIdx}].visible`]: true
          });
        }
      }
    }

    // Inspector dossier card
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
      ? `Med ${curve.median.toFixed(2)}s | Avg ${curve.mean.toFixed(2)}s | <=1s ${curve.instant_pct.toFixed(1)}% | 4-8s ${curve.pause_pct.toFixed(1)}%`
      : `Avg: ${Number(record.avg_move_time ?? 0).toFixed(2)}s`;
    const tierClean = String(record.risk_tier).replace(/_/g, " ");
    const cohortAvgObj = COHORT_GAME_ACCURACY[record.cohort];
    const cohortAvgText = cohortAvgObj ? `${Number(cohortAvgObj.avg_pct).toFixed(1)}%` : "-";

    const identityHtml = maskEnabled
      ? `<span class="masked-id inspector-identity">${escapeHtml(record.masked_id)}</span><span class="pill pill-muted">PII Masked</span>`
      : `<a class="player-link inspector-identity" href="https://lichess.org/@/${encodeURIComponent(record.player)}" target="_blank" rel="noopener">${escapeHtml(record.player)}</a>`;

    content.innerHTML = `
      <div class="inspector-top">
        <div class="inspector-title">
          ${identityHtml}
          <span class="cohort-${record.cohort}">(${COHORT_LABELS[record.cohort] || escapeHtml(record.cohort)})</span>
          <span class="pill pill-interaction">${sLower.toUpperCase()}</span>
          <span class="pill tier-${record.risk_tier}">${escapeHtml(tierClean)}</span>
        </div>
        <button type="button" class="btn-control" onclick="clearSelection()">Clear Selection</button>
      </div>
      <div class="inspector-kpi-grid">
        <div class="inspector-kpi-box">
          <div class="inspector-kpi-label">Fraud Risk Score</div>
          <div class="inspector-kpi-val">${fmtNum(record.fraud_risk_score, 1)} / 100</div>
          <div class="inspector-kpi-sub" title="${escapeHtml(ML_CALIBRATION_NOTE)}">ML Prob (50/50 cohort, not prevalence): ${record.ml_cheating_prob != null && Number.isFinite(Number(record.ml_cheating_prob)) ? (Number(record.ml_cheating_prob) * 100).toFixed(1) + "%" : "-"} | Z-Acc: ${zAcc} | Z-Top1: ${zTop1}</div>
        </div>
        <div class="inspector-kpi-box">
          <div class="inspector-kpi-label">Max Elo &amp; Sample</div>
          <div class="inspector-kpi-val">${record.max_elo}</div>
          <div class="inspector-kpi-sub">${record.games_analyzed ?? "-"} games (${record.moves_analyzed ?? "-"} moves)</div>
        </div>
        <div class="inspector-kpi-box">
          <div class="inspector-kpi-label">Avg CP Loss</div>
          <div class="inspector-kpi-val">${fmtNum(record.avg_cp_loss, 2)}</div>
          <div class="inspector-kpi-sub">Expected Baseline: ${fmtNum(record.baseline_cp_loss, 2)}</div>
        </div>
        <div class="inspector-kpi-box">
          <div class="inspector-kpi-label">Top-1 Engine Match</div>
          <div class="inspector-kpi-val">${fmtNum(record.top1_pct, 1)}%</div>
          <div class="inspector-kpi-sub">Cohort Game Avg: ${cohortAvgText} | Crit: ${critTop1}</div>
        </div>
        <div class="inspector-kpi-box">
          <div class="inspector-kpi-label">Clock Variability (CV)</div>
          <div class="inspector-kpi-val">${fmtNum(record.time_cv, 3)}</div>
          <div class="inspector-kpi-sub">${medText}</div>
        </div>
      </div>
      ${(() => {
        const tg = TOP_GAMES[selectedKey] || [];
        if (!tg.length) return "";
        const rowsHtml = tg.map((g, idx) => {
          const gameCell = maskEnabled
            ? `<span class="masked-id">Game #${idx + 1} (PII masked)</span>`
            : `<a class="player-link" href="${escapeHtml(g.url)}" target="_blank" rel="noopener">${escapeHtml(g.game_id)}</a>`;
          return `
          <tr>
            <td>${gameCell}</td>
            <td>${g.moves}</td>
            <td>${fmtNum(g.wp, 2)} vs ${fmtNum(g.exp_wp, 2)}</td>
            <td>${fmtNum(g.top1, 1)}% vs ${fmtNum(g.exp_top1, 1)}%</td>
            <td>${escapeHtml(g.flagged || "-")}</td>
          </tr>
        `;
        }).join("");
        return `
          <div style="margin-top:12px;">
            <div class="inspector-kpi-label" style="margin-bottom:6px;">Top ${tg.length} Most Anomalous Games (WP Loss vs. Expected)</div>
            <table style="width:100%;font-size:12px;border-collapse:collapse;">
              <thead>
                <tr>
                  <th style="text-align:left;padding:4px 6px;">Game</th>
                  <th style="text-align:left;padding:4px 6px;">Moves</th>
                  <th style="text-align:left;padding:4px 6px;">WP Loss (Obs vs Exp)</th>
                  <th style="text-align:left;padding:4px 6px;">Top-1 % (Obs vs Exp)</th>
                  <th style="text-align:left;padding:4px 6px;">Flagged Moves</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        `;
      })()}
    `;

    renderTable();
  }

  function clearSelection() {
    selectedKey = null;
    const spdObj = SPEED_BASELINES[activeClockSpeed] || { x_max: 35, y_max: BASE_Y2_MAX };

    const gd1 = document.getElementById("chart1");
    if (gd1 && gd1.data) {
      const idx = gd1.data.findIndex(t => t.name === "Selected Player (Scatter)");
      if (idx !== -1) Plotly.restyle(gd1, { x: [[]], y: [[]] }, [idx]);
    }
    updateOutlierNotice();

    renderP2StatsBar(activeClockSpeed, null, null);
    const gd2 = document.getElementById("chart2");
    if (gd2 && gd2.data) {
      const idx = gd2.data.findIndex(t => t.name === "Selected Player (Clock)");
      if (idx !== -1) {
        Plotly.restyle(gd2, { x: [[]], y: [[]], visible: [false] }, [idx]);
        Plotly.relayout(gd2, {
          "xaxis.range": [0, spdObj.x_max || 35],
          "yaxis.range": [0, spdObj.y_max || BASE_Y2_MAX]
        });
      }
    }

    const gd3 = document.getElementById("chart3");
    if (gd3 && gd3.data) {
      const idx = gd3.data.findIndex(t => t.name === "Selected Player (Box)");
      if (idx !== -1) Plotly.restyle(gd3, { x: [[]], y: [[]] }, [idx]);
    }

    const gd4 = document.getElementById("chart4");
    if (gd4 && gd4.data) {
      const idx = gd4.data.findIndex(t => t.name === "Selected Player (Game Acc)");
      if (idx !== -1) {
        Plotly.restyle(gd4, { x: [[]], y: [[]], visible: [false] }, [idx]);
        const annIdx = (gd4.layout.annotations || []).findIndex(a => a && a.name === "player_acc_badge");
        if (annIdx !== -1) {
          Plotly.relayout(gd4, { [`annotations[${annIdx}].visible`]: false });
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
    document.querySelectorAll("thead th .sort-arrow").forEach(el => { el.textContent = ""; });
    const indicator = document.getElementById("sort-" + col);
    if (indicator) indicator.innerHTML = sortAsc ? "&#9650;" : "&#9660;";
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
      const safePlayerArg = String(r.player).replace(/\\/g, "\\\\").replace(/'/g, "\\'");
      const safeSpeedArg = String(r.speed).replace(/\\/g, "\\\\").replace(/'/g, "\\'");
      const scoreVal = Number(r.fraud_risk_score ?? 0);
      const barColor = TIER_COLORS[r.risk_tier] || "#74ACDF";
      const barWidth = Math.max(0, Math.min(100, scoreVal));

      const playerCell = maskEnabled
        ? `<span class="masked-id">${escapeHtml(r.masked_id)}</span>`
        : `<a class="player-link" href="https://lichess.org/@/${encodeURIComponent(r.player)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">${escapeHtml(r.player)}</a>`;

      return `
        <tr class="${isSelected}" onclick="selectPlayer('${safePlayerArg}', '${safeSpeedArg}')">
          <td>${playerCell}</td>
          <td class="cohort-${r.cohort}">${COHORT_LABELS[r.cohort] || escapeHtml(r.cohort)}</td>
          <td>${escapeHtml(String(r.speed).toUpperCase())}</td>
          <td>${r.max_elo}</td>
          <td>${r.moves_analyzed ?? "-"}</td>
          <td>${fmtNum(r.avg_cp_loss, 2)}</td>
          <td>${fmtNum(r.baseline_cp_loss, 2)}</td>
          <td>${fmtNum(r.top1_pct, 1)}%</td>
          <td>${fmtNum(r.time_cv, 3)}</td>
          <td>
            <div class="score-cell">
              <strong>${scoreVal.toFixed(1)}</strong>
              <span class="score-bar-track"><span class="score-bar-fill" style="width:${barWidth}%;background:${barColor};"></span></span>
            </div>
          </td>
          <td>${r.ml_cheating_prob != null && Number.isFinite(Number(r.ml_cheating_prob)) ? (Number(r.ml_cheating_prob) * 100).toFixed(1) + "%" : "-"}</td>
          <td><span class="pill tier-${r.risk_tier}">${escapeHtml(String(r.risk_tier).replace(/_/g, " "))}</span></td>
        </tr>
      `;
    }).join("");
  }

  function resizeAllCharts() {
    ["chart1", "chart2", "chart3", "chart4"].forEach(id => {
      const el = document.getElementById(id);
      if (el && el.data) {
        Plotly.Plots.resize(el);
      }
    });
  }

  function scheduleResize() {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      requestAnimationFrame(resizeAllCharts);
    }, 90);
  }

  window.addEventListener("load", () => {
    Promise.all([
      Plotly.newPlot("chart1", FIG1_SPEC.data, FIG1_SPEC.layout, PLOT_CONFIG),
      Plotly.newPlot("chart2", FIG2_SPEC.data, FIG2_SPEC.layout, PLOT_CONFIG),
      Plotly.newPlot("chart3", FIG3_SPEC.data, FIG3_SPEC.layout, PLOT_CONFIG),
      Plotly.newPlot("chart4", FIG4_SPEC.data, FIG4_SPEC.layout, PLOT_CONFIG)
    ]).then(() => {
      ["chart1", "chart3"].forEach(id => {
        const gd = document.getElementById(id);
        if (gd && gd.on) {
          gd.on("plotly_click", function(data) {
            if (!data || !data.points || !data.points.length) return;
            const pt = data.points[0];
            if (pt.customdata && Array.isArray(pt.customdata) && pt.customdata.length >= 2) {
              selectPlayer(pt.customdata[0], pt.customdata[1]);
            }
          });
        }
      });

      syncCohortVisibilityUI();
      updateOutlierNotice();
      renderP2StatsBar(activeClockSpeed, null, null);
      renderTable();

      const shell = document.getElementById("appShell");
      if (shell && typeof ResizeObserver !== "undefined") {
        const obs = new ResizeObserver(scheduleResize);
        obs.observe(shell);
      }
      window.addEventListener("resize", scheduleResize, { passive: true });
    });
  });
</script>
</body>
</html>
"""


# ==============================================================================
# 3. INDIVIDUAL PLOTLY FIGURE BUILDERS
# ==============================================================================

def _build_panel1_figure(
    df_players: pd.DataFrame,
    hover_map: dict,
    scatter_cp_col: str,
) -> tuple[go.Figure, dict, dict, dict, int]:
    """Build Chart 1: Engine Signature Detection scatter with Dense Cluster default and Full View toggle."""
    fig = go.Figure()

    cp_cutoff = 35.0
    cv_cutoff = 0.75
    full_x_max = max(120.0, round(float(df_players["scatter_cp_loss"].max()) * 1.08, 1)) if not df_players.empty else 120.0
    max_cv_val = float(df_players["time_cv"].max()) if "time_cv" in df_players.columns and not df_players.empty else 2.6
    full_y_max = max(CLUSTER_Y_MAX, round(max_cv_val * 1.06, 2))

    cluster_x_max = min(CLUSTER_X_MAX, full_x_max)
    cluster_y_max = min(CLUSTER_Y_MAX, full_y_max)

    p1_views = {
        "cluster": {
            "x_range": [0, cluster_x_max],
            "y_range": [0, cluster_y_max],
            "x_dtick": 10,
            "y_dtick": 0.5,
            "ann_pos": {
                "engine": [round(cp_cutoff - 1.0, 2), round(cluster_y_max * 0.025, 3)],
                "selective": [1.2, round(cluster_y_max * 0.965, 3)],
                "mechanical": [round(cluster_x_max - 1.2, 2), round(cluster_y_max * 0.025, 3)],
                "organic": [round(cluster_x_max - 1.2, 2), round(cluster_y_max * 0.965, 3)],
            },
        },
        "full": {
            "x_range": [0, full_x_max],
            "y_range": [0, full_y_max],
            "x_dtick": 20,
            "y_dtick": 1.0,
            "ann_pos": {
                "engine": [round(cp_cutoff - 1.0, 2), round(full_y_max * 0.02, 3)],
                "selective": [1.8, round(full_y_max * 0.965, 3)],
                "mechanical": [round(full_x_max - 2.0, 2), round(full_y_max * 0.02, 3)],
                "organic": [round(full_x_max - 2.0, 2), round(full_y_max * 0.965, 3)],
            },
        },
    }

    # Subtle quadrant shading covering full viewport; primary tint reserved for Engine Signature zone
    zones = [
        dict(
            key="engine",
            x0=0, x1=cp_cutoff, y0=0, y1=cv_cutoff,
            fill="rgba(226, 33, 28, 0.07)",
            label="Engine Signature",
            xanchor="right", yanchor="bottom", color="#E2211C",
        ),
        dict(
            key="selective",
            x0=0, x1=cp_cutoff, y0=cv_cutoff, y1=full_y_max,
            fill="rgba(246, 180, 14, 0.02)",
            label="Selective / Deep Calc",
            xanchor="left", yanchor="top", color="#F6B40E",
        ),
        dict(
            key="mechanical",
            x0=cp_cutoff, x1=full_x_max, y0=0, y1=cv_cutoff,
            fill="rgba(116, 172, 223, 0.02)",
            label="Mechanical Pacing",
            xanchor="right", yanchor="bottom", color=INTERACTION_COLOR,
        ),
        dict(
            key="organic",
            x0=cp_cutoff, x1=full_x_max, y0=cv_cutoff, y1=full_y_max,
            fill="rgba(106, 167, 70, 0.02)",
            label="Organic Human",
            xanchor="right", yanchor="top", color="#6AA746",
        ),
    ]

    p1_zone_anns = {}
    default_ann_pos = p1_views["cluster"]["ann_pos"]
    for z in zones:
        fig.add_shape(
            type="rect",
            x0=z["x0"], x1=z["x1"], y0=z["y0"], y1=z["y1"],
            fillcolor=z["fill"],
            line=dict(width=0),
            layer="below",
        )
        tx, ty = default_ann_pos[z["key"]]
        fig.add_annotation(
            x=tx,
            y=ty,
            text=f"<b>{z['label']}</b>",
            showarrow=False,
            xanchor=z["xanchor"],
            yanchor=z["yanchor"],
            bgcolor="rgba(35, 31, 32, 0.72)",
            borderpad=3,
            font=dict(size=10.5, color=z["color"]),
        )
        p1_zone_anns[z["key"]] = len(fig.layout.annotations) - 1

    # Crisp dashed threshold lines at CP = 35.0 and CV = 0.75
    fig.add_shape(
        type="line",
        x0=cp_cutoff, x1=cp_cutoff, y0=0, y1=full_y_max,
        line=dict(color="rgba(229, 231, 235, 0.32)", width=1.2, dash="dash"),
        layer="below",
    )
    fig.add_shape(
        type="line",
        x0=0, x1=full_x_max, y0=cv_cutoff, y1=cv_cutoff,
        line=dict(color="rgba(229, 231, 235, 0.32)", width=1.2, dash="dash"),
        layer="below",
    )

    # Cohort visual hierarchy: Legit recedes slightly so Suspects and Cheaters stand out
    cohort_marker_style = {
        "control_0": dict(opacity=0.58, line_width=0.8),
        "suspect_0": dict(opacity=0.82, line_width=0.95),
        "cheater_1": dict(opacity=0.88, line_width=1.1),
    }

    p1_cohort_traces = {}
    for cohort in ["control_0", "suspect_0", "cheater_1"]:
        sub = df_players[df_players["cohort"] == cohort]
        if sub.empty:
            continue

        style_cfg = cohort_marker_style[cohort]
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
                showlegend=False,
                customdata=np.column_stack([sub["player"], sub["speed"], sub["masked_id"]]),
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(
                    size=sub["fraud_risk_score"] * 0.10 + 7.0,
                    color=PALETTE[cohort],
                    opacity=style_cfg["opacity"],
                    line=dict(width=style_cfg["line_width"], color=BG_COLOR),
                ),
            )
        )
        p1_cohort_traces[cohort] = len(fig.data) - 1

    # Selected player halo (always independent of cohort visibility toggles)
    fig.add_trace(
        go.Scatter(
            x=[], y=[],
            mode="markers",
            name="Selected Player (Scatter)",
            showlegend=False,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                size=22,
                color="rgba(116, 172, 223, 0.22)",
                line=dict(width=3, color=INTERACTION_COLOR),
            ),
        )
    )

    p1_x_title = (
        "Best-3 Games Avg CP Loss (Lower = Engine-Like)"
        if scatter_cp_col == "peak3_cp_loss"
        else "Average CP Loss (Lower = Engine-Like)"
    )

    layout = _base_chart_layout(height=520, margin=dict(t=18, b=56, l=64, r=24))
    layout["showlegend"] = False
    fig.update_layout(**layout)

    spike_style = dict(
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor="rgba(116, 172, 223, 0.45)",
        spikedash="dot",
    )

    fig.update_xaxes(
        title_text=p1_x_title,
        title_font=dict(size=12, color=TEXT_SECONDARY),
        title_standoff=10,
        tickfont=dict(size=11.5, color=TEXT_SECONDARY),
        range=p1_views["cluster"]["x_range"],
        dtick=p1_views["cluster"]["x_dtick"],
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
        **spike_style,
    )
    fig.update_yaxes(
        title_text="Move-Time CV (Lower = Robotic Pacing)",
        title_font=dict(size=12, color=TEXT_SECONDARY),
        title_standoff=10,
        tickfont=dict(size=11.5, color=TEXT_SECONDARY),
        range=p1_views["cluster"]["y_range"],
        dtick=p1_views["cluster"]["y_dtick"],
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
        **spike_style,
    )

    outlier_mask = (df_players["scatter_cp_loss"] > cluster_x_max) | (df_players["time_cv"] > cluster_y_max)
    initial_outliers = int(outlier_mask.sum())

    return fig, p1_views, p1_cohort_traces, p1_zone_anns, initial_outliers


def _build_panel2_figure(speed_baselines: dict) -> tuple[go.Figure, dict, dict, dict, float]:
    """Build Chart 2: Move-Time Distribution curves with Rapid/Blitz baselines and player overlay."""
    fig = go.Figure()
    p2_trace_indices = {}
    p2_shape_indices = {}
    p2_ann_indices = {}

    for speed in ["rapid", "blitz"]:
        is_default = (speed == "rapid")
        spd_info = speed_baselines.get(
            speed,
            {"cohorts": {}, "x_max": 35, "y_max": 24.0, "y_peak": 0.0, "base_summary_html": ""},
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
                    ),
                )
            )
            p2_trace_indices[speed][cohort] = len(fig.data) - 1

        ctrl_med = spd_info["cohorts"].get("control_0", {}).get("median")
        cht_med = spd_info["cohorts"].get("cheater_1", {}).get("median")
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
                line=dict(color="rgba(249, 250, 251, 0.45)", width=1.6, dash="dash"),
            )
            shape_ids.append(len(fig.layout.shapes) - 1)
            fig.add_annotation(
                x=ctrl_med, y=y_shared_top,
                text=f"Shared Med: {ctrl_med:.2f}s",
                visible=is_default,
                showarrow=False,
                xanchor="left",
                xshift=6,
                bgcolor=SEC_SURFACE,
                bordercolor=BORDER_COLOR,
                borderwidth=1,
                borderpad=4,
                font=dict(size=11, color=TEXT_PRIMARY),
            )
            ann_ids.append(len(fig.layout.annotations) - 1)
        else:
            if ctrl_med is not None and y_peak_s > 0:
                y_ctrl_top = y_max_s * 0.84
                fig.add_shape(
                    type="line",
                    x0=ctrl_med, x1=ctrl_med, y0=0, y1=y_ctrl_top,
                    visible=is_default,
                    line=dict(color=PALETTE["control_0"], width=1.6, dash="dash"),
                )
                shape_ids.append(len(fig.layout.shapes) - 1)
                fig.add_annotation(
                    x=ctrl_med, y=y_ctrl_top,
                    text=f"Legit Med: {ctrl_med:.2f}s",
                    visible=is_default,
                    showarrow=False,
                    xanchor="left",
                    xshift=6,
                    bgcolor=SEC_SURFACE,
                    bordercolor=PALETTE["control_0"],
                    borderwidth=1,
                    borderpad=4,
                    font=dict(size=11, color=PALETTE["control_0"]),
                )
                ann_ids.append(len(fig.layout.annotations) - 1)

            if cht_med is not None and y_peak_s > 0:
                y_cht_top = y_max_s * 0.66
                fig.add_shape(
                    type="line",
                    x0=cht_med, x1=cht_med, y0=0, y1=y_cht_top,
                    visible=is_default,
                    line=dict(color=PALETTE["cheater_1"], width=1.6, dash="dash"),
                )
                shape_ids.append(len(fig.layout.shapes) - 1)
                fig.add_annotation(
                    x=cht_med, y=y_cht_top,
                    text=f"Cheater Med: {cht_med:.2f}s",
                    visible=is_default,
                    showarrow=False,
                    xanchor="left",
                    xshift=6,
                    bgcolor=SEC_SURFACE,
                    bordercolor=PALETTE["cheater_1"],
                    borderwidth=1,
                    borderpad=4,
                    font=dict(size=11, color=PALETTE["cheater_1"]),
                )
                ann_ids.append(len(fig.layout.annotations) - 1)

        p2_shape_indices[speed] = shape_ids
        p2_ann_indices[speed] = ann_ids

    fig.add_trace(
        go.Scatter(
            x=[], y=[],
            mode="lines",
            name="Selected Player (Clock)",
            visible=False,
            showlegend=False,
            line=dict(color=INTERACTION_COLOR, width=3.2, shape="spline", smoothing=0.55),
            hovertemplate="<b>Selected Player</b><br>Second: %{x:.1f}s<br>Share: <b>%{y:.1f}%</b><extra></extra>",
        )
    )

    y_max_p2 = speed_baselines.get("rapid", {}).get("y_max", 24.0)
    fig.update_layout(**_base_chart_layout(height=360, margin=dict(t=16, b=46, l=58, r=24)))
    fig.update_xaxes(
        title_text="Move Time (Seconds)",
        title_font=dict(size=12, color=TEXT_SECONDARY),
        tickfont=dict(size=11.5, color=TEXT_SECONDARY),
        range=[0, speed_baselines.get("rapid", {}).get("x_max", 35)],
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
    )
    fig.update_yaxes(
        title_text="Move Share (%)",
        title_font=dict(size=12, color=TEXT_SECONDARY),
        tickfont=dict(size=11.5, color=TEXT_SECONDARY),
        ticksuffix="%",
        range=[0, y_max_p2],
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
    )
    return fig, p2_trace_indices, p2_shape_indices, p2_ann_indices, y_max_p2


def _build_panel3_figure(df_players: pd.DataFrame, hover_map: dict) -> tuple[go.Figure, dict]:
    """Build Chart 3: Fraud Risk Score by Cohort & Speed boxplots + jittered points."""
    fig = go.Figure()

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

    fig.add_vline(x=1.5, line_dash="solid", line_width=1.5, line_color=BORDER_COLOR)
    for x_pos, spd_lbl in [(1.0, "<b>RAPID</b>"), (2.0, "<b>BLITZ</b>")]:
        fig.add_annotation(
            x=x_pos, y=106,
            text=spd_lbl,
            showarrow=False,
            font=dict(size=11.5, color=TEXT_PRIMARY),
            bgcolor=SEC_SURFACE,
            bordercolor=BORDER_COLOR,
            borderwidth=1,
            borderpad=4,
        )

    p3_cohort_traces = {}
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
                line=dict(color=PALETTE[cohort], width=1.6),
            )
        )
        box_idx = len(fig.data) - 1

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
                marker=dict(color=PALETTE[cohort], size=7.0, opacity=0.76, line=dict(width=0.75, color=BG_COLOR)),
            )
        )
        scatter_idx = len(fig.data) - 1
        p3_cohort_traces[cohort] = [box_idx, scatter_idx]

    fig.add_hline(
        y=75,
        line_dash="dash",
        line_color=PALETTE["cheater_1"],
        annotation_text="HIGH RISK (75)",
        annotation_font=dict(size=10.5, color=PALETTE["cheater_1"]),
        annotation_bgcolor=SEC_SURFACE,
    )
    fig.add_hline(
        y=50,
        line_dash="dot",
        line_color=PALETTE["suspect_0"],
        annotation_text="SUSPICIOUS (50)",
        annotation_font=dict(size=10.5, color=PALETTE["suspect_0"]),
        annotation_bgcolor=SEC_SURFACE,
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
                line=dict(width=3, color=INTERACTION_COLOR),
            ),
        )
    )

    fig.update_layout(**_base_chart_layout(height=420, margin=dict(t=16, b=46, l=56, r=20)))
    fig.update_xaxes(
        title_text="Cohort & Speed",
        title_font=dict(size=12, color=TEXT_SECONDARY),
        showticklabels=False,
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
    )
    fig.update_yaxes(
        title_text="Fraud Risk Score (0-100)",
        title_font=dict(size=12, color=TEXT_SECONDARY),
        tickfont=dict(size=11.5, color=TEXT_SECONDARY),
        range=[0, 114],
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
    )
    return fig, p3_cohort_traces


def _build_panel4_figure(df_moves: pd.DataFrame, df_players: pd.DataFrame) -> tuple[go.Figure, dict]:
    """Build Chart 4: Total Game Accuracy Average by Cohort bar chart."""
    fig = go.Figure()

    cohort_acc_map = build_cohort_game_accuracy(df_moves, df_players)
    cohort_counts_map = (
        df_players.groupby("cohort")["player"].nunique().to_dict()
        if "cohort" in df_players.columns and "player" in df_players.columns
        else {}
    )
    bar_cohorts = [c for c in ["control_0", "suspect_0", "cheater_1"] if cohort_acc_map.get(c, {}).get("games_n", 0) > 0]
    if not bar_cohorts:
        bar_cohorts = ["control_0", "cheater_1"]

    bar_x = [SHORT_LABELS[c] for c in bar_cohorts]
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
            textfont=dict(size=12, color=TEXT_PRIMARY),
            marker=dict(color=bar_colors, line=dict(width=1.2, color=BG_COLOR)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Game Accuracy Avg: <b>%{y:.2f}%</b><br>"
                "Sample: <b>%{customdata[0]} Games</b> (%{customdata[1]} players)"
                "<extra></extra>"
            ),
        )
    )

    for x_val, y_val, g_val, p_val in zip(bar_x, bar_y, bar_games, bar_players):
        player_word = "Player" if p_val == 1 else "Players"
        fig.add_annotation(
            x=x_val,
            y=y_val,
            text=f"{g_val} Games | {p_val} {player_word}",
            showarrow=False,
            yshift=10,
            font=dict(size=11, color=TEXT_SECONDARY),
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
                line=dict(width=2.5, color=BG_COLOR),
            ),
            hovertemplate="%{text}<extra></extra>",
        )
    )

    fig.add_annotation(
        name="player_acc_badge",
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
        bgcolor=SEC_SURFACE,
        bordercolor=INTERACTION_COLOR,
        borderwidth=1.6,
        borderpad=5,
        font=dict(size=11.5, color=TEXT_PRIMARY),
    )

    max_player_acc = float(df_players["top1_pct"].max()) if "top1_pct" in df_players.columns and not df_players.empty else 0.0
    reference_max = max(bar_y + [max_player_acc, 65.0])
    if reference_max >= 85.0:
        y_max_p4 = min(103.0, reference_max * 1.03)
    else:
        y_max_p4 = max(80.0, reference_max * 1.20)

    fig.update_layout(**_base_chart_layout(height=420, margin=dict(t=16, b=46, l=56, r=20)))
    fig.update_xaxes(
        title_text="Cohort",
        title_font=dict(size=12, color=TEXT_SECONDARY),
        tickfont=dict(size=11.5, color=TEXT_PRIMARY),
        gridcolor=GRID_COLOR,
        showline=True,
        linewidth=1.5,
        linecolor=BORDER_COLOR,
    )
    fig.update_yaxes(
        title_text="Game Accuracy Avg (%)",
        title_font=dict(size=12, color=TEXT_SECONDARY),
        tickfont=dict(size=11.5, color=TEXT_SECONDARY),
        ticksuffix="%",
        range=[0, y_max_p4],
        dtick=20 if y_max_p4 >= 80 else None,
        gridcolor=GRID_COLOR,
        showline=True,
        linewidth=1.5,
        linecolor=BORDER_COLOR,
    )
    return fig, cohort_acc_map


# ==============================================================================
# 4. DASHBOARD ASSEMBLY & EXPORT
# ==============================================================================

def build_interactive_dashboard(
    df_players: pd.DataFrame,
    df_moves: pd.DataFrame,
    open_browser: bool = True,
):
    """build and export a standalone offline interactive HTML dashboard with cross-chart drill-down."""
    df_players = df_players.copy()
    df_players["masked_id"] = df_players["player"].apply(mask_username)

    scatter_cp_col = "peak3_cp_loss" if "peak3_cp_loss" in df_players.columns else "avg_cp_loss"
    df_players["scatter_cp_loss"] = pd.to_numeric(df_players[scatter_cp_col], errors="coerce").fillna(df_players["avg_cp_loss"])

    sep = " \u00b7 "
    hover_map = {}
    for r in df_players.itertuples():
        key = f"{str(r.player).lower()}|{str(r.speed).lower()}"
        short_cohort = _escape_plotly_text(SHORT_LABELS.get(r.cohort, r.cohort))
        tier_label = _escape_plotly_text(str(r.risk_tier).replace("_", " "))
        speed_txt = _escape_plotly_text(str(r.speed).upper())
        masked_txt = _escape_plotly_text(r.masked_id)
        player_txt = _escape_plotly_text(r.player)
        cp_line = (
            f"Best-3 CP {r.scatter_cp_loss:.2f}{sep}Avg CP {r.avg_cp_loss:.2f} (Base {r.baseline_cp_loss:.2f})"
            if scatter_cp_col == "peak3_cp_loss"
            else f"Avg CP {r.avg_cp_loss:.2f} (Base {r.baseline_cp_loss:.2f})"
        )
        cv_disp = f"{r.time_cv:.3f}" if pd.notna(r.time_cv) else "N/A"
        p1_body = (
            f"Risk <b>{r.fraud_risk_score:.1f}</b> ({tier_label}){sep}Elo {r.max_elo}<br>"
            f"{cp_line}<br>"
            f"Top-1 {r.top1_pct:.1f}%{sep}Clock CV {cv_disp}<br>"
            f"<span style='color:#74ACDF'><i>Click dot to inspect across all charts</i></span>"
        )
        hover_map[key] = {
            "p1_masked": f"<b>{masked_txt}</b>{sep}{speed_txt}{sep}{short_cohort}<br>{p1_body}",
            "p1_unmasked": f"<b>{player_txt}</b>{sep}{speed_txt}{sep}{short_cohort}<br>{p1_body}",
            "p3_masked": f"<b>{masked_txt}</b>{sep}{speed_txt}<br>Elo {r.max_elo}{sep}Risk <b>{r.fraud_risk_score:.1f}</b>",
            "p3_unmasked": f"<b>{player_txt}</b>{sep}{speed_txt}<br>Elo {r.max_elo}{sep}Risk <b>{r.fraud_risk_score:.1f}</b>",
        }

    speed_baselines = build_speed_time_baselines(df_moves)
    fig1, p1_views, p1_cohort_traces, p1_zone_anns, initial_outliers = _build_panel1_figure(
        df_players, hover_map, scatter_cp_col
    )
    fig2, p2_trace_indices, p2_shape_indices, p2_ann_indices, y_max_p2 = _build_panel2_figure(speed_baselines)
    fig3, p3_cohort_traces = _build_panel3_figure(df_players, hover_map)
    fig4, cohort_acc_map = _build_panel4_figure(df_moves, df_players)

    kpis = build_summary_kpis(df_players, df_moves)
    plotly_js = get_plotlyjs()

    if initial_outliers > 0:
        noun = "outlier" if initial_outliers == 1 else "outliers"
        initial_outlier_text = f"{initial_outliers} {noun} outside zoom - Switch to Full View"
    else:
        initial_outlier_text = "All visible points within Dense Cluster view"

    players_json = _safe_json_for_script(df_players.sort_values(by="fraud_risk_score", ascending=False).to_json(orient="records"))
    hover_map_json = _safe_json_for_script(json.dumps(hover_map))
    time_curves_json = _safe_json_for_script(json.dumps(build_player_time_curves(df_moves)))
    top_games_json = _safe_json_for_script(json.dumps(build_top_games_map(df_moves, df_players)))
    cohort_acc_json = _safe_json_for_script(json.dumps(cohort_acc_map))

    ml_note = format_ml_calibration_note()
    final_html = (
        HTML_SHELL
        .replace("__PLOTLY_JS__", plotly_js)
        .replace("__KPI_GAMES__", kpis["total_games"])
        .replace("__KPI_MOVES__", kpis["total_moves"])
        .replace("__KPI_PROFILES__", str(kpis["total_profiles"]))
        .replace("__KPI_PLAYERS__", str(kpis["unique_players"]))
        .replace("__KPI_N_CONTROLS__", str(kpis["n_controls"]))
        .replace("__KPI_N_SUSPECTS__", str(kpis["n_suspects"]))
        .replace("__KPI_N_CHEATERS__", str(kpis["n_cheaters"]))
        .replace("__INITIAL_OUTLIER_TEXT__", initial_outlier_text)
        .replace("__KPI_CHEATER_RECALL__", kpis["cheater_recall_pct"])
        .replace("__KPI_CHEATER_SUB__", kpis["cheater_sub"])
        .replace("__KPI_SUSPECT_RATE__", kpis["suspect_high_pct"])
        .replace("__KPI_SUSPECT_SUB__", kpis["suspect_sub"])
        .replace("__KPI_CONTROL_FPR__", kpis["control_fpr_pct"])
        .replace("__KPI_CONTROL_SUB__", kpis["control_sub"])
        .replace("__FIG1_JSON__", _safe_json_for_script(fig1.to_json()))
        .replace("__FIG2_JSON__", _safe_json_for_script(fig2.to_json()))
        .replace("__FIG3_JSON__", _safe_json_for_script(fig3.to_json()))
        .replace("__FIG4_JSON__", _safe_json_for_script(fig4.to_json()))
        .replace("__PLAYERS_JSON__", players_json)
        .replace("__HOVER_MAP_JSON__", hover_map_json)
        .replace("__TIME_CURVES_JSON__", time_curves_json)
        .replace("__TOP_GAMES_JSON__", top_games_json)
        .replace("__COHORT_ACC_JSON__", cohort_acc_json)
        .replace("__BASE_Y2_MAX__", str(y_max_p2))
        .replace("__SPEED_BASELINES_JSON__", _safe_json_for_script(json.dumps(speed_baselines)))
        .replace("__P1_VIEWS_JSON__", _safe_json_for_script(json.dumps(p1_views)))
        .replace("__P1_COHORT_TRACES_JSON__", _safe_json_for_script(json.dumps(p1_cohort_traces)))
        .replace("__P1_ZONE_ANNS_JSON__", _safe_json_for_script(json.dumps(p1_zone_anns)))
        .replace("__P2_TRACES_JSON__", _safe_json_for_script(json.dumps(p2_trace_indices)))
        .replace("__P2_SHAPES_JSON__", _safe_json_for_script(json.dumps(p2_shape_indices)))
        .replace("__P2_ANNS_JSON__", _safe_json_for_script(json.dumps(p2_ann_indices)))
        .replace("__P3_COHORT_TRACES_JSON__", _safe_json_for_script(json.dumps(p3_cohort_traces)))
        .replace("__ML_CALIBRATION_NOTE__", html.escape(ml_note, quote=True))
        .replace("__ML_CALIBRATION_NOTE_JSON__", _safe_json_for_script(json.dumps(ml_note)))
    )

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(final_html)

    print(f"[OK] Interactive dashboard saved to {OUT_HTML}")
    if open_browser:
        webbrowser.open(Path(OUT_HTML).resolve().as_uri())


# ==============================================================================
# 5. MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Build standalone offline interactive fair-play dashboard.")
    parser.add_argument("--no-open", action="store_true", help="Skip opening the generated HTML in a web browser.")
    args = parser.parse_args()

    df_players, df_moves = load_datasets()
    build_interactive_dashboard(df_players, df_moves, open_browser=not args.no_open)


if __name__ == "__main__":
    main()