import os
import json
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
# 1. DATA LOADING, PER-PLAYER TIME CURVES & COHORT GAME ACCURACY
# ==============================================================================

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


def build_player_time_curves(df_moves: pd.DataFrame) -> dict:
    """precompute 0-35s move-time percentage curves and medians per (player, speed)."""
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
            "median": round(float(times.median()), 1),
            "n": int(len(times))
        }
    return curves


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

    # fallback to player-level top1_pct if game-level grouping is unavailable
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
# 2. PLOTLY CHARTS + INTERACTIVE DRILL-DOWN & TABLE
# ==============================================================================

HTML_SHELL = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Chess Fair-Play Anomaly Detection</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 20px 28px 48px;
    background-color: #111827;
    color: #F9FAFB;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .inspector-card {
    background-color: #1F2937;
    border: 1px solid #374151;
    border-radius: 10px;
    padding: 16px 20px;
    margin-top: 16px;
    transition: border-color 0.2s;
  }
  .inspector-card.active {
    border-color: #74ACDF;
    box-shadow: 0 0 0 1px rgba(116, 172, 223, 0.28);
  }
  .inspector-hint {
    color: #9CA3AF;
    font-size: 13px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .inspector-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid #374151;
  }
  .inspector-title {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    font-size: 16px;
    font-weight: 700;
  }
  .btn-clear {
    background-color: #111827;
    color: #F9FAFB;
    border: 1px solid #374151;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    cursor: pointer;
  }
  .btn-clear:hover {
    border-color: #74ACDF;
    color: #74ACDF;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 10px;
  }
  .kpi-box {
    background-color: #111827;
    border: 1px solid #374151;
    border-radius: 8px;
    padding: 10px 12px;
  }
  .kpi-label {
    font-size: 11px;
    color: #9CA3AF;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
  }
  .kpi-val {
    font-size: 16px;
    font-weight: 700;
    color: #F9FAFB;
  }
  .kpi-sub {
    font-size: 11px;
    color: #9CA3AF;
    margin-top: 2px;
  }
  .table-card {
    background-color: #1F2937;
    border: 1px solid #374151;
    border-radius: 10px;
    padding: 20px;
    margin-top: 16px;
  }
  .table-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
  }
  .table-header h2 {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    color: #F9FAFB;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }
  input, select {
    background-color: #111827;
    color: #F9FAFB;
    border: 1px solid #374151;
    border-radius: 6px;
    padding: 7px 11px;
    font-size: 13px;
    outline: none;
  }
  input:focus, select:focus {
    border-color: #74ACDF;
  }
  .count-badge {
    font-size: 12px;
    color: #9CA3AF;
    margin-left: 4px;
  }
  .table-wrap {
    overflow-x: auto;
    max-height: 540px;
    overflow-y: auto;
    border: 1px solid #374151;
    border-radius: 8px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    text-align: left;
  }
  thead th {
    position: sticky;
    top: 0;
    background-color: #273449;
    color: #F9FAFB;
    font-weight: 600;
    padding: 11px 12px;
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
    padding: 9px 12px;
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
  .pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }
  .tier-HIGH_RISK { background: rgba(226, 33, 28, 0.22); color: #F9FAFB; border: 1px solid #E2211C; }
  .tier-MODERATE_SUSPICION { background: rgba(246, 180, 14, 0.22); color: #F9FAFB; border: 1px solid #F6B40E; }
  .tier-NORMAL { background: rgba(106, 167, 70, 0.20); color: #F9FAFB; border: 1px solid #6AA746; }
  .pill-interaction { background: rgba(116, 172, 223, 0.20); color: #F9FAFB; border: 1px solid #74ACDF; }
  .cohort-cheater_1 { color: #E2211C; font-weight: 600; }
  .cohort-suspect_0 { color: #F6B40E; font-weight: 600; }
  .cohort-control_0 { color: #6AA746; font-weight: 600; }
</style>
</head>
<body>

__PLOTLY_DIV__

<div class="inspector-card" id="inspectorCard">
  <div class="inspector-hint" id="inspectorHint">
    Click any user dot in Charts 1 or 3 (or any row in the ranking below) to highlight their signature across all charts.
  </div>
  <div id="inspectorContent" style="display: none;"></div>
</div>

<div class="table-card">
  <div class="table-header">
    <h2>5. Player Risk Ranking (Click Headers to Sort / Filter Live)</h2>
    <div class="controls">
      <input type="text" id="searchInput" placeholder="Search player..." oninput="renderTable()">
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
  const TIME_CURVES = __TIME_CURVES_JSON__;
  const COHORT_GAME_ACCURACY = __COHORT_ACC_JSON__;
  const BASE_Y2_MAX = __BASE_Y2_MAX__;
  const COHORT_LABELS = {
    suspect_0: "Suspect",
    cheater_1: "Cheater",
    control_0: "Legit"
  };

  let sortCol = "fraud_risk_score";
  let sortAsc = false;
  let selectedKey = null;

  function getPlotDiv() {
    return document.querySelector(".plotly-graph-div");
  }

  function selectPlayer(player, speed) {
    const pLower = String(player).toLowerCase();
    const sLower = String(speed).toLowerCase();
    const record = RAW_DATA.find(
      r => String(r.player).toLowerCase() === pLower && String(r.speed).toLowerCase() === sLower
    );
    if (!record) return;

    selectedKey = `${pLower}|${sLower}`;
    const curve = TIME_CURVES[selectedKey];

    // update plotly highlight traces across all charts
    const gd = getPlotDiv();
    if (gd && gd.data) {
      const idxScatter = gd.data.findIndex(t => t.name === "Selected Player (Scatter)");
      const idxTime = gd.data.findIndex(t => t.name === "Selected Player (Clock)");
      const idxBox = gd.data.findIndex(t => t.name === "Selected Player (Box)");
      const idxAcc = gd.data.findIndex(t => t.name === "Selected Player (Game Acc)");

      if (idxScatter !== -1) {
        Plotly.restyle(gd, {
          x: [[record.avg_cp_loss]],
          y: [[record.time_cv]],
          text: [[`<b>${record.player}</b> (${sLower.toUpperCase()})<br>Risk Score: ${Number(record.fraud_risk_score).toFixed(1)}`]],
          "marker.size": [[Number(record.fraud_risk_score) * 0.25 + 22]]
        }, [idxScatter]);
      }

      if (idxTime !== -1) {
        if (curve) {
          const maxCurveY = Math.max(...curve.y, BASE_Y2_MAX);
          Plotly.restyle(gd, {
            x: [curve.x],
            y: [curve.y],
            visible: [true]
          }, [idxTime]);
          Plotly.relayout(gd, { "yaxis2.range": [0, Math.ceil(maxCurveY * 1.12)] });
        } else {
          Plotly.restyle(gd, { x: [[]], y: [[]], visible: [false] }, [idxTime]);
          Plotly.relayout(gd, { "yaxis2.range": [0, BASE_Y2_MAX] });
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
        const badgeText = `Player: <b>${record.player}</b> | <b>${playerAcc.toFixed(1)}%</b>`;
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

    // render full player drill-down card
    const card = document.getElementById("inspectorCard");
    const hint = document.getElementById("inspectorHint");
    const content = document.getElementById("inspectorContent");
    card.classList.add("active");
    hint.style.display = "none";
    content.style.display = "block";

    const critTop1 = record.critical_top1_pct != null ? `${Number(record.critical_top1_pct).toFixed(1)}%` : "-";
    const zAcc = record.z_accuracy_cp != null ? Number(record.z_accuracy_cp).toFixed(2) : "-";
    const zTop1 = record.z_top1_match != null ? Number(record.z_top1_match).toFixed(2) : "-";
    const medText = curve ? `Median: ${curve.median}s` : `Avg: ${Number(record.avg_move_time ?? 0).toFixed(1)}s`;
    const tierClean = String(record.risk_tier).replace(/_/g, " ");
    const cohortAvgObj = COHORT_GAME_ACCURACY[record.cohort];
    const cohortAvgText = cohortAvgObj ? `${Number(cohortAvgObj.avg_pct).toFixed(1)}%` : "-";

    content.innerHTML = `
      <div class="inspector-top">
        <div class="inspector-title">
          <a class="player-link" style="font-size: 18px;" href="https://lichess.org/@/${encodeURIComponent(record.player)}" target="_blank" rel="noopener">${record.player}</a>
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
    const gd = getPlotDiv();
    if (gd && gd.data) {
      const idxScatter = gd.data.findIndex(t => t.name === "Selected Player (Scatter)");
      const idxTime = gd.data.findIndex(t => t.name === "Selected Player (Clock)");
      const idxBox = gd.data.findIndex(t => t.name === "Selected Player (Box)");
      const idxAcc = gd.data.findIndex(t => t.name === "Selected Player (Game Acc)");
      if (idxScatter !== -1) Plotly.restyle(gd, { x: [[]], y: [[]] }, [idxScatter]);
      if (idxTime !== -1) {
        Plotly.restyle(gd, { x: [[]], y: [[]], visible: [false] }, [idxTime]);
        Plotly.relayout(gd, { "yaxis2.range": [0, BASE_Y2_MAX] });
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
      if (query && !String(r.player).toLowerCase().includes(query)) return false;
      if (cohort !== "ALL" && r.cohort !== cohort) return false;
      if (speed !== "ALL" && String(r.speed).toLowerCase() !== speed) return false;
      if (tier !== "ALL" && r.risk_tier !== tier) return false;
      return true;
    });

    filtered.sort((a, b) => {
      let va = a[sortCol];
      let vb = b[sortCol];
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
      return `
        <tr class="${isSelected}" onclick="selectPlayer('${safePlayer}', '${safeSpeed}')">
          <td><a class="player-link" href="https://lichess.org/@/${encodeURIComponent(r.player)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">${r.player}</a></td>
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
    const gd = getPlotDiv();
    if (gd && gd.on) {
      gd.on("plotly_click", function(data) {
        if (!data || !data.points || !data.points.length) return;
        const pt = data.points[0];
        if (pt.customdata && Array.isArray(pt.customdata) && pt.customdata.length === 2) {
          selectPlayer(pt.customdata[0], pt.customdata[1]);
        }
      });
    }
  });
</script>
</body>
</html>
"""


def build_interactive_dashboard(df_players: pd.DataFrame, df_moves: pd.DataFrame):
    """build and export an interactive multi-panel html dashboard with cross-chart drill-down."""
    # row 1: signature scatter (full width)
    # row 2: move-time distribution (full width)
    # row 3: risk score boxplots (left) + cohort game accuracy average (right)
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
            "2. Move-Time Distribution: Baselines vs. Selected Player (0-35s)",
            "3. Fraud Risk Score by Cohort & Speed",
            "4. Total Game Accuracy Average by Cohort"
        )
    )

    # set all subplot titles to size 24
    fig.update_annotations(
    yshift=24,
    font=dict(size=24, color="#F9FAFB"),
    selector=dict(xref="paper")
)

    # highlighted badge for selected player in chart 4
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
        font=dict(size=12, color="#F9FAFB")
    )

    # dynamic quadrant boundaries covering 100% of panel 1
    cp_cutoff = 35.0
    cv_cutoff = 0.75
    x_max = max(225.0, float(df_players["avg_cp_loss"].max()) * 1.08)
    y_max = max(2.65, float(df_players["time_cv"].max()) * 1.10)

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
            font=dict(size=12, color=z["color"]),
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
            (
                f"<b>{r.player}</b> ({r.speed.upper()})<br>"
                f"Cohort: {LABELS[cohort]}<br>"
                f"Max Elo: {r.max_elo}<br>"
                f"Avg CP Loss: {r.avg_cp_loss:.2f} (Baseline: {r.baseline_cp_loss:.2f})<br>"
                f"Top-1 Match: {r.top1_pct:.1f}%<br>"
                f"Clock CV: {r.time_cv:.3f}<br>"
                f"<b>Risk Score: {r.fraud_risk_score:.1f} ({str(r.risk_tier).replace('_', ' ')})</b><br>"
                f"<i>Click dot to inspect across all charts</i>"
            )
            for r in sub.itertuples()
        ]

        fig.add_trace(
            go.Scatter(
                x=sub["avg_cp_loss"],
                y=sub["time_cv"],
                mode="markers",
                name=LABELS[cohort],
                legendgroup=cohort,
                customdata=np.column_stack([sub["player"], sub["speed"]]),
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

    # panel 2 (row 2, full width): smooth percentage curves + median markers for rapid move times
    rapid_moves = df_moves[(df_moves["speed"] == "rapid") & (df_moves["move_time"] <= 35)]
    bins = np.arange(0, 36, 1)
    y_peak = 0.0
    medians = {}

    for cohort in ["control_0", "cheater_1"]:
        sub_times = rapid_moves[rapid_moves["cohort"] == cohort]["move_time"]
        if sub_times.empty:
            continue

        counts, edges = np.histogram(sub_times, bins=bins)
        pct = (counts / len(sub_times)) * 100.0
        centers = edges[:-1] + 0.5
        y_peak = max(y_peak, float(pct.max()))
        medians[cohort] = float(sub_times.median())

        fig.add_trace(
            go.Scatter(
                x=centers,
                y=pct,
                mode="lines",
                name=LABELS[cohort],
                legendgroup=cohort,
                showlegend=False,
                customdata=np.column_stack([edges[:-1], edges[1:]]),
                line=dict(color=PALETTE[cohort], width=2.8, shape="spline", smoothing=0.55),
                fill="tozeroy",
                fillcolor=FILL_PALETTE[cohort],
                hovertemplate=(
                    f"<b>{LABELS[cohort]}</b><br>"
                    "Window: %{customdata[0]:.0f}-%{customdata[1]:.0f}s<br>"
                    "Share of Moves: <b>%{y:.1f}%</b><extra></extra>"
                )
            ),
            row=2, col=1
        )

    y_max_p2 = max(24.0, round(y_peak * 1.30, 1))

    if y_peak > 0:
        fig.add_shape(
            type="rect",
            x0=4.5, x1=9.5, y0=0, y1=y_max_p2,
            fillcolor="rgba(226, 33, 28, 0.10)",
            line=dict(color="rgba(226, 33, 28, 0.45)", width=1, dash="dot"),
            layer="below",
            row=2, col=1
        )
        fig.add_annotation(
            x=7.0, y=y_max_p2 * 0.93,
            text="Engine Lookup<br>Window (5-9s)",
            showarrow=False,
            font=dict(size=12, color="#F9FAFB"),
            row=2, col=1
        )

        if "control_0" in medians:
            fig.add_shape(
                type="line",
                x0=medians["control_0"], x1=medians["control_0"], y0=0, y1=y_peak * 1.18,
                line=dict(color=PALETTE["control_0"], width=1.4, dash="dash"),
                row=2, col=1
            )
            fig.add_annotation(
                x=medians["control_0"], y=y_peak * 1.18,
                text=f"Human Med: {medians['control_0']:.1f}s",
                showarrow=False,
                xanchor="left",
                xshift=6,
                yshift=-8,
                bgcolor="rgba(17, 24, 39, 0.92)",
                bordercolor=PALETTE["control_0"],
                borderwidth=1,
                borderpad=3,
                font=dict(size=12, color="#6AA746"),
                row=2, col=1
            )

        if "cheater_1" in medians:
            fig.add_shape(
                type="line",
                x0=medians["cheater_1"], x1=medians["cheater_1"], y0=0, y1=y_peak * 0.84,
                line=dict(color=PALETTE["cheater_1"], width=1.4, dash="dash"),
                row=2, col=1
            )
            fig.add_annotation(
                x=medians["cheater_1"], y=y_peak * 0.84,
                text=f"Cheater Med: {medians['cheater_1']:.1f}s",
                showarrow=False,
                xanchor="left",
                xshift=6,
                bgcolor="rgba(17, 24, 39, 0.92)",
                bordercolor=PALETTE["cheater_1"],
                borderwidth=1,
                borderpad=3,
                font=dict(size=12, color="#E2211C"),
                row=2, col=1
            )

    # panel 3 (row 3, left): fraud risk score by cohort & speed
    active_cohorts = [c for c in ["control_0", "suspect_0", "cheater_1"] if not df_players[df_players["cohort"] == c].empty]
    offsets = np.linspace(-0.22, 0.22, len(active_cohorts)) if len(active_cohorts) > 1 else [0.0]
    cohort_offset_map = dict(zip(active_cohorts, offsets))
    speed_base_map = {"rapid": 1.0, "blitz": 2.0}

    rng = np.random.default_rng(42)
    df_players = df_players.copy()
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
        font=dict(size=12, color="#F9FAFB"),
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
        font=dict(size=12, color="#F9FAFB"),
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
                customdata=np.column_stack([sub["player"], sub["speed"]]),
                text=[
                    f"<b>{r.player}</b> ({r.speed.upper()})<br>Elo: {r.max_elo}<br>Risk Score: <b>{r.fraud_risk_score:.1f}</b>"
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
            width=0.44,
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
            font=dict(size=12, color="#D1D5DB"),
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

    # global layout styling
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#253244",
        font=dict(size=12, color="#F9FAFB"),
title=dict(
    text="<b>Chess Fair-Play Anomaly Detection: Interactive Diagnostics</b>",
    font=dict(size=33, color="#F9FAFB"),
    x=0.01,
    y=0.99,
    yanchor="top"
),
        height=1500,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=12, color="#F9FAFB"),
            bgcolor="rgba(39, 52, 73, 0.9)",
            bordercolor="#374151",
            borderwidth=1
        ),
        margin=dict(t=130 , b=35, l=45, r=30)
    )

    # row 1 axes (scatter)
    fig.update_xaxes(
        title_text="Average Centipawn Loss (Lower = Engine-Like)",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        range=[0, x_max],
        row=1, col=1,
        gridcolor="#374151"
    )
    fig.update_yaxes(
        title_text="Move-Time CV (Lower = Robotic Pacing)",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        range=[0, y_max],
        row=1, col=1,
        gridcolor="#374151"
    )

    # row 2 axes (move-time distribution)
    fig.update_xaxes(
        title_text="Seconds Spent per Move (0-35s)",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        range=[0, 35],
        row=2, col=1,
        gridcolor="#374151"
    )
    fig.update_yaxes(
        title_text="Share of Moves (%)",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        ticksuffix="%",
        range=[0, y_max_p2],
        row=2, col=1,
        gridcolor="#374151"
    )

    # row 3 left axes (risk score boxplots)
    fig.update_xaxes(
        tickmode="array",
        tickvals=[1.0, 2.0],
        ticktext=["RAPID", "BLITZ"],
        tickfont=dict(size=12),
        range=[0.50, 2.50],
        row=3, col=1,
        gridcolor="#374151"
    )
    fig.update_yaxes(
        title_text="Fraud Risk Score (0-100)",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        range=[-5, 114],
        row=3, col=1,
        gridcolor="#374151"
    )

    # row 3 right axes (cohort game accuracy average)
    max_player_acc = float(df_players["top1_pct"].max()) if "top1_pct" in df_players.columns and not df_players.empty else 0.0
    reference_max = max(bar_y + [max_player_acc, 65.0])

    if reference_max >= 85.0:
        y_max_p4 = min(103.0, reference_max * 1.03)
    else:
        y_max_p4 = max(80.0, reference_max * 1.20)

    fig.update_xaxes(
        title_text="Cohort",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        domain=[0.74, 0.96],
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
        tickfont=dict(size=12),
        ticksuffix="%",
        range=[0, y_max_p4],
        dtick=20 if y_max_p4 >= 80 else None,
        row=3, col=2,
        gridcolor="#374151",
        gridwidth=2.5,
        showline=True,
        linewidth=2.5,
        linecolor="#4B5563"
    )

    plotly_div = fig.to_html(full_html=False, include_plotlyjs="cdn")
    players_json = df_players.sort_values(by="fraud_risk_score", ascending=False).to_json(orient="records")
    time_curves_json = json.dumps(build_player_time_curves(df_moves))
    cohort_acc_json = json.dumps(cohort_acc_map)

    final_html = (
        HTML_SHELL
        .replace("__PLOTLY_DIV__", plotly_div)
        .replace("__PLAYERS_JSON__", players_json)
        .replace("__TIME_CURVES_JSON__", time_curves_json)
        .replace("__COHORT_ACC_JSON__", cohort_acc_json)
        .replace("__BASE_Y2_MAX__", str(y_max_p2))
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