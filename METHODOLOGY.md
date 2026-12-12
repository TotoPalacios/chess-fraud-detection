# Technical Methodology & Architecture

This document describes the end-to-end data flow, feature engineering, statistical baselines, and risk-scoring mathematics implemented in the Chess Fair Play Detection codebase. Every formula, threshold, and schema below is grounded directly in the current source files under `src/`.

---

## 1. System Architecture & Data Flow

The project is split into three workflows:
1. **Offline Baseline Calibration (`00_build_baseline.py`):** Builds an out-of-sample reference distribution from 10,000 Lichess Blitz and Rapid games.
2. **Batch Detection Pipeline (`run_pipeline.py` -> `01a` through `04`):** Collects cohorts, evaluates moves with Stockfish, computes cross-sectional risk scores in DuckDB, and exports a standalone offline HTML dashboard.
3. **On-Demand Player Investigation (`check_player.py` / `player_window.py`):** Evaluates a single Lichess account against both the population baseline and the player's own historical games without mutating batch pipeline artifacts.

```text
                        [ Lichess Public API ]
                           /       |       \
                          /        |        \
  (0) 00_build_baseline.py   (1a) 01a_fetch_suspects.py   (standalone) check_player.py
      5k Blitz + 5k Rapid        suspect_0 + control_0        <-- invoked by player_window.py
      Stockfish (12k nodes)                |                          |
               |                           v                          |
               |                 data/raw/{cohort}_{user}.pgn         |
               |                           |                          |
               |             (1b) 01b_fetch_cheaters.py               |
               |                  ToS snowball crawler                |
               |                  -> data/raw/cheater_1_{user}.pgn    |
               |                           |                          |
               |                           v                          |
               |             (2) 02_extract_features.py               |
               |                  Stockfish (12k nodes)               |
               |                  -> data/processed/                  |
               |                     moves_dataset.parquet            |
               |                           |                          |
               v                           v                          v
  data/reference/baseline_stats.json ---> (3) 03_risk_scoring.py   data/processed/
               |                           |   (DuckDB SQL)        custom_player_check.csv
               |                           |
               |                           +--> data/processed/scored_moves.parquet
               |                           +--> data/processed/player_risk_ranking.csv
               |                                          |
               |                                          v
               +-------------------------> (4) 04_visualize_analysis.py
                                               + moves_dataset.parquet
                                               -> reports/fraud_dashboard.html (offline)
```

### Script Input / Output Contract

`src/run_pipeline.py` resolves the project root automatically (`cwd=BASE_DIR`), executes `01a` -> `01b` -> `02` -> `03` -> `04` sequentially using the active Python interpreter, and halts on any non-zero exit code.

| Script | Primary Inputs | Primary Outputs |
|---|---|---|
| `00_build_baseline.py` | Lichess `/api/tournament`, `/api/player/top/200/{speed}`, `/api/games/user/{u}` | `data/reference/baseline_blitz_5k.pgn`, `baseline_rapid_5k.pgn`, `baseline_stats.json` |
| `01a_fetch_suspects.py` | Lichess tournaments, `/api/users`, `/api/user/{u}/rating-history`, `/api/games/user/{u}` | `data/raw/suspect_0_{user}.pgn`, `data/raw/control_0_{user}.pgn` |
| `01b_fetch_cheaters.py` | Existing `data/raw/*.pgn` seeds + Lichess opponents & `/api/users` | `data/raw/cheater_1_{user}.pgn` |
| `02_extract_features.py` | `data/raw/**/*.pgn` + Stockfish binary | `data/processed/moves_dataset.parquet` |
| `03_risk_scoring.py` | `moves_dataset.parquet` + `baseline_stats.json` | `data/processed/scored_moves.parquet`, `data/processed/player_risk_ranking.csv` |
| `04_visualize_analysis.py` | `player_risk_ranking.csv` + `moves_dataset.parquet` | `reports/fraud_dashboard.html` |
| `check_player.py` | Lichess `/api/games/user/{u}` + `baseline_stats.json` + Stockfish | `data/processed/custom_player_check.csv` |
| `player_window.py` | `check_player.py` (background thread) + `player_risk_ranking.csv` | Interactive Tkinter GUI + Matplotlib diagnostics |

---

## 2. Baseline Construction & Cohort Sampling

### 2.1 Out-of-Sample Population Baseline (`00_build_baseline.py`)

To prevent in-sample data leakage when scoring `control_0` accounts, population benchmarks are calibrated on an independent corpus of **10,000 games** (`TARGET_PER_SPEED = 5000` for `blitz` and `5000` for `rapid`).

* **Two-phase collection per speed:**
  * *Phase A:* Streams rated games from finished/started Lichess tournaments with `maxRating >= 1501`.
  * *Phase B (fallback if Phase A < 5,000):* Collects candidate players with rating $\ge 1501$ from tournament standings (`nb=300`) and `/api/player/top/200/{speed}`, shuffles them with fixed seed `42`, and downloads up to `MAX_GAMES_PER_USER = 50` rated games per user until 5,000 valid games are saved.
* **Game validation filters:** Every saved game must contain `[%clk ...]` annotations, have both players rated $\ge 1501$ (`MIN_BASELINE_ELO`, excluding provisional 1500 defaults), and exclude titled accounts in `{"BOT", "GM", "IM", "WGM"}`.
* **Persisted benchmark statistics (`baseline_stats.json`):** Computed across all evaluated moves per `(speed, elo_bracket)` and per `(speed, global)`:
  * `cp_loss_mean`, `cp_loss_std` (uncapped centipawn loss)
  * `capped_cp_loss_mean`, `capped_cp_loss_std` (centipawn loss capped at `CP_LOSS_CAP = 150.0`)
  * `top1_mean`, `top1_std` (proportion of moves matching Stockfish's top choice)
  * `move_time_mean`, `move_time_std`
  * `time_cv_mean`, `time_cv_std`: Computed at the **player level** for players with $\ge 25$ evaluated moves (`MIN_CV_MOVES = 25`), where each player's CV is $s_t / \bar{t}$ (`ddof=1`). The standard deviation is floored at `0.15` (fallback defaults `1.15` / `0.25` if a bracket has $< 2$ qualifying players).

Elo brackets are defined identically across `00_build_baseline.py`, `03_risk_scoring.py`, and `check_player.py`:

| Bracket Key | Rating Range |
|---|---|
| `under_1600` | $\text{Elo} < 1600$ |
| `1600_1899` | $1600 \le \text{Elo} < 1900$ |
| `1900_2199` | $1900 \le \text{Elo} < 2200$ |
| `2200_plus` | $\text{Elo} \ge 2200$ |
| `global` | Missing/invalid Elo or fallback join |

### 2.2 Suspect & Control Selection (`01a_fetch_suspects.py`)

Scans up to 60 recent Blitz/Rapid Arena tournaments (`nb=300` results each), batch-fetches profiles in chunks of 300, and filters out disabled or `tosViolation` accounts. Targets `80` suspects and `100` controls, downloading up to `GAMES_PER_USER = 30` recent Blitz/Rapid games per selected account.

* **`suspect_0` heuristic scoring (`SUSPECT_SCORE_THRESHOLD = 3`):**
  * Pre-filter: `total_games >= 15` and at least one of (`base_pts >= 1`, `age_days <= 365`, `best_elo >= 1600`). Up to 350 top candidates (sorted by `best_elo`, then `base_pts`) have their rating history fetched.
  * **Profile snapshot points:** `age_days <= 180` (+1), `best_elo >= 1800` (+1), `best_elo >= 2100` (+1), `best_elo >= 2400` (+1), `best_prov or best_rd >= 110` (+1), `0 < best_games <= 50` (+1).
  * **Directional Elo gain points:** Computed across Blitz and Rapid rating histories as the maximum upward trough-to-subsequent-peak gain $\max_{i < j} (r_j - r_i)$ within 30-day and 90-day windows (anchored to the last point prior to the window if available):
    * 30-day gain $\ge 100$ (+2), else $\ge 75$ (+1).
    * 90-day gain $\ge 150$ (+2).
* **`control_0` selection criteria:** `total_games >= 25`, `age_days > 180`, $1400 \le \text{best\_elo} \le 2600$, `best_rd < 100`, `not best_prov`, and not already selected as a suspect.

### 2.3 Confirmed Reference Cheaters (`01b_fetch_cheaters.py`)

Uses a snowball BFS crawler (`TARGET_CHEATERS = 50`, `MAX_SEED_USERS = 40`, `GAMES_PER_USER = 30`):
1. Seeds from existing `data/raw/*.pgn` filenames and `[White]` / `[Black]` headers (prioritizing `cheater_1_`, then `suspect_0_`, then `control_0_`).
2. Fetches opponents from up to 100 recent Blitz/Rapid games per seed (lightweight NDJSON without moves/clocks).
3. Batch-checks opponents in chunks of 300 via `/api/users` for `tosViolation == True` and `not disabled`. Newly discovered cheaters are prepended to the queue (`appendleft`) to cluster around similar rating pools.

---

## 3. Engine Evaluation & Feature Engineering

Engine evaluation is shared in structure across `00_build_baseline.py`, `02_extract_features.py` (`MAX_GAMES_PER_FILE = 15`), and `check_player.py`.

### 3.1 Single-Pass Stockfish Evaluation (`NODE_LIMIT = 12000`)

Stockfish runs with `Threads = 4`, `Hash = 256` MB, and a fixed search budget of `12,000` nodes per position.

* **Opening exclusion:** Moves with `ply <= 10` (first 5 full moves) are skipped to avoid book theory inflating Top-1 match rates.
* **Centipawn conversion (`score_to_cp`):** Engine scores from the mover's perspective are bounded to $[-10000, 10000]$. Mate in $m$ moves is mapped to:
  $$\text{cp}(\text{mate } m) = \begin{cases} 10000 - 100|m| & \text{if } m > 0 \\ -10000 + 100|m| & \text{if } m < 0 \end{cases}$$
* **Pending-move resolution (single-pass optimization):**
  * If the played move equals Stockfish's first principal-variation move (`pv[0]`), `top1_match = 1` and `cp_loss = 0` immediately (saving a post-move search).
  * Otherwise (`top1_match = 0`), the move is held as `pending_move` and resolved on the immediate post-move board:
    $$\text{cp\_loss} = \text{clip}\!\left(\text{best\_cp} - \text{played\_cp},\ 0,\ 1000\right)$$
  * In `00_build_baseline.py`, `_resolve_pending_move()` explicitly handles terminal boards (checkmate $\to \pm 10000$, stalemate/insufficient material $\to 0$) and reuses the next ply's `engine.analyse()` call when both sides are being evaluated. Any pending move remaining at game end is flushed after the loop.

### 3.2 Move Time & Speed Classification

* **Speed classification:** Derived from the base seconds of the `TimeControl` header (`base < 480` $\to$ `blitz`, otherwise `rapid`).
* **Fischer increment parsing (`parse_increment`):** Extracts increment seconds from formats such as `180+2` or `40/180+2` (first time-control period), returning `0.0` for missing or non-finite values.
* **Elapsed move time:**
  $$\Delta t = \text{prev\_clk} + \text{increment} - \text{curr\_clk}$$
  * In `00_build_baseline.py`, `compute_move_time()` rejects negative clock-addition anomalies ($\Delta t < -1.0\text{s} \to \text{None}$), clamps remaining values to $\max(0.0, \Delta t)$, and resets `prev_clocks[turn] = clk` on every ply so missing timestamps never cause multi-move drift.
  * In `02_extract_features.py` and `check_player.py`, `move_time = round(max(0.0, prev_clock + increment - clk), 2)`.

---

## 4. Cross-Sectional Risk Scoring (`03_risk_scoring.py`)

DuckDB enriches `moves_dataset.parquet` against `baseline_stats.json` (joining on `(speed, elo_bracket)` with fallback to `(speed, 'global')`), writes `data/processed/scored_moves.parquet`, and scores each `(player, cohort, speed)` profile with at least `MIN_EVALUATED_MOVES = 25` moves.

### 4.1 Feature Capping & Sample-Size Caps

* **Capped CP loss:** Per-move loss is capped at `150.0` (`capped_cp_loss = LEAST(cp_loss, 150.0)`) so isolated blunders do not mask engine-like precision on all other moves. Both baseline calibration and player scoring use `capped_cp_loss`.
* **Effective sample caps:** To prevent players with more evaluated moves from receiving unbounded Z-scores:
  $$n_{\text{eff}} = \min(\text{moves\_analyzed},\ 120), \qquad n_{\text{peak3}} = \min(\text{peak3\_moves},\ 60)$$

### 4.2 Component Z-Scores & Order-Statistic Adjustment

1. **Overall accuracy Z-scores:**
   $$Z_{\text{cp}} = \frac{\mu_{\text{cap}} - \bar{x}_{\text{cap}}}{\sigma_{\text{cap}} / \sqrt{n_{\text{eff}}}}, \qquad Z_{\text{top1}} = \frac{\text{top1\_rate} - \mu_{\text{top1}}}{\sigma_{\text{top1}} / \sqrt{n_{\text{eff}}}}$$
2. **Best-3 games burst detection (`game_moves >= 10`):** Games are ranked by `AVG(capped_cp_loss) ASC, AVG(top1_match) DESC`, and the top $k \le 3$ games are averaged (`peak3_cp_loss`, `peak3_top1_pct`). Because selecting the best $k$ out of $N$ eligible games introduces positive selection bias, an order-statistic adjustment is subtracted whenever $N > k > 0$:
   $$B(N, k) = \sqrt{k} \cdot 1.05 \cdot \sqrt{\ln\!\left(\frac{N}{k}\right)} - \frac{N - k}{N - k + 0.5}$$
   $$Z_{\text{peak\_cp}} = \frac{\mu_{\text{cap}} - \text{peak3\_cp}}{\sigma_{\text{cap}} / \sqrt{n_{\text{peak3}}}} - B(N, k), \qquad Z_{\text{peak\_top1}} = \frac{\text{peak3\_top1} - \mu_{\text{top1}}}{\sigma_{\text{top1}} / \sqrt{n_{\text{peak3}}}} - B(N, k)$$
3. **Critical middle-game positions:** Defined as `ABS(best_cp) <= 150 AND move_number > 12` (balanced non-opening positions where engine assistance has maximum impact). Excess accuracy above the expected Top-1 percentage is measured as $\max(0,\ \text{critical\_top1\_pct} - 100\mu_{\text{top1}})$.
4. **Robotic pacing score ($0$ to $10$):**
   $$P_{\text{rob}} = \text{clip}\!\left(\frac{\mu_{\text{cv}} - \text{time\_cv}}{\max(\sigma_{\text{cv}}, 0.15)} \cdot 3.0,\ 0,\ 10\right)$$

### 4.3 Composite Fraud Risk Score & Tiers

Pacing anomalies amplify risk strongly only when accuracy is already elevated above baseline:

$$w_p = \begin{cases} 2.0 & \text{if } Z_{\text{cp}} > 0.5 \text{ or } Z_{\text{peak\_cp}} > 1.0 \\ 0.4 & \text{otherwise} \end{cases}$$

$$\text{RiskScore} = \text{clip}\!\Big(4.5 Z_{\text{cp}}^+ + 4.5 Z_{\text{top1}}^+ + 2.5 Z_{\text{peak\_cp}}^+ + 2.5 Z_{\text{peak\_top1}}^+ + 0.9 \max(0,\ \text{crit\_top1\%} - 100\mu_{\text{top1}}) + w_p P_{\text{rob}},\ 0,\ 100\Big)$$

where $Z^+ = \max(0, Z)$.

| Risk Tier | Batch Pipeline (`03_risk_scoring.py`) | Individual Analyzer (`check_player.py`) |
|---|---|---|
| `HIGH_RISK` | $\ge 75.0$ | $\ge 75.0$ |
| `MODERATE_SUSPICION` | $50.0 \le \text{score} < 75.0$ | $45.0 \le \text{score} < 75.0$ |
| `NORMAL` | $< 50.0$ | $< 45.0$ |

Validation metrics printed by `03_risk_scoring.py` compute **Control FPR** as the percentage of `control_0` profiles with `risk_tier != 'NORMAL'` (counting both `MODERATE_SUSPICION` and `HIGH_RISK`), and **Cheater FNR** as the percentage of `cheater_1` profiles classified as `NORMAL`.

---

## 5. Individual Self-Baseline & Temporal Shift (`check_player.py`)

In addition to cross-sectional scoring, `check_player.py` tests whether a player's recent games exhibit an abrupt behavioral shift relative to their own prior history, evaluated separately for `blitz` and `rapid`.

### 5.1 Chronological Split & Robust Scaling

* **Minimum history requirement:** Requires at least `MIN_HISTORY_GAMES = 12` historical games and `MIN_RECENT_GAMES = 6` recent games ($18$ total games in a speed pool). Otherwise returns `temporal_status = "INSUFFICIENT_HISTORY"` and uses the cross-sectional score unchanged.
* **Window split:** Games are ordered strictly oldest $\to$ newest (`api_order DESC`). The recent window is capped at one-third of available games so the historical baseline stays at least $2\times$ larger:
  $$w_{\text{rec}} = \min\!\left(\text{recent\_window},\ \max\!\left(6,\ \lfloor N_{\text{total}} / 3 \rfloor\right)\right)$$
* **Median / MAD scaling on historical games:** To resist outliers in a player's own history, scale is estimated via consistency-adjusted Median Absolute Deviation with metric-specific noise floors:
  $$\hat{\sigma} = \max\!\left(1.4826 \cdot \text{median}(|x_i - \tilde{x}|),\ \text{floor}\right)$$
  Floors: CP loss `4.0`, Top-1 `%` `4.0`, Critical Top-1 `%` `5.0`, Avg Move Time `0.8s`, Time CV `0.08`.
* **Shift Z-scores** use effective recent sample size $\text{eff}_n = \sqrt{\min(n_{\text{rec}}, 10)}$:
  * $z_{\text{cp}} = (\tilde{x}_{\text{cp}} - \bar{x}_{\text{rec,cp}}) / (\hat{\sigma}_{\text{cp}} / \text{eff}_n)$
  * $z_{\text{top1}} = (\bar{x}_{\text{rec,top1}} - \tilde{x}_{\text{top1}}) / (\hat{\sigma}_{\text{top1}} / \text{eff}_n)$
  * $z_{\text{crit}} = (\bar{x}_{\text{rec,crit}} - \tilde{x}_{\text{crit}}) / (\hat{\sigma}_{\text{crit}} / \text{eff}_n)$ (requires $\ge 4$ historical and $\ge 2$ recent games with critical moves; else `0.0`)
  * $z_{\text{cv}} = (\tilde{x}_{\text{cv}} - \bar{x}_{\text{rec,cv}}) / (\hat{\sigma}_{\text{cv}} / \text{eff}_n)$
  * $z_{\text{time}} = |\bar{x}_{\text{rec,time}} - \tilde{x}_{\text{time}}| / (\hat{\sigma}_{\text{time}} / \text{eff}_n)$

### 5.2 Multi-Pillar Concordance, Shrinkage & Blending

1. **Three independent pillars (active at $Z \ge 2.0$):** Precision ($\max(z_{\text{cp}}, z_{\text{top1}})$), Critical ($z_{\text{crit}}$), and Clock ($\max(z_{\text{cv}}, 0.7 z_{\text{time}})$).
   $$m_{\text{conc}} = \begin{cases} 0.35 & \text{if active pillars} \le 1 \\ 0.80 & \text{if active pillars} = 2 \\ 1.00 & \text{if active pillars} = 3 \end{cases}$$
2. **Sample-size shrinkage:** $w_{\text{sample}} = \min(1, n_{\text{hist}} / 25) \cdot \min(1, n_{\text{rec}} / 10)$.
3. **Temporal anomaly score** (with a $1.0\sigma$ deadband, $1.2\sigma$ for move time, to ignore ordinary improvement):
   $$S_{\text{temp}} = \text{clip}\!\Big(\big[12(z_{\text{cp}}-1)^+ + 12(z_{\text{top1}}-1)^+ + 10(z_{\text{crit}}-1)^+ + 14(z_{\text{cv}}-1)^+ + 6(z_{\text{time}}-1.2)^+\big] \cdot m_{\text{conc}} \cdot w_{\text{sample}},\ 0,\ 100\Big)$$
4. **Behavior-change flag:** `True` iff $S_{\text{temp}} \ge 55.0$, $\text{active\_pillars} \ge 2$, $\max(z_{\text{cp}}, z_{\text{top1}}) \ge 2.0$, and a practical jump occurred ($\Delta\text{CP} \ge 8.0$ or $\Delta\text{Top1} \ge 6.0\%$).
5. **Final blended score** (when `SUFFICIENT_HISTORY`):
   $$S_{\text{eff}} = \begin{cases} 0.40\,S_{\text{cs}} + 0.60\,S_{\text{rec\_cs}} & \text{if } S_{\text{temp}} \ge 35.0 \\ S_{\text{cs}} & \text{otherwise} \end{cases}, \qquad B_{\text{temp}} = \begin{cases} 0.30\,S_{\text{temp}} & \text{if behavior\_change\_flag} \\ 0.12\,(S_{\text{temp}} - 35.0) & \text{if } S_{\text{temp}} > 35.0 \\ 0 & \text{otherwise} \end{cases}$$
   $$S_{\text{final}} = \text{clip}(S_{\text{eff}} + B_{\text{temp}},\ 0,\ 100)$$

---

## 6. Visualization & Investigation Layer

Neither `04_visualize_analysis.py` nor `player_window.py` duplicates scoring logic; both consume outputs from `03_risk_scoring.py` and `check_player.py`.

* **Standalone HTML Dashboard (`04_visualize_analysis.py`):**
  * Embeds Plotly JS directly via `plotly.offline.get_plotlyjs()` so `reports/fraud_dashboard.html` renders with zero external network requests.
  * Computes **continuous interpolated move-time medians** from 1-second integer clock bins (`_interpolated_median`) and **game-level Top-1 accuracy averages** directly from `moves_dataset.parquet`.
  * Provides **PII masking** on by default using deterministic truncated SHA-256 hashes (`USR-` + first 6 hex chars of `sha256(username.lower())`). This is an obfuscation display mode, not cryptographic anonymization.
  * Chart 1 defaults to a `Dense Cluster` viewport (`X: 0-65`, `Y: 0-2.6`) with a dynamic out-of-frame outlier counter and one-click `Full View` toggle; cohort visibility pills stay synchronized across Charts 1 and 3 without clearing the selected player.
* **Desktop Inspector (`player_window.py`):**
  * Runs `check_player.py` functions inside a daemon `threading.Thread` so the Tkinter event loop remains responsive during Lichess downloads and Stockfish evaluation, updating the UI via `root.after(0, ...)`.
  * Renders an Overview tab (pool selector, 0-100 risk gauge with `45`/`75` markers, 4 cross-sectional KPI cards, and a Self-Baseline comparison table) alongside 4 embedded Matplotlib charts (`Signature Quadrant`, `Move-Time (0-35s)`, `Accuracy vs. Bracket`, and `Self-Baseline`).

---

## 7. Deliberate Design Choices vs. Implementation Limitations

### Deliberate Design Choices
* **12,000-node Stockfish limit:** Chosen for throughput across 10,000+ baseline games and batch cohorts while remaining accurate enough to separate human blunder distributions from engine-like precision.
* **Out-of-sample baseline (`00_build_baseline.py`):** Separates reference calibration from the evaluated `control_0` cohort so control FPR is not artificially depressed by in-sample fitting.
* **Capped CP loss (`150.0`) and sample caps (`120` / `60` moves):** Prevents single tactical blunders from masking engine use and keeps Z-scores comparable across players with different game counts.
* **Conditional pacing weight (`2.0` vs `0.4`):** Prevents fast/consistent human players with normal error rates from being flagged solely for low clock variance.

### Current Implementation Limitations
* **Top-1 zero-loss shortcut:** Moves matching `pv[0]` are assigned `cp_loss = 0` without a post-move search; minor search-horizon noise at 12,000 nodes can slightly understate true centipawn loss.
* **Label noise in reference cohorts:** `control_0` accounts are selected via profile heuristics (not verified clean), `suspect_0` are exploratory candidates, and `cheater_1` accounts closed for ToS violations may not have cheated in every sampled game.
* **Minor `order_bias` operator discrepancy in `check_player.py`:** In `src/03_risk_scoring.py`, the Best-3 order-statistic term multiplies `SQRT(peak3_games) * 1.05 * SQRT(LN(eligible_games / peak3_games))`, whereas `src/check_player.py` currently uses subtraction (`np.sqrt(peak3_games) - 1.05 - np.sqrt(...)`). This does not affect batch pipeline outputs (`player_risk_ranking.csv` or the HTML dashboard), only individual `check_player.py` lookups with `eligible_games > peak3_games`.
* **Clock-anomaly handling:** `00_build_baseline.py` rejects negative clock-addition anomalies ($\Delta t < -1.0\text{s}$) and resets the clock anchor on missing timestamps, while `02_extract_features.py` and `check_player.py` clamp negative deltas to `0.0` and retain the last non-null clock.