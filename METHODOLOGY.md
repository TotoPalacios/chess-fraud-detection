# Technical Methodology & Architecture

This document describes the end-to-end data flow, feature engineering, statistical baselines, risk-scoring mathematics, and player-grouped cross-validated ML classification implemented in the Chess Fair Play Detection codebase. Every formula, threshold, and schema below is grounded directly in the current source files under `src/`.

---

## 1. System Architecture & Data Flow

The codebase shares a single core package under `src/chess_fairplay/` (`config.py`, `engine.py`, `lichess_client.py`, `scoring.py`) so canonical project-root paths, `.env` and Stockfish resolution, Lichess HTTP retries, parallel Stockfish `MultiPV=2` evaluation, Win Probability Loss, clock parsing, and scoring formulas are never duplicated across scripts.

The project is split into three workflows:
1. **Offline Baseline Calibration (`00_build_baseline.py`):** Builds an out-of-sample reference distribution across 6 expanded Elo brackets (`under_1200` through `2400_plus`) using parallel `ProcessPoolExecutor` Stockfish workers (`40,000` nodes, `MultiPV=2`, `ply > 16`).
2. **Batch Detection Pipeline (`run_pipeline.py` -> `01a` through `04`):** Collects cohorts, extracts moves incrementally in parallel, computes unified cross-sectional heuristic scores + player-grouped cross-validated calibrated ML probabilities, and exports a standalone offline HTML dashboard.
3. **On-Demand Player Investigation (`check_player.py` / `player_window.py`):** Evaluates a single Lichess account in parallel against both the population baseline and the player's own historical games without mutating batch pipeline artifacts.

```text
                        [ Lichess Public API ]
                           /       |       \
                          /        |        \
  (0) 00_build_baseline.py   (1a) 01a_fetch_suspects.py   (standalone) check_player.py
      Blitz + Rapid + <1500      suspect_0 + control_0        <-- invoked by player_window.py
      Parallel SF (40k, MP=2)              |                  Parallel SF (40k, MP=2)
               |                           v                          |
               |                 data/raw/{cohort}_{user}.pgn         |
               |                           |                          |
               |             (1b) 01b_fetch_cheaters.py               |
               |                  ToS snowball crawler                |
               |                  -> data/raw/cheater_1_{user}.pgn    |
               |                           |                          |
               |                           v                          |
               |             (2) 02_extract_features.py               |
               |                  Parallel SF (40k, MP=2, cached)     |
               |                  -> data/processed/                  |
               |                     moves_dataset.parquet            |
               |                           |                          |
               v                           v                          v
  data/reference/baseline_stats.json ---> (3) 03_risk_scoring.py   data/processed/
               |                           |  (chess_fairplay.scoring  custom_player_check.csv
               |                           |   + DuckDB + sklearn CV)
               |                           +--> data/processed/scored_moves.parquet
               |                           +--> data/processed/player_risk_ranking.csv
               |                           +--> data/processed/classifier_eval.json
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
| `00_build_baseline.py` | Lichess `/api/tournament`, `/api/player/top/200/{speed}`, `/api/games/user/{u}` | `data/reference/baseline_{speed}_5k.pgn`, `baseline_{speed}_low_elo.pgn`, `baseline_stats.json` |
| `01a_fetch_suspects.py` | Lichess tournaments, `/api/users`, `/api/user/{u}/rating-history`, `/api/games/user/{u}` | `data/raw/suspect_0_{user}.pgn`, `data/raw/control_0_{user}.pgn` |
| `01b_fetch_cheaters.py` | Existing `data/raw/*.pgn` seeds + Lichess opponents & `/api/users` | `data/raw/cheater_1_{user}.pgn` |
| `02_extract_features.py` | `data/raw/**/*.pgn` + Stockfish binary (+ optional cache) | `data/processed/moves_dataset.parquet` |
| `03_risk_scoring.py` | `moves_dataset.parquet` + `baseline_stats.json` | `data/processed/scored_moves.parquet`, `player_risk_ranking.csv`, `classifier_eval.json` |
| `04_visualize_analysis.py` | `player_risk_ranking.csv` + `moves_dataset.parquet` | `reports/fraud_dashboard.html` |
| `check_player.py` | Lichess `/api/games/user/{u}` + `baseline_stats.json` + Stockfish | `data/processed/custom_player_check.csv` |
| `player_window.py` | `check_player.py` (background thread) + `player_risk_ranking.csv` | Interactive Tkinter GUI + Matplotlib diagnostics |

---

## 2. Baseline Construction & Cohort Sampling

### 2.1 Out-of-Sample Population Baseline (`00_build_baseline.py`)

To prevent in-sample data leakage when scoring `control_0` accounts, population benchmarks are calibrated out-of-sample across Blitz and Rapid games (current persisted `schema_version = 2` baseline calibrated on **3,000 games** - 1,500 Blitz and 1,500 Rapid including `<1500` Elo supplement games - yielding **76,538 scorable moves** out of **164,415 total moves**).

* **Collection & low-Elo supplement:**
  * Streams rated games from finished/started Lichess tournaments and active players down to `MIN_BASELINE_ELO = 800`, with `--supplement-low-elo` specifically populating `<1500` Elo brackets from capped rating-pool tournaments so lower-rated players are never scored against an extrapolated 1500+ benchmark.
  * Supports `--calibrate-only`, `--max-games-per-speed`, `--workers`, and `--force` CLI flags.
* **Game validation filters:** Every saved game must contain `[%clk ...]` annotations, have both players rated $\ge 800$ (`MIN_BASELINE_ELO`), and exclude titled accounts in `{"BOT", "GM", "IM", "WGM"}`.
* **Persisted benchmark statistics (`baseline_stats.json`, `schema_version = 2`):** Computed per `(speed, elo_bracket)` and per `(speed, global)`:
  * **Scorable accuracy stats** (`is_scorable == 1`): `sample_moves`, `wp_loss_mean`, `wp_loss_std`, `capped_wp_loss_mean`, `capped_wp_loss_std` (`WP_LOSS_CAP = 50.0`), `cp_loss_mean`, `cp_loss_std`, `capped_cp_loss_mean`, `capped_cp_loss_std` (`CP_LOSS_CAP = 150.0`), `top1_mean`, `top1_std`.
  * **Dedicated critical-position stats** (`is_critical == 1`): `critical_sample_moves`, `critical_top1_mean`, `critical_top1_std`.
  * **Robust player-level pacing stats** (players with $\ge 20$ moves, excluding `< 30s` time scrambles): `winsor_time_cv_mean` / `winsor_time_cv_std` (aliased as `time_cv_mean` / `time_cv_std`, std floored at `0.12`), `time_iqr_ratio_mean` / `std` (floored at `0.15`), `fast_recapture_mean` / `std` (floored at `0.10`), and `complexity_time_corr_mean` / `std` (floored at `0.10`), alongside raw `move_time_mean` / `std`.

Elo brackets are defined identically across `chess_fairplay.engine` and `chess_fairplay.scoring`:

| Bracket Key | Rating Range |
|---|---|
| `under_1200` | $\text{Elo} < 1200$ |
| `1200_1499` | $1200 \le \text{Elo} < 1500$ |
| `1500_1799` | $1500 \le \text{Elo} < 1800$ |
| `1800_2099` | $1800 \le \text{Elo} < 2100$ |
| `2100_2399` | $2100 \le \text{Elo} < 2400$ |
| `2400_plus` | $\text{Elo} \ge 2400$ |
| `global` | Missing/invalid Elo or fallback join |

### 2.2 Suspect & Control Selection (`01a_fetch_suspects.py`)

Scans up to 60 recent Blitz/Rapid Arena tournaments (`nb=300` results each), batch-fetches profiles in chunks of 300 via `LichessClient`, and filters out disabled or `tosViolation` accounts. Targets `80` suspects and `100` controls, downloading up to `GAMES_PER_USER = 30` recent Blitz/Rapid games per selected account.

* **`suspect_0` heuristic scoring (`SUSPECT_SCORE_THRESHOLD = 3`):**
  * **Profile snapshot points:** `age_days <= 180` (+1), `best_prov or best_rd >= 110` (+1), `0 < best_games <= 50` (+1), and at most `+1` contextual point for `best_elo >= 2000`.
  * **Anti-master-bias gate:** Selection requires at least one genuine behavioral anomaly (`age <= 180d`, provisional/high RD, low games) or directional rating spike (`30d >= 75` or `90d >= 150`) so established clean 2400+ masters are never auto-flagged purely for high Elo.
  * **Directional Elo gain points:** Computed across Blitz and Rapid rating histories as $\max_{i < j} (r_j - r_i)$ within 30-day and 90-day windows (`30d >= 100`: +2, `30d >= 75`: +1, `90d >= 150`: +2).
* **`control_0` selection criteria:** `total_games >= 25`, `age_days > 180`, $1400 \le \text{Elo}_{\text{best}} \le 2600$, `best_rd < 100`, `not best_prov`, and not already selected as a suspect.

### 2.3 Confirmed Reference Cheaters (`01b_fetch_cheaters.py`)

Uses a snowball BFS crawler (`TARGET_CHEATERS = 50`, `MAX_SEED_USERS = 40`, `GAMES_PER_USER = 30`):
1. Seeds from existing `data/raw/*.pgn` filenames and `[White]` / `[Black]` headers (prioritizing `cheater_1_`, then `suspect_0_`, then `control_0_`).
2. Fetches opponents from up to 100 recent Blitz/Rapid games per seed (lightweight NDJSON without moves/clocks).
3. Batch-checks opponents in chunks of 300 via `/api/users` for `tosViolation == True` and `not disabled` (case-insensitive deduplication). Newly discovered cheaters are prepended to the queue (`appendleft`) to cluster around similar rating pools.

---

## 3. Engine Evaluation & Feature Engineering

Engine evaluation is centralized in `src/chess_fairplay/engine.py` and shared across `00_build_baseline.py`, `02_extract_features.py` (`MAX_GAMES_PER_FILE = 15`), and `check_player.py`.

### 3.1 Parallel MultiPV=2 Stockfish Evaluation (`NODE_LIMIT = 40000`)

All evaluation entrypoints run `ProcessPoolExecutor` worker batches with deterministic `Threads = 1`, `Hash = 64` MB, `NODE_LIMIT = 40,000`, and `MultiPV = 2` (opening and closing Stockfish explicitly via `try ... finally: engine.quit()` inside each worker batch so Windows process teardown never deadlocks).

* **Opening, decided, and forced-move filtering:**
  * **Opening exclusion:** `ply <= 16` (first 8 full moves) are skipped to reduce opening-book inflation.
  * **Decided positions:** Positions with `|best_cp| > 350` are flagged (`is_decided = 1`) and excluded from accuracy scoring (`is_scorable = 0`).
  * **Forced/obvious moves:** Single legal moves (`legal_moves <= 1`) or `MultiPV=2` gap `best_cp - second_cp > 200` are flagged (`is_forced = 1`) and excluded from accuracy scoring (`is_scorable = 0`) while preserving move-time, recapture, and complexity-contrast context.
  * **Critical positions:** Defined as `is_scorable == 1` with `|best_cp| <= 150` and `multipv_gap_cp <= 120` (balanced, genuinely non-forced positions with multiple plausible candidate moves).
* **Win Probability transform (`cp_to_win_prob`):**

  ```math
  \text{WP}(cp) = 50 + 50 \cdot \left(\frac{2}{1 + \exp(-0.00368208 \cdot cp)} - 1\right), \qquad \text{WP}_{\text{loss}} = \text{clip}\!\big(\text{WP}(\text{cp}_{\text{best}}) - \text{WP}(\text{cp}_{\text{played}}),\ 0,\ 100\big)
  ```

* **Centipawn conversion (`score_to_cp`):** Explicitly maps `MateGiven` (`#+0`) to `+10000` and `Mate(-0)` to `-10000`, with mate-in-$m$ bounded to $[-10000, 10000]$. Terminal boards (`is_checkmate`, `is_stalemate`, `is_insufficient_material`) are resolved directly in `resolve_pending_move()` without incurring checkmate penalties.
* **Pending-move single-pass optimization:** Scorable moves matching `pv[0]` are assigned `wp_loss = 0.0` and `cp_loss = 0` directly; non-scorable moves skip post-move Stockfish evaluation altogether; scorable non-Top-1 moves resolve on the immediate post-move board.
* **Incremental caching (`02_extract_features.py`):** Loads existing v2 `moves_dataset.parquet` and skips already-extracted `(player, game_id)` pairs unless `--force` is passed.

### 3.2 Move Time, Speed & Pacing Context

* **Speed classification (`parse_speed`):** Derived from Lichess estimated duration `base + 40 * increment` (`< 180` bullet, `180-479` blitz, `480-1499` rapid, `>= 1500` classical); non-Blitz/Rapid games are excluded across all extractors and DuckDB queries.
* **Fischer increment parsing (`parse_increment`):** Extracts increment seconds from formats such as `180+2` or `40/180+2` (first time-control period), returning `0.0` for missing or non-finite values.
* **Elapsed move time (`chess_fairplay.engine.compute_move_time`):**

  ```math
  \Delta t = t_{\text{prev}} + t_{\text{inc}} - t_{\text{curr}}
  ```

  Rejects negative clock-addition anomalies ($\Delta t < -1.0\text{s} \to \text{None}$), clamps remaining values to $\max(0.0, \Delta t)$, and resets `prev_clock` on every ply so missing timestamps never cause multi-move drift.
* **Contextual timing flags:** Each evaluated ply records `is_recapture` (capture on the opponent's last destination square) and `is_time_scramble` (`clock_seconds < 30.0`).

---

## 4. Cross-Sectional Risk Scoring & ML Classification (`chess_fairplay.scoring`)

Both `03_risk_scoring.py` and `check_player.py` invoke `chess_fairplay.scoring` directly. DuckDB enriches move-level data against `baseline_stats.json` across the 6 expanded Elo brackets (with fallback to `(speed, 'global')`), writes `data/processed/scored_moves.parquet`, and scores each `(player, cohort, speed)` profile with at least `MIN_EVALUATED_MOVES = 25` scorable moves.

### 4.1 Feature Capping & Sample-Size Caps

* **Capped Win Probability & CP loss:** Per-move losses are capped at `WP_LOSS_CAP = 50.0` and `CP_LOSS_CAP = 150.0` so isolated blunders do not mask engine-like precision elsewhere.
* **Effective sample caps:** To keep Z-scores comparable across players with different game counts:

  ```math
  n_{\text{eff}} = \min(n_{\text{moves}},\ 120), \qquad n_{\text{peak3}} = \min(n_{\text{p3}},\ 60)
  ```

### 4.2 Component Z-Scores, Order-Statistic Adjustment & Robust Pacing

1. **Overall accuracy Z-scores (scorable moves only):**

   ```math
   Z_{\text{wp}} = \frac{\mu_{\text{cap,wp}} - \bar{x}_{\text{cap,wp}}}{\sigma_{\text{cap,wp}} / \sqrt{n_{\text{eff}}}}, \qquad Z_{\text{top1}} = \frac{r_{\text{top1}} - \mu_{\text{top1}}}{\sigma_{\text{top1}} / \sqrt{n_{\text{eff}}}}
   ```

   ($Z_{\text{cp}}$ is also computed analogously for interpretability and classifier features.)

2. **Best-3 games burst detection (`game_moves >= 8`):** Games are ranked by `game_capped_wp_loss ASC, game_top1_pct DESC`, and the top $k \le 3$ games are averaged (`peak3_wp_loss`, `peak3_cp_loss`, `peak3_top1_pct`). Selection bias is corrected via `compute_order_bias(N, k)` whenever $N > k > 0$:

   ```math
   B(N, k) = \sqrt{k} \cdot 1.05 \cdot \sqrt{\ln\!\left(\frac{N}{k}\right)} - \frac{N - k}{N - k + 0.5}
   ```

   ```math
   Z_{\text{peak,wp}} = \frac{\mu_{\text{cap,wp}} - \bar{x}_{\text{p3,wp}}}{\sigma_{\text{cap,wp}} / \sqrt{n_{\text{peak3}}}} - B(N, k), \qquad Z_{\text{peak,top1}} = \frac{r_{\text{p3,top1}} - \mu_{\text{top1}}}{\sigma_{\text{top1}} / \sqrt{n_{\text{peak3}}}} - B(N, k)
   ```

3. **Critical-position accuracy (`MIN_CRITICAL_MOVES = 10`):** When a player has at least 10 critical moves (`is_critical == 1`), `critical_top1_pct` is compared against the **dedicated critical-position baseline** `ref_critical_top1_mean`:

   ```math
   E_{\text{crit}} = \max\!\big(0,\ \text{critTop1}\% - 100\mu_{\text{crit,top1}}\big)
   ```

   When fewer than 10 critical moves exist, `critical_top1_pct` is `NULL` and falls back to overall `top1_pct` vs. $100\mu_{\text{top1}}$ to prevent small-sample spikes.

4. **Robust pacing metrics & robotic pacing score ($0$ to $10$):**
   Computed on non-time-scramble moves (`clock_seconds >= 30.0`, falling back to all moves only if $< 10$ non-scramble moves exist):
   * `winsorized_time_cv` (exported as `time_cv`): discrete-endpoint `[P5, P95]` winsorized CV (`method="higher"` / `method="lower"` so a single disconnect spike cannot pull the 95th percentile via interpolation).
   * `time_iqr_ratio`: $(Q_{75} - Q_{25}) / \max(\text{median}, 0.5)$.
   * `fast_recapture_rate`: share of non-scramble recaptures played in $\le 2.0\text{s}$ (requires $\ge 3$ recaptures).
   * `complexity_time_corr`: Spearman rank correlation between position complexity $1 / (1 + g_{\text{mpv}} / 50)$ (where $g_{\text{mpv}}$ is `multipv_gap_cp`) and $\ln(1 + t_{\text{move}})$.
   * Combined into `robotic_pacing_score` using normalized positive Z-deviations weighted `0.45` (winsorized CV), `0.25` (IQR ratio), `0.15` (low fast-recapture rate), and `0.15` (flat complexity-time correlation), scaled by `3.0` and clipped to `[0, 10]`.

### 4.3 Composite Heuristic Score & Unified Tiers

Pacing anomalies amplify risk strongly only when Win Probability accuracy is already elevated above baseline:

```math
w_p = \begin{cases}
2.0 & \text{if } Z_{\text{wp}} > 0.5 \text{ or } Z_{\text{peak,wp}} > 1.0 \\
0.4 & \text{otherwise}
\end{cases}
```

```math
\text{RiskScore} = \text{clip}\!\Big(4.5 Z_{\text{wp}}^+ + 4.5 Z_{\text{top1}}^+ + 2.5 Z_{\text{peak,wp}}^+ + 2.5 Z_{\text{peak,top1}}^+ + 0.9 E_{\text{crit}} + w_p P_{\text{rob}},\ 0,\ 100\Big)
```

where $Z^+ = \max(0, Z)$. Risk tiers are unified identically across `03_risk_scoring.py`, `check_player.py`, and `player_window.py`:

| Risk Tier | Batch Pipeline (`03_risk_scoring.py`) | Individual Analyzer (`check_player.py`) |
|---|---|---|
| `HIGH_RISK` | $\ge 75.0$ | $\ge 75.0$ |
| `MODERATE_SUSPICION` | $50.0 \le \text{score} < 75.0$ | $50.0 \le \text{score} < 75.0$ |
| `NORMAL` | $< 50.0$ | $< 50.0$ |

### 4.4 Player-Grouped Cross-Validated Calibrated Classifier (`fit_and_evaluate_classifier`)

Alongside the heuristic score, `03_risk_scoring.py` fits and evaluates two regularized supervised classifiers on 16 engineered features (`z_accuracy_wp`, `z_accuracy_cp`, `z_top1_match`, `z_peak_wp`, `z_peak_top1`, `avg_wp_loss`, `peak3_wp_loss`, `top1_pct`, `critical_top1_excess`, `time_cv`, `time_iqr_ratio`, `fast_recapture_rate`, `complexity_time_corr`, `robotic_pacing_score`, `avg_move_time`, `is_rapid`):

* **Cross-validation:** `StratifiedGroupKFold(n_splits=5, group=player)` ensures a player's Blitz and Rapid profiles never split across train and validation folds.
* **Calibration:** Within each fold, raw model probabilities are calibrated via 1D Platt scaling (logistic regression on log-odds fit strictly on the training fold) to produce leak-free out-of-fold probabilities (`ml_cheating_prob` / `ml_risk_score`) for labeled profiles; unlabeled `suspect_0` profiles are scored by the full-data calibrated selected model.
* **Benchmarks on current v2 dataset** (168 labeled profiles across 47 `cheater_1` and 99 `control_0` players; saved to `data/processed/classifier_eval.json`):

| Model / Scorer | OOF ROC-AUC | OOF PR-AUC | Brier Score |
|---|---|---|---|
| Heuristic Risk Score (`fraud_risk_score`) | `0.6436` | `0.6124` | `0.1849` |
| Regularized Logistic Regression (Platt calibrated) | `0.8495` | `0.6533` | `0.1471` |
| HistGradientBoosting (Platt calibrated, selected) | **`0.8827`** | **`0.7957`** | **`0.1363`** |

**Heuristic cohort tier breakdown (253 scored profiles across 230 raw PGNs / 86,527 moves, 38,204 scorable):**
* `control_0` (118 profiles): **0.0%** `HIGH_RISK` (0/118), **0.8%** flagged `!= NORMAL` (1/118).
* `cheater_1` (50 profiles): **18.0%** `HIGH_RISK` (9/50), **28.0%** flagged `!= NORMAL` (14/50), **72.0% FNR** (36/50).
* `suspect_0` (85 profiles): **2.4%** `HIGH_RISK` (2/85), **4.7%** flagged `!= NORMAL` (4/85).

---

## 5. Individual Self-Baseline & Temporal Shift (`check_player.py`)

In addition to cross-sectional scoring, `check_player.py` tests whether a player's recent games exhibit an abrupt behavioral shift relative to their own prior history, evaluated separately for `blitz` and `rapid`.

### 5.1 Chronological Split & Robust Scaling

* **Minimum history requirement:** Requires at least `MIN_HISTORY_GAMES = 12` historical games and `MIN_RECENT_GAMES = 6` recent games ($18$ total games in a speed pool). Otherwise returns `temporal_status = "INSUFFICIENT_HISTORY"` and uses the cross-sectional score unchanged.
* **Window split:** Games are ordered strictly oldest $\to$ newest (`api_order DESC`). The recent window is capped at one-third of available games so the historical baseline stays at least $2\times$ larger:

  ```math
  w_{\text{rec}} = \min\!\left(w_{\text{target}},\ \max\!\left(6,\ \lfloor N_{\text{total}} / 3 \rfloor\right)\right)
  ```

* **Median / MAD scaling on historical games:** Scale is estimated via consistency-adjusted Median Absolute Deviation with metric-specific noise floors:

  ```math
  \hat{\sigma} = \max\!\left(1.4826 \cdot \text{median}(|x_i - \tilde{x}|),\ \text{floor}\right)
  ```

  Floors: WP loss `1.2`, Top-1 `%` `4.0`, Critical Top-1 `%` `5.0`, Avg Move Time `0.8s`, Winsorized Time CV `0.08`.
* **Shift Z-scores** use effective recent sample size $\text{eff}_n = \sqrt{\min(n_{\text{rec}}, 10)}$:
  * $z_{\text{wp}} = (\tilde{x}_{\text{wp}} - \bar{x}_{\text{rec,wp}}) / (\hat{\sigma}_{\text{wp}} / \text{eff}_n)$
  * $z_{\text{top1}} = (\bar{x}_{\text{rec,top1}} - \tilde{x}_{\text{top1}}) / (\hat{\sigma}_{\text{top1}} / \text{eff}_n)$
  * $z_{\text{crit}} = (\bar{x}_{\text{rec,crit}} - \tilde{x}_{\text{crit}}) / (\hat{\sigma}_{\text{crit}} / \text{eff}_n)$ (requires $\ge 4$ historical and $\ge 2$ recent games with critical moves; else `0.0`)
  * $z_{\text{cv}} = (\tilde{x}_{\text{cv}} - \bar{x}_{\text{rec,cv}}) / (\hat{\sigma}_{\text{cv}} / \text{eff}_n)$
  * $z_{\text{time}} = |\bar{x}_{\text{rec,time}} - \tilde{x}_{\text{time}}| / (\hat{\sigma}_{\text{time}} / \text{eff}_n)$

### 5.2 Multi-Pillar Concordance, Shrinkage & Blending

1. **Three independent pillars (active at $Z \ge 2.0$):** Precision ($\max(z_{\text{wp}}, z_{\text{top1}})$), Critical ($z_{\text{crit}}$), and Clock ($\max(z_{\text{cv}}, 0.7 z_{\text{time}})$).

   ```math
   m_{\text{conc}} = \begin{cases}
   0.35 & \text{if } k_{\text{pillars}} \le 1 \\
   0.80 & \text{if } k_{\text{pillars}} = 2 \\
   1.00 & \text{if } k_{\text{pillars}} = 3
   \end{cases}
   ```

2. **Sample-size shrinkage:** $w_{\text{sample}} = \min(1, n_{\text{hist}} / 25) \cdot \min(1, n_{\text{rec}} / 10)$.

3. **Temporal anomaly score** (with a $1.0\sigma$ deadband, $1.2\sigma$ for move time, to ignore ordinary improvement):

   ```math
   S_{\text{temp}} = \text{clip}\!\Big(\big[12(z_{\text{wp}}-1)^+ + 12(z_{\text{top1}}-1)^+ + 10(z_{\text{crit}}-1)^+ + 14(z_{\text{cv}}-1)^+ + 6(z_{\text{time}}-1.2)^+\big] \cdot m_{\text{conc}} \cdot w_{\text{sample}},\ 0,\ 100\Big)
   ```

4. **Behavior-change flag:** `True` iff $S_{\text{temp}} \ge 55.0$, $k_{\text{pillars}} \ge 2$, $\max(z_{\text{wp}}, z_{\text{top1}}) \ge 2.0$, and a practical jump occurred ($\Delta\text{WP} \ge 1.5$ or $\Delta\text{CP} \ge 8.0$ or $\Delta\text{Top1} \ge 6.0\%$).

5. **Final blended score** (when `SUFFICIENT_HISTORY`):

   ```math
   S_{\text{eff}} = \begin{cases}
   0.40\,S_{\text{cs}} + 0.60\,S_{\text{rec,cs}} & \text{if } S_{\text{temp}} \ge 35.0 \\
   S_{\text{cs}} & \text{otherwise}
   \end{cases}, \qquad
   B_{\text{temp}} = \begin{cases}
   0.30\,S_{\text{temp}} & \text{if behavior-change flag is true} \\
   0.12\,(S_{\text{temp}} - 35.0) & \text{if } S_{\text{temp}} > 35.0 \\
   0 & \text{otherwise}
   \end{cases}
   ```

   ```math
   S_{\text{final}} = \text{clip}(S_{\text{eff}} + B_{\text{temp}},\ 0,\ 100)
   ```

---

## 6. Visualization & Investigation Layer

Neither `04_visualize_analysis.py` nor `player_window.py` duplicates scoring logic; both consume outputs from `chess_fairplay.scoring`.

* **Standalone HTML Dashboard (`04_visualize_analysis.py`):**
  * Embeds Plotly JS directly via `plotly.offline.get_plotlyjs()` so `reports/fraud_dashboard.html` renders with zero external network requests; supports `--no-open` for headless/CI execution.
  * Computes **continuous interpolated move-time medians** from 1-second integer clock bins (`_interpolated_median`) and **game-level Top-1 accuracy averages** on scorable moves from `moves_dataset.parquet`.
  * Provides **PII masking** on by default using deterministic truncated SHA-256 hashes (`USR-` + first 6 hex chars of `sha256(username.lower())`). This is an obfuscation display mode, not cryptographic anonymization.
  * Chart 1 defaults to a `Dense Cluster` viewport (`X: 0-65`, `Y: 0-2.6`) with a dynamic out-of-frame outlier counter and one-click `Full View` toggle; cohort visibility pills stay synchronized across Charts 1 and 3 without clearing the selected player.
* **Desktop Inspector (`player_window.py`):**
  * Runs parallel `check_player.py` evaluation inside a daemon `threading.Thread` so the Tkinter event loop remains responsive, updating the UI via `root.after(0, ...)` and persisting deduplicated, UTC-timestamped results to `data/processed/custom_player_check.csv`.
  * Renders an Overview tab (pool selector, 0-100 risk gauge with unified `50`/`75` markers, 4 cross-sectional KPI cards, and a Self-Baseline comparison table) alongside 4 embedded Matplotlib charts (`Signature Quadrant`, speed-filtered `Move-Time (0-35s)`, `Accuracy vs. Bracket`, and `Self-Baseline`).

---

## 7. Deliberate Design Choices vs. Implementation Limitations

### Deliberate Design Choices
* **Parallel `40,000`-node `MultiPV=2` Stockfish (`Threads=1, Hash=64 MB` per worker):** Eliminates Lazy SMP non-determinism, unlocks multi-core throughput across baseline calibration and feature extraction, and exposes the #1 vs. #2 candidate gap (`multipv_gap_cp`) required for forced-move filtering and complexity-time correlation.
* **Win Probability Loss & decided/forced filtering:** Replaces linear centipawn distortion in already-won/lost positions (`|best_cp| > 350`) with expected win-probability drop and excludes trivial forced moves (`gap > 200` or single legal move) and opening theory (`ply <= 16`).
* **Out-of-sample 6-bracket baseline (`under_1200` to `2400_plus`):** Prevents in-sample leakage on `control_0` and eliminates `<1500` Elo extrapolation bias via dedicated low-Elo supplement calibration.
* **Player-grouped cross-validation (`StratifiedGroupKFold`):** Guarantees Blitz and Rapid profiles from the same player never leak between training and validation folds when estimating ML ROC-AUC, PR-AUC, and calibrated probabilities.

### Current Implementation Limitations
* **Label noise in reference cohorts:** `control_0` accounts are selected via profile heuristics (not verified clean), `suspect_0` are exploratory candidates, and `cheater_1` accounts closed for ToS violations may include non-engine offenses (sandbagging, boosting) or intermittent cheating across games.
* **Top-1 zero-loss shortcut:** Scorable moves matching `pv[0]` are assigned `wp_loss = 0.0` / `cp_loss = 0` directly without a post-move search; minor search-horizon noise at 40,000 nodes can slightly understate true loss on sharp tactical positions.
* **Critical-move minimum sample:** `critical_top1_pct` requires at least `MIN_CRITICAL_MOVES = 10` critical positions (`is_scorable == 1`, `|best_cp| <= 150`, `multipv_gap_cp <= 120`); otherwise it returns `NULL` and falls back to overall `top1_pct` to prevent small-sample spikes.
