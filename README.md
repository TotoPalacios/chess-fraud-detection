# Chess Fair Play Detection

A Python-based chess analytics project that identifies unusual playing patterns through Stockfish evaluations, move accuracy, and decision-time behavior.

For an interactive overview of the project, visit [FairPlay Studio](https://totopalacios.github.io/chess-fraud-detection/).

The system compares player performance against statistical benchmarks and assigns risk scores to highlight profiles that may require further review. It also includes an individual player analysis tool that compares recent behavior against the player's own historical performance.

A high risk score indicates statistical anomalies, not proof of cheating.

> **Important Label Caveat:** Lichess `tosViolation` accounts include non-engine offenses (sandbagging, rating manipulation, multi-accounting, harassment) and players who cheated only intermittently. A later account closure does not prove cheating in any specific game or move. Treat both `fraud_risk_score` and `ml_cheating_prob` (calibrated on a balanced 50/50 cohort, not real-world prevalence) as triage signals for human review, never as accusations.

## Project Overview

> **Technical Reference:** For the exact mathematical formulas, DuckDB aggregation logic, order-statistic adjustments, and end-to-end data-flow diagram, see [METHODOLOGY.md](METHODOLOGY.md).

The project analyzes Blitz and Rapid games from Lichess using Stockfish to evaluate player decisions and measure behavioral patterns, and now includes a zero-Stockfish **Web Studio** (`web/` + `src/web_server.py`) for live **Chess.com and Lichess Opponent Ban Audits**, interactive single-game **Engine Match Timeline** review, and precomputed forensic case studies.

The analysis uses three player groups:

- **Control (`control_0`):** Established accounts selected as a reference for normal playing behavior. These accounts are not independently verified as legitimate.
- **Suspects (`suspect_0`):** Active accounts selected through exploratory profile and rating-history heuristics. They are candidates for analysis, not confirmed cheaters.
- **Confirmed reference cheaters (`cheater_1`):** Accounts identified through Lichess profile data as having been closed for Terms of Service violations (`tosViolation = true`, including disabled accounts).

The project uses two complementary approaches:

- **Cross-sectional analysis:** Compares a player's behavior against population-level benchmarks.
- **Self-baseline analysis:** Compares a player's recent behavior against their own previous games.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Data collection, processing, and analysis |
| python-chess | PGN parsing and chess position handling |
| Stockfish | Parallel MultiPV=2 (optional MultiPV=3) move evaluation and engine comparison |
| SQLite (stdlib) | Transposition-safe 4-field FEN eval cache with WAL + busy timeout |
| Pandas / NumPy | Data manipulation and robust statistical calculations |
| DuckDB | Analytical enrichment and baseline joins |
| PyArrow | Parquet file support |
| scikit-learn / joblib | Player-grouped cross-validated classifiers, nested grouped Platt calibration, and model persistence |
| Matplotlib | Individual player charts |
| Plotly | Offline interactive HTML dashboard |
| Requests | Lichess API requests with retry, backoff, and immediate 4xx failure |
| tqdm | Command-line progress indicators |
| pytest | Automated unit and integration test suite |
| Tkinter | Cross-platform individual player lookup interface |
| HTML / CSS / JavaScript | Zero-build Web Studio (`web/`) + offline dashboard interface |

## Project Structure

```text
chess-fraud-detection/
├── data/
│   ├── raw/                    # Downloaded PGN files (git-ignored)
│   ├── processed/              # Extracted features, rankings, classifier.joblib, classifier_eval.json
│   └── reference/              # Baseline PGNs and baseline_stats.json
│
├── reports/
│   └── fraud_dashboard.html    # Standalone offline interactive dashboard (git-ignored)
│
├── web/                        # Zero-build Web Studio (GitHub Pages ready)
│   ├── index.html              # Ban Audit, Game Analyzer, and Showcase Gallery views
│   ├── styles.css              # Editorial dark/light responsive design system
│   ├── chess_audit.js          # Live Chess.com + Lichess API scan client with pause/resume & cache
│   ├── showcase_data.js        # Precomputed games, sample audit, and live eval benchmark snapshot
│   └── app.js                  # Interactive timeline SVG, PGN upload/paste, CSV export, theme state
│
├── src/
│   ├── chess_fairplay/         # Shared core package (single source of truth)
│   │   ├── __init__.py
│   │   ├── config.py           # Canonical paths, .env loading, Stockfish resolution
│   │   ├── engine.py           # Parallel Stockfish MultiPV=2/3, WP Loss, SQLite cache, clock parsing
│   │   ├── game_analysis.py    # Zero-Stockfish rarity tiers, eval-state splits, behavioral signals, audit CSV
│   │   ├── lichess_client.py   # Shared Lichess HTTP client with retry/rate-limit handling
│   │   └── scoring.py          # Unified cross-sectional, temporal, and nested-grouped CV scoring
│   ├── 00_build_baseline.py
│   ├── 01a_fetch_suspects.py
│   ├── 01b_fetch_cheaters.py
│   ├── 02_extract_features.py
│   ├── 03_risk_scoring.py
│   ├── 04_visualize_analysis.py
│   ├── check_player.py
│   ├── player_window.py
│   ├── run_pipeline.py
│   └── web_server.py           # Optional local stdlib server auto-hooking Stockfish when available
│
├── tests/                      # Automated offline mocked pytest suite
│   ├── conftest.py
│   ├── test_fairplay_core.py
│   ├── test_extraction_and_scoring.py
│   └── test_audit_and_game_analysis.py
│
├── stockfish/                  # Optional local Stockfish binary location
│   └── stockfish.exe           # (or `stockfish` on macOS/Linux)
│
├── .env.example                # Template for optional Lichess token and Stockfish path
├── launch_lookup.bat           # Windows convenience launcher for player_window.py
├── pyproject.toml              # Editable package metadata (`pip install -e ".[dev]"`)
├── requirements.txt            # Pinned lockfile
├── METHODOLOGY.md
└── README.md
```

## Data Pipeline

The main pipeline consists of five sequential scripts, preceded by a separate baseline construction step.

### 0. Baseline Construction

`00_build_baseline.py`

Builds the statistical reference dataset used by the scoring system.

- Collects Blitz and Rapid games from Lichess tournaments and active players across the full rating spectrum (`min_elo = 800`, including `--supplement-low-elo` for `<1500`, `--supplement-mid-high-elo` for `2100_2399`, and `--supplement-high-elo` for `2400_plus`, plus `--top-up-min-moves` to top up starved cells without double-counting calibrated games).
- Excludes only `BOT` accounts (`EXCLUDED_TITLES = {"BOT"}`) so titled human play (GM/IM/WGM) informs the `2400_plus` bracket.
- Evaluates positions in parallel via `ProcessPoolExecutor` (`N` workers x `Threads=1, Hash=64 MB`) using Stockfish at **40,000 nodes with `MultiPV=2`** (optional `--multipv 3`), excluding the opening (`ply <= 16`), decided positions (`|best_cp| > 350`), and forced moves (`MultiPV` gap > 200 CP or single legal move).
- Persists out-of-sample reference statistics across 6 expanded Elo brackets (`under_1200`, `1200_1499`, `1500_1799`, `1800_2099`, `2100_2399`, `2400_plus`) plus `global`, including Win Probability Loss (`wp_loss`, `capped_wp_loss`), centipawn loss, Top-1 match rate, critical-position Top-1 benchmarks (`critical_top1_mean`), blunder rate (`blunder_rate_mean` / `std`), discrete winsorized `time_cv`, `time_iqr_ratio`, `fast_recapture_rate`, `complexity_time_corr`, and `calibrated_game_ids` for duplicate-free top-ups.

The resulting files are stored in:

- `data/reference/baseline_blitz_5k.pgn`
- `data/reference/baseline_rapid_5k.pgn`
- `data/reference/baseline_stats.json`

The script avoids rebuilding an existing baseline unless `--force`, `--calibrate-only`, or `--top-up-min-moves` is supplied.

### 1. Suspect and Control Collection

`01a_fetch_suspects.py`

Collects active Lichess accounts and classifies them into suspect and control groups. It seeds `speed_counts`, `high_elo_counts`, and `cell_counts` from existing on-disk PGNs before fetching so resumed runs maintain matched quotas.

**Suspect selection**

Uses account and rating-history indicators, including:

- Account age.
- Highest recorded Elo.
- Rating deviation and provisional status.
- Number of games played.
- Directional rating gains (trough-to-peak) over 30- and 90-day windows.

Candidates receive heuristic points based on these indicators. Accounts reaching the selection threshold are saved as `suspect_0`.

**Control selection**

Selects established active accounts using criteria such as:

- At least 25 total games.
- Account age greater than 180 days.
- Best Elo between 1,400 and 2,600.
- Rating deviation below 100.
- Non-provisional rating.

Default CLI flags support scaling up to balanced matched cohorts (e.g., `--controls 150 --suspects 50 --min-high-elo-per-speed 20 --games-per-user 45`).

Selected players' recent Blitz and Rapid games are downloaded with clock annotations.

**Output:**

- `data/raw/suspect_0_{username}.pgn`
- `data/raw/control_0_{username}.pgn`

### 2. Confirmed Cheater Collection

`01b_fetch_cheaters.py`

Collects reference accounts identified by Lichess profile data as having Terms of Service violations.

It uses a snowball collection approach:

1. Reads existing PGN files in `data/raw/` to build a seed list, interleaving Blitz and Rapid top-200 leaderboard seeds when targeting `2100+` accounts.
2. Seeds matched `(speed, elo_bracket)` quotas from existing `cheater_1_*.pgn` files on disk.
3. Extracts opponents from recent games and queries Lichess profile data in batches of up to 300 users.
4. Identifies accounts with `tosViolation = true` (including disabled closed accounts).
5. Crawls until `len(crawled) < MAX_SEED_USERS` is exhausted, the queue empties, or `TARGET_CHEATERS` is reached.

Recent Blitz and Rapid games are then downloaded for each collected account.

**Output:**

- `data/raw/cheater_1_{username}.pgn`

### 3. Feature Extraction

`02_extract_features.py`

Processes the collected PGN files and evaluates individual player moves in parallel using `chess_fairplay.engine` (`N` workers x `Threads=1, Hash=64 MB`, **40,000 nodes**, **`MultiPV=2`**).

- Scans `data/raw/` recursively, filters to valid Blitz/Rapid games using Lichess's official duration rule (`base + 40 * increment`), and processes up to **`MAX_GAMES_PER_FILE = 30`** games per PGN file by default (configurable via `--max-games` and `--min-games`).
- Supports **incremental PGN caching** by default (deduplicating on `["player", "game_id", "move_number"]` and skipping already-extracted pairs unless `--force` is passed).
- Reuses MultiPV #2 scores directly (skipping redundant post-move searches) and supports an optional transposition-safe SQLite eval cache (`--eval-cache`, 4-field FEN key, WAL mode with `busy_timeout=30000`, batched per-game writes).
- Logs average moves per game alongside `games_analyzed` to distinguish short games from missing history.

**Extracted features**

| Feature | Description |
|---|---|
| Win Probability Loss (`wp_loss`) | Logistic Win Probability drop (0-100%) between the best move and played move. |
| Centipawn Loss (`cp_loss`) | Difference between the best engine evaluation and the evaluation after the played move (with terminal checkmate/stalemate handling). |
| Top-1 Match | Whether the played move matches Stockfish's first-choice move on scorable positions. |
| MultiPV Gap (`multipv_gap_cp`) | Evaluation gap between Stockfish's #1 and #2 moves (used for forced-move filtering and complexity-time correlation). |
| Move Time & Pacing Flags | Elapsed seconds accounting for Fischer increments and rejecting negative clock-addition anomalies, plus `is_recapture` and `is_time_scramble` (`clock < 30s`). |
| Best CP / Elo / Speed | Pre-move evaluation, player/opponent Elo, and Blitz/Rapid classification. |

The resulting move-level dataset is saved as:

- `data/processed/moves_dataset.parquet`

### 4. Risk Scoring & Calibrated Classifier

`03_risk_scoring.py`

Delegates to `chess_fairplay.scoring` to enrich moves against `baseline_stats.json` across the 6 expanded Elo brackets, compute the cross-sectional heuristic score, and fit player-grouped cross-validated classifiers.

**Feature aggregation**

- Accuracy (scorable moves only): `avg_wp_loss`, `avg_cp_loss`, `top1_pct`, Best-3 game burst metrics (`peak3_wp_loss`, `peak3_top1_pct` with order-statistic bias adjustment), `blunder_rate` / `blunder_avoidance_z` (SE-scaled by `1 / sqrt(n_eff)`), and `critical_top1_pct` (requiring at least 10 critical moves and compared against dedicated critical-position baselines, emitting signed `critical_top1_delta` for ML and clipped `critical_top1_excess` for the heuristic score).
- Robust pacing (excluding time scrambles `< 30s`): discrete-endpoint winsorized `time_cv`, `time_iqr_ratio`, `fast_recapture_rate`, and Spearman `complexity_time_corr`.

**Risk tiers (unified across batch and individual lookup)**

| Risk Tier | Score |
|---|---|
| HIGH_RISK | 75-100 |
| MODERATE_SUSPICION | 50-74.9 |
| NORMAL | 0-49.9 |

**Player-grouped cross-validated ML evaluation**

Fits regularized `LogisticRegression` and `HistGradientBoostingClassifier` pipelines on 6 speed- and Elo-normalized features (`z_accuracy_wp`, `z_peak_wp`, `critical_top1_delta`, `z_time_cv`, `z_fast_recapture`, `z_complexity_corr`) under `StratifiedGroupKFold(n_splits=5, group=player)` with nested grouped `CalibratedClassifierCV(method="sigmoid")` so a player's Blitz and Rapid profiles never split across outer or inner calibration folds.

**Outputs:**

- `data/processed/scored_moves.parquet`
- `data/processed/player_risk_ranking.csv`
- `data/processed/classifier_eval.json`
- `data/processed/classifier.joblib`

### 5. Interactive Dashboard

`04_visualize_analysis.py`

Generates a standalone offline interactive HTML dashboard using Plotly, HTML, CSS, and JavaScript. Plotly is embedded directly inside the HTML file so the report renders without external CDN requests or internet access.

The dashboard combines player-level rankings with move-level information to explore behavioral patterns and investigate individual profiles.

**Main dashboard views**

- **Engine Signature Detection:** Compares centipawn loss and move-time consistency to visualize unusual combinations of accuracy and pacing.
- **Move-Time Distribution:** Compares the move-time distributions of control and confirmed reference-cheater groups, with separate Blitz and Rapid views.
- **Fraud Risk Score:** Displays risk-score distributions by player group and speed category.
- **Game Accuracy:** Compares average game-level engine agreement across groups.

**Interactive features**

- Searchable and sortable player ranking.
- Filters by player group, speed, and risk tier.
- Player-level inspection.
- Synchronized highlighting across charts.
- Optional username masking.

The dashboard uses deterministic SHA-256-based identifiers for its default masked view. This is an obfuscation feature, not secure anonymization.

**Output:**

- `reports/fraud_dashboard.html`

## Individual Player Analysis

The project also includes a separate tool for investigating individual Lichess accounts without modifying the main pipeline datasets.

### `check_player.py`

Downloads a player's recent games, evaluates their moves with Stockfish, and calculates individual risk indicators.

It combines two analysis methods.

**Cross-sectional analysis**

Uses the same cross-sectional scoring methodology, sample caps, and Elo fallbacks as `03_risk_scoring.py` to compare the player's accuracy, engine agreement, critical-position performance, and move-time behavior against the population baseline in `baseline_stats.json`.

**Self-baseline analysis**

Compares the player's recent performance against their own previous games, separately for Blitz and Rapid.

The temporal analysis:

- Separates historical games from recent games.
- Requires a minimum historical and recent sample.
- Uses historical medians and scaled Median Absolute Deviation (MAD) to measure deviations.
- Evaluates changes in accuracy, critical-position performance, and move timing.
- Applies sample-size weighting and practical-change requirements.
- Reports insufficient history rather than generating a temporal score from an inadequate sample.

By default, the temporal analysis requires at least 12 historical games and 6 recent games within a speed category.

When sufficient history is available, the final risk score can incorporate both the cross-sectional score and the temporal anomaly score.

The individual analyzer uses the same unified risk thresholds as the batch pipeline:

| Risk Tier | Score |
|---|---|
| HIGH_RISK | 75-100 |
| MODERATE_SUSPICION | 50-74.9 |
| NORMAL | 0-49.9 |

**Output:**

- `data/processed/custom_player_check.csv`

This file is separate from the main pipeline outputs.

### `player_window.py`

Provides a cross-platform (Windows, macOS, and Linux) Tkinter desktop interface for `check_player.py`.

The application allows the user to:

- Enter a Lichess username.
- Select the number of games to analyze.
- Run an individual analysis.
- View the resulting risk indicators.
- Open the main HTML dashboard in the default browser (with a dynamic count of ranked profiles).
- Explore individual player charts.

**Available charts**

1. **Signature Quadrant:** Plots centipawn loss against move-time variation, with reference players from the main ranking.
2. **Move-Time Distribution:** Displays the player's move-time histogram.
3. **Accuracy vs Bracket:** Compares individual accuracy metrics against the corresponding Elo-bracket baseline.
4. **Self-Baseline:** Compares historical and recent performance when sufficient personal game history is available.

The desktop application is an additional investigation tool, not a replacement for the batch pipeline or the HTML dashboard.

### `launch_lookup.bat`

Windows-only convenience launcher for the individual player interface.

It runs `src/player_window.py` using the project's virtual environment when available, falling back to the system Python installation otherwise. On macOS and Linux, launch the app directly with `python src/player_window.py`.

## Validation & Benchmark Results

The current persisted evaluation (`data/processed/classifier_eval.json`) covers a matched **`n=80`** labeled cohort (**40 `cheater_1`** / **40 `control_0`** profiles across 37 cheater players and 36 control players, scored against **`3,460`** out-of-sample baseline games at 40,000 nodes `MultiPV=2`, `StratifiedGroupKFold(n_splits=5, group=player)` with nested `CalibratedClassifierCV(sigmoid)`):

| Model / Scorer | Overall ROC-AUC | PR-AUC | Recall@1%FPR | Recall@5%FPR | Brier | Blitz ROC / R@5% | Rapid ROC / R@5% |
|---|---|---|---|---|---|---|---|
| Heuristic Risk Score (`fraud_risk_score`) | `0.6922` | `0.7804` | `0.325` | `0.450` | `0.2732` | `0.7625` / `0.500` | `0.5987` / `0.450` |
| **Logistic Regression (selected)** | **`0.6969`** | `0.7723` | `0.250` | **`0.475`** | **`0.2157`** | `0.7425` / `0.500` | `0.6725` / `0.450` |
| HistGradientBoosting | `0.6681` | `0.7210` | `0.250` | `0.300` | `0.2270` | `0.6200` / `0.350` | `0.7050` / `0.400` |

**Standardized logistic regression feature weights (from live `classifier_eval.json`):**
`critical_top1_excess` `+1.2917`, `z_fast_recapture` `-0.6736`, `z_accuracy_wp` `+0.4616`, `z_time_cv` `+0.4339`, `z_peak_wp` `-0.2698`, `z_complexity_corr` `-0.0615`. (The next desktop retrain after `02`/`03` will swap in signed `critical_top1_delta` and nested grouped inner CV.)

These metrics are strictly on the balanced 50/50 sample (`n=80`) and do not estimate real-world precision or recall across Lichess.

## Installation

Clone the repository:

```bash
git clone https://github.com/TotoPalacios/chess-fraud-detection.git
cd chess-fraud-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install the package and dependencies (choose pinned lockfile or editable install):

```bash
pip install -r requirements.txt
# or editable package install with dev tools (pytest):
pip install -e ".[dev]"
```

`requirements.txt` pins `chess`, `pandas`, `numpy`, `duckdb`, `pyarrow`, `scikit-learn`, `joblib`, `matplotlib`, `plotly`, `requests`, `tqdm`, and `pytest`.

Install Stockfish via your system package manager or download the binary for your operating system only if you want to run `00`, `02`, `check_player.py`, or local Stockfish mode in `web_server.py`. The **Web Studio** (`web/`) works with **zero Stockfish** for Opponent Ban Audits, PGN showcase playback, and client-side timeline inspection.

## Configuration

Copy `.env.example` to `.env` in the project root to configure optional settings:

```bash
cp .env.example .env
```

```env
LICHESS_TOKEN=
STOCKFISH_PATH=
```

Keep `.env` private and never commit API tokens to the repository.

### Lichess API Token

A token is optional for the public API requests used by the project, though authenticating with a Personal Access Token provides higher rate limits.

If configured, the scripts read `LICHESS_TOKEN` from the environment or from `.env` in the project root. Leave it blank to run anonymously.

### Stockfish

The scripts resolve the Stockfish binary automatically across Windows, macOS, and Linux in the following order:

1. `STOCKFISH_PATH` from the environment or `.env` (supports absolute paths or paths relative to the project root).
2. Project-local `stockfish/stockfish.exe` (Windows) or `stockfish/stockfish` (Windows, macOS, Linux).
3. System `PATH` lookup (`stockfish` / `stockfish.exe`).
4. Common Unix / macOS install locations (`/opt/homebrew/bin/stockfish`, `/usr/local/bin/stockfish`, `/usr/games/stockfish`, `/usr/bin/stockfish`).

The baseline, feature-extraction, and individual lookup scripts run deterministic parallel Stockfish workers (`N` workers x `Threads=1, Hash=64 MB`) at a **40,000-node** `MultiPV=2` search limit.

## Testing

Run the automated offline mocked `pytest` unit and integration suite (requires zero Stockfish):

```bash
pytest -v
```

## Usage

### 1. Launch the Zero-Stockfish Web Studio

Run the lightweight stdlib server to use the Opponent Ban Audit (Chess.com + Lichess), Game Analyzer timeline, and Forensic Showcase Gallery locally (auto-hooks Stockfish if installed):

```bash
python src/web_server.py
```

Or open `web/index.html` directly (or host `web/` on GitHub Pages) for pure client-side mode.

### 2. Build the baseline (desktop with Stockfish)

```bash
python src/00_build_baseline.py
```

To rebuild from scratch or top up starved cells without double-counting calibrated games:

```bash
python src/00_build_baseline.py --force
python src/00_build_baseline.py --top-up-min-moves 3000 --eval-cache data/processed/eval_cache.sqlite
```

### 3. Run the main pipeline

```bash
python src/run_pipeline.py
```

`run_pipeline.py` sets the project root as its working directory automatically, so it can be launched from any location. It executes the following scripts sequentially using the active Python interpreter and stops if any step fails:

1. `01a_fetch_suspects.py`
2. `01b_fetch_cheaters.py`
3. `02_extract_features.py`
4. `03_risk_scoring.py`
5. `04_visualize_analysis.py`

### 4. Run an individual player analysis

Command-line usage:

```bash
python src/check_player.py --user USERNAME --games 60
```

The analyzer also supports temporal-analysis and cache parameters such as:

```bash
python src/check_player.py --user USERNAME --games 60 --recent-games 10 --min-history 12 --eval-cache data/processed/eval_cache.sqlite
```

### 5. Open the desktop lookup interface

On Windows:

```bash
launch_lookup.bat
```

On Windows, macOS, or Linux:

```bash
python src/player_window.py
```

### 6. View the batch dashboard

Generate and open:

```text
reports/fraud_dashboard.html
```

The generated HTML file works offline out of the box (pass `--no-open` when running headless). It is git-ignored due to its embedded Plotly bundle size (~5.6 MB).

## Main Outputs

| File | Description |
|---|---|
| `baseline_stats.json` | Population-level reference statistics (including `wp_loss`, `blunder_rate_mean`/`std`, `time_cv`, and `calibrated_game_ids`) |
| `baseline_blitz_5k.pgn` | Cached Blitz baseline games |
| `baseline_rapid_5k.pgn` | Cached Rapid baseline games |
| `moves_dataset.parquet` | Extracted move-level features |
| `scored_moves.parquet` | Move-level data enriched with baseline comparisons |
| `player_risk_ranking.csv` | Main player risk ranking (`fraud_risk_score` + `ml_cheating_prob`) |
| `classifier_eval.json` | Overall and within-speed ROC-AUC, PR-AUC, Recall@1%/5% FPR, Brier score, and LR weights |
| `classifier.joblib` | Serialized calibrated ML classifier artifact |
| `custom_player_check.csv` | Individual player analysis results |
| `fraud_dashboard.html` | Standalone offline interactive dashboard (git-ignored) |

## Limitations

- Risk scores identify statistical anomalies, not confirmed cheating.
- Control accounts are selected through profile criteria and are not guaranteed to be free of engine assistance.
- Suspect accounts are selected through exploratory heuristics and are not confirmed cheaters.
- Lichess Terms of Service closures provide a reference label, but do not establish the exact behavior of every analyzed game.
- Sample sizes and available game histories limit statistical reliability.
- Playing strength, time control, rating differences, and game circumstances can affect engine agreement.
- Move-time analysis depends on the availability and quality of PGN clock annotations.
- Moves matching Stockfish's first choice are assigned zero centipawn loss directly, which can affect average loss calculations.
- While the individual analyzer aligns its cross-sectional scoring and unified risk thresholds (`50` / `75`) with the main pipeline, it also blends in temporal self-baseline scores when sufficient history is available.
- Baseline benchmarks and scoring thresholds may require further calibration.
- The dashboard's engine-signature regions are heuristic visual references, not statistically validated decision boundaries.
- **Current ML calibration & feature caveats (`n=80`, 40 `cheater_1` / 40 `control_0`):**
  - `ml_cheating_prob` is calibrated on a balanced 50/50 sample (40 cheaters / 40 controls), not real-world Lichess cheating prevalence.
  - Standardized logistic weights: `z_fast_recapture` (`-0.6736`) indicates higher fast-recapture rates lower predicted cheating probability (consistent with human reflexive recaptures vs. engine-toggle hesitation); `z_peak_wp` (`-0.2698`) shows a mild remaining sign flip likely from collinearity at `n=80`.
  - Residual sample-volume confounds exist in the labeled set (`games_analyzed` dir-agnostic AUC `0.6991`, `moves_analyzed` `0.6575`), though neither is used as a classifier feature.
  - Sample-size limits: at `n=80`, `FPR <= 1%` allows `0` false positives across 40 controls and 1 player equals 5 percentage points of recall per speed; the `2100+` Elo tail remains sparse (8 `cheater_1` vs. 1 `control_0`).
  - Baseline cells below 3,000 scorable moves: `under_1200` (Blitz `1,481`, Rapid `1,393`), Rapid `1200_1499` (`2,279`, with `wp_loss_mean` `6.851` vs. `6.215` in `under_1200`), and Rapid `2100_2399` (`2,287`).
  - Phase 1 VM feature extraction used `max_games_per_file=20` for runtime budgeting, while `src/02_extract_features.py` defaults to `MAX_GAMES_PER_FILE=30`.

## Project Status

The project includes the full analysis workflow plus the zero-Stockfish Web Studio:

- Lichess data collection and quota-seeded cohort balancing.
- Statistical baseline construction with duplicate-free top-ups.
- Stockfish-based move feature extraction with MultiPV #2 reuse and SQLite eval cache.
- Cross-sectional risk scoring and nested grouped calibrated ML classification.
- Standalone offline interactive HTML dashboard (`reports/fraud_dashboard.html`).
- Individual player analysis with 4-pillar temporal self-baseline detection.
- Cross-platform desktop interface for player investigation.
- Zero-build Web Studio (`web/` + `src/web_server.py`) for Chess.com and Lichess Opponent Ban Audits and interactive single-game Engine Match Timelines.

**Disclaimer:** This project is an experimental statistical analysis tool for research and educational purposes. Its outputs should not be used as standalone evidence to accuse or classify individual players as cheaters.
