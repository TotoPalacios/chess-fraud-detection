# Chess Fair Play Detection

A Python-based chess analytics project that identifies unusual playing patterns through Stockfish evaluations, move accuracy, and decision-time behavior.

The system compares player performance against statistical benchmarks and assigns risk scores to highlight profiles that may require further review. It also includes an individual player analysis tool that compares recent behavior against the player's own historical performance.

A high risk score indicates statistical anomalies, not proof of cheating.

## Project Overview

> **Technical Reference:** For the exact mathematical formulas, DuckDB aggregation logic, order-statistic adjustments, and end-to-end data-flow diagram, see [METHODOLOGY.md](METHODOLOGY.md).

The project analyzes Blitz and Rapid games from Lichess using Stockfish to evaluate player decisions and measure behavioral patterns.

It combines chess engine evaluations with statistical analysis to identify patterns that may be consistent with external engine assistance.

The analysis uses three player groups:

- **Control (`control_0`):** Established accounts selected as a reference for normal playing behavior. These accounts are not independently verified as legitimate.
- **Suspects (`suspect_0`):** Active accounts selected through exploratory profile and rating-history heuristics. They are candidates for analysis, not confirmed cheaters.
- **Confirmed reference cheaters (`cheater_1`):** Accounts identified through Lichess profile data as having been closed for Terms of Service violations.

The project uses two complementary approaches:

- **Cross-sectional analysis:** Compares a player's behavior against population-level benchmarks.
- **Self-baseline analysis:** Compares a player's recent behavior against their own previous games.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Data collection, processing, and analysis |
| python-chess | PGN parsing and chess position handling |
| Stockfish | Parallel MultiPV=2 move evaluation and engine comparison |
| Pandas / NumPy | Data manipulation and robust statistical calculations |
| DuckDB | Analytical enrichment and baseline joins |
| PyArrow | Parquet file support |
| scikit-learn | Player-grouped cross-validated classifiers and Platt calibration |
| Matplotlib | Individual player charts |
| Plotly | Offline interactive HTML dashboard |
| Requests | Lichess API requests with retry and backoff |
| tqdm | Command-line progress indicators |
| pytest | Automated unit and integration test suite |
| Tkinter | Cross-platform individual player lookup interface |
| HTML / CSS / JavaScript | Dashboard interface |

## Project Structure

```text
chess-fraud-detection/
├── data/
│   ├── raw/                    # Downloaded PGN files
│   ├── processed/              # Extracted features, rankings, and classifier_eval.json
│   └── reference/              # Baseline PGNs and baseline_stats.json
│
├── reports/
│   └── fraud_dashboard.html    # Standalone offline interactive dashboard
│
├── src/
│   ├── chess_fairplay/         # Shared core package (single source of truth)
│   │   ├── __init__.py
│   │   ├── config.py           # Canonical paths, .env loading, Stockfish resolution
│   │   ├── engine.py           # Parallel Stockfish MultiPV=2, Win Prob Loss, clock parsing
│   │   ├── lichess_client.py   # Shared Lichess HTTP client with retry/rate-limit handling
│   │   └── scoring.py          # Unified cross-sectional, temporal, and CV classifier scoring
│   ├── 00_build_baseline.py
│   ├── 01a_fetch_suspects.py
│   ├── 01b_fetch_cheaters.py
│   ├── 02_extract_features.py
│   ├── 03_risk_scoring.py
│   ├── 04_visualize_analysis.py
│   ├── check_player.py
│   ├── player_window.py
│   └── run_pipeline.py
│
├── tests/                      # Automated pytest suite
│   ├── conftest.py
│   ├── test_fairplay_core.py
│   └── test_extraction_and_scoring.py
│
├── stockfish/                  # Optional local Stockfish binary location
│   └── stockfish.exe           # (or `stockfish` on macOS/Linux)
│
├── .env.example                # Template for optional Lichess token and Stockfish path
├── launch_lookup.bat           # Windows convenience launcher for player_window.py
├── requirements.txt
├── METHODOLOGY.md
└── README.md
```

## Data Pipeline

The main pipeline consists of five sequential scripts, preceded by a separate baseline construction step.

### 0. Baseline Construction

`00_build_baseline.py`

Builds the statistical reference dataset used by the scoring system.

- Collects Blitz and Rapid games from Lichess tournaments and active players across the full rating spectrum (`min_elo = 800`, including `--supplement-low-elo` for `<1500` brackets).
- Evaluates positions in parallel via `ProcessPoolExecutor` (`N` workers x `Threads=1, Hash=64 MB`) using Stockfish at **40,000 nodes with `MultiPV=2`**, excluding the opening (`ply <= 16`), decided positions (`|best_cp| > 350`), and forced moves (`MultiPV` gap > 200 CP or single legal move).
- Persists out-of-sample reference statistics across 6 expanded Elo brackets (`under_1200`, `1200_1499`, `1500_1799`, `1800_2099`, `2100_2399`, `2400_plus`) plus `global`, including Win Probability Loss (`wp_loss`, `capped_wp_loss`), centipawn loss, Top-1 match rate, dedicated critical-position Top-1 benchmarks (`critical_top1_mean`), discrete winsorized `time_cv`, `time_iqr_ratio`, `fast_recapture_rate`, and `complexity_time_corr`.

The resulting files are stored in:

- `data/reference/baseline_blitz_5k.pgn`
- `data/reference/baseline_rapid_5k.pgn`
- `data/reference/baseline_stats.json`

The script avoids rebuilding an existing baseline unless `--force` or `--calibrate-only` is supplied.

### 1. Suspect and Control Collection

`01a_fetch_suspects.py`

Collects active Lichess accounts and classifies them into suspect and control groups.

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

The script targets 80 suspects and 100 controls.

Selected players' recent Blitz and Rapid games are downloaded with clock annotations.

**Output:**

- `data/raw/suspect_0_{username}.pgn`
- `data/raw/control_0_{username}.pgn`

### 2. Confirmed Cheater Collection

`01b_fetch_cheaters.py`

Collects reference accounts identified by Lichess profile data as having Terms of Service violations.

It uses a snowball collection approach:

1. Reads existing PGN files in `data/raw/` to build a list of seed players.
2. Extracts opponents from their recent games.
3. Queries Lichess profile data in batches.
4. Identifies accounts with `tosViolation = true` that are not disabled.
5. Adds newly identified accounts to the search queue.
6. Repeats the process until the target of 50 accounts is reached or the available search queue is exhausted.

The crawler examines up to 40 seed players and retrieves opponents from up to 100 recent games per seed. Profile requests are processed in batches of up to 300 users.

Recent Blitz and Rapid games are then downloaded for each collected account.

**Output:**

- `data/raw/cheater_1_{username}.pgn`

### 3. Feature Extraction

`02_extract_features.py`

Processes the collected PGN files and evaluates individual player moves in parallel using `chess_fairplay.engine` (`N` workers x `Threads=1, Hash=64 MB`, **40,000 nodes**, **`MultiPV=2`**).

- Scans `data/raw/` recursively, filters to valid Blitz/Rapid games using Lichess's official duration rule (`base + 40 * increment`), and processes up to 15 games per PGN file.
- Supports **incremental PGN caching** by default (skipping already-extracted `(player, game_id)` pairs unless `--force` is passed).
- Excludes opening theory (`ply <= 16`) and flags decided positions (`|best_cp| > 350`) and forced moves (`multipv_gap_cp > 200` or single legal move) so accuracy metrics are computed strictly on meaningful non-forced decisions while retaining timing/recapture context.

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

- Accuracy (scorable moves only): `avg_wp_loss`, `avg_cp_loss`, `top1_pct`, Best-3 game burst metrics (`peak3_wp_loss`, `peak3_top1_pct` with order-statistic bias adjustment), and `critical_top1_pct` (requiring at least 10 critical moves and compared against dedicated critical-position baselines).
- Robust pacing (excluding time scrambles `< 30s`): discrete-endpoint winsorized `time_cv`, `time_iqr_ratio`, `fast_recapture_rate`, and Spearman `complexity_time_corr`.

**Risk tiers (unified across batch and individual lookup)**

| Risk Tier | Score |
|---|---|
| HIGH_RISK | 75-100 |
| MODERATE_SUSPICION | 50-74.9 |
| NORMAL | 0-49.9 |

**Player-grouped cross-validated ML evaluation**

Fits regularized `LogisticRegression` and `HistGradientBoostingClassifier` pipelines under `StratifiedGroupKFold(n_splits=5, group=player)` with within-fold Platt scaling so labeled profiles receive leak-free out-of-fold calibrated probabilities (`ml_cheating_prob` / `ml_risk_score`).

**Outputs:**

- `data/processed/scored_moves.parquet`
- `data/processed/player_risk_ranking.csv`
- `data/processed/classifier_eval.json`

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

The main scoring pipeline evaluates both heuristic tier rates and leak-free out-of-fold ML classification (`StratifiedGroupKFold(n_splits=5, group=player)`, 168 labeled profiles across 47 `cheater_1` and 99 `control_0` players, calibrated against 3,000 out-of-sample baseline games at 40,000 nodes `MultiPV=2`):

| Model / Scorer | OOF ROC-AUC | OOF PR-AUC | Brier Score |
|---|---|---|---|
| Heuristic Risk Score (`fraud_risk_score`) | `0.6436` | `0.6124` | `0.1849` |
| Regularized Logistic Regression (Platt calibrated) | `0.8495` | `0.6533` | `0.1471` |
| HistGradientBoosting (Platt calibrated, selected) | **`0.8827`** | **`0.7957`** | **`0.1363`** |

**Heuristic cohort tier breakdown (253 scored profiles across all 230 raw PGNs):**

- `control_0` (118 profiles): **0.0%** `HIGH_RISK` (0/118), **0.8%** flagged `!= NORMAL` (1/118).
- `cheater_1` (50 profiles): **18.0%** `HIGH_RISK` (9/50), **28.0%** flagged `!= NORMAL` (14/50). Note that Lichess `tosViolation` includes non-engine offenses and intermittent cheating across games.
- `suspect_0` (85 profiles): **2.4%** `HIGH_RISK` (2/85), **4.7%** flagged `!= NORMAL` (4/85).

These indicators describe performance on the selected samples and should not be interpreted as estimates of real-world detection accuracy.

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

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

The requirements file includes:

```text
chess
pandas
numpy
duckdb
pyarrow
scikit-learn
matplotlib
plotly
requests
tqdm
```

Install Stockfish via your system package manager or download the binary for your operating system (see **Configuration** below).

The project also requires access to the Lichess API for data collection and individual player analysis.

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

Run the automated `pytest` unit and integration suite:

```bash
pytest -v
```

## Usage

### 1. Build the baseline

Run this step before the main pipeline:

```bash
python src/00_build_baseline.py
```

To rebuild an existing baseline:

```bash
python src/00_build_baseline.py --force
```

### 2. Run the main pipeline

```bash
python src/run_pipeline.py
```

`run_pipeline.py` sets the project root as its working directory automatically, so it can be launched from any location. It executes the following scripts sequentially using the active Python interpreter and stops if any step fails:

1. `01a_fetch_suspects.py`
2. `01b_fetch_cheaters.py`
3. `02_extract_features.py`
4. `03_risk_scoring.py`
5. `04_visualize_analysis.py`

### 3. Run an individual player analysis

Command-line usage:

```bash
python src/check_player.py --user USERNAME --games 60
```

The analyzer also supports temporal-analysis parameters such as:

```bash
python src/check_player.py --user USERNAME --games 60 --recent-games 10 --min-history 12
```

### 4. Open the desktop lookup interface

On Windows:

```bash
launch_lookup.bat
```

On Windows, macOS, or Linux:

```bash
python src/player_window.py
```

### 5. View the dashboard

Open:

```text
reports/fraud_dashboard.html
```

The generated HTML file works offline out of the box and can also be hosted through GitHub Pages.

## Main Outputs

| File | Description |
|---|---|
| `baseline_stats.json` | Population-level reference statistics (including `capped_cp_loss` and `time_cv`) |
| `baseline_blitz_5k.pgn` | Cached Blitz baseline games |
| `baseline_rapid_5k.pgn` | Cached Rapid baseline games |
| `moves_dataset.parquet` | Extracted move-level features |
| `scored_moves.parquet` | Move-level data enriched with baseline comparisons |
| `player_risk_ranking.csv` | Main player risk ranking |
| `custom_player_check.csv` | Individual player analysis results |
| `fraud_dashboard.html` | Standalone offline interactive dashboard |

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
- **Phase 1 ML calibration & feature caveats (`n=80`, 40 `cheater_1` / 40 `control_0`):**
  - `ml_cheating_prob` is calibrated on a balanced 50/50 sample (40 cheaters / 40 controls), not real-world Lichess cheating prevalence.
  - Standardized logistic weights: `z_fast_recapture` (`-0.6736`) indicates higher fast-recapture rates lower predicted cheating probability (consistent with human reflexive recaptures vs. engine-toggle hesitation); `z_peak_wp` (`-0.2698`) shows a mild remaining sign flip likely from collinearity at `n=80`.
  - Residual sample-volume confounds exist in the labeled set (`games_analyzed` dir-agnostic AUC `0.6991`, `moves_analyzed` `0.6575`), though neither is used as a classifier feature.
  - Sample-size limits: at `n=80`, `FPR <= 1%` allows `0` false positives across 40 controls and 1 player equals 5 percentage points of recall per speed; the `2100+` Elo tail remains sparse (8 `cheater_1` vs. 1 `control_0`).
  - Baseline cells below 3,000 scorable moves: `under_1200` (Blitz `1,481`, Rapid `1,393`), Rapid `1200_1499` (`2,279`, with `wp_loss_mean` `6.851` vs. `6.215` in `under_1200`), and Rapid `2100_2399` (`2,287`).
  - Phase 1 VM feature extraction used `max_games_per_file=20` for runtime budgeting, while `src/02_extract_features.py` defaults to `MAX_GAMES_PER_FILE=30`.

## Project Status

The project is complete and includes the full analysis workflow:

- Lichess data collection and player classification.
- Statistical baseline construction.
- Stockfish-based move feature extraction.
- Cross-sectional risk scoring.
- Standalone offline interactive HTML dashboard.
- Individual player analysis with temporal self-baseline detection.
- Cross-platform desktop interface for player investigation.

**Disclaimer:** This project is an experimental statistical analysis tool for research and educational purposes. Its outputs should not be used as standalone evidence to accuse or classify individual players as cheaters.
