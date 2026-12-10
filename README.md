# Chess Fair Play Detection

**Work in Progress**

A Python-based chess analytics project that identifies unusual playing patterns through engine evaluations, move accuracy and decision-time behavior.

The system compares player performance against statistical benchmarks and assigns a risk score to highlight profiles that may require further review.

## Project Overview

The project analyzes Blitz and Rapid games using Stockfish to evaluate player decisions and measure behavioral patterns.

It combines chess engine evaluations with statistical analysis to distinguish normal playing behavior from patterns that may indicate external engine assistance.

The analysis is organized around three player groups:

- **Legitimate:** Control players used to establish normal performance benchmarks.
- **Suspects:** Active accounts selected for unusual rating or account-age patterns.
- **Cheaters:** Accounts previously closed for Terms of Service violations.

A high risk score indicates statistical anomalies, not proof of cheating.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Data collection and processing |
| python-chess | PGN parsing and chess position analysis |
| Stockfish | Move evaluation and engine comparison |
| Pandas | Data manipulation |
| DuckDB | Analytical queries and risk scoring |
| Parquet | Move-level data storage |
| Plotly | Interactive dashboard and charts |
| Tkinter | Player lookup graphical interface |
| HTML / CSS / JavaScript | Dashboard interface |

## Project Structure

```text
chess-fraud-detection/
│
├── assets/
│   └── player_lookup_preview.png
│
├── data/
│   ├── raw/                 # Downloaded PGN games
│   ├── processed/           # Extracted features and rankings
│   └── reference/           # Baseline statistics
│
├── reports/
│   └── fraud_dashboard.html # Interactive dashboard
│
├── src/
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
├── stockfish/               # Local Stockfish executable
├── launch_lookup.bat        # Player lookup launcher
├── requirements.txt
└── README.md
```

## Pipeline

The project is organized into six main stages.

### 1. Baseline Construction

`00_build_baseline.py`

Collects legitimate Blitz and Rapid games from Lichess and evaluates them with Stockfish.

- Targets 5,000 games per time control.
- Filters players by rating and game eligibility.
- Builds reference statistics by speed and rating bracket.
- Saves the resulting benchmarks to `baseline_stats.json`.

### 2. Suspect Collection

`01a_fetch_suspects.py`

Collects active accounts using profile and rating-history signals.

Main filters include:

- Recently created accounts with high ratings.
- Significant rating increases over a short period.
- Existing legitimate control accounts for comparison.

### 3. Confirmed Cheater Collection

`01b_fetch_cheaters.py`

Collects accounts previously identified and closed for Terms of Service violations.

These profiles provide a reference group for evaluating the scoring model.

### 4. Feature Extraction

`02_extract_features.py`

Processes PGN games and evaluates player decisions using Stockfish.

The extracted features include:

| Feature | Description |
|---|---|
| Centipawn Loss | Evaluation difference between the best move and the played move. |
| Move Time | Time spent making each move. |
| Top-1 Match | Whether the played move matches Stockfish's first choice. |
| Critical Top-1 | Top-1 accuracy in selected critical positions. |
| Average Move Time | Mean decision time across evaluated moves. |
| Time CV | Coefficient of variation of move times. |

The resulting move-level dataset is saved as `moves_dataset.parquet`.

### 5. Risk Scoring

`03_risk_scoring.py`

Uses DuckDB to aggregate player-level metrics and compare them against the baseline.

Players are evaluated by speed and rating bracket.

The scoring model combines:

- Accuracy deviations from baseline.
- Top-1 engine agreement.
- Consistency in move timing.
- Engine agreement in critical positions.

Each eligible player receives a score between 0 and 100.

**Risk tiers**

| Risk Tier | Score |
|---|---:|
| HIGH_RISK | 75–100 |
| MODERATE_SUSPICION | 45–74.9 |
| NORMAL | 0–44.9 |

A minimum of 25 evaluated moves is required for a player profile to receive a score.

The outputs are:

- `player_risk_ranking.csv`
- `scored_moves.parquet`

### 6. Interactive Dashboard

`04_visualize_analysis.py`

Generates `reports/fraud_dashboard.html` using Plotly.

The dashboard includes:

- Player risk distribution.
- Accuracy and behavioral comparisons.
- Move-time patterns.
- Player-level investigation.
- Interactive ranking with search, sorting and filters.

Selecting a player highlights their data across the dashboard views.

**Live Dashboard:** [Open Interactive Dashboard](https://totopalacios.github.io/chess-fraud-detection/reports/fraud_dashboard.html)

## Player Lookup

The project also includes a Windows launcher (`launch_lookup.bat`) for individual player analysis.

![Player Lookup Preview](assets/player_lookup_preview.png)

Users can:

- Enter a Lichess username and select the number of games to analyze.
- Fetch games and run local Stockfish evaluations.
- Compare player metrics against baseline benchmarks.
- View an individual risk score and performance summary.
- Open the HTML dashboard or access player-specific diagnostic charts.

The diagnostic window includes three views:

- **Signature Quadrant:** Compares centipawn loss and move-time consistency.
- **Move-Time:** Examines the distribution of decision times.
- **Accuracy vs. Bracket:** Compares player accuracy against the corresponding rating benchmark.

## Validation

The scoring pipeline calculates two reference error indicators:

- **False Positive Rate (FPR):** Percentage of `control_0` profiles receiving a non-normal risk tier.
- **False Negative Rate (FNR):** Percentage of `cheater_1` profiles receiving a normal risk tier.

Moderate suspicion and high risk are both counted as flagged profiles for the FPR calculation.

These metrics are calculated on profiles that pass the minimum evaluated-move requirement. They should be interpreted in the context of the selected samples, not as estimates of real-world detection accuracy.

## Installation

Clone the repository:

```bash
git clone https://github.com/TotoPalacios/chess-fraud-detection.git
cd chess-fraud-detection
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the Stockfish executable and place it at:

```text
stockfish/stockfish.exe
```

The project also requires its input PGN datasets. The baseline script can collect reference games, while the suspect and cheater collection scripts retrieve their respective samples.

## Usage

### Full Pipeline

Run the complete pipeline:

```bash
python src/run_pipeline.py
```

The pipeline executes each stage in order and stops if a script fails.

### Interactive Dashboard

To open the dashboard locally, open:

```text
reports/fraud_dashboard.html
```

The dashboard is also available online through GitHub Pages:

[Open Interactive Dashboard](https://totopalacios.github.io/chess-fraud-detection/reports/fraud_dashboard.html)

### Individual Player Analysis

On Windows, run:

```powershell
.\launch_lookup.bat
```

Enter a Lichess username, select the number of games and click **Analyze**.

The interface provides an individual player summary and access to diagnostic charts.

## Limitations

- Risk scores identify statistical anomalies, not confirmed cheating.
- Player samples are limited and depend on available game data.
- Playing strength, time control and rating differences can affect engine agreement.
- Move-time analysis depends on the availability and quality of clock data.
- The scoring thresholds and baseline benchmarks may require further calibration.
- False positive and false negative rates depend on the selected reference groups.

## Current Status

The main data collection, feature extraction, scoring and visualization stages are implemented.

The project is currently focused on improving the scoring methodology, validating results and refining the interactive dashboard.
