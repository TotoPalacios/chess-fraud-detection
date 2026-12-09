# Chess Fair Play Detection

**Work in Progress**

Python-based data analytics project focused on detecting suspicious chess behavior through move accuracy, decision times and statistical anomalies.

The goal is to build a fair play detection system that identifies unusual playing patterns and assigns a risk score to each player, using an approach inspired by fraud prevention and risk analytics.

## Project Overview

The project will analyze chess games using Stockfish to evaluate player decisions and identify patterns that may indicate external engine assistance.

Rather than relying on a single metric, the system will combine chess engine evaluations with behavioral analysis to build an explainable risk scoring model.

## Planned Tech Stack

- **Python:** Data ingestion, processing and feature extraction.
- **python-chess:** PGN parsing and chess position analysis.
- **Stockfish:** Move evaluation and engine comparison.
- **DuckDB:** Analytical queries and risk scoring.
- **Parquet:** Efficient storage of processed game data.
- **Power BI:** Interactive dashboard and risk monitoring.

## Development Roadmap

### 1. Data Collection & Processing

- Collect chess games from Lichess public databases and APIs.
- Filter games by time control, player rating and game length.
- Extract move timestamps when available.
- Process PGN files without loading entire datasets into memory.

### 2. Feature Engineering

Use Stockfish to evaluate moves and extract relevant behavioral metrics.

Planned features include:

| Feature | Description |
|---|---|
| Centipawn Loss | Difference between the played move and the engine's best move. |
| Move Time | Time spent making each move. |
| Top-1 Match | Whether the player selected the engine's first choice. |
| Top-2 Match | Whether the player selected the engine's second choice. |
| Evaluation Gap | Difference in evaluation between the best and second-best engine moves. |
| ACPL | Average Centipawn Loss across a game or player history. |
| Suboptimal Engine Selection | Detection of second-best engine moves that result in significant evaluation losses. |

### 3. Risk Scoring & Analytics

Use DuckDB to aggregate player-level metrics and build an explainable suspicion score (0-100).

Planned detection signals:

- Unusually consistent move times in complex positions.
- Sudden improvements in playing accuracy.
- High engine top-move agreement in difficult positions.
- Significant deviations from a player's historical performance.

### 4. Power BI Dashboard

Build an interactive dashboard focused on risk monitoring and decision-making.

Planned views:

- **Executive Overview:** Games analyzed, flagged players and risk score distribution.
- **Risk Analysis:** Accuracy patterns, behavioral anomalies and detection thresholds.
- **Player Investigation:** Historical performance, move times and suspicious game patterns.

## Current Status

<escape>🚧</escape> Work in progress. Initial development will focus on data collection, PGN processing and Stockfish integration.

The project will initially use a limited sample of games to validate the methodology before scaling up.
