import argparse
import os
import sys
from pathlib import Path
import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import (
    BASELINE_JSON as _BASELINE_JSON,
    CLASSIFIER_MODEL_PATH as _CLASSIFIER_MODEL_PATH,
    CP_LOSS_CAP,
    CUSTOM_CHECK_CSV as _CUSTOM_CHECK_CSV,
    DEFAULT_WORKERS,
    MAX_EFF_MOVES,
    MAX_PEAK3_MOVES,
    MIN_CRITICAL_MOVES,
    MIN_EVALUATED_MOVES,
    MULTIPV,
    NODE_LIMIT,
    OPENING_PLY_CUTOFF,
    load_lichess_token,
    read_env_value as _read_env_value,
    resolve_stockfish_path,
)
from chess_fairplay.engine import (
    CLK_REGEX,
    compute_move_time,
    evaluate_player_pgn_parallel,
    evaluate_target_player_game,
    parse_clock,
    parse_elo,
    parse_increment,
    parse_speed,
    resolve_pending_move,
    score_to_cp,
    split_pgn_texts,
)
from chess_fairplay.lichess_client import LichessClient
from chess_fairplay.scoring import (
    DEFAULT_RECENT_WINDOW,
    MIN_HISTORY_GAMES,
    MIN_RECENT_GAMES,
    compute_order_bias,
    enrich_moves_with_baseline,
    evaluate_self_baseline as _evaluate_self_baseline,
    extract_top_anomalous_games,
    load_baseline_df,
    predict_ml_cheating_prob,
    save_custom_player_result,
    score_player_with_temporal,
)

BASELINE_JSON = str(_BASELINE_JSON)
OUT_CUSTOM_CSV = str(_CUSTOM_CHECK_CSV)
MODEL_PATH = str(_CLASSIFIER_MODEL_PATH)
LICHESS_TOKEN = load_lichess_token()


def fetch_player_pgn(username: str, max_games: int) -> str:
    """Download up to max_games recent Blitz/Rapid PGNs for a Lichess player."""
    client = LichessClient(token=LICHESS_TOKEN, min_interval=0.1)
    return client.fetch_user_pgn(username, max_games=max_games, perf_type="blitz,rapid", opening=True)


def extract_player_moves(
    pgn_text: str,
    username: str,
    max_games: int,
    engine=None,
    *,
    stockfish_path: str | None = None,
    workers: int = DEFAULT_WORKERS,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    eval_cache_path: str | Path | None = None,
) -> list[dict]:
    """Extract upgraded moves for one player (parallel across workers when engine is None)."""
    if engine is None:
        sf_path = stockfish_path or resolve_stockfish_path()
        return evaluate_player_pgn_parallel(
            pgn_text,
            username=username,
            max_games=max_games,
            stockfish_path=sf_path,
            node_limit=node_limit,
            multipv=multipv,
            opening_ply=opening_ply,
            workers=workers,
            eval_cache_path=eval_cache_path,
        )

    # Sequential path when caller passes an explicit/mock engine instance (e.g. unit tests)
    import io
    import chess.pgn

    target_lower = username.lower()
    rows = []
    games_processed = 0
    for g_text in split_pgn_texts(pgn_text):
        if games_processed >= max_games:
            break
        game = chess.pgn.read_game(io.StringIO(g_text))
        if game is None:
            continue
        w = game.headers.get("White", "").lower()
        b = game.headers.get("Black", "").lower()
        if target_lower != w and target_lower != b:
            continue
        if parse_speed(game.headers.get("TimeControl", "")) not in ("blitz", "rapid"):
            continue
        rows.extend(
            evaluate_target_player_game(
                game,
                target_user=target_lower,
                group="custom_check",
                is_cheater=0,
                engine=engine,
                api_order=games_processed,
                node_limit=node_limit,
                multipv=multipv,
                opening_ply=opening_ply,
            )
        )
        games_processed += 1
    return rows


def score_custom_moves(
    moves_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    recent_window: int = DEFAULT_RECENT_WINDOW,
    min_history_games: int = MIN_HISTORY_GAMES,
    model_path: str | Path | None = None,
) -> pd.DataFrame:
    """Score a player's extracted moves via unified cross-sectional + self-baseline + ML scoring."""
    scored = score_player_with_temporal(
        moves_df,
        baseline_df,
        recent_window=recent_window,
        min_history_games=min_history_games,
        min_evaluated_moves=MIN_EVALUATED_MOVES,
    )
    if scored.empty:
        return scored
    return predict_ml_cheating_prob(scored, model_path=MODEL_PATH if model_path is None else model_path)


def main():
    parser = argparse.ArgumentParser(description="Analyze a specific Lichess player over N recent games.")
    parser.add_argument("--user", required=True, help="Lichess username")
    parser.add_argument("--games", type=int, default=60, help="Number of recent Blitz/Rapid games to download")
    parser.add_argument("--recent-games", type=int, default=DEFAULT_RECENT_WINDOW, help="Target recent window size per speed")
    parser.add_argument("--min-history", type=int, default=MIN_HISTORY_GAMES, help="Minimum prior games per speed for self-baseline")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Number of parallel Stockfish workers")
    parser.add_argument("--eval-cache", type=str, default=None, help="Optional local SQLite eval cache path")
    args = parser.parse_args()

    print(f"[*] Downloading up to {args.games} Blitz/Rapid games for '{args.user}'...")
    pgn_text = fetch_player_pgn(args.user, args.games)
    if not pgn_text.strip():
        print(f"[!] No games returned for '{args.user}'. Check the username or try again.")
        return

    sf_path = resolve_stockfish_path()
    print(f"[*] Evaluating moves with {args.workers} Stockfish worker(s) ({NODE_LIMIT:,} nodes, MultiPV={MULTIPV})...")
    rows = extract_player_moves(
        pgn_text,
        args.user,
        args.games,
        engine=None,
        stockfish_path=sf_path,
        workers=args.workers,
        eval_cache_path=args.eval_cache,
    )

    if not rows:
        print(f"[!] No clock-tagged moves after ply {OPENING_PLY_CUTOFF} found for '{args.user}'.")
        return

    moves_df = pd.DataFrame(rows)
    baseline_df = load_baseline_df(BASELINE_JSON)
    result_df = score_custom_moves(
        moves_df,
        baseline_df,
        recent_window=args.recent_games,
        min_history_games=args.min_history,
    )
    if result_df.empty:
        print(f"[!] No speed pool reached the minimum of {MIN_EVALUATED_MOVES} scorable moves for '{args.user}'.")
        return

    save_custom_player_result(result_df, OUT_CUSTOM_CSV)

    print(f"\n[OK] Evaluated {len(moves_df)} moves for '{args.user}':\n")
    display_cols = [
        "player", "speed", "max_elo", "temporal_status", "historical_games", "recent_games",
        "avg_wp_loss", "avg_cp_loss", "top1_pct", "blunder_rate", "blunder_avoidance_z",
        "time_cv", "fast_recapture_rate", "complexity_time_corr",
        "temporal_anomaly_score", "behavior_change_flag",
        "cross_sectional_score", "fraud_risk_score", "ml_cheating_prob", "risk_tier",
    ]
    avail_cols = [c for c in display_cols if c in result_df.columns]
    print(result_df[avail_cols].to_string(index=False))
    if "ml_cheating_prob" in avail_cols:
        print("\n[Note] ml_cheating_prob is a balanced-cohort score calibrated on a 50/50 sample (40 cheaters / 40 controls), not real-world Lichess prevalence.")

    top_games = extract_top_anomalous_games(enrich_moves_with_baseline(moves_df, baseline_df), top_n=5)
    if not top_games.empty:
        print("\n[*] Top 5 Most Anomalous Games (by WP Loss vs. Expected):")
        game_cols = ["speed", "lichess_url", "scorable_moves", "game_wp_loss", "exp_wp_loss", "game_top1_pct", "exp_top1_pct", "flagged_moves"]
        print(top_games[game_cols].to_string(index=False))

    print(f"\n[*] Saved result log to {OUT_CUSTOM_CSV}")


if __name__ == "__main__":
    main()
