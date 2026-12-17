import argparse
import glob
import os
import sys
import time
from pathlib import Path
import chess.pgn
import pandas as pd
from tqdm import tqdm

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import (
    BASELINE_JSON,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_WORKERS,
    MOVES_PARQUET,
    MULTIPV,
    NODE_LIMIT,
    OPENING_PLY_CUTOFF,
    VALID_SPEEDS,
    resolve_stockfish_path,
)
from chess_fairplay.engine import (
    analyze_pgn_file,
    evaluate_pgn_files_parallel,
    parse_filename_metadata,
    parse_speed,
)
from chess_fairplay.scoring import validate_multipv_baseline_compat

RAW_DIR = str(DATA_RAW_DIR)
OUT_PATH = str(MOVES_PARQUET)
MAX_GAMES_PER_FILE = 30

# Required columns for the v2 upgraded feature schema (Win Prob + MultiPV + pacing flags)
REQUIRED_SCHEMA_COLS = {
    "game_id",
    "player",
    "speed",
    "wp_loss",
    "cp_loss",
    "multipv_gap_cp",
    "is_scorable",
    "is_critical",
    "is_recapture",
    "is_time_scramble",
}

os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)


def count_eligible_games(filepath: str, target_user: str) -> int:
    """Count valid Blitz/Rapid games for target_user in a PGN file via fast header scan."""
    target_lower = target_user.lower()
    count = 0
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        while True:
            hdrs = chess.pgn.read_headers(f)
            if hdrs is None:
                break
            w = hdrs.get("White", "").lower()
            b = hdrs.get("Black", "").lower()
            if target_lower != w and target_lower != b:
                continue
            if parse_speed(hdrs.get("TimeControl", "")) in VALID_SPEEDS:
                count += 1
    return count


def load_cached_moves(parquet_path: str, force: bool = False) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Load existing moves_dataset.parquet for incremental extraction if schema matches v2."""
    if force or not os.path.exists(parquet_path):
        return pd.DataFrame(), {}

    try:
        cached = pd.read_parquet(parquet_path)
    except Exception as exc:
        print(f"[!] Could not read existing cache ({exc}); running full extraction.")
        return pd.DataFrame(), {}

    if not REQUIRED_SCHEMA_COLS.issubset(set(cached.columns)):
        print("[*] Existing moves_dataset.parquet uses legacy schema; triggering full v2 rebuild.")
        return pd.DataFrame(), {}

    skip_map: dict[str, set[str]] = {}
    for player, grp in cached.groupby("player", sort=False):
        skip_map[str(player).lower()] = set(grp["game_id"].dropna().astype(str).unique())

    return cached, skip_map


def run_feature_extraction(
    *,
    raw_dir: str = RAW_DIR,
    out_path: str = OUT_PATH,
    max_games_per_file: int = MAX_GAMES_PER_FILE,
    min_games_per_file: int = 0,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    workers: int = DEFAULT_WORKERS,
    force: bool = False,
    eval_cache_path: str | Path | None = None,
    baseline_json_path: str | Path = BASELINE_JSON,
) -> pd.DataFrame:
    """Extract move-level Win-Prob, MultiPV, and pacing features across raw PGNs in parallel."""
    validate_multipv_baseline_compat(multipv, baseline_json_path)

    pgn_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.pgn"), recursive=True))
    if not pgn_files:
        print("[!] No .pgn files found in data/raw/. Run the download scripts first.")
        return pd.DataFrame()

    if min_games_per_file > 0:
        kept = []
        skipped = 0
        for fp in pgn_files:
            _, _, user = parse_filename_metadata(fp)
            if count_eligible_games(fp, user) >= min_games_per_file:
                kept.append(fp)
            else:
                skipped += 1
        print(f"[*] History-length filter (--min-games {min_games_per_file}): kept {len(kept)}/{len(pgn_files)} files (skipped {skipped}).")
        pgn_files = kept
        if not pgn_files:
            print("[!] No PGN files met --min-games threshold.")
            return pd.DataFrame()

    group_counts = {}
    for fp in pgn_files:
        grp, _, _ = parse_filename_metadata(fp)
        group_counts[grp] = group_counts.get(grp, 0) + 1
    print(f"[*] Discovered {len(pgn_files)} PGN files (cap={max_games_per_file} games/file): {group_counts}")

    cached_df, skip_map = load_cached_moves(out_path, force=force)
    if skip_map:
        cached_games = sum(len(gids) for gids in skip_map.values())
        print(f"[*] Incremental cache active: {len(cached_df):,} moves across {cached_games:,} cached (player, game_id) pairs.")

    engine_path = resolve_stockfish_path()
    cache_note = f" | cache={eval_cache_path}" if eval_cache_path else ""
    print(
        f"[*] Running parallel Stockfish extraction ({engine_path}) | "
        f"{workers} workers x (Threads=1, Hash=64MB) | {node_limit:,} nodes | MultiPV={multipv} | ply>{opening_ply}{cache_note}"
    )

    pbar = tqdm(total=len(pgn_files), desc="Extracting PGNs", unit="file")
    t0 = time.perf_counter()
    new_rows = evaluate_pgn_files_parallel(
        pgn_files,
        engine_path,
        max_games_per_file=max_games_per_file,
        skip_game_ids_by_player=skip_map,
        node_limit=node_limit,
        multipv=multipv,
        opening_ply=opening_ply,
        workers=workers,
        progress_callback=pbar.update,
        eval_cache_path=eval_cache_path,
    )
    pbar.close()
    dt = time.perf_counter() - t0

    new_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame()
    if not cached_df.empty and not new_df.empty:
        df = pd.concat([cached_df, new_df], ignore_index=True)
    elif not cached_df.empty:
        df = cached_df
    else:
        df = new_df

    if df.empty:
        print("[!] No evaluated moves produced.")
        return df

    df = df.drop_duplicates(subset=["player", "game_id", "move_number"], keep="last").reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    df.to_parquet(out_path, index=False)

    scorable = df[df["is_scorable"] == 1]
    print(
        f"\n[OK] Saved {len(df):,} total moves ({len(scorable):,} scorable; +{len(new_df):,} new in {dt:.1f}s) -> {out_path}\n"
    )
    summary = scorable.groupby("group")[["wp_loss", "cp_loss", "top1_match", "move_time"]].mean()
    # Log games_analyzed and average moves/game per cohort to separate fewer fetched games from shorter games
    per_player_games = df.groupby(["group", "player"])["game_id"].nunique().groupby("group").mean()
    per_game_moves = scorable.groupby(["group", "player", "game_id"]).size().groupby("group").mean()
    summary["avg_games_per_player"] = per_player_games
    summary["avg_moves_per_game"] = per_game_moves
    print(summary.round(3))
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract upgraded Stockfish MultiPV + Win-Prob features in parallel.")
    parser.add_argument("--force", action="store_true", help="Ignore existing cache and re-extract all PGNs.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Number of parallel Stockfish workers.")
    parser.add_argument("--max-games", type=int, default=MAX_GAMES_PER_FILE, help="Fixed max recent Blitz/Rapid games per PGN file (identical across cohorts).")
    parser.add_argument("--min-games", type=int, default=0, help="Optional minimum eligible Blitz/Rapid games per file (0=disabled to avoid survivorship bias).")
    parser.add_argument("--node-limit", type=int, default=NODE_LIMIT, help="Stockfish node limit per position.")
    parser.add_argument("--multipv", type=int, default=MULTIPV, help="Stockfish MultiPV setting (MultiPV=3 requires a MultiPV=3 baseline_stats.json).")
    parser.add_argument("--eval-cache", type=str, default=None, help="Optional local SQLite eval cache path (e.g., data/processed/eval_cache.sqlite).")
    return parser


def main(argv: list[str] | None = None):
    args = build_arg_parser().parse_args(argv)

    run_feature_extraction(
        max_games_per_file=args.max_games,
        min_games_per_file=args.min_games,
        node_limit=args.node_limit,
        multipv=args.multipv,
        workers=args.workers,
        force=args.force,
        eval_cache_path=args.eval_cache,
    )


if __name__ == "__main__":
    main()
