import os
import re
import io
import json
import argparse
import requests
import chess
import chess.pgn
import chess.engine
import duckdb
import pandas as pd

ENGINE_PATH = r"stockfish\stockfish.exe"
BASELINE_JSON = "data/reference/baseline_stats.json"
OUT_CUSTOM_CSV = "data/processed/custom_player_check.csv"

CLK_REGEX = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
NODE_LIMIT = 12000
HEADERS = {
    "User-Agent": "ChessFairPlayResearch/1.0 (https://github.com/TotoPalacios/chess-fraud-detection)"
}


def parse_clock(comment: str) -> float | None:
    match = CLK_REGEX.search(comment)
    if not match:
        return None
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    pov = score.pov(turn)
    if pov.is_mate():
        mate_in = pov.mate()
        return 10000 - (abs(mate_in) * 100) if mate_in > 0 else -10000 + (abs(mate_in) * 100)
    return max(-10000, min(10000, pov.score()))


def fetch_player_pgn(username: str, max_games: int) -> str:
    url = f"https://lichess.org/api/games/user/{username}"
    params = {
        "max": max_games,
        "perfType": "blitz,rapid",
        "clocks": "true",
        "evals": "false",
        "opening": "true",
    }
    resp = requests.get(
        url,
        params=params,
        headers={"Accept": "application/x-chess-pgn", **HEADERS},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.text


def extract_player_moves(pgn_text: str, username: str, max_games: int, engine: chess.engine.SimpleEngine) -> list[dict]:
    target_user = username.lower()
    rows = []
    games_processed = 0
    stream = io.StringIO(pgn_text)

    while games_processed < max_games:
        game = chess.pgn.read_game(stream)
        if game is None:
            break

        white = game.headers.get("White", "").lower()
        black = game.headers.get("Black", "").lower()
        if target_user == white:
            target_color = chess.WHITE
            player_elo = int(game.headers.get("WhiteElo", 1500))
            opp_elo = int(game.headers.get("BlackElo", 1500))
        elif target_user == black:
            target_color = chess.BLACK
            player_elo = int(game.headers.get("BlackElo", 1500))
            opp_elo = int(game.headers.get("WhiteElo", 1500))
        else:
            continue

        games_processed += 1
        game_id = game.headers.get("Site", "").split("/")[-1]
        time_control = game.headers.get("TimeControl", "")
        date_played = game.headers.get("UTCDate", "")

        board = game.board()
        prev_clock = None
        ply = 0
        pending_move = None

        for node in game.mainline():
            ply += 1
            move = node.move
            turn = board.turn
            clk = parse_clock(" ".join(node.comments))

            if pending_move is not None:
                info_after = engine.analyse(board, chess.engine.Limit(nodes=NODE_LIMIT))
                played_cp = score_to_cp(info_after["score"], target_color)
                cp_loss = max(0, min(1000, pending_move["best_cp"] - played_cp))
                pending_move["cp_loss"] = cp_loss
                rows.append(pending_move)
                pending_move = None

            if turn == target_color:
                move_time = None
                if prev_clock is not None and clk is not None:
                    move_time = round(max(0.0, prev_clock - clk), 2)

                if ply > 10 and clk is not None and move_time is not None:
                    info = engine.analyse(board, chess.engine.Limit(nodes=NODE_LIMIT))
                    best_move = info["pv"][0] if "pv" in info else None
                    best_cp = score_to_cp(info["score"], turn)
                    is_top1 = int(move == best_move)

                    record = {
                        "game_id": game_id,
                        "date": date_played,
                        "time_control": time_control,
                        "player": target_user,
                        "group": "custom_check",
                        "is_cheater_label": 0,
                        "player_elo": player_elo,
                        "opp_elo": opp_elo,
                        "move_number": (ply + 1) // 2,
                        "clock_seconds": clk,
                        "move_time": move_time,
                        "best_cp": best_cp,
                        "cp_loss": 0,
                        "top1_match": is_top1,
                    }

                    if is_top1:
                        rows.append(record)
                    else:
                        pending_move = record

                if clk is not None:
                    prev_clock = clk

            board.push(move)

        if pending_move is not None:
            info_after = engine.analyse(board, chess.engine.Limit(nodes=NODE_LIMIT))
            played_cp = score_to_cp(info_after["score"], target_color)
            pending_move["cp_loss"] = max(0, min(1000, pending_move["best_cp"] - played_cp))
            rows.append(pending_move)

    return rows


def load_baseline_df(json_path: str) -> pd.DataFrame:
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Baseline file not found at {json_path}. Run src/00_build_baseline.py first.")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    control_benchmarks = payload.get("benchmarks", {}).get("control_0", {})
    rows = []
    for speed, brackets in control_benchmarks.items():
        for bracket, metrics in brackets.items():
            rows.append({
                "speed": speed,
                "elo_bracket": bracket,
                "ref_cp_loss_mean": metrics["cp_loss_mean"],
                "ref_cp_loss_std": max(metrics["cp_loss_std"], 1.0),
                "ref_top1_mean": metrics["top1_mean"],
                "ref_top1_std": max(metrics["top1_std"], 0.05),
                "ref_time_mean": metrics["move_time_mean"],
                "ref_time_std": max(metrics["move_time_std"], 0.5),
            })
    return pd.DataFrame(rows)


def score_custom_moves(moves_df: pd.DataFrame, baseline_df: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect(database=":memory:")
    con.register("moves_df", moves_df)
    con.register("baseline_ref", baseline_df)

    query = """
    WITH enriched AS (
        SELECT
            m.*,
            CASE
                WHEN TRY_CAST(SPLIT_PART(CAST(time_control AS VARCHAR), '+', 1) AS INTEGER) < 480 THEN 'blitz'
                ELSE 'rapid'
            END AS speed,
            CASE
                WHEN player_elo < 1600 THEN 'under_1600'
                WHEN player_elo < 1900 THEN '1600_1899'
                WHEN player_elo < 2200 THEN '1900_2199'
                ELSE '2200_plus'
            END AS elo_bracket
        FROM moves_df m
    ),
    joined AS (
        SELECT
            e.*,
            COALESCE(r_exact.ref_cp_loss_mean, r_glob.ref_cp_loss_mean) AS ref_cp_loss_mean,
            COALESCE(r_exact.ref_cp_loss_std, r_glob.ref_cp_loss_std)   AS ref_cp_loss_std,
            COALESCE(r_exact.ref_top1_mean, r_glob.ref_top1_mean)       AS ref_top1_mean,
            COALESCE(r_exact.ref_top1_std, r_glob.ref_top1_std)         AS ref_top1_std
        FROM enriched e
        LEFT JOIN baseline_ref r_exact
            ON e.speed = r_exact.speed AND e.elo_bracket = r_exact.elo_bracket
        LEFT JOIN baseline_ref r_glob
            ON e.speed = r_glob.speed AND r_glob.elo_bracket = 'global'
    ),
    player_stats AS (
        SELECT
            player,
            speed,
            MAX(player_elo) AS max_elo,
            COUNT(DISTINCT game_id) AS games_analyzed,
            COUNT(*) AS moves_analyzed,
            ROUND(AVG(cp_loss), 2) AS avg_cp_loss,
            ROUND(AVG(ref_cp_loss_mean), 2) AS baseline_cp_loss,
            ROUND(AVG(top1_match) * 100, 2) AS top1_pct,
            ROUND(AVG(ref_top1_mean) * 100, 2) AS baseline_top1_pct,
            ROUND(AVG(CASE WHEN ABS(best_cp) <= 150 AND move_number > 12 THEN top1_match END) * 100, 2) AS critical_top1_pct,
            ROUND(AVG(move_time), 2) AS avg_move_time,
            ROUND(STDDEV_SAMP(move_time) / NULLIF(AVG(move_time), 0), 3) AS time_cv,
            AVG(ref_cp_loss_mean) AS exp_cp_loss,
            AVG(ref_cp_loss_std) AS exp_cp_loss_std,
            AVG(ref_top1_mean) AS exp_top1,
            AVG(ref_top1_std) AS exp_top1_std
        FROM joined
        GROUP BY player, speed
    ),
    scored AS (
        SELECT
            *,
            ROUND((exp_cp_loss - avg_cp_loss) / NULLIF(exp_cp_loss_std / SQRT(GREATEST(moves_analyzed, 1)), 0), 2) AS z_accuracy_cp,
            ROUND(((top1_pct / 100.0) - exp_top1) / NULLIF(exp_top1_std / SQRT(GREATEST(moves_analyzed, 1)), 0), 2) AS z_top1_match,
            ROUND(GREATEST(0, (1.15 - COALESCE(time_cv, 1.15)) * 10), 2) AS robotic_pacing_score
        FROM player_stats
    )
    SELECT
        player,
        speed,
        max_elo,
        games_analyzed,
        moves_analyzed,
        avg_cp_loss,
        baseline_cp_loss,
        top1_pct,
        baseline_top1_pct,
        critical_top1_pct,
        avg_move_time,
        time_cv,
        ROUND(LEAST(100.0, GREATEST(0.0,
            (GREATEST(0, COALESCE(z_accuracy_cp, 0)) * 4.5) +
            (GREATEST(0, COALESCE(z_top1_match, 0)) * 4.5) +
            (robotic_pacing_score * 4.0) +
            (GREATEST(0, COALESCE(critical_top1_pct, top1_pct) - (COALESCE(exp_top1, 0) * 100)) * 0.8)
        )), 1) AS fraud_risk_score,
        CASE
            WHEN LEAST(100.0, GREATEST(0.0,
                (GREATEST(0, COALESCE(z_accuracy_cp, 0)) * 4.5) +
                (GREATEST(0, COALESCE(z_top1_match, 0)) * 4.5) +
                (robotic_pacing_score * 4.0) +
                (GREATEST(0, COALESCE(critical_top1_pct, top1_pct) - (COALESCE(exp_top1, 0) * 100)) * 0.8)
            )) >= 75 THEN 'HIGH_RISK'
            WHEN LEAST(100.0, GREATEST(0.0,
                (GREATEST(0, COALESCE(z_accuracy_cp, 0)) * 4.5) +
                (GREATEST(0, COALESCE(z_top1_match, 0)) * 4.5) +
                (robotic_pacing_score * 4.0) +
                (GREATEST(0, COALESCE(critical_top1_pct, top1_pct) - (COALESCE(exp_top1, 0) * 100)) * 0.8)
            )) >= 45 THEN 'MODERATE_SUSPICION'
            ELSE 'NORMAL'
        END AS risk_tier
    FROM scored
    ORDER BY fraud_risk_score DESC;
    """
    return con.execute(query).df()


def main():
    parser = argparse.ArgumentParser(description="Analyze a specific Lichess player over N recent games.")
    parser.add_argument("--user", required=True, help="Lichess username")
    parser.add_argument("--games", type=int, default=20, help="Number of recent Blitz/Rapid games to analyze")
    args = parser.parse_args()

    print(f"[*] Downloading up to {args.games} Blitz/Rapid games for '{args.user}'...")
    pgn_text = fetch_player_pgn(args.user, args.games)
    if not pgn_text.strip():
        print(f"[!] No games returned for '{args.user}'. Check the username or try again.")
        return

    engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
    engine.configure({"Threads": 4, "Hash": 256})
    try:
        rows = extract_player_moves(pgn_text, args.user, args.games, engine)
    finally:
        engine.quit()

    if not rows:
        print(f"[!] No clock-tagged moves after ply 10 found for '{args.user}'.")
        return

    moves_df = pd.DataFrame(rows)
    baseline_df = load_baseline_df(BASELINE_JSON)
    result_df = score_custom_moves(moves_df, baseline_df)

    # append/update separate log without touching the main pipeline outputs
    if os.path.exists(OUT_CUSTOM_CSV):
        prev = pd.read_csv(OUT_CUSTOM_CSV)
        combined = pd.concat([prev, result_df], ignore_index=True)
    else:
        combined = result_df
    combined.to_csv(OUT_CUSTOM_CSV, index=False)

    print(f"\n[OK] Evaluated {len(moves_df)} moves for '{args.user}':\n")
    print(result_df.to_string(index=False))
    print(f"\n[*] Saved result log to {OUT_CUSTOM_CSV}")


if __name__ == "__main__":
    main()