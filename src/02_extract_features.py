import os
import re
import glob
import chess
import chess.pgn
import chess.engine
import pandas as pd
from tqdm import tqdm

ENGINE_PATH = r"stockfish\stockfish.exe"
RAW_DIR = "data/raw"
OUT_PATH = "data/processed/moves_dataset.parquet"

os.makedirs("data/processed", exist_ok=True)

CLK_REGEX = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")

def parse_clock(comment: str) -> float | None:
    """Convierte '[%clk 0:09:54.2]' a segundos totales."""
    match = CLK_REGEX.search(comment)
    if not match:
        return None
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)

def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    """Convierte evaluación de Stockfish (incluyendo mates) a centipawns desde la perspectiva del jugador que mueve."""
    pov = score.pov(turn)
    if pov.is_mate():
        mate_in = pov.mate()
        return 10000 - (abs(mate_in) * 100) if mate_in > 0 else -10000 + (abs(mate_in) * 100)
    return max(-10000, min(10000, pov.score()))

def analyze_pgn_file(filepath: str, engine: chess.engine.SimpleEngine) -> list[dict]:
    filename = os.path.basename(filepath)
    is_cheater = 1 if filename.startswith("cheater_") else 0
    target_user = filename.replace("cheater_", "").replace("legit_", "").replace(".pgn", "").lower()

    rows = []
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        while True:
            game = chess.pgn.read_game(f)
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

            game_id = game.headers.get("Site", "").split("/")[-1]
            time_control = game.headers.get("TimeControl", "")
            date_played = game.headers.get("UTCDate", "")

            board = game.board()
            prev_clock = None
            ply = 0

            for node in game.mainline():
                ply += 1
                move = node.move
                turn = board.turn
                clk = parse_clock(" ".join(node.comments))

                if turn == target_color:
                    move_time = None
                    if prev_clock is not None and clk is not None:
                        # Tiempo gastado (puede ser ligeramente negativo si hay incremento)
                        move_time = round(max(0.0, prev_clock - clk), 2)

                    # Saltamos las primeras 10 medias jugadas (teoría de apertura)
                    if ply > 10 and clk is not None and move_time is not None:
                        info = engine.analyse(board, chess.engine.Limit(depth=11), multipv=3)
                        
                        top_moves = [entry["pv"][0] for entry in info if "pv" in entry]
                        top_scores = [score_to_cp(entry["score"], turn) for entry in info if "score" in entry]

                        best_cp = top_scores[0] if len(top_scores) > 0 else 0
                        second_cp = top_scores[1] if len(top_scores) > 1 else best_cp
                        eval_gap = max(0, best_cp - second_cp)

                        # Determinar qué opción del módulo jugó (1, 2, 3 o 0 si no está en el top 3)
                        if move in top_moves:
                            sf_rank = top_moves.index(move) + 1
                            played_cp = top_scores[sf_rank - 1]
                        else:
                            sf_rank = 0
                            # Evaluamos brevemente la jugada que realmente hizo
                            board.push(move)
                            res_played = engine.analyse(board, chess.engine.Limit(depth=10))
                            played_cp = score_to_cp(res_played["score"], turn)
                            board.pop()

                        cp_loss = max(0, min(1000, best_cp - played_cp))

                        rows.append({
                            "game_id": game_id,
                            "date": date_played,
                            "time_control": time_control,
                            "player": target_user,
                            "is_cheater_label": is_cheater,
                            "player_elo": player_elo,
                            "opp_elo": opp_elo,
                            "move_number": (ply + 1) // 2,
                            "clock_seconds": clk,
                            "move_time": move_time,
                            "best_cp": best_cp,
                            "eval_gap": eval_gap,
                            "cp_loss": cp_loss,
                            "sf_rank": sf_rank,
                            "top1_match": int(sf_rank == 1),
                            "top2_3_blunder_mask": int(sf_rank in (2, 3) and cp_loss >= 150)
                        })

                    if clk is not None:
                        prev_clock = clk

                board.push(move)

    return rows

if __name__ == "__main__":
    pgn_files = glob.glob(os.path.join(RAW_DIR, "*.pgn"))
    if not pgn_files:
        print("[!] No hay archivos .pgn en data/raw/. Corré primero los scripts de descarga.")
        exit(1)

    print(f"[*] Iniciando Stockfish en {ENGINE_PATH}...")
    engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
    engine.configure({"Threads": 4, "Hash": 256})

    all_rows = []
    try:
        for filepath in tqdm(pgn_files, desc="Procesando archivos PGN"):
            file_rows = analyze_pgn_file(filepath, engine)
            all_rows.extend(file_rows)
    finally:
        engine.quit()

    df = pd.DataFrame(all_rows)
    df.to_parquet(OUT_PATH, index=False)
    print(f"\n[OK] Listo. Se guardaron {len(df):,} jugadas en {OUT_PATH}")
    print(df.groupby("is_cheater_label")[["cp_loss", "top1_match", "top2_3_blunder_mask", "move_time"]].mean())