import io
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
import chess
import chess.engine
import chess.pgn

from chess_fairplay.config import (
    CRITICAL_CP_CUTOFF,
    CRITICAL_GAP_CP,
    DECIDED_CP_CUTOFF,
    DEFAULT_WORKERS,
    FORCED_GAP_CP,
    MULTIPV,
    NODE_LIMIT,
    OPENING_PLY_CUTOFF,
    SRC_DIR,
    TIME_SCRAMBLE_CLOCK_SEC,
    VALID_SPEEDS,
    WORKER_HASH_MB,
    WORKER_THREADS,
)

CLK_REGEX = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
_TC_PERIOD_RE = re.compile(r"^(?:\d+/)?(\d+(?:\.\d+)?)(?:\s*\+\s*(\d+(?:\.\d+)?))?$")
GROUP_PREFIXES = ("cheater_1_", "suspect_0_", "control_0_", "legit_")
VALID_GROUPS = {"cheater_1", "suspect_0", "control_0", "legit"}

# Lichess logistic Win Probability scaling constant
_WIN_PROB_K = 0.00368208


def _ensure_src_on_pythonpath():
    """Ensure SRC_DIR is present in PYTHONPATH so spawned Windows workers can always import chess_fairplay."""
    src_str = str(SRC_DIR)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if src_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_str] + parts) if parts else src_str


# ==============================================================================
# PGN, CLOCK, TIME CONTROL & ELO UTILITIES
# ==============================================================================

def parse_filename_metadata(filepath: str) -> tuple[str, int, str]:
    """Extract cohort ('cheater_1', 'suspect_0', 'control_0'), binary label, and lowercase username."""
    filename = os.path.basename(filepath)
    parent_dir = os.path.basename(os.path.dirname(filepath)).lower()

    group = "unknown"
    username = filename[:-4].lower()

    for prefix in GROUP_PREFIXES:
        if filename.lower().startswith(prefix):
            raw_group = prefix[:-1]
            group = "control_0" if raw_group == "legit" else raw_group
            username = filename[len(prefix):-4].lower()
            break

    if group == "unknown" and parent_dir in VALID_GROUPS:
        group = "control_0" if parent_dir == "legit" else parent_dir

    is_cheater = 1 if group == "cheater_1" else 0
    return group, is_cheater, username


def parse_clock(comment: str) -> float | None:
    """Extract remaining seconds from a '[%clk h:mm:ss]' PGN comment."""
    if not comment:
        return None
    match = CLK_REGEX.search(comment)
    if not match:
        return None
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_time_control(time_control: str | None) -> tuple[float | None, float]:
    """Parse base seconds and Fischer increment from a PGN TimeControl string."""
    if time_control is None:
        return None, 0.0
    raw = str(time_control).strip()
    if not raw or raw in ("-", "?", "*"):
        return None, 0.0
    first_period = raw.split(":", 1)[0].strip()
    match = _TC_PERIOD_RE.match(first_period)
    if not match:
        return None, 0.0
    base = float(match.group(1))
    inc = float(match.group(2)) if match.group(2) is not None else 0.0
    if not math.isfinite(base):
        return None, 0.0
    if not math.isfinite(inc):
        inc = 0.0
    return base, inc


def parse_increment(time_control: str | None) -> float:
    """Extract Fischer increment seconds from a PGN TimeControl string (e.g. '180+2' -> 2.0)."""
    _, inc = parse_time_control(time_control)
    return inc


def parse_speed(time_control: str | None) -> str | None:
    """Classify game speed using Lichess estimated duration (base + 40 * increment)."""
    base, inc = parse_time_control(time_control)
    if base is None:
        return None
    est_duration = base + (40.0 * inc)
    if est_duration < 180.0:
        return "bullet"
    if est_duration < 480.0:
        return "blitz"
    if est_duration < 1500.0:
        return "rapid"
    return "classical"


def parse_elo(val) -> int | None:
    """Safely parse player rating headers, returning None if missing or invalid."""
    try:
        elo = int(val)
        return elo if elo > 0 else None
    except (ValueError, TypeError):
        return None


def get_elo_bracket(elo: int | None) -> str:
    """Map Lichess Glicko-2 rating into 6 expanded brackets (under_1200 through 2400_plus)."""
    if elo is None:
        return "global"
    if elo < 1200:
        return "under_1200"
    if elo < 1500:
        return "1200_1499"
    if elo < 1800:
        return "1500_1799"
    if elo < 2100:
        return "1800_2099"
    if elo < 2400:
        return "2100_2399"
    return "2400_plus"


def compute_move_time(
    prev_clk: float | None,
    curr_clk: float | None,
    increment: float,
    neg_tolerance: float = 1.0,
) -> float | None:
    """Compute elapsed seconds for a move, rejecting clock-addition/sign anomalies."""
    if prev_clk is None or curr_clk is None:
        return None
    raw_dt = prev_clk + increment - curr_clk
    if raw_dt < -neg_tolerance:
        return None
    return round(max(0.0, raw_dt), 2)


# ==============================================================================
# CENTIPAWN, WIN PROBABILITY & MULTIPV EVALUATION
# ==============================================================================

def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    """Convert Stockfish PovScore (including MateGiven / Mate(-0)) to bounded centipawns."""
    pov = score.pov(turn)
    if pov.is_mate():
        if pov == chess.engine.MateGiven:
            return 10000
        mate_in = pov.mate()
        if mate_in is None or mate_in == 0:
            return -10000
        return 10000 - (abs(mate_in) * 100) if mate_in > 0 else -10000 + (abs(mate_in) * 100)
    cp_val = pov.score()
    if cp_val is None:
        return 0
    return max(-10000, min(10000, int(cp_val)))


def cp_to_win_prob(cp: float) -> float:
    """Convert centipawns to expected Win Probability percentage [0.0, 100.0] (Lichess logistic curve)."""
    clamped = max(-10000.0, min(10000.0, float(cp)))
    z = _WIN_PROB_K * clamped
    if z >= 35.0:
        return 100.0
    if z <= -35.0:
        return 0.0
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-z)) - 1.0)


def compute_win_prob_loss(best_cp: float, played_cp: float) -> float:
    """Compute non-negative Win Probability Loss in percentage points [0.0, 100.0]."""
    loss = cp_to_win_prob(best_cp) - cp_to_win_prob(played_cp)
    return round(max(0.0, min(100.0, loss)), 3)


def analyze_position(
    board: chess.Board,
    engine,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
) -> tuple[chess.Move | None, int, int | None, int, dict]:
    """Run Stockfish MultiPV analysis and return (best_move, best_cp, second_cp, multipv_gap_cp, primary_info)."""
    turn = board.turn
    limit = chess.engine.Limit(nodes=node_limit)
    if multipv > 1:
        infos = engine.analyse(board, limit, multipv=multipv)
        if not isinstance(infos, list):
            infos = [infos]
    else:
        infos = [engine.analyse(board, limit)]

    primary = infos[0]
    best_move = primary["pv"][0] if primary.get("pv") else None
    best_cp = score_to_cp(primary["score"], turn)

    if len(infos) >= 2 and "score" in infos[1]:
        second_cp = score_to_cp(infos[1]["score"], turn)
        multipv_gap_cp = max(0, best_cp - second_cp)
    else:
        second_cp = None
        multipv_gap_cp = 10000

    return best_move, best_cp, second_cp, multipv_gap_cp, primary


def resolve_pending_move(
    pending_move: dict,
    pending_turn: chess.Color,
    board: chess.Board,
    engine,
    node_limit: int = NODE_LIMIT,
    info: dict | None = None,
) -> dict:
    """Resolve cp_loss and wp_loss for a pending non-top1 scorable move on the post-move board."""
    if board.is_checkmate():
        played_cp = 10000 if board.turn != pending_turn else -10000
    elif board.is_stalemate() or board.is_insufficient_material():
        played_cp = 0
    else:
        if info is None:
            info = engine.analyse(board, chess.engine.Limit(nodes=node_limit))
        played_cp = score_to_cp(info["score"], pending_turn)

    pending_move["cp_loss"] = max(0, min(1000, pending_move["best_cp"] - played_cp))
    pending_move["wp_loss"] = compute_win_prob_loss(pending_move["best_cp"], played_cp)
    return pending_move


# ==============================================================================
# SINGLE-GAME EVALUATION (TARGET PLAYER & BOTH PLAYERS FOR BASELINE)
# ==============================================================================

def evaluate_target_player_game(
    game: chess.pgn.Game,
    target_user: str,
    group: str,
    is_cheater: int,
    engine,
    *,
    api_order: int = 0,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
) -> list[dict]:
    """Extract upgraded Win-Probability, MultiPV, and pacing features for one target player's game."""
    white = game.headers.get("White", "").lower()
    black = game.headers.get("Black", "").lower()
    target_lower = target_user.lower()

    if target_lower == white:
        target_color = chess.WHITE
        player_elo = parse_elo(game.headers.get("WhiteElo"))
        opp_elo = parse_elo(game.headers.get("BlackElo"))
    elif target_lower == black:
        target_color = chess.BLACK
        player_elo = parse_elo(game.headers.get("BlackElo"))
        opp_elo = parse_elo(game.headers.get("WhiteElo"))
    else:
        return []

    time_control = game.headers.get("TimeControl", "")
    speed = parse_speed(time_control)
    if speed not in VALID_SPEEDS:
        return []

    game_id = game.headers.get("Site", "").split("/")[-1]
    increment = parse_increment(time_control)
    date_played = game.headers.get("UTCDate", "")
    utc_time = game.headers.get("UTCTime", "")

    board = game.board()
    prev_clock = None
    prev_move_to_sq = None
    ply = 0
    pending_move = None
    rows = []

    for node in game.mainline():
        ply += 1
        move = node.move
        turn = board.turn
        clk = parse_clock(" ".join(node.comments))

        if pending_move is not None:
            rows.append(
                resolve_pending_move(pending_move, target_color, board, engine, node_limit)
            )
            pending_move = None

        if turn == target_color:
            move_time = compute_move_time(prev_clock, clk, increment)

            if ply > opening_ply and clk is not None and move_time is not None:
                legal_count = board.legal_moves.count()
                is_recapture = int(
                    board.is_capture(move)
                    and prev_move_to_sq is not None
                    and move.to_square == prev_move_to_sq
                )
                is_time_scramble = int(clk < TIME_SCRAMBLE_CLOCK_SEC)

                if legal_count <= 1:
                    # Single legal move: forced/trivial - record timing context without wasting Stockfish nodes
                    rows.append({
                        "game_id": game_id,
                        "api_order": api_order,
                        "date": date_played,
                        "utc_time": utc_time,
                        "time_control": time_control,
                        "speed": speed,
                        "player": target_lower,
                        "group": group,
                        "is_cheater_label": is_cheater,
                        "player_elo": player_elo,
                        "opp_elo": opp_elo,
                        "move_number": (ply + 1) // 2,
                        "clock_seconds": clk,
                        "move_time": move_time,
                        "legal_moves": legal_count,
                        "best_cp": 0,
                        "second_cp": None,
                        "multipv_gap_cp": 10000,
                        "cp_loss": None,
                        "wp_loss": None,
                        "top1_match": None,
                        "is_decided": 0,
                        "is_forced": 1,
                        "is_scorable": 0,
                        "is_critical": 0,
                        "is_recapture": is_recapture,
                        "is_time_scramble": is_time_scramble,
                    })
                else:
                    best_move, best_cp, second_cp, multipv_gap_cp, _ = analyze_position(
                        board, engine, node_limit=node_limit, multipv=multipv
                    )
                    is_decided = int(abs(best_cp) > DECIDED_CP_CUTOFF)
                    is_forced = int(multipv_gap_cp > FORCED_GAP_CP)
                    is_scorable = int(not is_decided and not is_forced)
                    is_critical = int(
                        is_scorable
                        and abs(best_cp) <= CRITICAL_CP_CUTOFF
                        and multipv_gap_cp <= CRITICAL_GAP_CP
                    )
                    is_top1 = int(move == best_move)

                    record = {
                        "game_id": game_id,
                        "api_order": api_order,
                        "date": date_played,
                        "utc_time": utc_time,
                        "time_control": time_control,
                        "speed": speed,
                        "player": target_lower,
                        "group": group,
                        "is_cheater_label": is_cheater,
                        "player_elo": player_elo,
                        "opp_elo": opp_elo,
                        "move_number": (ply + 1) // 2,
                        "clock_seconds": clk,
                        "move_time": move_time,
                        "legal_moves": legal_count,
                        "best_cp": best_cp,
                        "second_cp": second_cp,
                        "multipv_gap_cp": multipv_gap_cp,
                        "cp_loss": 0 if (is_scorable and is_top1) else None,
                        "wp_loss": 0.0 if (is_scorable and is_top1) else None,
                        "top1_match": is_top1 if is_scorable else None,
                        "is_decided": is_decided,
                        "is_forced": is_forced,
                        "is_scorable": is_scorable,
                        "is_critical": is_critical,
                        "is_recapture": is_recapture,
                        "is_time_scramble": is_time_scramble,
                    }

                    if is_scorable and not is_top1:
                        pending_move = record
                    else:
                        rows.append(record)

            # Always update clock anchor (resets to None on missing clock to prevent multi-move drift)
            prev_clock = clk

        prev_move_to_sq = move.to_square
        board.push(move)

    if pending_move is not None:
        rows.append(
            resolve_pending_move(pending_move, target_color, board, engine, node_limit)
        )

    return rows


def evaluate_baseline_game(
    game: chess.pgn.Game,
    speed: str,
    engine,
    *,
    excluded_titles: set[str] | frozenset[str] = frozenset({"BOT", "GM", "IM", "WGM"}),
    min_elo: int = 800,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
) -> list[dict]:
    """Evaluate both sides of a baseline PGN game with single-pass reuse, MultiPV=2, and Win Prob Loss."""
    if (
        game.headers.get("WhiteTitle") in excluded_titles
        or game.headers.get("BlackTitle") in excluded_titles
    ):
        return []

    w_elo = parse_elo(game.headers.get("WhiteElo"))
    b_elo = parse_elo(game.headers.get("BlackElo"))
    if w_elo is None or b_elo is None or min(w_elo, b_elo) < min_elo:
        return []

    increment = parse_increment(game.headers.get("TimeControl", ""))
    players = {
        chess.WHITE: game.headers.get("White", "").strip().lower(),
        chess.BLACK: game.headers.get("Black", "").strip().lower(),
    }
    brackets = {chess.WHITE: get_elo_bracket(w_elo), chess.BLACK: get_elo_bracket(b_elo)}
    prev_clocks = {chess.WHITE: None, chess.BLACK: None}
    prev_move_to_sq = None
    board = game.board()
    ply = 0
    pending_move = None
    pending_turn = None
    game_rows = []

    for node in game.mainline():
        ply += 1
        move = node.move
        turn = board.turn
        clk = parse_clock(" ".join(node.comments))
        move_time = compute_move_time(prev_clocks[turn], clk, increment)

        legal_count = board.legal_moves.count()
        need_record = ply > opening_ply and clk is not None and move_time is not None
        need_resolve = pending_move is not None

        if need_record and legal_count <= 1:
            # Resolve previous ply's pending move cleanly without MultiPV search
            if need_resolve:
                game_rows.append(
                    resolve_pending_move(pending_move, pending_turn, board, engine, node_limit)
                )
                pending_move = None
                pending_turn = None

            is_recapture = int(
                board.is_capture(move)
                and prev_move_to_sq is not None
                and move.to_square == prev_move_to_sq
            )
            game_rows.append({
                "player": players[turn],
                "speed": speed,
                "elo_bracket": brackets[turn],
                "clock_seconds": clk,
                "move_time": move_time,
                "multipv_gap_cp": 10000,
                "best_cp": 0,
                "cp_loss": None,
                "wp_loss": None,
                "top1_match": None,
                "is_scorable": 0,
                "is_critical": 0,
                "is_recapture": is_recapture,
                "is_time_scramble": int(clk < TIME_SCRAMBLE_CLOCK_SEC),
            })
        elif need_resolve or need_record:
            # Single-pass reuse: MultiPV=2 when recording current move, MultiPV=1 if only resolving pending
            mpv = multipv if need_record else 1
            best_move, curr_best_cp, _, multipv_gap_cp, primary_info = analyze_position(
                board, engine, node_limit=node_limit, multipv=mpv
            )

            if need_resolve:
                game_rows.append(
                    resolve_pending_move(
                        pending_move, pending_turn, board, engine, node_limit, info=primary_info
                    )
                )
                pending_move = None
                pending_turn = None

            if need_record:
                is_decided = int(abs(curr_best_cp) > DECIDED_CP_CUTOFF)
                is_forced = int(multipv_gap_cp > FORCED_GAP_CP)
                is_scorable = int(not is_decided and not is_forced)
                is_critical = int(
                    is_scorable
                    and abs(curr_best_cp) <= CRITICAL_CP_CUTOFF
                    and multipv_gap_cp <= CRITICAL_GAP_CP
                )
                is_top1 = int(move == best_move)
                is_recapture = int(
                    board.is_capture(move)
                    and prev_move_to_sq is not None
                    and move.to_square == prev_move_to_sq
                )

                rec = {
                    "player": players[turn],
                    "speed": speed,
                    "elo_bracket": brackets[turn],
                    "clock_seconds": clk,
                    "move_time": move_time,
                    "multipv_gap_cp": multipv_gap_cp,
                    "best_cp": curr_best_cp,
                    "cp_loss": 0 if (is_scorable and is_top1) else None,
                    "wp_loss": 0.0 if (is_scorable and is_top1) else None,
                    "top1_match": is_top1 if is_scorable else None,
                    "is_scorable": is_scorable,
                    "is_critical": is_critical,
                    "is_recapture": is_recapture,
                    "is_time_scramble": int(clk < TIME_SCRAMBLE_CLOCK_SEC),
                }
                if is_scorable and not is_top1:
                    pending_move = rec
                    pending_turn = turn
                else:
                    game_rows.append(rec)

        prev_clocks[turn] = clk
        prev_move_to_sq = move.to_square
        board.push(move)

    if pending_move is not None:
        game_rows.append(
            resolve_pending_move(pending_move, pending_turn, board, engine, node_limit, info=None)
        )

    return game_rows


# ==============================================================================
# PARALLEL WORKER ENTRYPOINTS (WINDOWS SPAWN-SAFE)
# ==============================================================================

def analyze_pgn_file(
    filepath: str,
    engine,
    *,
    max_games_per_file: int = 15,
    skip_game_ids: set[str] | None = None,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
) -> list[dict]:
    """Extract moves from a single player PGN file using a provided Stockfish engine instance."""
    group, is_cheater, target_user = parse_filename_metadata(filepath)
    skip_ids = skip_game_ids or set()
    rows = []
    games_seen = 0

    with open(filepath, encoding="utf-8", errors="ignore") as f:
        while games_seen < max_games_per_file:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            white = game.headers.get("White", "").lower()
            black = game.headers.get("Black", "").lower()
            if target_user != white and target_user != black:
                continue

            speed = parse_speed(game.headers.get("TimeControl", ""))
            if speed not in VALID_SPEEDS:
                continue

            api_order = games_seen
            games_seen += 1
            game_id = game.headers.get("Site", "").split("/")[-1]
            if game_id and game_id in skip_ids:
                continue

            rows.extend(
                evaluate_target_player_game(
                    game,
                    target_user=target_user,
                    group=group,
                    is_cheater=is_cheater,
                    engine=engine,
                    api_order=api_order,
                    node_limit=node_limit,
                    multipv=multipv,
                    opening_ply=opening_ply,
                )
            )

    return rows


def _worker_analyze_pgn_batch(task: tuple) -> tuple[int, list[dict]]:
    """Evaluate a batch of PGN files in one worker process with explicit engine startup/shutdown."""
    file_tasks, stockfish_path, node_limit, multipv, opening_ply = task
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
    rows = []
    try:
        for filepath, max_games, skip_ids in file_tasks:
            rows.extend(
                analyze_pgn_file(
                    filepath,
                    engine,
                    max_games_per_file=max_games,
                    skip_game_ids=skip_ids,
                    node_limit=node_limit,
                    multipv=multipv,
                    opening_ply=opening_ply,
                )
            )
    finally:
        engine.quit()
    return len(file_tasks), rows


def _worker_evaluate_player_pgn_chunk(task: tuple) -> list[dict]:
    """Evaluate a chunk of one player's games in a worker process with explicit engine shutdown."""
    indexed_games, stockfish_path, username, group, is_cheater, node_limit, multipv, opening_ply = task
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
    rows = []
    try:
        for api_order, game_text in indexed_games:
            game = chess.pgn.read_game(io.StringIO(game_text))
            if game is None:
                continue
            rows.extend(
                evaluate_target_player_game(
                    game,
                    target_user=username,
                    group=group,
                    is_cheater=is_cheater,
                    engine=engine,
                    api_order=api_order,
                    node_limit=node_limit,
                    multipv=multipv,
                    opening_ply=opening_ply,
                )
            )
    finally:
        engine.quit()
    return rows


def _worker_evaluate_baseline_chunk(task: tuple) -> tuple[int, list[dict]]:
    """Evaluate a batch of baseline PGN games in a worker process with explicit engine shutdown."""
    speed, game_texts, stockfish_path, min_elo, node_limit, multipv, opening_ply = task
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
    rows = []
    try:
        for game_text in game_texts:
            game = chess.pgn.read_game(io.StringIO(game_text))
            if game is None:
                continue
            rows.extend(
                evaluate_baseline_game(
                    game,
                    speed=speed,
                    engine=engine,
                    min_elo=min_elo,
                    node_limit=node_limit,
                    multipv=multipv,
                    opening_ply=opening_ply,
                )
            )
    finally:
        engine.quit()
    return len(game_texts), rows


def split_pgn_texts(pgn_text: str, max_games: int | None = None) -> list[str]:
    """Split a multi-game PGN string into individual PGN game strings."""
    games = []
    buf = []
    in_movetext = False
    for line in pgn_text.splitlines():
        if line.strip():
            buf.append(line)
            if not line.startswith("["):
                in_movetext = True
        elif in_movetext and buf:
            games.append("\n".join(buf) + "\n\n")
            buf = []
            in_movetext = False
            if max_games is not None and len(games) >= max_games:
                break
    if buf and in_movetext and (max_games is None or len(games) < max_games):
        games.append("\n".join(buf) + "\n\n")
    return games


def evaluate_pgn_files_parallel(
    filepaths: list[str],
    stockfish_path: str,
    *,
    max_games_per_file: int = 15,
    skip_game_ids_by_player: dict[str, set[str]] | None = None,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    workers: int = DEFAULT_WORKERS,
    progress_callback=None,
) -> list[dict]:
    """Evaluate multiple PGN files concurrently using N x (Threads=1, Hash=64) Stockfish workers."""
    if not filepaths:
        return []

    skip_map = skip_game_ids_by_player or {}
    file_items = []
    for fp in filepaths:
        _, _, player = parse_filename_metadata(fp)
        file_items.append((fp, max_games_per_file, skip_map.get(player, set())))

    eff_workers = max(1, min(int(workers), len(file_items)))
    all_rows = []

    if eff_workers == 1:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
        try:
            for fp, max_g, skip_ids in file_items:
                all_rows.extend(
                    analyze_pgn_file(
                        fp,
                        engine,
                        max_games_per_file=max_g,
                        skip_game_ids=skip_ids,
                        node_limit=node_limit,
                        multipv=multipv,
                        opening_ply=opening_ply,
                    )
                )
                if progress_callback is not None:
                    progress_callback(1)
        finally:
            engine.quit()
        return all_rows

    _ensure_src_on_pythonpath()
    # Small balanced batches (4 files/batch) balance progress reporting vs. Stockfish startup overhead
    batch_size = max(1, min(4, math.ceil(len(file_items) / (eff_workers * 4))))
    batches = [
        (file_items[i:i + batch_size], stockfish_path, node_limit, multipv, opening_ply)
        for i in range(0, len(file_items), batch_size)
    ]

    with ProcessPoolExecutor(max_workers=eff_workers) as pool:
        futures = [pool.submit(_worker_analyze_pgn_batch, batch) for batch in batches]
        for fut in as_completed(futures):
            n_done, batch_rows = fut.result()
            all_rows.extend(batch_rows)
            if progress_callback is not None:
                progress_callback(n_done)

    return all_rows


def evaluate_player_pgn_parallel(
    pgn_text: str,
    username: str,
    max_games: int,
    stockfish_path: str,
    *,
    group: str = "custom_check",
    is_cheater: int = 0,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    workers: int = DEFAULT_WORKERS,
) -> list[dict]:
    """Evaluate a single player's multi-game PGN text across N deterministic Stockfish workers."""
    raw_games = split_pgn_texts(pgn_text)
    target_lower = username.lower()

    eligible: list[tuple[int, str]] = []
    for g_text in raw_games:
        if len(eligible) >= max_games:
            break
        game = chess.pgn.read_game(io.StringIO(g_text))
        if game is None:
            continue
        w = game.headers.get("White", "").lower()
        b = game.headers.get("Black", "").lower()
        if target_lower != w and target_lower != b:
            continue
        if parse_speed(game.headers.get("TimeControl", "")) not in VALID_SPEEDS:
            continue
        eligible.append((len(eligible), g_text))

    if not eligible:
        return []

    eff_workers = max(1, min(int(workers), len(eligible)))
    if eff_workers == 1 or len(eligible) < 4:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
        rows = []
        try:
            for api_order, g_text in eligible:
                game = chess.pgn.read_game(io.StringIO(g_text))
                if game is not None:
                    rows.extend(
                        evaluate_target_player_game(
                            game,
                            target_user=target_lower,
                            group=group,
                            is_cheater=is_cheater,
                            engine=engine,
                            api_order=api_order,
                            node_limit=node_limit,
                            multipv=multipv,
                            opening_ply=opening_ply,
                        )
                    )
        finally:
            engine.quit()
        return rows

    _ensure_src_on_pythonpath()
    chunks: list[list[tuple[int, str]]] = [[] for _ in range(eff_workers)]
    for idx, item in enumerate(eligible):
        chunks[idx % eff_workers].append(item)

    tasks = [
        (chunk, stockfish_path, target_lower, group, is_cheater, node_limit, multipv, opening_ply)
        for chunk in chunks
        if chunk
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        for chunk_rows in pool.map(_worker_evaluate_player_pgn_chunk, tasks):
            rows.extend(chunk_rows)

    rows.sort(key=lambda r: (r["api_order"], r["move_number"]))
    return rows


def evaluate_baseline_games_parallel(
    speed_to_game_texts: dict[str, list[str]],
    stockfish_path: str,
    *,
    min_elo: int = 800,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    workers: int = DEFAULT_WORKERS,
    chunk_size: int = 25,
    progress_callback=None,
) -> list[dict]:
    """Evaluate baseline PGN games across N deterministic Stockfish workers."""
    tasks = []
    for speed, game_texts in speed_to_game_texts.items():
        for i in range(0, len(game_texts), chunk_size):
            batch = game_texts[i:i + chunk_size]
            if batch:
                tasks.append((speed, batch, stockfish_path, min_elo, node_limit, multipv, opening_ply))

    if not tasks:
        return []

    eff_workers = max(1, min(int(workers), len(tasks)))
    all_rows = []

    if eff_workers == 1:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
        try:
            for speed, batch, _, m_elo, n_lim, mpv, op_ply in tasks:
                for g_text in batch:
                    game = chess.pgn.read_game(io.StringIO(g_text))
                    if game is not None:
                        all_rows.extend(
                            evaluate_baseline_game(
                                game,
                                speed=speed,
                                engine=engine,
                                min_elo=m_elo,
                                node_limit=n_lim,
                                multipv=mpv,
                                opening_ply=op_ply,
                            )
                        )
                if progress_callback is not None:
                    progress_callback(len(batch))
        finally:
            engine.quit()
        return all_rows

    _ensure_src_on_pythonpath()
    with ProcessPoolExecutor(max_workers=eff_workers) as pool:
        futures = [pool.submit(_worker_evaluate_baseline_chunk, task) for task in tasks]
        for fut in as_completed(futures):
            n_done, batch_rows = fut.result()
            all_rows.extend(batch_rows)
            if progress_callback is not None:
                progress_callback(n_done)

    return all_rows
