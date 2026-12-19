import hashlib
import io
import math
import multiprocessing
import os
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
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


def _position_cache_key(board: chess.Board) -> str:
    """Return a 4-field transposition-safe FEN key below 80 halfmove plies, else full FEN for 50-move rule accuracy."""
    fen = board.fen()
    if board.halfmove_clock < 80:
        return " ".join(fen.split()[:4])
    return fen


def _open_eval_cache(cache_path: str | Path | None) -> sqlite3.Connection | None:
    """Open or create an optional local SQLite eval cache keyed by (fen, node_limit, multipv)."""
    if not cache_path:
        return None
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS eval_cache (
            fen TEXT NOT NULL,
            node_limit INTEGER NOT NULL,
            multipv INTEGER NOT NULL,
            best_uci TEXT,
            best_cp INTEGER NOT NULL,
            second_uci TEXT,
            second_cp INTEGER,
            multipv_gap_cp INTEGER NOT NULL,
            PRIMARY KEY (fen, node_limit, multipv)
        )
        """
    )
    conn.commit()
    return conn


def _cache_get(
    conn: sqlite3.Connection,
    fen: str,
    node_limit: int,
    multipv: int,
    *,
    fallback_fen: str | None = None,
) -> tuple[chess.Move | None, int, chess.Move | None, int | None, int] | None:
    if fallback_fen and fallback_fen != fen:
        row = conn.execute(
            "SELECT best_uci, best_cp, second_uci, second_cp, multipv_gap_cp "
            "FROM eval_cache WHERE fen IN (?, ?) AND node_limit = ? AND multipv = ? "
            "ORDER BY CASE WHEN fen = ? THEN 0 ELSE 1 END LIMIT 1",
            (fen, fallback_fen, int(node_limit), int(multipv), fen),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT best_uci, best_cp, second_uci, second_cp, multipv_gap_cp "
            "FROM eval_cache WHERE fen = ? AND node_limit = ? AND multipv = ?",
            (fen, int(node_limit), int(multipv)),
        ).fetchone()
    if row is None:
        return None
    best_uci, best_cp, second_uci, second_cp, gap_cp = row
    best_move = chess.Move.from_uci(best_uci) if best_uci else None
    second_move = chess.Move.from_uci(second_uci) if second_uci else None
    return best_move, int(best_cp), second_move, (int(second_cp) if second_cp is not None else None), int(gap_cp)


def _cache_put(
    conn: sqlite3.Connection,
    fen: str,
    node_limit: int,
    multipv: int,
    best_move: chess.Move | None,
    best_cp: int,
    second_move: chess.Move | None,
    second_cp: int | None,
    multipv_gap_cp: int,
    *,
    commit: bool = True,
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO eval_cache "
        "(fen, node_limit, multipv, best_uci, best_cp, second_uci, second_cp, multipv_gap_cp) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            fen,
            int(node_limit),
            int(multipv),
            best_move.uci() if best_move is not None else None,
            int(best_cp),
            second_move.uci() if second_move is not None else None,
            int(second_cp) if second_cp is not None else None,
            int(multipv_gap_cp),
        ),
    )
    if commit:
        conn.commit()


def _flush_cache_writes(conn: sqlite3.Connection | None, pending_writes: list[tuple]) -> None:
    """Flush buffered cache rows in one short transaction so no write lock is held during Stockfish search."""
    if conn is None or not pending_writes:
        return
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO eval_cache "
            "(fen, node_limit, multipv, best_uci, best_cp, second_uci, second_cp, multipv_gap_cp) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            pending_writes,
        )
    pending_writes.clear()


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


def extract_game_id(game: chess.pgn.Game) -> str:
    """Extract a collision-free game ID from Lichess/Chess.com headers or fall back to a deterministic SHA-1 hash."""
    site = str(game.headers.get("Site", "") or "").strip()
    if site and site not in ("?", "Chess.com"):
        clean = site.rstrip("/")
        lower = clean.lower()
        if "lichess.org/" in lower:
            parts = [p for p in clean.split("/") if p]
            if parts and parts[-1].lower() in ("white", "black") and len(parts) >= 2:
                return parts[-2]
            if parts:
                return parts[-1]
        if "chess.com/" in lower:
            tail = clean.split("/")[-1].split("?")[0]
            if tail:
                return f"chesscom_{tail}"
        tail = clean.split("/")[-1].split("?")[0]
        if tail and tail not in ("?", ""):
            return tail
    else:
        link = str(game.headers.get("Link", "") or "").strip()
        if "chess.com/" in link.lower():
            tail = link.rstrip("/").split("/")[-1].split("?")[0]
            if tail:
                return f"chesscom_{tail}"

    moves_sig = []
    for idx, mv in enumerate(game.mainline_moves()):
        if idx >= 12:
            break
        moves_sig.append(mv.uci())
    payload = "|".join([
        str(game.headers.get("White", "")).strip().lower(),
        str(game.headers.get("Black", "")).strip().lower(),
        str(game.headers.get("UTCDate", game.headers.get("Date", ""))).strip(),
        str(game.headers.get("UTCTime", "")).strip(),
        str(game.headers.get("Result", "")).strip(),
        " ".join(moves_sig),
    ])
    return f"pgn_{hashlib.sha1(payload.encode('utf-8')).hexdigest()[:12]}"


def is_forced_mate_in_k(best_cp: int | float | None, max_mate_moves: int = 2) -> bool:
    """Return True when best_cp represents a forced mate in at most max_mate_moves."""
    if best_cp is None:
        return False
    return abs(float(best_cp)) >= (10000 - max(0, int(max_mate_moves)) * 100)


def classify_eval_state(best_cp: float | None, cutoff_cp: float = CRITICAL_CP_CUTOFF) -> str:
    """Bucket a position's pre-move eval into 'losing', 'equal', or 'winning'."""
    if best_cp is None:
        return "equal"
    val = float(best_cp)
    if val < -cutoff_cp:
        return "losing"
    if val > cutoff_cp:
        return "winning"
    return "equal"


def summarize_existing_pgn_quotas(
    raw_dir: str,
    prefixes: tuple[str, ...],
) -> tuple[dict[str, int], dict[str, int], dict[tuple[str, str], int]]:
    """Scan existing on-disk PGNs to seed (speed, elo_bracket) and 2100+ quota counters before fetching."""
    speed_counts = {"blitz": 0, "rapid": 0}
    high_elo_counts = {"blitz": 0, "rapid": 0}
    cell_counts: dict[tuple[str, str], int] = {}
    high_brackets = {"2100_2399", "2400_plus"}

    if not os.path.isdir(raw_dir):
        return speed_counts, high_elo_counts, cell_counts

    for name in sorted(os.listdir(raw_dir)):
        lower = name.lower()
        if not lower.endswith(".pgn"):
            continue
        matched_prefix = next((p for p in prefixes if lower.startswith(p)), None)
        if matched_prefix is None:
            continue
        target_user = name[len(matched_prefix):-4].lower()
        filepath = os.path.join(raw_dir, name)
        per_speed_elos: dict[str, list[int]] = {}
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                while True:
                    hdrs = chess.pgn.read_headers(f)
                    if hdrs is None:
                        break
                    sp = parse_speed(hdrs.get("TimeControl", ""))
                    if sp not in VALID_SPEEDS:
                        continue
                    w = hdrs.get("White", "").lower()
                    b = hdrs.get("Black", "").lower()
                    elo = parse_elo(hdrs.get("WhiteElo")) if target_user == w else (
                        parse_elo(hdrs.get("BlackElo")) if target_user == b else None
                    )
                    if elo is not None:
                        per_speed_elos.setdefault(sp, []).append(elo)
        except OSError:
            continue

        if not per_speed_elos:
            continue
        # Assign each existing player to their primary speed present on disk
        chosen_sp = max(per_speed_elos.items(), key=lambda kv: (len(kv[1]), kv[0]))[0]
        bracket = get_elo_bracket(max(per_speed_elos[chosen_sp]))
        speed_counts[chosen_sp] += 1
        if bracket in high_brackets:
            high_elo_counts[chosen_sp] += 1
        cell_counts[(chosen_sp, bracket)] = cell_counts.get((chosen_sp, bracket), 0) + 1

    return speed_counts, high_elo_counts, cell_counts


def _score_move_classification(
    move: chess.Move,
    best_move: chess.Move | None,
    best_cp: int,
    second_move: chess.Move | None,
    second_cp: int | None,
    multipv_gap_cp: int,
) -> dict:
    """Classify a candidate move consistently for both target-player and baseline evaluation."""
    is_decided = int(abs(best_cp) > DECIDED_CP_CUTOFF)
    is_forced = int(multipv_gap_cp > FORCED_GAP_CP)
    is_scorable = int(not is_decided and not is_forced)
    is_critical = int(
        is_scorable
        and abs(best_cp) <= CRITICAL_CP_CUTOFF
        and multipv_gap_cp <= CRITICAL_GAP_CP
    )
    is_top1 = int(move == best_move)
    is_top2 = bool(
        not is_top1
        and second_move is not None
        and second_cp is not None
        and move == second_move
    )
    if is_scorable and is_top1:
        cp_loss_val = 0
        wp_loss_val = 0.0
    elif is_scorable and is_top2:
        cp_loss_val = max(0, min(1000, best_cp - second_cp))
        wp_loss_val = compute_win_prob_loss(best_cp, second_cp)
    else:
        cp_loss_val = None
        wp_loss_val = None

    return {
        "is_decided": is_decided,
        "is_forced": is_forced,
        "is_scorable": is_scorable,
        "is_critical": is_critical,
        "is_top1": is_top1,
        "is_top2": is_top2,
        "cp_loss": cp_loss_val,
        "wp_loss": wp_loss_val,
    }


def _analyze_position_full(
    board: chess.Board,
    engine,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    eval_cache: sqlite3.Connection | None = None,
    *,
    pending_writes: list[tuple] | None = None,
    mem_cache: dict[tuple[str, int, int], tuple] | None = None,
) -> tuple[chess.Move | None, int, chess.Move | None, int | None, int, dict | None]:
    """Run Stockfish MultiPV analysis with transposition-safe SQLite lookup and optional write buffering."""
    use_cache = eval_cache is not None or mem_cache is not None
    cache_key = _position_cache_key(board) if use_cache else None
    full_fen = board.fen() if use_cache else None
    mem_key = (cache_key, int(node_limit), int(multipv)) if cache_key is not None else None

    if mem_cache is not None and mem_key in mem_cache:
        best_move, best_cp, second_move, second_cp, multipv_gap_cp = mem_cache[mem_key]
        return best_move, best_cp, second_move, second_cp, multipv_gap_cp, None

    if eval_cache is not None and cache_key is not None:
        cached = _cache_get(eval_cache, cache_key, node_limit, multipv, fallback_fen=full_fen)
        if cached is not None:
            if mem_cache is not None:
                mem_cache[mem_key] = cached
            best_move, best_cp, second_move, second_cp, multipv_gap_cp = cached
            return best_move, best_cp, second_move, second_cp, multipv_gap_cp, None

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
        second_move = infos[1]["pv"][0] if infos[1].get("pv") else None
        second_cp = score_to_cp(infos[1]["score"], turn)
        multipv_gap_cp = max(0, best_cp - second_cp)
    else:
        second_move = None
        second_cp = None
        multipv_gap_cp = 10000

    if mem_cache is not None and mem_key is not None:
        mem_cache[mem_key] = (best_move, best_cp, second_move, second_cp, multipv_gap_cp)

    if eval_cache is not None and cache_key is not None:
        row_tuple = (
            cache_key,
            int(node_limit),
            int(multipv),
            best_move.uci() if best_move is not None else None,
            int(best_cp),
            second_move.uci() if second_move is not None else None,
            int(second_cp) if second_cp is not None else None,
            int(multipv_gap_cp),
        )
        if pending_writes is not None:
            pending_writes.append(row_tuple)
        else:
            _cache_put(eval_cache, cache_key, node_limit, multipv, best_move, best_cp, second_move, second_cp, multipv_gap_cp, commit=True)

    return best_move, best_cp, second_move, second_cp, multipv_gap_cp, primary


def analyze_position(
    board: chess.Board,
    engine,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    eval_cache: sqlite3.Connection | None = None,
) -> tuple[chess.Move | None, int, int | None, int, dict | None]:
    """Run Stockfish MultiPV analysis and return (best_move, best_cp, second_cp, multipv_gap_cp, primary_info)."""
    best_move, best_cp, _, second_cp, multipv_gap_cp, primary = _analyze_position_full(
        board, engine, node_limit=node_limit, multipv=multipv, eval_cache=eval_cache
    )
    return best_move, best_cp, second_cp, multipv_gap_cp, primary


def resolve_pending_move(
    pending_move: dict,
    pending_turn: chess.Color,
    board: chess.Board,
    engine,
    node_limit: int = NODE_LIMIT,
    info: dict | None = None,
    *,
    eval_cache: sqlite3.Connection | None = None,
    post_cp_pov_turn: int | None = None,
    pending_writes: list[tuple] | None = None,
    mem_cache: dict[tuple[str, int, int], tuple] | None = None,
) -> dict:
    """Resolve cp_loss and wp_loss for a pending non-top1/non-top2 scorable move on the post-move board."""
    if board.is_checkmate():
        played_cp = 10000 if board.turn != pending_turn else -10000
    elif board.is_stalemate() or board.is_insufficient_material():
        played_cp = 0
    elif info is not None:
        played_cp = score_to_cp(info["score"], pending_turn)
    elif post_cp_pov_turn is not None:
        played_cp = post_cp_pov_turn if board.turn == pending_turn else -post_cp_pov_turn
    else:
        _, turn_cp, _, _, _, _ = _analyze_position_full(
            board, engine, node_limit=node_limit, multipv=1, eval_cache=eval_cache,
            pending_writes=pending_writes, mem_cache=mem_cache,
        )
        played_cp = turn_cp if board.turn == pending_turn else -turn_cp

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
    eval_cache: sqlite3.Connection | None = None,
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

    game_id = extract_game_id(game)
    increment = parse_increment(time_control)
    date_played = game.headers.get("UTCDate", "")
    utc_time = game.headers.get("UTCTime", "")

    board = game.board()
    prev_clock = None
    prev_move_to_sq = None
    ply = 0
    pending_move = None
    pending_writes: list[tuple] = []
    mem_cache: dict[tuple[str, int, int], tuple] = {}
    rows = []

    for node in game.mainline():
        ply += 1
        move = node.move
        turn = board.turn
        clk = parse_clock(" ".join(node.comments))

        if pending_move is not None:
            rows.append(
                resolve_pending_move(
                    pending_move, target_color, board, engine, node_limit,
                    eval_cache=eval_cache, pending_writes=pending_writes, mem_cache=mem_cache,
                )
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
                    best_move, best_cp, second_move, second_cp, multipv_gap_cp, _ = _analyze_position_full(
                        board, engine, node_limit=node_limit, multipv=multipv,
                        eval_cache=eval_cache, pending_writes=pending_writes, mem_cache=mem_cache,
                    )
                    cls = _score_move_classification(move, best_move, best_cp, second_move, second_cp, multipv_gap_cp)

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
                        "cp_loss": cls["cp_loss"],
                        "wp_loss": cls["wp_loss"],
                        "top1_match": cls["is_top1"] if cls["is_scorable"] else None,
                        "is_decided": cls["is_decided"],
                        "is_forced": cls["is_forced"],
                        "is_scorable": cls["is_scorable"],
                        "is_critical": cls["is_critical"],
                        "is_recapture": is_recapture,
                        "is_time_scramble": is_time_scramble,
                    }

                    if cls["is_scorable"] and not cls["is_top1"] and not cls["is_top2"]:
                        pending_move = record
                    else:
                        rows.append(record)

            # Always update clock anchor (resets to None on missing clock to prevent multi-move drift)
            prev_clock = clk

        prev_move_to_sq = move.to_square
        board.push(move)

    if pending_move is not None:
        rows.append(
            resolve_pending_move(
                pending_move, target_color, board, engine, node_limit,
                eval_cache=eval_cache, pending_writes=pending_writes, mem_cache=mem_cache,
            )
        )

    _flush_cache_writes(eval_cache, pending_writes)
    return rows


def evaluate_baseline_game(
    game: chess.pgn.Game,
    speed: str,
    engine,
    *,
    excluded_titles: set[str] | frozenset[str] = frozenset({"BOT"}),
    min_elo: int = 800,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    eval_cache: sqlite3.Connection | None = None,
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
    pending_writes: list[tuple] = []
    mem_cache: dict[tuple[str, int, int], tuple] = {}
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
                    resolve_pending_move(
                        pending_move, pending_turn, board, engine, node_limit,
                        eval_cache=eval_cache, pending_writes=pending_writes, mem_cache=mem_cache,
                    )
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
            best_move, curr_best_cp, second_move, second_cp, multipv_gap_cp, primary_info = _analyze_position_full(
                board, engine, node_limit=node_limit, multipv=mpv,
                eval_cache=eval_cache, pending_writes=pending_writes, mem_cache=mem_cache,
            )

            if need_resolve:
                game_rows.append(
                    resolve_pending_move(
                        pending_move,
                        pending_turn,
                        board,
                        engine,
                        node_limit,
                        info=primary_info,
                        eval_cache=eval_cache,
                        post_cp_pov_turn=curr_best_cp,
                        pending_writes=pending_writes,
                        mem_cache=mem_cache,
                    )
                )
                pending_move = None
                pending_turn = None

            if need_record:
                cls = _score_move_classification(move, best_move, curr_best_cp, second_move, second_cp, multipv_gap_cp)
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
                    "cp_loss": cls["cp_loss"],
                    "wp_loss": cls["wp_loss"],
                    "top1_match": cls["is_top1"] if cls["is_scorable"] else None,
                    "is_scorable": cls["is_scorable"],
                    "is_critical": cls["is_critical"],
                    "is_recapture": is_recapture,
                    "is_time_scramble": int(clk < TIME_SCRAMBLE_CLOCK_SEC),
                }
                if cls["is_scorable"] and not cls["is_top1"] and not cls["is_top2"]:
                    pending_move = rec
                    pending_turn = turn
                else:
                    game_rows.append(rec)

        prev_clocks[turn] = clk
        prev_move_to_sq = move.to_square
        board.push(move)

    if pending_move is not None:
        game_rows.append(
            resolve_pending_move(
                pending_move, pending_turn, board, engine, node_limit,
                info=None, eval_cache=eval_cache, pending_writes=pending_writes, mem_cache=mem_cache,
            )
        )

    _flush_cache_writes(eval_cache, pending_writes)
    return game_rows


# ==============================================================================
# PARALLEL WORKER ENTRYPOINTS (WINDOWS SPAWN-SAFE)
# ==============================================================================

def analyze_pgn_file(
    filepath: str,
    engine,
    *,
    max_games_per_file: int = 30,
    skip_game_ids: set[str] | None = None,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    eval_cache: sqlite3.Connection | None = None,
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
            game_id = extract_game_id(game)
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
                    eval_cache=eval_cache,
                )
            )

    return rows


def _worker_analyze_pgn_batch(task: tuple) -> tuple[int, list[dict]]:
    """Evaluate a worker's full slice of PGN files using one persistent Threads=1 Stockfish process."""
    file_tasks, stockfish_path, node_limit, multipv, opening_ply, eval_cache_path = task
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
    eval_cache = _open_eval_cache(eval_cache_path)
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
                    eval_cache=eval_cache,
                )
            )
    finally:
        if eval_cache is not None:
            eval_cache.commit()
            eval_cache.close()
        engine.quit()
    return len(file_tasks), rows


def _worker_evaluate_player_pgn_chunk(task: tuple) -> list[dict]:
    """Evaluate a worker's full chunk of one player's games using one persistent Threads=1 Stockfish process."""
    indexed_games, stockfish_path, username, group, is_cheater, node_limit, multipv, opening_ply, eval_cache_path = task
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
    eval_cache = _open_eval_cache(eval_cache_path)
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
                    eval_cache=eval_cache,
                )
            )
    finally:
        if eval_cache is not None:
            eval_cache.commit()
            eval_cache.close()
        engine.quit()
    return rows


def _worker_evaluate_baseline_chunk(task: tuple) -> tuple[int, list[dict]]:
    """Evaluate a worker's full slice of baseline games using one persistent Threads=1 Stockfish process."""
    game_items, stockfish_path, min_elo, node_limit, multipv, opening_ply, eval_cache_path = task
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
    eval_cache = _open_eval_cache(eval_cache_path)
    rows = []
    try:
        for speed, game_text in game_items:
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
                    eval_cache=eval_cache,
                )
            )
    finally:
        if eval_cache is not None:
            eval_cache.commit()
            eval_cache.close()
        engine.quit()
    return len(game_items), rows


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
    max_games_per_file: int = 30,
    skip_game_ids_by_player: dict[str, set[str]] | None = None,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    opening_ply: int = OPENING_PLY_CUTOFF,
    workers: int = DEFAULT_WORKERS,
    files_per_batch: int = 5,
    progress_callback=None,
    eval_cache_path: str | Path | None = None,
) -> list[dict]:
    """Evaluate multiple PGN files concurrently using N deterministic (Threads=1, Hash=64) Stockfish workers."""
    if not filepaths:
        return []

    skip_map = skip_game_ids_by_player or {}
    file_items = []
    for fp in filepaths:
        _, _, player = parse_filename_metadata(fp)
        file_items.append((fp, max_games_per_file, skip_map.get(player, set())))

    eff_workers = max(1, min(int(workers), len(file_items)))
    cache_str = str(eval_cache_path) if eval_cache_path else None
    all_rows = []

    if eff_workers == 1:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
        eval_cache = _open_eval_cache(cache_str)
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
                        eval_cache=eval_cache,
                    )
                )
                if progress_callback is not None:
                    progress_callback(1)
        finally:
            if eval_cache is not None:
                eval_cache.commit()
                eval_cache.close()
            engine.quit()
        return all_rows

    _ensure_src_on_pythonpath()
    # Pre-create schema once before workers open WAL connections concurrently
    if cache_str:
        init_conn = _open_eval_cache(cache_str)
        if init_conn is not None:
            init_conn.close()

    # shortcut: bounded batches (~5 files) trade ~40ms engine spawn/batch for smooth tqdm updates without atexit deadlock
    batch_sz = max(1, int(files_per_batch))
    tasks = [
        (file_items[i:i + batch_sz], stockfish_path, node_limit, multipv, opening_ply, cache_str)
        for i in range(0, len(file_items), batch_sz)
    ]

    with ProcessPoolExecutor(
        max_workers=min(eff_workers, len(tasks)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = [pool.submit(_worker_analyze_pgn_batch, task) for task in tasks]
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
    eval_cache_path: str | Path | None = None,
) -> list[dict]:
    """Evaluate a single player's multi-game PGN text across N persistent deterministic Stockfish workers."""
    raw_games = split_pgn_texts(pgn_text)
    target_lower = username.lower()

    eligible: list[tuple[int, str]] = []
    for g_text in raw_games:
        if len(eligible) >= max_games:
            break
        hdrs = chess.pgn.read_headers(io.StringIO(g_text))
        if hdrs is None:
            continue
        w = hdrs.get("White", "").lower()
        b = hdrs.get("Black", "").lower()
        if target_lower != w and target_lower != b:
            continue
        if parse_speed(hdrs.get("TimeControl", "")) not in VALID_SPEEDS:
            continue
        eligible.append((len(eligible), g_text))

    if not eligible:
        return []

    eff_workers = max(1, min(int(workers), len(eligible)))
    cache_str = str(eval_cache_path) if eval_cache_path else None
    if eff_workers == 1 or len(eligible) < 4:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
        eval_cache = _open_eval_cache(cache_str)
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
                            eval_cache=eval_cache,
                        )
                    )
        finally:
            if eval_cache is not None:
                eval_cache.commit()
                eval_cache.close()
            engine.quit()
        return rows

    _ensure_src_on_pythonpath()
    if cache_str:
        init_conn = _open_eval_cache(cache_str)
        if init_conn is not None:
            init_conn.close()

    chunks: list[list[tuple[int, str]]] = [[] for _ in range(eff_workers)]
    for idx, item in enumerate(eligible):
        chunks[idx % eff_workers].append(item)

    tasks = [
        (chunk, stockfish_path, target_lower, group, is_cheater, node_limit, multipv, opening_ply, cache_str)
        for chunk in chunks
        if chunk
    ]
    rows = []
    with ProcessPoolExecutor(
        max_workers=len(tasks),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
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
    eval_cache_path: str | Path | None = None,
) -> list[dict]:
    """Evaluate baseline PGN games across N deterministic Stockfish workers with streaming chunk progress."""
    all_games: list[tuple[str, str]] = []
    for speed, game_texts in speed_to_game_texts.items():
        for g_text in game_texts:
            all_games.append((speed, g_text))

    if not all_games:
        return []

    eff_workers = max(1, min(int(workers), len(all_games)))
    cache_str = str(eval_cache_path) if eval_cache_path else None
    all_rows = []
    eff_chunk = max(1, int(chunk_size))

    if eff_workers == 1:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
        eval_cache = _open_eval_cache(cache_str)
        try:
            for idx, (speed, g_text) in enumerate(all_games, start=1):
                game = chess.pgn.read_game(io.StringIO(g_text))
                if game is not None:
                    all_rows.extend(
                        evaluate_baseline_game(
                            game,
                            speed=speed,
                            engine=engine,
                            min_elo=min_elo,
                            node_limit=node_limit,
                            multipv=multipv,
                            opening_ply=opening_ply,
                            eval_cache=eval_cache,
                        )
                    )
                if progress_callback is not None and (idx % eff_chunk == 0 or idx == len(all_games)):
                    progress_callback(eff_chunk if idx % eff_chunk == 0 else (idx % eff_chunk))
        finally:
            if eval_cache is not None:
                eval_cache.commit()
                eval_cache.close()
            engine.quit()
        return all_rows

    _ensure_src_on_pythonpath()
    if cache_str:
        init_conn = _open_eval_cache(cache_str)
        if init_conn is not None:
            init_conn.close()

    # shortcut: chunked submission honors chunk_size for live tqdm updates without non-daemon thread atexit deadlock
    tasks = [
        (all_games[i:i + eff_chunk], stockfish_path, min_elo, node_limit, multipv, opening_ply, cache_str)
        for i in range(0, len(all_games), eff_chunk)
    ]

    with ProcessPoolExecutor(
        max_workers=min(eff_workers, len(tasks)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = [pool.submit(_worker_evaluate_baseline_chunk, task) for task in tasks]
        for fut in as_completed(futures):
            n_done, batch_rows = fut.result()
            all_rows.extend(batch_rows)
            if progress_callback is not None:
                progress_callback(n_done)

    return all_rows
