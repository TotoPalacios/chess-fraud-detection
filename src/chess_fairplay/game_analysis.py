"""Pure-Python game analysis, rarity classification, behavioral signals, and ban-audit helpers.

Runs with zero Stockfish dependency so laptops, CI, and web clients can score audits,
preview PGNs, and compute post-evaluation timeline splits consistently.
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import datetime, timezone
from typing import Iterable

import chess.pgn

from chess_fairplay.config import BLUNDER_WP_LOSS_THRESHOLD, CRITICAL_CP_CUTOFF, OPENING_PLY_CUTOFF
from chess_fairplay.engine import (
    compute_move_time,
    extract_game_id,
    is_forced_mate_in_k,
    parse_clock,
    parse_elo,
    parse_increment,
    parse_speed,
)

SINGLE_GAME_WARNING = (
    "Single-game scores are noisy. Strong players, tactical patterns, and opening prep can look "
    "engine-like in isolation. Review 15+ games before drawing conclusions."
)

LATER_BAN_CAVEAT = (
    "A later account ban does not prove cheating in your specific game. Platforms close accounts "
    "across many games and sometimes for non-engine Terms of Service violations."
)

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_SITE_URL_RE = re.compile(r"^https?://(lichess\.org|www\.chess\.com|chess\.com)/", re.IGNORECASE)


def engine_closeness_pct(wp_loss: float | None) -> float | None:
    """Convert per-move win-probability loss (0-100) into a 0-100 closeness bar height."""
    if wp_loss is None or not math.isfinite(float(wp_loss)):
        return None
    clamped = max(0.0, min(50.0, float(wp_loss)))
    return round(100.0 - (clamped * 2.0), 1)


def classify_move_rarity(
    elo: int | None,
    wp_loss: float | None,
    is_top1: bool,
    *,
    multipv_gap_cp: float | None = None,
    is_forced: bool = False,
) -> str:
    """Classify human move rarity for the player's rating band.

    Prevents coloring every top engine move red: obvious or forced top moves stay 'Common',
    and razor-thin top engine choices are rated relative to the player's Elo.
    """
    if is_forced or wp_loss is None or not math.isfinite(float(wp_loss)):
        return "Not scored"

    rating = int(elo) if elo is not None and math.isfinite(float(elo)) else 1500
    gap = float(multipv_gap_cp) if multipv_gap_cp is not None and math.isfinite(float(multipv_gap_cp)) else None

    if is_top1:
        if gap is not None and gap >= 100.0:
            return "Common"
        if gap is not None and gap >= 35.0:
            return "Common" if rating >= 1800 else "Plausible"
        if rating >= 2300:
            return "Plausible"
        if rating >= 2000:
            return "Plausible" if gap is None or gap >= 15.0 else "Uncommon"
        return "Uncommon"

    if float(wp_loss) <= 3.0:
        if gap is not None and gap < 25.0 and rating < 1700:
            return "Plausible"
        return "Common" if rating >= 1500 else "Plausible"
    return "Common"


def compute_eval_state_splits(
    moves: Iterable[dict],
    *,
    cutoff_cp: int = CRITICAL_CP_CUTOFF,
    opening_ply_cutoff: int = OPENING_PLY_CUTOFF,
    exclude_forced_mate_k: int = 2,
) -> dict:
    """Aggregate accuracy and blunder rates by pre-move evaluation state (losing / equal / winning).

    Applies optional opening-ply cutoff and forced-mate-in-k filtering so trivial mating nets
    and memorized theory do not inflate precision splits.
    """
    buckets: dict[str, list[dict]] = {"losing": [], "equal": [], "winning": []}
    excluded_opening = 0
    excluded_mate = 0

    for mv in moves:
        ply = mv.get("ply")
        if ply is not None and int(ply) <= opening_ply_cutoff:
            excluded_opening += 1
            continue
        if mv.get("is_scorable", 1) != 1:
            continue
        best_cp = mv.get("best_cp")
        wp_loss = mv.get("wp_loss")
        if best_cp is None or wp_loss is None:
            continue
        if exclude_forced_mate_k > 0 and is_forced_mate_in_k(best_cp, max_mate_moves=exclude_forced_mate_k):
            excluded_mate += 1
            continue
        cp_val = float(best_cp)
        if cp_val < -cutoff_cp:
            buckets["losing"].append(mv)
        elif cp_val > cutoff_cp:
            buckets["winning"].append(mv)
        else:
            buckets["equal"].append(mv)

    summary = {}
    for state, rows in buckets.items():
        n = len(rows)
        if n == 0:
            summary[state] = {
                "count": 0,
                "top1_pct": None,
                "avg_wp_loss": None,
                "blunder_rate": None,
            }
            continue
        top1_rate = sum(1 for r in rows if r.get("top1_match")) / n
        avg_wp = sum(float(r["wp_loss"]) for r in rows) / n
        blunders = sum(1 for r in rows if float(r["wp_loss"]) > BLUNDER_WP_LOSS_THRESHOLD) / n
        summary[state] = {
            "count": n,
            "top1_pct": round(top1_rate * 100.0, 1),
            "avg_wp_loss": round(avg_wp, 2),
            "blunder_rate": round(blunders * 100.0, 1),
        }

    return {
        "cutoff_cp": cutoff_cp,
        "opening_ply_cutoff": opening_ply_cutoff,
        "excluded_opening_moves": excluded_opening,
        "excluded_mate_moves": excluded_mate,
        "states": summary,
    }


def _parse_ts(val) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return v / 1000.0 if v > 1e12 else v
    text = str(val).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def compute_behavioral_signals(
    games: Iterable[dict],
    *,
    account_created_at: int | float | str | None = None,
    now_ts: float | None = None,
) -> dict:
    """Compute zero-Stockfish behavioral anomaly signals from game history metadata.

    Expected game keys (all optional): timestamp, result ('win'|'draw'|'loss'), player_rating.
    """
    rows = list(games)
    ordered = sorted(
        rows,
        key=lambda g: _parse_ts(g.get("timestamp")) or 0.0,
    )

    wins = 0
    draws = 0
    losses = 0
    cur_streak = 0
    longest_streak = 0
    rating_points: list[tuple[float, float]] = []
    peak_rating: float | None = None

    for g in ordered:
        res = str(g.get("result", "")).lower()
        if res == "win":
            wins += 1
            cur_streak += 1
            longest_streak = max(longest_streak, cur_streak)
        elif res == "draw":
            draws += 1
            cur_streak = 0
        elif res == "loss":
            losses += 1
            cur_streak = 0

        r = g.get("player_rating")
        if r is not None:
            try:
                rf = float(r)
                if math.isfinite(rf) and rf > 0:
                    peak_rating = rf if peak_rating is None else max(peak_rating, rf)
                    ts = _parse_ts(g.get("timestamp"))
                    if ts is not None:
                        rating_points.append((ts, rf))
            except (TypeError, ValueError):
                pass

    # Maximum directional trough-to-peak gain within any 30-day rolling window
    max_spike_30d = 0.0
    window_sec = 30.0 * 86400.0
    for i in range(len(rating_points)):
        t_start, r_start = rating_points[i]
        for j in range(i + 1, len(rating_points)):
            t_end, r_end = rating_points[j]
            if (t_end - t_start) > window_sec:
                break
            if (r_end - r_start) > max_spike_30d:
                max_spike_30d = r_end - r_start

    total_games = wins + draws + losses
    win_rate = round((wins / total_games) * 100.0, 1) if total_games > 0 else None

    account_age_days = None
    created_ts = _parse_ts(account_created_at)
    if created_ts is not None:
        ref_now = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
        account_age_days = max(0, int((ref_now - created_ts) // 86400.0))

    flags = []
    if max_spike_30d >= 150.0:
        flags.append(f"30-day rating jump of +{int(round(max_spike_30d))} Elo")
    if longest_streak >= 10:
        flags.append(f"Win streak of {longest_streak} consecutive games")
    if account_age_days is not None and account_age_days <= 120 and peak_rating is not None and peak_rating >= 1800:
        flags.append(f"New account ({account_age_days} days old) reached {int(round(peak_rating))} Elo")

    return {
        "total_games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate_pct": win_rate,
        "longest_win_streak": longest_streak,
        "peak_rating": int(round(peak_rating)) if peak_rating is not None else None,
        "max_rating_spike_30d": int(round(max_spike_30d)),
        "account_age_days": account_age_days,
        "age_vs_strength_flag": bool(
            account_age_days is not None and account_age_days <= 120 and peak_rating is not None and peak_rating >= 1800
        ),
        "flags": flags,
    }


def classify_closure_reason(platform: str, profile: dict) -> str:
    """Separate fair-play bans from generic/abuse/ToS account closures."""
    plat = str(platform).lower()
    if plat == "chesscom":
        status = str(profile.get("status", "")).lower()
        if "fair_play" in status:
            return "fair_play"
        if status.startswith("closed"):
            return "abuse_or_tos"
        return "open"
    if plat == "lichess":
        if profile.get("tosViolation"):
            return "fair_play"
        if profile.get("disabled"):
            return "abuse_or_tos"
        return "open"
    return "open"


def summarize_opponent_ban_audit(games: Iterable[dict], *, losses_only: bool = False) -> dict:
    """Deduplicate audit games and compute W-D-L, rating loss, and closure breakdowns."""
    deduped: dict[tuple[str, str], dict] = {}
    for g in games:
        plat = str(g.get("platform", "")).lower()
        gid = str(g.get("game_id", "")).strip()
        if not gid:
            continue
        deduped[(plat, gid)] = g

    all_games = list(deduped.values())
    all_w = sum(1 for g in all_games if g.get("result") == "win")
    all_d = sum(1 for g in all_games if g.get("result") == "draw")
    all_l = sum(1 for g in all_games if g.get("result") == "loss")
    n_all = len(all_games)
    usual_score_pct = round(((all_w + 0.5 * all_d) / n_all) * 100.0, 1) if n_all > 0 else 0.0

    banned_games = [g for g in all_games if g.get("closure_category") in ("fair_play", "abuse_or_tos")]
    fair_play_games = [g for g in all_games if g.get("closure_category") == "fair_play"]
    abuse_games = [g for g in all_games if g.get("closure_category") == "abuse_or_tos"]

    bw = sum(1 for g in banned_games if g.get("result") == "win")
    bd = sum(1 for g in banned_games if g.get("result") == "draw")
    bl = sum(1 for g in banned_games if g.get("result") == "loss")
    nb = len(banned_games)
    banned_score_pct = round(((bw + 0.5 * bd) / nb) * 100.0, 1) if nb > 0 else None

    rating_lost = 0
    net_delta = 0
    for g in banned_games:
        delta = g.get("rating_delta")
        if delta is not None:
            try:
                di = int(round(float(delta)))
                net_delta += di
                if di < 0:
                    rating_lost += abs(di)
            except (TypeError, ValueError):
                pass

    visible_rows = [g for g in banned_games if (not losses_only or g.get("result") == "loss")]
    visible_rows.sort(key=lambda g: _parse_ts(g.get("timestamp")) or 0.0, reverse=True)

    return {
        "total_games_scanned": n_all,
        "usual_wdl": {"win": all_w, "draw": all_d, "loss": all_l},
        "usual_score_pct": usual_score_pct,
        "unique_banned_opponents": len({(str(g.get("platform", "")).lower(), str(g.get("opponent", "")).lower()) for g in banned_games}),
        "games_vs_banned": nb,
        "games_vs_fair_play": len(fair_play_games),
        "games_vs_abuse_or_tos": len(abuse_games),
        "banned_wdl": {"win": bw, "draw": bd, "loss": bl},
        "banned_score_pct": banned_score_pct,
        "rating_points_lost_vs_banned": rating_lost,
        "net_rating_delta_vs_banned": net_delta,
        "losses_only": losses_only,
        "rows": visible_rows,
        "caveat": LATER_BAN_CAVEAT,
    }


def _safe_csv_cell(val) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return str(val)
    text = str(val)
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


def format_audit_csv(rows: Iterable[dict]) -> str:
    """Serialize opponent ban audit rows to CSV with formula-injection neutralization."""
    columns = [
        "date",
        "platform",
        "speed",
        "opponent",
        "closure_reason",
        "closure_category",
        "result",
        "player_rating",
        "opponent_rating",
        "rating_delta",
        "game_url",
    ]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_safe_csv_cell(row.get(col, "")) for col in columns])
    return buf.getvalue()


def _report_url_for_game(game_id: str, site: str, opponent: str) -> str:
    if "chess.com" in site.lower():
        return f"https://www.chess.com/member/{opponent}" if opponent else "https://www.chess.com/fair-play"
    if game_id and not game_id.startswith("pgn_") and not game_id.startswith("chesscom_"):
        return f"https://lichess.org/report?user={opponent}" if opponent else f"https://lichess.org/{game_id}"
    return "https://lichess.org/report"


def build_zero_stockfish_game_preview(pgn_text: str, perspective: str = "white") -> dict:
    """Parse a raw PGN without Stockfish, returning metadata, clock pacing, and honest warnings."""
    game = chess.pgn.read_game(io.StringIO(pgn_text or ""))
    if game is None:
        raise ValueError("Could not parse PGN text. Paste a single game with standard headers and moves.")

    headers = game.headers
    white = headers.get("White", "White")
    black = headers.get("Black", "Black")
    white_elo = parse_elo(headers.get("WhiteElo"))
    black_elo = parse_elo(headers.get("BlackElo"))
    site = headers.get("Site", "")
    tc = headers.get("TimeControl", "")
    speed = parse_speed(tc) or "unknown"
    inc = parse_increment(tc)
    game_id = extract_game_id(game)
    side = "black" if str(perspective).lower() == "black" else "white"
    side_color = chess.BLACK if side == "black" else chess.WHITE
    opponent = white if side_color == chess.BLACK else black

    prev_clk = {chess.WHITE: None, chess.BLACK: None}
    move_rows = []
    times = []
    has_clocks = False
    ply = 0

    for node in game.mainline():
        ply += 1
        mover = node.parent.board().turn
        clk_sec = parse_clock(" ".join(node.comments))
        if clk_sec is not None:
            has_clocks = True
        elapsed = compute_move_time(prev_clk[mover], clk_sec, inc) if clk_sec is not None else None
        prev_clk[mover] = clk_sec

        if mover == side_color:
            if elapsed is not None:
                times.append(elapsed)
            move_rows.append({
                "ply": ply,
                "move_number": (ply + 1) // 2,
                "san": node.san(),
                "clock_seconds": round(clk_sec, 1) if clk_sec is not None else None,
                "move_time": round(elapsed, 2) if elapsed is not None else None,
                "engine_closeness": None,
                "rarity": "Not scored",
                "wp_loss": None,
                "best_cp": None,
                "is_top1": False,
                "is_forced": False,
            })

    avg_t = round(sum(times) / len(times), 2) if times else None
    time_cv = None
    if len(times) >= 5 and avg_t and avg_t > 0:
        mean_val = sum(times) / len(times)
        var = sum((t - mean_val) ** 2 for t in times) / (len(times) - 1)
        time_cv = round(math.sqrt(var) / mean_val, 3)

    warnings_list = [SINGLE_GAME_WARNING]
    if not has_clocks:
        warnings_list.append("No [%clk] timestamps found in this PGN. Pacing metrics are unavailable.")
    if white_elo is None or black_elo is None:
        warnings_list.append("One or both player ratings are missing. Defaulting rarity banding to 1500 Elo.")

    safe_url = site if _SITE_URL_RE.match(site) else (f"https://lichess.org/{game_id}" if game_id and not game_id.startswith(("pgn_", "chesscom_")) else "")

    return {
        "mode": "zero_stockfish",
        "game_id": game_id,
        "game_url": safe_url,
        "report_url": _report_url_for_game(game_id, site, opponent),
        "white": white,
        "black": black,
        "white_elo": white_elo,
        "black_elo": black_elo,
        "time_control": tc or "Unknown",
        "speed": speed,
        "perspective": side,
        "has_clocks": has_clocks,
        "total_moves": len(move_rows),
        "avg_move_time": avg_t,
        "time_cv": time_cv,
        "suspicion_score_pct": None,
        "suspicion_tier": "PREVIEW_ONLY",
        "warnings": warnings_list,
        "moves": move_rows,
        "eval_state_splits": None,
    }
