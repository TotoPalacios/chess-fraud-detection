import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chess_fairplay import game_analysis as ga
from chess_fairplay import scoring
import web_server


def test_classify_move_rarity_does_not_flag_obvious_top_moves():
    # Obvious top engine move with large MultiPV gap stays Common even for a 1300 player
    assert ga.classify_move_rarity(1300, 0.0, True, multipv_gap_cp=140.0) == "Common"
    # Forced move stays Not scored
    assert ga.classify_move_rarity(1600, 0.0, True, multipv_gap_cp=25.0, is_forced=True) == "Not scored"
    # Razor-thin top engine move is Uncommon for 1600 but Plausible for 2400 GM
    assert ga.classify_move_rarity(1600, 0.0, True, multipv_gap_cp=10.0) == "Uncommon"
    assert ga.classify_move_rarity(2400, 0.0, True, multipv_gap_cp=10.0) == "Plausible"
    # Moderate gap top move: Common for 1900, Plausible for 1500
    assert ga.classify_move_rarity(1900, 0.0, True, multipv_gap_cp=55.0) == "Common"
    assert ga.classify_move_rarity(1500, 0.0, True, multipv_gap_cp=55.0) == "Plausible"


def test_compute_eval_state_splits_filters_opening_and_forced_mates():
    moves = [
        {"ply": 10, "is_scorable": 1, "best_cp": 20, "wp_loss": 0.0, "top1_match": 1},     # opening skipped
        {"ply": 20, "is_scorable": 1, "best_cp": 9900, "wp_loss": 0.0, "top1_match": 1},   # mate in 1 skipped
        {"ply": 22, "is_scorable": 1, "best_cp": -220, "wp_loss": 18.0, "top1_match": 0},  # losing blunder
        {"ply": 24, "is_scorable": 1, "best_cp": 10, "wp_loss": 0.0, "top1_match": 1},     # equal top1
        {"ply": 26, "is_scorable": 1, "best_cp": 210, "wp_loss": 4.0, "top1_match": 0},    # winning
    ]
    res = ga.compute_eval_state_splits(moves, cutoff_cp=150, opening_ply_cutoff=16, exclude_forced_mate_k=2)
    assert res["excluded_opening_moves"] == 1
    assert res["excluded_mate_moves"] == 1
    assert res["states"]["losing"] == {"count": 1, "top1_pct": 0.0, "avg_wp_loss": 18.0, "blunder_rate": 100.0}
    assert res["states"]["equal"] == {"count": 1, "top1_pct": 100.0, "avg_wp_loss": 0.0, "blunder_rate": 0.0}
    assert res["states"]["winning"] == {"count": 1, "top1_pct": 0.0, "avg_wp_loss": 4.0, "blunder_rate": 0.0}


def test_behavioral_signals_rating_spike_streak_and_age():
    base_ts = 1_700_000_000
    games = [
        {"timestamp": base_ts + i * 86400, "result": "win", "player_rating": 1650 + i * 20}
        for i in range(11)
    ]
    sig = ga.compute_behavioral_signals(games, account_created_at=base_ts - 40 * 86400, now_ts=base_ts + 20 * 86400)
    assert sig["longest_win_streak"] == 11
    assert sig["max_rating_spike_30d"] == 200
    assert sig["age_vs_strength_flag"] is True
    assert len(sig["flags"]) == 3


def test_opponent_ban_audit_dedup_closures_losses_and_csv_injection():
    assert ga.classify_closure_reason("chesscom", {"status": "closed:fair_play_violations"}) == "fair_play"
    assert ga.classify_closure_reason("chesscom", {"status": "closed:abuse"}) == "abuse_or_tos"
    assert ga.classify_closure_reason("lichess", {"tosViolation": True, "disabled": True}) == "fair_play"
    assert ga.classify_closure_reason("lichess", {"tosViolation": False, "disabled": True}) == "abuse_or_tos"

    games = [
        {"platform": "lichess", "game_id": "g1", "date": "2026-10-01", "opponent": "=SUM(A1)", "closure_category": "fair_play", "closure_reason": "tosViolation", "result": "loss", "rating_delta": -9},
        {"platform": "lichess", "game_id": "g1", "date": "2026-10-01", "opponent": "=SUM(A1)", "closure_category": "fair_play", "closure_reason": "tosViolation", "result": "loss", "rating_delta": -9},  # dup
        {"platform": "lichess", "game_id": "g2", "date": "2026-10-02", "opponent": "clean_opp", "closure_category": "open", "closure_reason": "active", "result": "win", "rating_delta": 8},
        {"platform": "lichess", "game_id": "g3", "date": "2026-10-03", "opponent": "abuse_opp", "closure_category": "abuse_or_tos", "closure_reason": "disabled", "result": "win", "rating_delta": 6},
    ]
    summary = ga.summarize_opponent_ban_audit(games, losses_only=True)
    assert summary["total_games_scanned"] == 3
    assert summary["games_vs_banned"] == 2
    assert summary["games_vs_fair_play"] == 1
    assert summary["games_vs_abuse_or_tos"] == 1
    assert summary["rating_points_lost_vs_banned"] == 9
    assert summary["net_rating_delta_vs_banned"] == -3
    assert len(summary["rows"]) == 1  # losses_only filter applied

    csv_text = ga.format_audit_csv(summary["rows"])
    assert "'=SUM(A1)" in csv_text
    assert ",-9," in csv_text  # numeric negative delta stays numeric


def test_zero_stockfish_pgn_preview_handles_missing_clocks_and_ratings():
    pgn = '[Event "Casual"]\n[White "Alice"]\n[Black "Bob"]\n[TimeControl "600+0"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0'
    res = ga.build_zero_stockfish_game_preview(pgn, perspective="white")
    assert res["mode"] == "zero_stockfish"
    assert res["has_clocks"] is False
    assert res["white_elo"] is None
    assert res["suspicion_score_pct"] is None
    assert any("No [%clk]" in w for w in res["warnings"])
    assert any("missing" in w.lower() for w in res["warnings"])


def test_web_server_capabilities_and_zero_stockfish_fallback(monkeypatch):
    monkeypatch.setattr(web_server, "resolve_stockfish_path", lambda: (_ for _ in ()).throw(FileNotFoundError("no sf")))
    caps = web_server.get_capabilities()
    assert caps["stockfish_available"] is False
    assert caps["mode"] == "zero_stockfish"

    pgn = '[White "A"]\n[Black "B"]\n[WhiteElo "1500"]\n[BlackElo "1500"]\n[TimeControl "180+2"]\n\n1. e4 e5 2. Nf3 Nc6 *'
    out = web_server.analyze_game_payload(pgn, perspective="white")
    assert out["mode"] == "zero_stockfish"
    assert out["total_moves"] == 2
    assert caps["chesscom_proxy_available"] is True


def test_zero_stockfish_pgn_preview_with_clocks_and_proxy_ssrf_guard():
    pgn_clk = (
        '[White "Alice"]\n[Black "Bob"]\n[WhiteElo "1800"]\n[BlackElo "1790"]\n'
        '[TimeControl "180+2"]\n\n'
        '1. e4 {[%clk 0:03:00]} e5 {[%clk 0:03:00]} '
        '2. Nf3 {[%clk 0:02:58]} Nc6 {[%clk 0:02:57]} '
        '3. Bb5 {[%clk 0:02:54]} a6 {[%clk 0:02:55]} 1-0'
    )
    res = ga.build_zero_stockfish_game_preview(pgn_clk, perspective="white")
    assert res["has_clocks"] is True
    assert res["avg_move_time"] is not None and res["avg_move_time"] > 0
    assert res["moves"][1]["move_time"] == pytest.approx(4.0)
    assert res["moves"][2]["move_time"] == pytest.approx(6.0)

    # SSRF allowlist rejects arbitrary paths, traversal, and query strings
    for bad in ("http://127.0.0.1/", "/pub/player/a/../../secret", "/pub/leaderboards", "/pub/player/a?x=1", ""):
        status, _, _ = web_server.fetch_chesscom_proxy(bad)
        assert status == 400

    assert web_server.CHESSCOM_PATH_RE.match("/pub/player/magnuscarlsen")
    assert web_server.CHESSCOM_PATH_RE.match("/pub/player/hikaru/games/archives")
    assert web_server.CHESSCOM_PATH_RE.match("/pub/player/hikaru/games/2026/11")

    # Sanitize User-Agent strips control characters
    assert "\r" not in web_server.sanitize_user_agent("MyApp/1.0\r\nEvil: 1")
    assert "\n" not in web_server.sanitize_user_agent("MyApp/1.0\r\nEvil: 1")
    assert web_server.sanitize_user_agent("") != ""

