import math
import chess
import chess.engine
import numpy as np
import pandas as pd
import pytest

from chess_fairplay import config, engine as eng, scoring


class DummyEngine:
    """Minimal mock engine returning configurable single or MultiPV info."""

    def __init__(self, score: chess.engine.PovScore, pv=None, second_score: chess.engine.PovScore | None = None):
        self.score = score
        self.pv = pv or []
        self.second_score = second_score
        self.calls = 0

    def analyse(self, board, limit, multipv=1):
        self.calls += 1
        primary = {"score": self.score, "pv": self.pv}
        if multipv > 1:
            if self.second_score is not None:
                return [primary, {"score": self.second_score, "pv": []}]
            return [primary]
        return primary


def test_score_to_cp_handles_mate_given_and_mate_zero():
    pov_mate_given = chess.engine.PovScore(chess.engine.Mate(-0), chess.WHITE)
    assert eng.score_to_cp(pov_mate_given, chess.BLACK) == 10000
    assert eng.score_to_cp(pov_mate_given, chess.WHITE) == -10000

    pov_m1 = chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE)
    assert eng.score_to_cp(pov_m1, chess.WHITE) == 9900
    assert eng.score_to_cp(pov_m1, chess.BLACK) == -9900

    pov_m3 = chess.engine.PovScore(chess.engine.Mate(-3), chess.WHITE)
    assert eng.score_to_cp(pov_m3, chess.WHITE) == -9700
    assert eng.score_to_cp(pov_m3, chess.BLACK) == 9700


def test_win_probability_transform_and_loss():
    assert math.isclose(eng.cp_to_win_prob(0), 50.0, abs_tol=1e-6)
    assert 58.0 < eng.cp_to_win_prob(100) < 60.5
    assert eng.cp_to_win_prob(10000) == 100.0
    assert eng.cp_to_win_prob(-10000) == 0.0
    # Symmetry: WP(+cp) + WP(-cp) == 100
    assert math.isclose(eng.cp_to_win_prob(250) + eng.cp_to_win_prob(-250), 100.0, abs_tol=1e-6)
    # In a totally won position (+800 -> +650), WP loss is tiny compared to losing 150cp from equality (0 -> -150)
    wp_loss_decided = eng.compute_win_prob_loss(800, 650)
    wp_loss_equal = eng.compute_win_prob_loss(0, -150)
    assert wp_loss_decided < 4.0
    assert wp_loss_equal > 12.0
    assert wp_loss_decided < wp_loss_equal / 3.0


def test_resolve_pending_move_checkmate_and_stalemate():
    board = chess.Board()
    for uci in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        board.push_uci(uci)
    assert board.is_checkmate()

    mock = DummyEngine(chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE))
    pending = {"best_cp": 9900, "cp_loss": None, "wp_loss": None}
    resolved = eng.resolve_pending_move(pending, chess.BLACK, board, mock, node_limit=1000)
    assert resolved["cp_loss"] == 0
    assert resolved["wp_loss"] == 0.0
    assert mock.calls == 0

    stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert stale.is_stalemate()
    pending_stale = {"best_cp": 800, "cp_loss": None, "wp_loss": None}
    resolved_stale = eng.resolve_pending_move(pending_stale, chess.WHITE, stale, mock, node_limit=1000)
    assert resolved_stale["cp_loss"] == 800
    assert resolved_stale["wp_loss"] > 40.0
    assert mock.calls == 0


def test_analyze_position_multipv_gap():
    board = chess.Board()
    best_m = chess.Move.from_uci("e2e4")
    mock = DummyEngine(
        score=chess.engine.PovScore(chess.engine.Cp(180), chess.WHITE),
        pv=[best_m],
        second_score=chess.engine.PovScore(chess.engine.Cp(-70), chess.WHITE),
    )
    bm, bcp, scp, gap, _ = eng.analyze_position(board, mock, node_limit=1000, multipv=2)
    assert bm == best_m
    assert bcp == 180
    assert scp == -70
    assert gap == 250


@pytest.mark.parametrize(
    "elo,expected",
    [
        (None, "global"),
        (950, "under_1200"),
        (1199, "under_1200"),
        (1200, "1200_1499"),
        (1499, "1200_1499"),
        (1500, "1500_1799"),
        (1799, "1500_1799"),
        (1800, "1800_2099"),
        (2099, "1800_2099"),
        (2100, "2100_2399"),
        (2399, "2100_2399"),
        (2400, "2400_plus"),
        (2750, "2400_plus"),
    ],
)
def test_expanded_elo_brackets(elo, expected):
    assert eng.get_elo_bracket(elo) == expected


def test_compute_move_time_handles_increment_jitter_and_clock_additions():
    assert eng.compute_move_time(180.0, 175.0, 0.0) == 5.0
    assert eng.compute_move_time(180.0, 179.0, 2.0) == 3.0
    assert eng.compute_move_time(180.0, 180.5, 0.0) == 0.0
    assert eng.compute_move_time(100.0, 115.0, 0.0) is None
    assert eng.compute_move_time(None, 175.0, 0.0) is None


@pytest.mark.parametrize(
    "tc,expected_inc,expected_speed",
    [
        ("60+0", 0.0, "bullet"),
        ("120+1", 1.0, "bullet"),
        ("180+0", 0.0, "blitz"),
        ("180+2", 2.0, "blitz"),
        ("300+0", 0.0, "blitz"),
        ("300+3", 3.0, "blitz"),
        ("300+5", 5.0, "rapid"),
        ("360+3", 3.0, "rapid"),
        ("600+0", 0.0, "rapid"),
        ("900+10", 10.0, "rapid"),
        ("1800+0", 0.0, "classical"),
        ("40/180+2", 2.0, "blitz"),
        ("-", 0.0, None),
        (None, 0.0, None),
    ],
)
def test_parse_increment_and_speed(tc, expected_inc, expected_speed):
    assert eng.parse_increment(tc) == expected_inc
    assert eng.parse_speed(tc) == expected_speed


def test_compute_order_bias_positive_and_monotonic():
    assert scoring.compute_order_bias(3, 3) == 0.0
    assert scoring.compute_order_bias(2, 3) == 0.0
    assert scoring.compute_order_bias(10, 0) == 0.0
    vals = [scoring.compute_order_bias(n, 3) for n in (4, 6, 10, 15, 27, 60)]
    assert all(v > 0 for v in vals)
    assert vals == sorted(vals)


def test_robust_pacing_winsorizes_disconnects_and_excludes_scrambles():
    # 19 robotic 4-5s moves + 1 massive 300s disconnect + 5 time-scramble 0.2s moves (<30s clock)
    rows = []
    for i in range(19):
        rows.append({
            "move_time": 4.0 + (i % 2) * 0.5,
            "clock_seconds": 120.0 - i * 4.0,
            "is_time_scramble": 0,
            "is_recapture": 1 if i < 5 else 0,
            "multipv_gap_cp": 250 if i < 5 else 20,
        })
    # One 300s disconnect (raw CV explodes, winsorized CV stays low!)
    rows.append({
        "move_time": 300.0,
        "clock_seconds": 60.0,
        "is_time_scramble": 0,
        "is_recapture": 0,
        "multipv_gap_cp": 20,
    })
    # Time scramble moves (must be excluded since 20 non-scramble moves exist)
    for _ in range(5):
        rows.append({
            "move_time": 0.2,
            "clock_seconds": 10.0,
            "is_time_scramble": 1,
            "is_recapture": 1,
            "multipv_gap_cp": 300,
        })

    pacing = scoring.compute_robust_pacing_metrics(pd.DataFrame(rows))
    assert pacing["raw_time_cv"] > 3.0
    assert pacing["winsorized_time_cv"] < 0.25  # disconnect neutralized!
    assert pacing["fast_recapture_rate"] == 0.0  # all non-scramble recaptures took 4-4.5s!


def test_read_env_value_and_custom_result_dedup(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\ufeff# comment\nexport LICHESS_TOKEN='abc123' # trailing\nSTOCKFISH_PATH=\"stockfish/sf.exe\"\n",
        encoding="utf-8",
    )
    assert config.read_env_value("LICHESS_TOKEN", env_file) == "abc123"
    assert config.read_env_value("STOCKFISH_PATH", env_file) == "stockfish/sf.exe"

    csv_path = tmp_path / "custom.csv"
    df1 = pd.DataFrame([{"player": "alice", "speed": "blitz", "fraud_risk_score": 12.0}])
    df2 = pd.DataFrame([
        {"player": "alice", "speed": "blitz", "fraud_risk_score": 25.0},
        {"player": "alice", "speed": "rapid", "fraud_risk_score": 8.0},
    ])
    scoring.save_custom_player_result(df1, csv_path)
    combined = scoring.save_custom_player_result(df2, csv_path)

    assert len(combined) == 2
    assert "checked_at" in combined.columns
    blitz_row = combined[(combined["player"] == "alice") & (combined["speed"] == "blitz")].iloc[0]
    assert blitz_row["fraud_risk_score"] == 25.0
