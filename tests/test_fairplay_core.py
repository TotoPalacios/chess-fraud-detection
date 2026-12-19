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


def _build_two_move_scorable_game() -> chess.pgn.Game:
    """Build a >16-ply Blitz game with 2 scorable White moves (ply 17: c1e3, ply 19: d1e2)."""
    game = chess.pgn.Game()
    game.headers["Site"] = "https://lichess.org/cachetest1"
    game.headers["White"] = "alice"
    game.headers["Black"] = "bob"
    game.headers["WhiteElo"] = "1800"
    game.headers["BlackElo"] = "1800"
    game.headers["TimeControl"] = "180+0"
    game.headers["UTCDate"] = "2026.01.01"
    game.headers["UTCTime"] = "12:00:00"

    moves_and_clks = [
        ("e2e4", "0:03:00"), ("e7e5", "0:03:00"),
        ("g1f3", "0:02:58"), ("b8c6", "0:02:58"),
        ("f1c4", "0:02:56"), ("g8f6", "0:02:56"),
        ("d2d3", "0:02:54"), ("h7h6", "0:02:54"),
        ("b1c3", "0:02:52"), ("a7a6", "0:02:52"),
        ("a2a3", "0:02:50"), ("f8c5", "0:02:50"),
        ("h2h3", "0:02:48"), ("d7d6", "0:02:48"),
        ("e1g1", "0:02:46"), ("e8g8", "0:02:46"),
        ("c1e3", "0:02:42"), ("c5b6", "0:02:42"),
        ("d1e2", "0:02:37"),
    ]
    node = game
    for uci, clk in moves_and_clks:
        node = node.add_variation(chess.Move.from_uci(uci))
        node.comments.append(f"[%clk {clk}]")
    return game


def test_multipv2_match_skips_post_move_search():
    class CountingMultiPVEngine:
        def __init__(self):
            self.calls = []

        def analyse(self, board, limit, multipv=1):
            self.calls.append((board.fen(), multipv))
            legal = list(board.legal_moves)
            played_ply17 = chess.Move.from_uci("c1e3")
            if multipv > 1 and played_ply17 in legal:
                # Make c1e3 the MultiPV #2 move (best_cp=80, second_cp=35 -> gap=45)
                other = next(m for m in legal if m != played_ply17)
                return [
                    {"score": chess.engine.PovScore(chess.engine.Cp(80), board.turn), "pv": [other]},
                    {"score": chess.engine.PovScore(chess.engine.Cp(35), board.turn), "pv": [played_ply17]},
                ]
            if multipv > 1:
                # For ply 19 (d1e2), pick two other moves so d1e2 triggers post-move search
                non_played = [m for m in legal if m != chess.Move.from_uci("d1e2")]
                return [
                    {"score": chess.engine.PovScore(chess.engine.Cp(60), board.turn), "pv": [non_played[0]]},
                    {"score": chess.engine.PovScore(chess.engine.Cp(40), board.turn), "pv": [non_played[1]]},
                ]
            # Post-move multipv=1 search (board.turn is Black, so -10 for Black == +10 for White)
            return {"score": chess.engine.PovScore(chess.engine.Cp(-10), board.turn), "pv": [legal[0]]}

    mock = CountingMultiPVEngine()
    game = _build_two_move_scorable_game()
    rows = eng.evaluate_target_player_game(
        game, target_user="alice", group="control_0", is_cheater=0, engine=mock, node_limit=1000
    )

    assert len(rows) == 2
    # Ply 17 matched MultiPV #2 -> reused second_cp=35 directly (cp_loss=45), NO post-move multipv=1 call!
    assert rows[0]["cp_loss"] == 45
    assert rows[0]["wp_loss"] == eng.compute_win_prob_loss(80, 35)
    assert rows[0]["top1_match"] == 0
    # Ply 19 was neither #1 nor #2 -> triggered 1 post-move multipv=1 call (cp_loss = 60 - 10 = 50)
    assert rows[1]["cp_loss"] == 50
    assert [mpv for _, mpv in mock.calls] == [2, 2, 1]


def test_sqlite_eval_cache_parity_and_hit(tmp_path):
    game = _build_two_move_scorable_game()
    cache_path = tmp_path / "eval_cache.sqlite"

    class DeterministicMultiPVMock:
        def __init__(self):
            self.calls = 0

        def analyse(self, board, limit, multipv=1):
            self.calls += 1
            legal = list(board.legal_moves)
            if multipv > 1:
                return [
                    {"score": chess.engine.PovScore(chess.engine.Cp(70), board.turn), "pv": [legal[0]]},
                    {"score": chess.engine.PovScore(chess.engine.Cp(25), board.turn), "pv": [legal[1]]},
                ]
            return {"score": chess.engine.PovScore(chess.engine.Cp(-15), board.turn), "pv": [legal[0]]}

    mock1 = DeterministicMultiPVMock()
    uncached_rows = eng.evaluate_target_player_game(
        game, target_user="alice", group="control_0", is_cheater=0, engine=mock1, node_limit=1000
    )

    conn = eng._open_eval_cache(cache_path)
    try:
        mock2 = DeterministicMultiPVMock()
        populated_rows = eng.evaluate_target_player_game(
            game, target_user="alice", group="control_0", is_cheater=0, engine=mock2, node_limit=1000, eval_cache=conn
        )
        timeout_row = conn.execute("PRAGMA busy_timeout").fetchone()
        assert timeout_row is not None and timeout_row[0] >= 30000
        assert not conn.in_transaction
    finally:
        conn.close()

    class FailOnCallEngine:
        def analyse(self, *args, **kwargs):
            raise AssertionError("Engine should not be invoked on warm SQLite cache hit")

    conn2 = eng._open_eval_cache(cache_path)
    try:
        cached_rows = eng.evaluate_target_player_game(
            game, target_user="alice", group="control_0", is_cheater=0, engine=FailOnCallEngine(), node_limit=1000, eval_cache=conn2
        )
    finally:
        conn2.close()

    assert len(uncached_rows) == len(populated_rows) == len(cached_rows) == 2
    assert populated_rows == uncached_rows
    assert cached_rows == uncached_rows


def test_sqlite_no_write_lock_during_search_and_4field_fen_transposition(tmp_path):
    cache_path = tmp_path / "wal_lock.sqlite"
    conn = eng._open_eval_cache(cache_path)
    reader = eng._open_eval_cache(cache_path)
    try:
        lock_observed = []

        class LockCheckingEngine:
            def analyse(self, board, limit, multipv=1):
                lock_observed.append(conn.in_transaction)
                # Confirm second writer connection is NOT blocked during engine.analyse
                with reader:
                    eng._cache_put(reader, "probe", 100, 1, None, 0, None, None, 0, commit=False)
                legal = list(board.legal_moves)
                if multipv > 1:
                    return [
                        {"score": chess.engine.PovScore(chess.engine.Cp(40), board.turn), "pv": [legal[0]]},
                        {"score": chess.engine.PovScore(chess.engine.Cp(10), board.turn), "pv": [legal[1]]},
                    ]
                return {"score": chess.engine.PovScore(chess.engine.Cp(-5), board.turn), "pv": [legal[0]]}

        game = _build_two_move_scorable_game()
        eng.evaluate_target_player_game(
            game, target_user="alice", group="control_0", is_cheater=0, engine=LockCheckingEngine(), node_limit=1000, eval_cache=conn
        )
        assert lock_observed and all(v is False for v in lock_observed)

        # 4-field transposition key ignores halfmove/fullmove when halfmove_clock < 80
        b1 = chess.Board()
        b1.halfmove_clock = 0
        b1.fullmove_number = 5
        b2 = b1.copy()
        b2.halfmove_clock = 12
        b2.fullmove_number = 25
        assert eng._position_cache_key(b1) == eng._position_cache_key(b2)
        assert len(eng._position_cache_key(b1).split()) == 4

        # Full FEN preserved once halfmove_clock >= 80 (near 50-move draw boundary)
        b3 = b1.copy()
        b3.halfmove_clock = 84
        assert eng._position_cache_key(b3) == b3.fen()
        assert len(eng._position_cache_key(b3).split()) == 6
    finally:
        reader.close()
        conn.close()


def test_extract_game_id_hashes_non_lichess_and_deduplicates_correctly():
    import io
    import chess.pgn

    lichess_pgn = '[Site "https://lichess.org/AbCdEfGh/white"]\n[White "a"]\n[Black "b"]\n\n1. e4 e5 *'
    cc_pgn = '[Site "Chess.com"]\n[Link "https://www.chess.com/game/live/123456789"]\n[White "a"]\n[Black "b"]\n\n1. e4 e5 *'
    missing1 = '[Site "?"]\n[White "alice"]\n[Black "bob"]\n[Date "2026.01.01"]\n\n1. e4 e5 *'
    missing2 = '[Site "?"]\n[White "alice"]\n[Black "bob"]\n[Date "2026.01.02"]\n\n1. d4 d5 *'

    g_li = chess.pgn.read_game(io.StringIO(lichess_pgn))
    g_cc = chess.pgn.read_game(io.StringIO(cc_pgn))
    g_m1 = chess.pgn.read_game(io.StringIO(missing1))
    g_m2 = chess.pgn.read_game(io.StringIO(missing2))

    assert eng.extract_game_id(g_li) == "AbCdEfGh"
    assert eng.extract_game_id(g_cc) == "chesscom_123456789"
    id1 = eng.extract_game_id(g_m1)
    id2 = eng.extract_game_id(g_m2)
    assert id1.startswith("pgn_") and id2.startswith("pgn_") and id1 != id2
    assert id1 == eng.extract_game_id(chess.pgn.read_game(io.StringIO(missing1)))


def test_lichess_client_fails_fast_on_4xx_and_quotes_usernames(monkeypatch):
    import requests
    from chess_fairplay.lichess_client import LichessClient

    calls = []

    class FakeResp:
        def __init__(self, status_code, text=""):
            self.status_code = status_code
            self.text = text
            self.headers = {}

        def raise_for_status(self):
            if self.status_code >= 400:
                err = requests.HTTPError(f"HTTP {self.status_code}")
                err.response = self
                raise err

    def fake_request(self, method, url, **kwargs):
        calls.append(url)
        return FakeResp(403, "Forbidden")

    client = LichessClient(min_interval=0.0, max_retries=5)
    monkeypatch.setattr(client.session, "request", fake_request.__get__(client.session, type(client.session)))
    with pytest.raises(requests.HTTPError):
        client.fetch_user_pgn("user/name?x=1", max_games=5)
    assert len(calls) == 1
    assert "user%2Fname%3Fx%3D1" in calls[0]

    calls.clear()
    res = client.fetch_rating_history("Alice Bob")
    assert res == []
    assert len(calls) == 1
    assert "Alice%20Bob" in calls[0]


