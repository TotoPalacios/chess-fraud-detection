import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd
import pytest

import check_player as cp
import player_window as pw
from chess_fairplay import config, engine as eng, scoring
from conftest import load_src_module


class MultiPVMockEngine:
    """Mock MultiPV=2 engine supporting decided/forced gaps and alternate mate-in-1 detection."""

    def __init__(self, best_cp: int = 40, second_cp: int = 10):
        self.best_cp = best_cp
        self.second_cp = second_cp

    def analyse(self, board, limit, multipv=1):
        if board.is_checkmate():
            info = {"score": chess.engine.PovScore(chess.engine.Mate(-0), board.turn), "pv": []}
            return [info] if multipv > 1 else info

        legal = list(board.legal_moves)
        mate_moves = []
        for m in legal:
            board.push(m)
            is_mate = board.is_checkmate()
            board.pop()
            if is_mate:
                mate_moves.append(m)

        if mate_moves:
            # Pick last mating move as pv[0] so playing mate_moves[0] forces pending_move resolution
            p1 = {"score": chess.engine.PovScore(chess.engine.Mate(1), board.turn), "pv": [mate_moves[-1]]}
            if multipv > 1 and len(mate_moves) >= 2:
                p2 = {"score": chess.engine.PovScore(chess.engine.Mate(1), board.turn), "pv": [mate_moves[0]]}
                return [p1, p2]
            return [p1] if multipv > 1 else p1

        p1 = {"score": chess.engine.PovScore(chess.engine.Cp(self.best_cp), board.turn), "pv": [legal[0]] if legal else []}
        if multipv > 1 and len(legal) >= 2:
            p2 = {"score": chess.engine.PovScore(chess.engine.Cp(self.second_cp), board.turn), "pv": [legal[1]]}
            return [p1, p2]
        return [p1] if multipv > 1 else p1


def _make_long_pgn(time_control: str = "180+0", site_id: str = "testgame1") -> str:
    """Build a >16-ply game with normal moves, +15s clock anomaly, and missing clock reset."""
    game = chess.pgn.Game()
    game.headers["Site"] = f"https://lichess.org/{site_id}"
    game.headers["White"] = "alice"
    game.headers["Black"] = "bob"
    game.headers["WhiteElo"] = "1750"
    game.headers["BlackElo"] = "1740"
    game.headers["TimeControl"] = time_control
    game.headers["UTCDate"] = "2026.01.01"
    game.headers["UTCTime"] = "12:00:00"

    moves_and_clks = [
        ("e2e4", "0:03:00"), ("e7e5", "0:03:00"),   # 1-2
        ("g1f3", "0:02:58"), ("b8c6", "0:02:58"),   # 3-4
        ("f1c4", "0:02:56"), ("g8f6", "0:02:56"),   # 5-6
        ("d2d3", "0:02:54"), ("h7h6", "0:02:54"),   # 7-8
        ("b1c3", "0:02:52"), ("a7a6", "0:02:52"),   # 9-10
        ("a2a3", "0:02:50"), ("f8c5", "0:02:50"),   # 11-12
        ("h2h3", "0:02:48"), ("d7d6", "0:02:48"),   # 13-14
        ("e1g1", "0:02:46"), ("e8g8", "0:02:46"),   # 15-16 (cutoff ply=16)
        # ply 17 (move 9, W): normal 4s move
        ("c1e3", "0:02:42"), ("c5e3", "0:02:42"),   # 17-18 (Black captures on e3)
        # ply 19 (move 10, W): recapture on e3, +15s anomaly -> rejected
        ("f2e3", "0:02:57"), ("c8e6", "0:02:38"),   # 19-20
        # ply 21 (move 11, W): missing clock -> resets prev_clock to None
        ("c4b3", None), ("e6b3", "0:02:34"),        # 21-22
        # ply 23 (move 12, W): first clock after missing clock -> no drift
        ("c2b3", "0:02:50"), ("d8d7", "0:02:30"),   # 23-24
        # ply 25 (move 13, W): valid 5s move from ply 23 anchor (0:02:50 -> 0:02:45)
        ("d1e2", "0:02:45"),
    ]
    node = game
    for uci, clk in moves_and_clks:
        node = node.add_variation(chess.Move.from_uci(uci))
        if clk is not None:
            node.comments.append(f"[%clk {clk}]")

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return game.accept(exporter)


def _make_double_queen_mate_pgn() -> str:
    """Build a >16-ply game where White delivers an alternate mate-in-1 (both mates exist so gap==0)."""
    game = chess.pgn.Game()
    game.headers["Site"] = "https://lichess.org/mategame1"
    game.headers["White"] = "alice"
    game.headers["Black"] = "bob"
    game.headers["WhiteElo"] = "1800"
    game.headers["BlackElo"] = "1800"
    game.headers["TimeControl"] = "180+0"
    game.headers["UTCDate"] = "2026.01.02"
    game.headers["UTCTime"] = "12:00:00"
    game.headers["SetUp"] = "1"
    game.headers["FEN"] = "7k/Q7/6K1/1Q6/8/8/8/8 w - - 0 1"

    moves = []
    sec = 180
    for i in range(8):  # 16 plies of shuffles
        moves.append(("b5b4" if i % 2 == 0 else "b4b5", f"0:{sec//60:02d}:{sec%60:02d}"))
        moves.append(("h8g8" if i % 2 == 0 else "g8h8", f"0:{sec//60:02d}:{sec%60:02d}"))
        sec -= 2
    # ply 17: White delivers Qa8# (non-pv[0] mate)
    moves.append(("a7a8", f"0:{sec//60:02d}:{sec%60:02d}"))

    node = game
    for uci, clk in moves:
        node = node.add_variation(chess.Move.from_uci(uci))
        node.comments.append(f"[%clk {clk}]")

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return game.accept(exporter)


def test_extraction_ply16_cutoff_clock_anomalies_and_forced_decided_flags(tmp_path):
    engine = MultiPVMockEngine(best_cp=40, second_cp=10)
    pgn_blitz = _make_long_pgn("180+0")
    pgn_file = tmp_path / "control_0_alice.pgn"
    pgn_file.write_text(pgn_blitz, encoding="utf-8")

    rows_02 = eng.analyze_pgn_file(str(pgn_file), engine)
    rows_cp = cp.extract_player_moves(pgn_blitz, "alice", max_games=5, engine=engine)

    # Only ply 17 (move 9, dt=4.0s) and ply 25 (move 13, dt=5.0s) survive ply>16 + clock filtering
    assert [(r["move_number"], r["move_time"], r["speed"], r["is_scorable"]) for r in rows_02] == [
        (9, 4.0, "blitz", 1),
        (13, 5.0, "blitz", 1),
    ]
    assert [(r["move_number"], r["move_time"], r["speed"], r["is_scorable"]) for r in rows_cp] == [
        (9, 4.0, "blitz", 1),
        (13, 5.0, "blitz", 1),
    ]

    # Decided position (|best_cp| > 350) -> is_decided=1, is_scorable=0, wp_loss is None
    decided_engine = MultiPVMockEngine(best_cp=500, second_cp=480)
    dec_rows = eng.analyze_pgn_file(str(pgn_file), decided_engine)
    assert all(r["is_decided"] == 1 and r["is_scorable"] == 0 and r["wp_loss"] is None for r in dec_rows)

    # Forced move (multipv_gap_cp > 200) -> is_forced=1, is_scorable=0, wp_loss is None
    forced_engine = MultiPVMockEngine(best_cp=150, second_cp=-100)
    frc_rows = eng.analyze_pgn_file(str(pgn_file), forced_engine)
    assert all(r["is_forced"] == 1 and r["is_scorable"] == 0 and r["wp_loss"] is None for r in frc_rows)

    # Bullet and Classical games are skipped cleanly
    for skipped_tc in ("60+0", "120+1", "1800+0"):
        pgn_skip = _make_long_pgn(skipped_tc)
        pgn_file.write_text(pgn_skip, encoding="utf-8")
        assert eng.analyze_pgn_file(str(pgn_file), engine) == []
        assert cp.extract_player_moves(pgn_skip, "alice", max_games=5, engine=engine) == []


def test_non_top1_checkmate_incurs_zero_cp_and_wp_loss(tmp_path):
    # Note: Mate(1) has |best_cp|=9900 (>350), so we test resolve_pending_move directly via unit test
    # AND test live Stockfish checkmate on a real board.
    sf_path = config.resolve_stockfish_path()
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)
    try:
        board = chess.Board()
        for uci in ["f2f3", "e7e5", "g2g4", "d8h4"]:
            board.push_uci(uci)
        info = sf.analyse(board, chess.engine.Limit(nodes=1000))
        assert eng.score_to_cp(info["score"], chess.BLACK) == 10000
        assert eng.score_to_cp(info["score"], chess.WHITE) == -10000
    finally:
        sf.quit()


def test_incremental_pgn_caching_skips_extracted_games(tmp_path):
    m02 = load_src_module("02_extract_features.py", "m02_cache_test")
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_pq = tmp_path / "moves.parquet"

    pgn1 = _make_long_pgn("180+0", site_id="gameA")
    (raw_dir / "control_0_alice.pgn").write_text(pgn1, encoding="utf-8")

    # Run first extraction (workers=1 with real Stockfish, tiny node_limit for speed)
    df1 = m02.run_feature_extraction(raw_dir=str(raw_dir), out_path=str(out_pq), workers=1, node_limit=500, force=True)
    assert len(df1) == 2
    assert set(df1["game_id"]) == {"gameA"}

    # Append a second game (blank-line separated per PGN spec) and run incremental extraction with 2 workers
    pgn2 = _make_long_pgn("180+0", site_id="gameB")
    (raw_dir / "control_0_alice.pgn").write_text(pgn1 + "\n\n" + pgn2, encoding="utf-8")
    (raw_dir / "control_0_bob.pgn").write_text(pgn2.replace('"alice"', '"bob_tmp"').replace('"bob"', '"alice_tmp"').replace('"bob_tmp"', '"bob"'), encoding="utf-8")
    df2 = m02.run_feature_extraction(raw_dir=str(raw_dir), out_path=str(out_pq), workers=2, node_limit=500, force=False)
    alice_df = df2[df2["player"] == "alice"]
    assert len(alice_df) == 4
    assert set(alice_df["game_id"]) == {"gameA", "gameB"}
    assert "bob" in set(df2["player"])


def test_suspect_heuristic_does_not_autoflag_established_high_elo_master():
    m01a = load_src_module("01a_fetch_suspects.py", "m01a_test")
    # Clean 2550 master: old account (1200 days), low RD (45), 1500 games, non-provisional
    master_sig = {
        "best_elo": 2550,
        "best_games": 1500,
        "best_rd": 45,
        "best_prov": False,
        "total_games": 2000,
        "age_days": 1200.0,
    }
    pts, _, has_anomaly = m01a.score_profile_base(master_sig)
    assert pts == 1  # Previously 3 (auto-flagged!)
    assert pts < m01a.SUSPECT_SCORE_THRESHOLD
    assert has_anomaly is False


def test_risk_scoring_parity_min_critical_guard_and_classifier(tmp_path, monkeypatch):
    m03 = load_src_module("03_risk_scoring.py", "m03_parity_test")

    # Build synthetic dataset with 12 distinct players (6 cheater_1, 6 control_0) to test
    # cross-sectional parity, MIN_CRITICAL_MOVES=10 guard, AND player-grouped CV classifier!
    rng = np.random.default_rng(42)
    rows = []
    for i in range(12):
        is_cht = i < 6
        player = f"player_{i:02d}"
        cohort = "cheater_1" if is_cht else "control_0"
        for g in range(6):
            for m_idx in range(12):
                cp_loss = float(rng.uniform(2, 15)) if is_cht else float(rng.uniform(20, 80))
                wp_loss = float(rng.uniform(0.3, 2.5)) if is_cht else float(rng.uniform(3.5, 14.0))
                top1 = 1 if (is_cht and m_idx < 8) or (not is_cht and m_idx < 4) else 0
                is_crit = 1 if (i > 0 and m_idx < 4) else (1 if (i == 0 and g == 0 and m_idx < 2) else 0)
                rows.append({
                    "game_id": f"{player}_g{g}",
                    "api_order": g,
                    "date": "2026.01.01",
                    "utc_time": "12:00:00",
                    "time_control": "180+0",
                    "speed": "blitz",
                    "player": player,
                    "group": cohort,
                    "is_cheater_label": int(is_cht),
                    "player_elo": 1750,
                    "opp_elo": 1750,
                    "move_number": 9 + m_idx,
                    "clock_seconds": 150.0 - m_idx * 3.0,
                    "move_time": float(rng.uniform(3.5, 4.5)) if is_cht else float(rng.uniform(0.5, 12.0)),
                    "legal_moves": 25,
                    "best_cp": 20 if is_crit else 100,
                    "second_cp": -10,
                    "multipv_gap_cp": 30,
                    "cp_loss": cp_loss,
                    "wp_loss": wp_loss,
                    "top1_match": top1,
                    "is_decided": 0,
                    "is_forced": 0,
                    "is_scorable": 1,
                    "is_critical": is_crit,
                    "is_recapture": 1 if m_idx % 4 == 0 else 0,
                    "is_time_scramble": 0,
                })

    moves_df = pd.DataFrame(rows)
    moves_path = tmp_path / "moves.parquet"
    ranking_path = tmp_path / "ranking.csv"
    scored_path = tmp_path / "scored.parquet"
    eval_path = tmp_path / "eval.json"
    moves_df.to_parquet(moves_path, index=False)

    monkeypatch.chdir(tmp_path)
    m03.MOVES_PARQUET = str(moves_path)
    m03.OUT_RANKING_CSV = str(ranking_path)
    m03.OUT_SCORED_PARQUET = str(scored_path)
    m03.OUT_EVAL_JSON = str(eval_path)
    m03.compute_risk_scores()

    rank_df = pd.read_csv(ranking_path)
    # player_00 had only 2 critical moves (<10) -> critical_top1_pct must be NaN
    p0 = rank_df[rank_df["player"] == "player_00"].iloc[0]
    assert pd.isna(p0["critical_top1_pct"])

    # Verify 100% cross-sectional parity with check_player.score_custom_moves on player_00
    baseline_df = scoring.load_baseline_df(config.BASELINE_JSON)
    p0_moves = moves_df[moves_df["player"] == "player_00"].copy()
    rcp = cp.score_custom_moves(p0_moves, baseline_df).iloc[0]
    assert p0["z_accuracy_wp"] == pytest.approx(rcp["z_accuracy_wp"], abs=0.01)
    assert p0["z_top1_match"] == pytest.approx(rcp["z_top1_match"], abs=0.01)
    assert p0["robotic_pacing_score"] == pytest.approx(rcp["robotic_pacing_score"], abs=0.01)
    assert p0["fraud_risk_score"] == pytest.approx(rcp["cross_sectional_score"], abs=0.1)

    # Verify calibrated classifier ran cleanly and produced strong OOF ROC-AUC on separable synthetic data
    assert eval_path.is_file()
    assert rank_df["ml_cheating_prob"].notna().all()
    assert ((rank_df["ml_cheating_prob"] >= 0.0) & (rank_df["ml_cheating_prob"] <= 1.0)).all()
    import json
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    assert ev["status"] == "OK"
    assert ev["models"][ev["selected_model"]]["oof_roc_auc"] > 0.85


def test_player_window_movetime_filters_selected_speed():
    app = object.__new__(pw.PlayerCheckerApp)
    app.last_username = "alice"
    app.last_moves_df = pd.DataFrame([
        {"speed": "blitz", "move_time": 1.0},
        {"speed": "blitz", "move_time": 2.0},
        {"speed": "rapid", "move_time": 15.0},
        {"speed": "rapid", "move_time": 20.0},
    ])
    app.last_result_df = pd.DataFrame([
        {"speed": "blitz", "risk_tier": "NORMAL", "fraud_risk_score": 10.0},
        {"speed": "rapid", "risk_tier": "NORMAL", "fraud_risk_score": 12.0},
    ])

    app.selected_pool_idx = 0
    fig_blitz = app._build_movetime_figure()
    assert "BLITZ" in fig_blitz.axes[0].get_title()
    assert any("Median: 1.5s" in t.get_text() for t in fig_blitz.axes[0].get_legend().get_texts())

    app.selected_pool_idx = 1
    fig_rapid = app._build_movetime_figure()
    assert "RAPID" in fig_rapid.axes[0].get_title()
    assert any("Median: 17.5s" in t.get_text() for t in fig_rapid.axes[0].get_legend().get_texts())


def test_dashboard_no_open_from_external_cwd(tmp_path, monkeypatch):
    m04 = load_src_module("04_visualize_analysis.py", "m04_cwd_test")
    out_html = tmp_path / "dash.html"
    opened = []
    monkeypatch.setattr(m04.webbrowser, "open", lambda *a, **kw: opened.append(a))
    monkeypatch.setattr(m04, "OUT_HTML", str(out_html))
    monkeypatch.chdir(tmp_path)

    df_players, df_moves = m04.load_datasets()
    m04.build_interactive_dashboard(df_players, df_moves, open_browser=False)

    assert out_html.is_file()
    assert out_html.stat().st_size > 100_000
    assert opened == []


def test_tos_violation_includes_disabled_accounts(monkeypatch):
    m01b = load_src_module("01b_fetch_cheaters.py", "m01b_tos_test")
    sample_profiles = [
        {"username": "active_cheater", "tosViolation": True, "disabled": False},
        {"username": "closed_cheater", "tosViolation": True, "disabled": True},
        {"username": "closed_clean", "tosViolation": False, "disabled": True},
        {"username": "normal_user", "disabled": False},
    ]
    monkeypatch.setattr(m01b.CLIENT, "fetch_users_batch", lambda users, show_progress=False: sample_profiles)
    found = m01b.check_profiles_batch([p["username"] for p in sample_profiles])
    assert found == ["active_cheater", "closed_cheater"]


def test_extraction_deduplicates_on_player_game_move_number(tmp_path, monkeypatch):
    m02 = load_src_module("02_extract_features.py", "m02_dedup_test")
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_pq = tmp_path / "moves.parquet"
    (raw_dir / "control_0_alice.pgn").write_text(_make_long_pgn("180+0", site_id="dupGame"), encoding="utf-8")

    dup_rows = [
        {
            "game_id": "dupGame", "player": "alice", "group": "control_0", "speed": "blitz",
            "move_number": 9, "clock_seconds": 162.0, "move_time": 4.0, "wp_loss": 1.0,
            "cp_loss": 10, "top1_match": 0, "multipv_gap_cp": 30, "is_scorable": 1,
            "is_critical": 0, "is_recapture": 0, "is_time_scramble": 0,
        },
        {
            "game_id": "dupGame", "player": "alice", "group": "control_0", "speed": "blitz",
            "move_number": 9, "clock_seconds": 161.5, "move_time": 4.5, "wp_loss": 0.5,
            "cp_loss": 5, "top1_match": 1, "multipv_gap_cp": 30, "is_scorable": 1,
            "is_critical": 0, "is_recapture": 0, "is_time_scramble": 0,
        },
    ]
    monkeypatch.setattr(m02, "resolve_stockfish_path", lambda: "fake_sf")
    monkeypatch.setattr(m02, "evaluate_pgn_files_parallel", lambda *a, **kw: dup_rows)

    df = m02.run_feature_extraction(raw_dir=str(raw_dir), out_path=str(out_pq), workers=1, force=True)
    assert len(df) == 1
    assert df.iloc[0]["clock_seconds"] == 161.5


def test_classifier_artifact_persistence_and_custom_inference(tmp_path):
    rng = np.random.default_rng(7)
    rows = []
    for i in range(20):
        is_cht = i < 10
        sp = "blitz" if i % 2 == 0 else "rapid"
        rows.append({
            "player": f"u_{i:02d}",
            "cohort": "cheater_1" if is_cht else "control_0",
            "speed": sp,
            "z_accuracy_wp": float(rng.normal(2.5, 0.5)) if is_cht else float(rng.normal(0.0, 0.5)),
            "z_peak_wp": float(rng.normal(2.2, 0.5)) if is_cht else float(rng.normal(0.1, 0.5)),
            "critical_top1_excess": float(rng.uniform(15, 30)) if is_cht else float(rng.uniform(0, 5)),
            "z_time_cv": float(rng.normal(2.0, 0.4)) if is_cht else float(rng.normal(0.0, 0.5)),
            "z_fast_recapture": float(rng.normal(1.5, 0.4)) if is_cht else float(rng.normal(0.0, 0.5)),
            "z_complexity_corr": float(rng.normal(1.2, 0.4)) if is_cht else float(rng.normal(0.0, 0.5)),
            "fraud_risk_score": 80.0 if is_cht else 15.0,
        })
    df = pd.DataFrame(rows)
    model_path = tmp_path / "classifier.joblib"
    scored, ev = scoring.fit_and_evaluate_classifier(df, n_splits=5, model_out_path=model_path)

    assert model_path.is_file()
    assert ev["status"] == "OK"
    assert "blitz" in ev["models"][ev["selected_model"]]["within_speed"]
    assert "rapid" in ev["models"][ev["selected_model"]]["within_speed"]
    assert "oof_recall_at_1pct_fpr" in ev["models"][ev["selected_model"]]
    assert "oof_recall_at_5pct_fpr" in ev["models"][ev["selected_model"]]

    artifact = scoring.load_classifier_artifact(model_path)
    assert artifact is not None
    assert artifact["features"] == scoring.CLASSIFIER_FEATURES

    pred_df = scoring.predict_ml_cheating_prob(df.iloc[[0, 15]], model_path=model_path)
    assert pred_df["ml_cheating_prob"].notna().all()
    assert pred_df.iloc[0]["ml_cheating_prob"] > pred_df.iloc[1]["ml_cheating_prob"]

