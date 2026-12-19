/* Precomputed showcase games, sample Opponent Ban Audit, and live n=80 classifier benchmarks.
   Illustrative game timelines give first-time visitors immediate value with zero Stockfish. */

window.SHOWCASE_DATA = {
  sampleAuditMeta: {
    platform: "lichess",
    username: "sample_club_player",
    period: "12m",
    usualWdl: { win: 142, draw: 18, loss: 120 },
    usualScorePct: 53.9,
    totalGamesScanned: 280,
    behavioralSignals: {
      longestWinStreak: 7,
      maxRatingSpike30d: 48,
      peakRating: 1842,
      accountAgeDays: 912,
      flags: []
    }
  },

  sampleAuditRows: [
    {
      game_id: "showcase_endgame_switch",
      platform: "lichess",
      speed: "rapid",
      date: "2026-11-18",
      opponent: "closed_tactician_demo",
      closure_reason: "tosViolation",
      closure_category: "fair_play",
      result: "loss",
      player_rating: 1831,
      opponent_rating: 1848,
      rating_delta: -7,
      game_url: "",
      showcase_id: "selective_endgame_switch"
    },
    {
      game_id: "demo_fp_2",
      platform: "lichess",
      speed: "blitz",
      date: "2026-10-29",
      opponent: "blitz_toggle_demo",
      closure_reason: "tosViolation",
      closure_category: "fair_play",
      result: "loss",
      player_rating: 1814,
      opponent_rating: 1796,
      rating_delta: -9,
      game_url: "",
      showcase_id: "selective_endgame_switch"
    },
    {
      game_id: "demo_fp_3",
      platform: "lichess",
      speed: "rapid",
      date: "2026-10-04",
      opponent: "quiet_prep_demo",
      closure_reason: "tosViolation",
      closure_category: "fair_play",
      result: "draw",
      player_rating: 1806,
      opponent_rating: 1811,
      rating_delta: 0,
      game_url: "",
      showcase_id: "sharp_tactical_clean"
    },
    {
      game_id: "demo_abuse_1",
      platform: "lichess",
      speed: "blitz",
      date: "2026-09-12",
      opponent: "sandbag_demo",
      closure_reason: "disabled (non-ToS)",
      closure_category: "abuse_or_tos",
      result: "win",
      player_rating: 1792,
      opponent_rating: 1740,
      rating_delta: 6,
      game_url: "",
      showcase_id: "time_scramble_human"
    },
    {
      game_id: "demo_fp_4",
      platform: "lichess",
      speed: "rapid",
      date: "2026-08-21",
      opponent: "endgame_oracle_demo",
      closure_reason: "tosViolation",
      closure_category: "fair_play",
      result: "loss",
      player_rating: 1801,
      opponent_rating: 1825,
      rating_delta: -8,
      game_url: "",
      showcase_id: "selective_endgame_switch"
    },
    {
      game_id: "demo_fp_5",
      platform: "lichess",
      speed: "blitz",
      date: "2026-07-03",
      opponent: "late_switch_demo",
      closure_reason: "tosViolation",
      closure_category: "fair_play",
      result: "loss",
      player_rating: 1790,
      opponent_rating: 1803,
      rating_delta: -11,
      game_url: "",
      showcase_id: "selective_endgame_switch"
    },
    {
      game_id: "demo_abuse_2",
      platform: "lichess",
      speed: "rapid",
      date: "2026-05-15",
      opponent: "closed_abuse_demo",
      closure_reason: "disabled (non-ToS)",
      closure_category: "abuse_or_tos",
      result: "loss",
      player_rating: 1775,
      opponent_rating: 1788,
      rating_delta: -6,
      game_url: "",
      showcase_id: "time_scramble_human"
    }
  ],

  games: [
    {
      id: "sharp_tactical_clean",
      title: "Sharp Tactical Win (Clean Play)",
      subtitle: "High engine match, mostly obvious human moves",
      description: "Illustrates why coloring every top move red misleads reviewers. White plays 79% close matches, yet nearly every strong move occurs in forcing lines with large MultiPV gaps and natural think-time spikes.",
      mode: "precomputed_demo",
      game_id: "showcase_sharp_clean",
      game_url: "",
      report_url: "https://lichess.org/report",
      white: "ClubMaster_Demo",
      black: "AggressiveSicilian_Demo",
      white_elo: 1980,
      black_elo: 1955,
      time_control: "600+5",
      speed: "rapid",
      perspective: "white",
      has_clocks: true,
      total_moves: 20,
      avg_move_time: 12.4,
      time_cv: 1.08,
      suspicion_score_pct: 18.4,
      suspicion_tier: "Low",
      warnings: [
        "Illustrative precomputed showcase example (not a live player game)."
      ],
      eval_state_splits: {
        cutoff_cp: 150,
        opening_ply_cutoff: 16,
        excluded_opening_moves: 8,
        excluded_mate_moves: 1,
        states: {
          losing: { count: 0, top1_pct: null, avg_wp_loss: null, blunder_rate: null },
          equal: { count: 9, top1_pct: 55.6, avg_wp_loss: 4.1, blunder_rate: 0.0 },
          winning: { count: 10, top1_pct: 70.0, avg_wp_loss: 2.3, blunder_rate: 0.0 }
        }
      },
      moves: [
        { ply: 17, move_number: 9, san: "Nd5", clock_seconds: 560, move_time: 4.2, engine_closeness: 98, rarity: "Common", wp_loss: 1.0, best_cp: 35, multipv_gap_cp: 112, is_top1: true, is_forced: false },
        { ply: 19, move_number: 10, san: "Nxe7+", clock_seconds: 552, move_time: 1.8, engine_closeness: 100, rarity: "Not scored", wp_loss: 0.0, best_cp: 60, multipv_gap_cp: 240, is_top1: true, is_forced: true },
        { ply: 21, move_number: 11, san: "Bd3", clock_seconds: 538, move_time: 14.0, engine_closeness: 94, rarity: "Common", wp_loss: 3.0, best_cp: 52, multipv_gap_cp: 42, is_top1: false, is_forced: false },
        { ply: 23, move_number: 12, san: "O-O", clock_seconds: 531, move_time: 2.5, engine_closeness: 96, rarity: "Common", wp_loss: 2.0, best_cp: 48, multipv_gap_cp: 55, is_top1: false, is_forced: false },
        { ply: 25, move_number: 13, san: "Re1", clock_seconds: 495, move_time: 36.0, engine_closeness: 92, rarity: "Plausible", wp_loss: 4.0, best_cp: 55, multipv_gap_cp: 28, is_top1: false, is_forced: false },
        { ply: 27, move_number: 14, san: "c3", clock_seconds: 472, move_time: 23.0, engine_closeness: 85, rarity: "Common", wp_loss: 7.5, best_cp: 68, multipv_gap_cp: 40, is_top1: false, is_forced: false },
        { ply: 29, move_number: 15, san: "Bxh7+", clock_seconds: 428, move_time: 44.0, engine_closeness: 100, rarity: "Plausible", wp_loss: 0.0, best_cp: 110, multipv_gap_cp: 74, is_top1: true, is_forced: false },
        { ply: 31, move_number: 16, san: "Ng5+", clock_seconds: 422, move_time: 6.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 185, multipv_gap_cp: 160, is_top1: true, is_forced: false },
        { ply: 33, move_number: 17, san: "Qh5", clock_seconds: 416, move_time: 6.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 225, multipv_gap_cp: 142, is_top1: true, is_forced: false },
        { ply: 35, move_number: 18, san: "Re3", clock_seconds: 388, move_time: 28.0, engine_closeness: 96, rarity: "Plausible", wp_loss: 2.0, best_cp: 210, multipv_gap_cp: 36, is_top1: false, is_forced: false },
        { ply: 37, move_number: 19, san: "Rh3", clock_seconds: 381, move_time: 7.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 260, multipv_gap_cp: 138, is_top1: true, is_forced: false },
        { ply: 39, move_number: 20, san: "Nxf7", clock_seconds: 364, move_time: 17.0, engine_closeness: 90, rarity: "Common", wp_loss: 5.0, best_cp: 280, multipv_gap_cp: 48, is_top1: false, is_forced: false },
        { ply: 41, move_number: 21, san: "Bg6", clock_seconds: 359, move_time: 5.0, engine_closeness: 100, rarity: "Not scored", wp_loss: 0.0, best_cp: 390, multipv_gap_cp: 260, is_top1: true, is_forced: true },
        { ply: 43, move_number: 22, san: "Qxh7+", clock_seconds: 352, move_time: 1.9, engine_closeness: 100, rarity: "Not scored", wp_loss: 0.0, best_cp: 450, multipv_gap_cp: 290, is_top1: true, is_forced: true },
        { ply: 45, move_number: 23, san: "f4", clock_seconds: 334, move_time: 18.0, engine_closeness: 95, rarity: "Common", wp_loss: 2.5, best_cp: 295, multipv_gap_cp: 64, is_top1: false, is_forced: false },
        { ply: 47, move_number: 24, san: "Qg8+", clock_seconds: 329, move_time: 5.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 315, multipv_gap_cp: 152, is_top1: true, is_forced: false },
        { ply: 49, move_number: 25, san: "Rf3", clock_seconds: 312, move_time: 17.0, engine_closeness: 88, rarity: "Common", wp_loss: 6.0, best_cp: 290, multipv_gap_cp: 52, is_top1: false, is_forced: false },
        { ply: 51, move_number: 26, san: "Rxg3", clock_seconds: 306, move_time: 6.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 340, multipv_gap_cp: 120, is_top1: true, is_forced: false },
        { ply: 53, move_number: 27, san: "Qh7+", clock_seconds: 299, move_time: 7.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 330, multipv_gap_cp: 118, is_top1: true, is_forced: false },
        { ply: 55, move_number: 28, san: "Qxg7#", clock_seconds: 297, move_time: 1.5, engine_closeness: 100, rarity: "Not scored", wp_loss: 0.0, best_cp: 10000, multipv_gap_cp: 999, is_top1: true, is_forced: true }
      ]
    },
    {
      id: "selective_endgame_switch",
      title: "Selective Endgame Switch",
      subtitle: "Flat 4s rhythm + 9 razor-thin top moves",
      description: "Normal club-level opening turns abruptly robotic after move 12: flat 4-second move cadence across quiet and critical positions, zero blunders, and repeated Uncommon #1 choices in balanced endgames.",
      mode: "precomputed_demo",
      game_id: "showcase_endgame_switch",
      game_url: "",
      report_url: "https://lichess.org/report",
      white: "closed_tactician_demo",
      black: "sample_club_player",
      white_elo: 1848,
      black_elo: 1831,
      time_control: "600+0",
      speed: "rapid",
      perspective: "white",
      has_clocks: true,
      total_moves: 20,
      avg_move_time: 4.8,
      time_cv: 0.24,
      suspicion_score_pct: 82.6,
      suspicion_tier: "High",
      warnings: [
        "Illustrative precomputed showcase example (not a live player game)."
      ],
      eval_state_splits: {
        cutoff_cp: 150,
        opening_ply_cutoff: 16,
        excluded_opening_moves: 8,
        excluded_mate_moves: 0,
        states: {
          losing: { count: 2, top1_pct: 50.0, avg_wp_loss: 2.1, blunder_rate: 0.0 },
          equal: { count: 14, top1_pct: 85.7, avg_wp_loss: 0.4, blunder_rate: 0.0 },
          winning: { count: 4, top1_pct: 100.0, avg_wp_loss: 0.0, blunder_rate: 0.0 }
        }
      },
      moves: [
        { ply: 17, move_number: 9, san: "cxd5", clock_seconds: 562, move_time: 3.1, engine_closeness: 90, rarity: "Common", wp_loss: 5.0, best_cp: -18, multipv_gap_cp: 44, is_top1: false, is_forced: false },
        { ply: 19, move_number: 10, san: "Nf3", clock_seconds: 551, move_time: 11.0, engine_closeness: 82, rarity: "Common", wp_loss: 9.0, best_cp: -42, multipv_gap_cp: 52, is_top1: false, is_forced: false },
        { ply: 21, move_number: 11, san: "a3", clock_seconds: 540, move_time: 11.0, engine_closeness: 88, rarity: "Common", wp_loss: 6.0, best_cp: -165, multipv_gap_cp: 31, is_top1: false, is_forced: false },
        { ply: 23, move_number: 12, san: "Rac1", clock_seconds: 534, move_time: 6.0, engine_closeness: 96, rarity: "Plausible", wp_loss: 2.0, best_cp: -158, multipv_gap_cp: 24, is_top1: false, is_forced: false },
        { ply: 25, move_number: 13, san: "Qb1", clock_seconds: 529, move_time: 5.0, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: -120, multipv_gap_cp: 12, is_top1: true, is_forced: false },
        { ply: 27, move_number: 14, san: "h3", clock_seconds: 524, move_time: 5.0, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: -60, multipv_gap_cp: 16, is_top1: true, is_forced: false },
        { ply: 29, move_number: 15, san: "Rfd1", clock_seconds: 519, move_time: 4.9, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: -15, multipv_gap_cp: 11, is_top1: true, is_forced: false },
        { ply: 31, move_number: 16, san: "Be1", clock_seconds: 515, move_time: 4.1, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 12, multipv_gap_cp: 9, is_top1: true, is_forced: false },
        { ply: 33, move_number: 17, san: "Na4", clock_seconds: 510, move_time: 4.6, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 34, multipv_gap_cp: 18, is_top1: true, is_forced: false },
        { ply: 35, move_number: 18, san: "Nc5", clock_seconds: 506, move_time: 4.3, engine_closeness: 99, rarity: "Plausible", wp_loss: 0.5, best_cp: 42, multipv_gap_cp: 38, is_top1: false, is_forced: false },
        { ply: 37, move_number: 19, san: "Rb1", clock_seconds: 501, move_time: 4.8, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 58, multipv_gap_cp: 14, is_top1: true, is_forced: false },
        { ply: 39, move_number: 20, san: "Kf1", clock_seconds: 497, move_time: 4.4, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 74, multipv_gap_cp: 8, is_top1: true, is_forced: false },
        { ply: 41, move_number: 21, san: "b4", clock_seconds: 492, move_time: 4.5, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 92, multipv_gap_cp: 19, is_top1: true, is_forced: false },
        { ply: 43, move_number: 22, san: "Bd2", clock_seconds: 488, move_time: 4.2, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 118, multipv_gap_cp: 15, is_top1: true, is_forced: false },
        { ply: 45, move_number: 23, san: "Ke2", clock_seconds: 484, move_time: 4.0, engine_closeness: 100, rarity: "Plausible", wp_loss: 0.0, best_cp: 136, multipv_gap_cp: 44, is_top1: true, is_forced: false },
        { ply: 47, move_number: 24, san: "Kd3", clock_seconds: 479, move_time: 4.7, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 145, multipv_gap_cp: 13, is_top1: true, is_forced: false },
        { ply: 49, move_number: 25, san: "c4", clock_seconds: 475, move_time: 4.3, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: 178, multipv_gap_cp: 20, is_top1: true, is_forced: false },
        { ply: 51, move_number: 26, san: "Rbc1", clock_seconds: 470, move_time: 4.6, engine_closeness: 100, rarity: "Plausible", wp_loss: 0.0, best_cp: 210, multipv_gap_cp: 48, is_top1: true, is_forced: false },
        { ply: 53, move_number: 27, san: "Kc4", clock_seconds: 466, move_time: 4.2, engine_closeness: 100, rarity: "Plausible", wp_loss: 0.0, best_cp: 255, multipv_gap_cp: 62, is_top1: true, is_forced: false },
        { ply: 55, move_number: 28, san: "a4", clock_seconds: 462, move_time: 4.1, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 310, multipv_gap_cp: 112, is_top1: true, is_forced: false }
      ]
    },
    {
      id: "time_scramble_human",
      title: "Time-Scramble Blunder Swing",
      subtitle: "High variance, natural mistakes under 30s",
      description: "Classic human blitz rollercoaster with sharp inaccuracies, one lucky tactical find, and realistic clock acceleration below 30 seconds. Demonstrates clean baseline variance.",
      mode: "precomputed_demo",
      game_id: "showcase_scramble_human",
      game_url: "",
      report_url: "https://lichess.org/report",
      white: "BlitzRunner_Demo",
      black: "FlaggedRook_Demo",
      white_elo: 1620,
      black_elo: 1645,
      time_control: "180+0",
      speed: "blitz",
      perspective: "white",
      has_clocks: true,
      total_moves: 18,
      avg_move_time: 5.9,
      time_cv: 1.32,
      suspicion_score_pct: 11.2,
      suspicion_tier: "Low",
      warnings: [
        "Illustrative precomputed showcase example (not a live player game)."
      ],
      eval_state_splits: {
        cutoff_cp: 150,
        opening_ply_cutoff: 16,
        excluded_opening_moves: 8,
        excluded_mate_moves: 0,
        states: {
          losing: { count: 4, top1_pct: 25.0, avg_wp_loss: 11.8, blunder_rate: 25.0 },
          equal: { count: 10, top1_pct: 30.0, avg_wp_loss: 9.4, blunder_rate: 20.0 },
          winning: { count: 4, top1_pct: 50.0, avg_wp_loss: 8.2, blunder_rate: 25.0 }
        }
      },
      moves: [
        { ply: 17, move_number: 9, san: "Bg5", clock_seconds: 122, move_time: 4.5, engine_closeness: 92, rarity: "Common", wp_loss: 4.0, best_cp: 20, multipv_gap_cp: 50, is_top1: false, is_forced: false },
        { ply: 19, move_number: 10, san: "e5", clock_seconds: 108, move_time: 14.0, engine_closeness: 74, rarity: "Common", wp_loss: 13.0, best_cp: -60, multipv_gap_cp: 34, is_top1: false, is_forced: false },
        { ply: 21, move_number: 11, san: "Re1", clock_seconds: 94, move_time: 14.0, engine_closeness: 88, rarity: "Common", wp_loss: 6.0, best_cp: -90, multipv_gap_cp: 42, is_top1: false, is_forced: false },
        { ply: 23, move_number: 12, san: "Nxd4", clock_seconds: 91, move_time: 3.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: -45, multipv_gap_cp: 128, is_top1: true, is_forced: false },
        { ply: 25, move_number: 13, san: "Qd2", clock_seconds: 80, move_time: 11.0, engine_closeness: 62, rarity: "Common", wp_loss: 19.0, best_cp: -195, multipv_gap_cp: 60, is_top1: false, is_forced: false },
        { ply: 27, move_number: 14, san: "Rad1", clock_seconds: 75, move_time: 5.0, engine_closeness: 91, rarity: "Common", wp_loss: 4.5, best_cp: -170, multipv_gap_cp: 38, is_top1: false, is_forced: false },
        { ply: 29, move_number: 15, san: "Qxf4", clock_seconds: 58, move_time: 17.0, engine_closeness: 100, rarity: "Uncommon", wp_loss: 0.0, best_cp: -165, multipv_gap_cp: 18, is_top1: true, is_forced: false },
        { ply: 31, move_number: 16, san: "Bxf6", clock_seconds: 51, move_time: 7.0, engine_closeness: 95, rarity: "Common", wp_loss: 2.5, best_cp: 40, multipv_gap_cp: 52, is_top1: false, is_forced: false },
        { ply: 33, move_number: 17, san: "Qg3", clock_seconds: 40, move_time: 11.0, engine_closeness: 56, rarity: "Common", wp_loss: 22.0, best_cp: -110, multipv_gap_cp: 70, is_top1: false, is_forced: false },
        { ply: 35, move_number: 18, san: "h4", clock_seconds: 34, move_time: 6.0, engine_closeness: 79, rarity: "Common", wp_loss: 10.5, best_cp: -180, multipv_gap_cp: 48, is_top1: false, is_forced: false },
        { ply: 37, move_number: 19, san: "Rfe1", clock_seconds: 26, move_time: 8.0, engine_closeness: 85, rarity: "Common", wp_loss: 7.5, best_cp: 20, multipv_gap_cp: 32, is_top1: false, is_forced: false },
        { ply: 39, move_number: 20, san: "e6", clock_seconds: 24, move_time: 2.0, engine_closeness: 100, rarity: "Common", wp_loss: 0.0, best_cp: 160, multipv_gap_cp: 115, is_top1: true, is_forced: false },
        { ply: 41, move_number: 21, san: "Rxe6", clock_seconds: 21, move_time: 3.0, engine_closeness: 100, rarity: "Plausible", wp_loss: 0.0, best_cp: 215, multipv_gap_cp: 58, is_top1: true, is_forced: false },
        { ply: 43, move_number: 22, san: "Rxd6", clock_seconds: 18, move_time: 3.0, engine_closeness: 66, rarity: "Common", wp_loss: 17.0, best_cp: 180, multipv_gap_cp: 88, is_top1: false, is_forced: false },
        { ply: 45, move_number: 23, san: "Kh2", clock_seconds: 14, move_time: 4.0, engine_closeness: 84, rarity: "Common", wp_loss: 8.0, best_cp: 95, multipv_gap_cp: 36, is_top1: false, is_forced: false },
        { ply: 47, move_number: 24, san: "Qd3", clock_seconds: 11, move_time: 3.0, engine_closeness: 58, rarity: "Common", wp_loss: 21.0, best_cp: 160, multipv_gap_cp: 95, is_top1: false, is_forced: false },
        { ply: 49, move_number: 25, san: "Kg1", clock_seconds: 8, move_time: 3.0, engine_closeness: 90, rarity: "Not scored", wp_loss: 5.0, best_cp: 420, multipv_gap_cp: 210, is_top1: false, is_forced: true },
        { ply: 51, move_number: 26, san: "Qe4", clock_seconds: 6, move_time: 2.0, engine_closeness: 93, rarity: "Common", wp_loss: 3.5, best_cp: 90, multipv_gap_cp: 46, is_top1: false, is_forced: false }
      ]
    }
  ],

  /* Live snapshot synced from data/processed/classifier_eval.json (n=80 balanced 50/50 cohort) */
  liveEval: {
    n_labeled_profiles: 80,
    n_cheater_profiles: 40,
    n_control_profiles: 40,
    selected_model: "logistic_regression",
    baseline_games: 3460,
    models: [
      { label: "Heuristic Risk Score", roc: 0.6922, pr: 0.7804, r1: 0.325, r5: 0.450, brier: 0.2732, blitz_roc: 0.7625, rapid_roc: 0.5987 },
      { label: "Logistic Regression (selected)", roc: 0.6969, pr: 0.7723, r1: 0.250, r5: 0.475, brier: 0.2157, blitz_roc: 0.7425, rapid_roc: 0.6725 },
      { label: "HistGradientBoosting", roc: 0.6681, pr: 0.7210, r1: 0.250, r5: 0.300, brier: 0.2270, blitz_roc: 0.6200, rapid_roc: 0.7050 }
    ],
    lrWeights: [
      { name: "critical_top1_excess", weight: 1.2917 },
      { name: "z_fast_recapture", weight: -0.6736 },
      { name: "z_accuracy_wp", weight: 0.4616 },
      { name: "z_time_cv", weight: 0.4339 },
      { name: "z_peak_wp", weight: -0.2698 },
      { name: "z_complexity_corr", weight: -0.0615 }
    ]
  }
};
