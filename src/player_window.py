import os
import sys
import threading
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ensure src/ is importable regardless of working directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import chess.engine
import check_player as cp

DASHBOARD_HTML = os.path.join(BASE_DIR, "reports", "fraud_dashboard.html")
RANKING_CSV = os.path.join(BASE_DIR, "data", "processed", "player_risk_ranking.csv")

# defined palette
BG_COLOR = "#111827"
CARD_COLOR = "#1F2937"
SEC_SURFACE = "#273449"
BORDER_COLOR = "#374151"
TEXT_PRIMARY = "#F9FAFB"
TEXT_SECONDARY = "#9CA3AF"
ACCENT_INTERACTION = "#74ACDF"
TIER_COLORS = {
    "HIGH_RISK": "#E2211C",
    "MODERATE_SUSPICION": "#F6B40E",
    "NORMAL": "#6AA746",
}


def get_platform_fonts(platform: str | None = None) -> tuple[str, str]:
    """Return (ui_font, mono_font) appropriate for the current operating system."""
    plat = platform or sys.platform
    if plat.startswith("win"):
        return "Segoe UI", "Consolas"
    if plat == "darwin":
        return "Helvetica Neue", "Menlo"
    return "DejaVu Sans", "DejaVu Sans Mono"


def get_dashboard_button_label(csv_path: str = RANKING_CSV) -> str:
    """Return the dashboard button label with the live profile count from player_risk_ranking.csv."""
    if os.path.exists(csv_path):
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                row_count = sum(1 for line in f if line.strip()) - 1
            if row_count > 0:
                noun = "Profile" if row_count == 1 else "Profiles"
                return f"Open HTML Dashboard ({row_count} {noun})"
        except OSError:
            pass
    return "Open HTML Dashboard"


def open_file_in_browser(file_path: str) -> bool:
    """Open a local HTML file in the default browser across Windows, macOS, and Linux."""
    if not os.path.exists(file_path):
        return False
    webbrowser.open(Path(file_path).resolve().as_uri())
    return True


UI_FONT, MONO_FONT = get_platform_fonts()


class PlayerCheckerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Chess Fair-Play - Player Lookup")
        self.root.geometry("650x530")
        self.root.configure(bg=BG_COLOR)

        # store latest analyzed player data for chart inspection
        self.last_username: str | None = None
        self.last_moves_df: pd.DataFrame | None = None
        self.last_result_df: pd.DataFrame | None = None

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.TFrame", background=BG_COLOR)
        style.configure("Title.TLabel", background=BG_COLOR, foreground=TEXT_PRIMARY, font=(UI_FONT, 14, "bold"))
        style.configure("Sub.TLabel", background=BG_COLOR, foreground=TEXT_SECONDARY, font=(UI_FONT, 9))
        style.configure("TNotebook", background=BG_COLOR, borderwidth=0)
        style.configure("TNotebook.Tab", background=SEC_SURFACE, foreground=TEXT_SECONDARY, padding=[10, 4])
        style.map("TNotebook.Tab", background=[("selected", CARD_COLOR)], foreground=[("selected", TEXT_PRIMARY)])

        main_frame = ttk.Frame(root, style="Dark.TFrame", padding=18)
        main_frame.pack(fill="both", expand=True)

        ttk.Label(main_frame, text="Player Lookup - Fair-Play & Self-Baseline Check", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            main_frame,
            text="Fetch Lichess games, run Stockfish evaluation, and compare against peer & personal historical baselines.",
            style="Sub.TLabel"
        ).pack(anchor="w", pady=(2, 14))

        # input row: username and game count
        form_frame = ttk.Frame(main_frame, style="Dark.TFrame")
        form_frame.pack(fill="x", pady=(0, 10))

        tk.Label(form_frame, text="Lichess Username:", bg=BG_COLOR, fg=TEXT_PRIMARY, font=(UI_FONT, 10)).grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.user_entry = tk.Entry(
            form_frame,
            width=22,
            bg=CARD_COLOR,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_INTERACTION,
            highlightbackground=BORDER_COLOR,
            highlightcolor=ACCENT_INTERACTION,
            highlightthickness=1,
            relief="flat",
            font=(UI_FONT, 10)
        )
        self.user_entry.grid(row=0, column=1, padx=(0, 14), ipady=4)

        tk.Label(form_frame, text="Games:", bg=BG_COLOR, fg=TEXT_PRIMARY, font=(UI_FONT, 10)).grid(
            row=0, column=2, sticky="w", padx=(0, 6)
        )
        self.games_spin = tk.Spinbox(
            form_frame,
            from_=5,
            to=100,
            width=5,
            bg=CARD_COLOR,
            fg=TEXT_PRIMARY,
            buttonbackground=SEC_SURFACE,
            highlightbackground=BORDER_COLOR,
            highlightcolor=ACCENT_INTERACTION,
            highlightthickness=1,
            relief="flat",
            font=(UI_FONT, 10)
        )
        self.games_spin.grid(row=0, column=3, padx=(0, 14), ipady=3)
        self.games_spin.delete(0, "end")
        self.games_spin.insert(0, "30")

        self.run_btn = tk.Button(
            form_frame,
            text="Analyze",
            command=self.start_analysis,
            bg=ACCENT_INTERACTION,
            fg=BG_COLOR,
            activebackground="#5A96CE",
            activeforeground=BG_COLOR,
            relief="flat",
            font=(UI_FONT, 10, "bold"),
            padx=14,
            pady=5,
            cursor="hand2"
        )
        self.run_btn.grid(row=0, column=4)

        self.status_var = tk.StringVar(value="Ready to analyze (30+ games recommended for Self-Baseline).")
        tk.Label(main_frame, textvariable=self.status_var, bg=BG_COLOR, fg=ACCENT_INTERACTION, font=(UI_FONT, 9)).pack(
            anchor="w", pady=(0, 10)
        )

        # result card framed with secondary surface and border
        card_border = tk.Frame(main_frame, bg=BORDER_COLOR, padx=1, pady=1)
        card_border.pack(fill="both", expand=True, pady=(0, 12))

        self.result_box = tk.Text(
            card_border,
            height=15,
            bg=CARD_COLOR,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_INTERACTION,
            relief="flat",
            font=(MONO_FONT, 9),
            padx=12,
            pady=10,
            state="disabled"
        )
        self.result_box.pack(fill="both", expand=True)

        # configure color tags for risk tiers and status highlights
        self.result_box.tag_configure("HIGH_RISK", foreground=TIER_COLORS["HIGH_RISK"])
        self.result_box.tag_configure("MODERATE_SUSPICION", foreground=TIER_COLORS["MODERATE_SUSPICION"])
        self.result_box.tag_configure("NORMAL", foreground=TIER_COLORS["NORMAL"])
        self.result_box.tag_configure("muted", foreground=TEXT_SECONDARY)
        self.result_box.tag_configure("accent", foreground=ACCENT_INTERACTION)

        # bottom action buttons
        bottom_frame = ttk.Frame(main_frame, style="Dark.TFrame")
        bottom_frame.pack(fill="x")

        tk.Button(
            bottom_frame,
            text=get_dashboard_button_label(),
            command=self.open_dashboard_html,
            bg=SEC_SURFACE,
            fg=TEXT_PRIMARY,
            activebackground=BORDER_COLOR,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            font=(UI_FONT, 9),
            padx=12,
            pady=5,
            cursor="hand2"
        ).pack(side="left")

        self.chart_btn = tk.Button(
            bottom_frame,
            text="View Player Charts",
            command=self.open_player_charts,
            bg=SEC_SURFACE,
            fg=ACCENT_INTERACTION,
            activebackground=BORDER_COLOR,
            activeforeground=TEXT_PRIMARY,
            disabledforeground=TEXT_SECONDARY,
            relief="flat",
            font=(UI_FONT, 9, "bold"),
            padx=12,
            pady=5,
            cursor="hand2",
            state="disabled"
        )
        self.chart_btn.pack(side="right")

    def set_result_blocks(self, blocks: list[dict]):
        self.result_box.config(state="normal")
        self.result_box.delete("1.0", "end")
        for idx, block in enumerate(blocks):
            if idx > 0:
                self.result_box.insert("end", "\n" + ("-" * 62) + "\n", "muted")
            self.result_box.insert("end", block["header"] + "\n", "accent")
            self.result_box.insert("end", "Combined Fraud Risk Score: ")
            self.result_box.insert("end", f"{block['score']}/100  -->  {block['tier']}\n", block["tier"])
            self.result_box.insert("end", block["metrics"] + "\n")
            if block.get("temporal_header"):
                self.result_box.insert("end", block["temporal_header"] + "\n", block.get("temporal_tag", "accent"))
            if block.get("temporal_metrics"):
                self.result_box.insert("end", block["temporal_metrics"] + "\n", block.get("temporal_body_tag", ""))
        self.result_box.config(state="disabled")

    def open_dashboard_html(self):
        if not open_file_in_browser(DASHBOARD_HTML):
            messagebox.showwarning("File Not Found", f"Could not find {DASHBOARD_HTML}")

    def _style_axis(self, ax):
        ax.set_facecolor(CARD_COLOR)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        ax.grid(True, color=BORDER_COLOR, linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(BORDER_COLOR)

    def _build_quadrant_figure(self) -> Figure:
        fig = Figure(figsize=(7.6, 4.6), dpi=100, facecolor=BG_COLOR)
        ax = fig.add_subplot(111)
        self._style_axis(ax)

        cp_cut = 30.0
        cv_cut = 0.75

        ref_df = None
        if os.path.exists(RANKING_CSV):
            try:
                ref_df = pd.read_csv(RANKING_CSV)
            except Exception:
                ref_df = None

        player_row = self.last_result_df.iloc[0] if self.last_result_df is not None and not self.last_result_df.empty else None
        p_cp = float(player_row["avg_cp_loss"]) if player_row is not None else 0.0
        p_cv = float(player_row["time_cv"]) if player_row is not None and pd.notna(player_row["time_cv"]) else 1.0
        p_score = float(player_row["fraud_risk_score"]) if player_row is not None else 0.0
        p_tier = str(player_row["risk_tier"]) if player_row is not None else "NORMAL"
        p_color = TIER_COLORS.get(p_tier, ACCENT_INTERACTION)

        max_cp = max(140.0, p_cp * 1.25)
        max_cv = max(2.2, p_cv * 1.25)
        if ref_df is not None and not ref_df.empty:
            max_cp = max(max_cp, float(ref_df["avg_cp_loss"].max()) * 1.08)
            max_cv = max(max_cv, float(ref_df["time_cv"].dropna().max()) * 1.08)

        ax.axvspan(0, cp_cut, ymin=0, ymax=cv_cut / max_cv, color=TIER_COLORS["HIGH_RISK"], alpha=0.14)
        ax.axvspan(0, cp_cut, ymin=cv_cut / max_cv, ymax=1.0, color=TIER_COLORS["MODERATE_SUSPICION"], alpha=0.10)
        ax.axvspan(cp_cut, max_cp, ymin=0, ymax=cv_cut / max_cv, color=ACCENT_INTERACTION, alpha=0.08)
        ax.axvspan(cp_cut, max_cp, ymin=cv_cut / max_cv, ymax=1.0, color=TIER_COLORS["NORMAL"], alpha=0.08)

        ax.axvline(cp_cut, color=TEXT_SECONDARY, linestyle="--", linewidth=1.0, alpha=0.8)
        ax.axhline(cv_cut, color=TEXT_SECONDARY, linestyle="--", linewidth=1.0, alpha=0.8)

        ax.text(2, max_cv * 0.04, "ENGINE SIGNATURE ZONE", color=TIER_COLORS["HIGH_RISK"], fontsize=7.5, fontweight="bold")
        ax.text(2, max_cv * 0.93, "SELECTIVE ENGINE / DEEP CALC", color=TIER_COLORS["MODERATE_SUSPICION"], fontsize=7.5, fontweight="bold")
        ax.text(max_cp * 0.98, max_cv * 0.04, "MECHANICAL / IMPULSIVE", color=ACCENT_INTERACTION, fontsize=7.5, fontweight="bold", ha="right")
        ax.text(max_cp * 0.98, max_cv * 0.93, "ORGANIC HUMAN ZONE", color=TIER_COLORS["NORMAL"], fontsize=7.5, fontweight="bold", ha="right")

        if ref_df is not None and not ref_df.empty and "cohort" in ref_df.columns:
            for cohort, label, col in [
                ("control_0", "Legit", TIER_COLORS["NORMAL"]),
                ("suspect_0", "Suspect", TIER_COLORS["MODERATE_SUSPICION"]),
                ("cheater_1", "Cheater", TIER_COLORS["HIGH_RISK"]),
            ]:
                sub = ref_df[ref_df["cohort"] == cohort]
                if not sub.empty:
                    ax.scatter(
                        sub["avg_cp_loss"],
                        sub["time_cv"],
                        s=32,
                        color=col,
                        alpha=0.45,
                        edgecolors=BG_COLOR,
                        linewidths=0.6,
                        label=label
                    )

        ax.scatter(
            [p_cp],
            [p_cv],
            s=140,
            color=p_color,
            edgecolors=TEXT_PRIMARY,
            linewidths=1.6,
            zorder=6,
            label=f"{self.last_username} ({p_score:.1f})"
        )
        ax.annotate(
            f"{self.last_username}\nCP: {p_cp:.1f} | CV: {p_cv:.2f}",
            xy=(p_cp, p_cv),
            xytext=(8, 8),
            textcoords="offset points",
            color=TEXT_PRIMARY,
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=SEC_SURFACE, edgecolor=p_color, lw=1.0),
            zorder=7
        )

        ax.set_title(
            f"Signature Quadrant - {self.last_username} ({p_tier})",
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=8
        )
        ax.set_xlabel("Average Centipawn Loss (Lower = Engine-Like)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_ylabel("Move-Time CV (Lower = Robotic Pacing)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_xlim(0, max_cp)
        ax.set_ylim(0, max_cv)

        ax.legend(
            facecolor=SEC_SURFACE,
            edgecolor=BORDER_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=7.5,
            loc="upper right"
        )
        fig.tight_layout()
        return fig

    def _build_movetime_figure(self) -> Figure:
        line_color = ACCENT_INTERACTION
        tier_label = "NORMAL"
        score_val = 0.0
        if self.last_result_df is not None and not self.last_result_df.empty:
            top_row = self.last_result_df.iloc[0]
            tier_label = str(top_row.get("risk_tier", "NORMAL"))
            score_val = float(top_row.get("fraud_risk_score", 0.0))
            line_color = TIER_COLORS.get(tier_label, ACCENT_INTERACTION)

        fig = Figure(figsize=(7.6, 4.6), dpi=100, facecolor=BG_COLOR)
        ax = fig.add_subplot(111)
        self._style_axis(ax)

        times = self.last_moves_df["move_time"].dropna().clip(0, 35)
        bins = np.arange(0, 36, 1)
        counts, edges = np.histogram(times, bins=bins)
        pct = (counts / max(len(times), 1)) * 100.0
        centers = edges[:-1] + 0.5

        ax.plot(centers, pct, color=line_color, linewidth=2.0, label=f"{self.last_username} ({tier_label})")
        ax.fill_between(centers, pct, color=line_color, alpha=0.20)

        if len(times) > 0:
            med = float(np.median(times))
            ax.axvline(med, color=TEXT_PRIMARY, linestyle="--", linewidth=1.2, label=f"Median: {med:.1f}s")

        ax.set_title(
            f"Move-Time Distribution - {self.last_username} (Score: {score_val:.1f}/100)",
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=8
        )
        ax.set_xlabel("Seconds Spent per Move (0-35s)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_ylabel("Share of Moves (%)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_xlim(0, 35)
        ax.set_ylim(0, max(float(pct.max()) * 1.2, 5.0))

        ax.legend(
            facecolor=SEC_SURFACE,
            edgecolor=BORDER_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=7.5,
            loc="upper right"
        )
        fig.tight_layout()
        return fig

    def _build_accuracy_figure(self) -> Figure:
        fig = Figure(figsize=(7.6, 4.6), dpi=100, facecolor=BG_COLOR)
        ax = fig.add_subplot(111)
        self._style_axis(ax)

        if self.last_result_df is None or self.last_result_df.empty:
            return fig

        row = self.last_result_df.iloc[0]
        tier_label = str(row.get("risk_tier", "NORMAL"))
        p_color = TIER_COLORS.get(tier_label, ACCENT_INTERACTION)

        metrics = ["Top-1 Match (%)", "Critical Top-1 (%)", "Avg CP Loss"]
        player_vals = [
            float(row.get("top1_pct", 0.0) or 0.0),
            float(row.get("critical_top1_pct", 0.0) or 0.0),
            float(row.get("avg_cp_loss", 0.0) or 0.0),
        ]
        base_top1 = float(row.get("baseline_top1_pct", 0.0) or 0.0)
        base_cp = float(row.get("baseline_cp_loss", 0.0) or 0.0)
        baseline_vals = [base_top1, base_top1, base_cp]

        x = np.arange(len(metrics))
        width = 0.34

        bars_p = ax.bar(
            x - width / 2,
            player_vals,
            width,
            color=p_color,
            edgecolor=BG_COLOR,
            label=f"{self.last_username} ({tier_label})"
        )
        bars_b = ax.bar(
            x + width / 2,
            baseline_vals,
            width,
            color=ACCENT_INTERACTION,
            alpha=0.75,
            edgecolor=BG_COLOR,
            label=f"Bracket Avg ({str(row.get('speed', '')).upper()})"
        )

        pad_y = max(player_vals + baseline_vals + [10.0]) * 0.02
        for bar in bars_p:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + pad_y,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY,
                fontsize=8,
                fontweight="bold"
            )

        for bar in bars_b:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + pad_y,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                color=TEXT_SECONDARY,
                fontsize=8
            )

        ax.set_title(
            f"Accuracy vs. Bracket Baseline - {self.last_username}",
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=10
        )
        ax.set_ylabel("Value (% for Top-1 | CP for Loss)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, color=TEXT_PRIMARY, fontsize=8.5)
        ax.set_ylim(0, max(player_vals + baseline_vals + [10.0]) * 1.18)

        ax.text(
            0.01,
            0.02,
            "Note: For CP Loss, lower = higher precision; for Top-1 %, higher = closer to engine.",
            transform=ax.transAxes,
            color=TEXT_SECONDARY,
            fontsize=7.2
        )

        ax.legend(
            facecolor=SEC_SURFACE,
            edgecolor=BORDER_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=7.5,
            loc="upper right"
        )
        fig.tight_layout()
        return fig

    def _build_temporal_figure(self) -> Figure:
        fig = Figure(figsize=(7.6, 4.6), dpi=100, facecolor=BG_COLOR)
        if self.last_result_df is None or self.last_result_df.empty:
            return fig

        # prefer a speed pool that has SUFFICIENT_HISTORY
        suff = self.last_result_df[self.last_result_df["temporal_status"] == "SUFFICIENT_HISTORY"]
        row = suff.iloc[0] if not suff.empty else self.last_result_df.iloc[0]
        speed_lbl = str(row.get("speed", "")).upper()

        if str(row.get("temporal_status")) != "SUFFICIENT_HISTORY":
            ax = fig.add_subplot(111)
            self._style_axis(ax)
            ax.set_xticks([])
            ax.set_yticks([])
            min_req = cp.MIN_HISTORY_GAMES + cp.MIN_RECENT_GAMES
            msg = (
                f"INSUFFICIENT HISTORY FOR SELF-BASELINE ({speed_lbl})\n\n"
                f"Games found in {speed_lbl}: {int(row.get('games_analyzed', 0))} "
                f"(Minimum required: {min_req} = {cp.MIN_HISTORY_GAMES} historical + {cp.MIN_RECENT_GAMES} recent)\n"
                f"Increase 'Games' to 30-50 and click Analyze again to evaluate temporal shifts."
            )
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color=TEXT_SECONDARY, fontsize=9.5)
            fig.tight_layout()
            return fig

        n_hist = int(row["historical_games"])
        n_rec = int(row["recent_games"])
        t_score = float(row["temporal_anomaly_score"])
        flagged = bool(row["behavior_change_flag"])
        rec_color = TIER_COLORS["HIGH_RISK"] if flagged else (
            TIER_COLORS["MODERATE_SUSPICION"] if t_score >= 35.0 else ACCENT_INTERACTION
        )

        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        self._style_axis(ax1)
        self._style_axis(ax2)

        # Left subplot: Precision percentages (Historical vs Recent)
        acc_labels = ["Top-1 Match (%)", "Critical Top-1 (%)"]
        hist_acc = [
            float(row["historical_top1_pct"] or 0.0),
            float(row["historical_critical_top1_pct"] if pd.notna(row["historical_critical_top1_pct"]) else 0.0),
        ]
        rec_acc = [
            float(row["recent_top1_pct"] or 0.0),
            float(row["recent_critical_top1_pct"] if pd.notna(row["recent_critical_top1_pct"]) else 0.0),
        ]

        x1 = np.arange(len(acc_labels))
        w = 0.34
        b1_h = ax1.bar(x1 - w / 2, hist_acc, w, color=TEXT_SECONDARY, alpha=0.75, label=f"Historical ({n_hist}g)")
        b1_r = ax1.bar(x1 + w / 2, rec_acc, w, color=rec_color, label=f"Recent ({n_rec}g)")

        for bars, col in [(b1_h, TEXT_SECONDARY), (b1_r, TEXT_PRIMARY)]:
            for bar in bars:
                h = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", color=col, fontsize=8)

        ax1.set_xticks(x1)
        ax1.set_xticklabels(acc_labels, color=TEXT_PRIMARY, fontsize=8.5)
        ax1.set_ylabel("Engine Match (%)", color=TEXT_SECONDARY, fontsize=8.5)
        ax1.set_ylim(0, max(hist_acc + rec_acc + [60.0]) * 1.18)
        ax1.set_title("Precision Shift", color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")
        ax1.legend(facecolor=SEC_SURFACE, edgecolor=BORDER_COLOR, labelcolor=TEXT_PRIMARY, fontsize=7.5, loc="upper right")

        # Right subplot: CP Loss, Move Time (s), and Clock CV (x10 for visual scale)
        other_labels = ["Avg CP Loss", "Move Time (s)", "Time CV (x10)"]
        h_cv = float(row["historical_time_cv"] if pd.notna(row["historical_time_cv"]) else 0.0)
        r_cv = float(row["recent_time_cv"] if pd.notna(row["recent_time_cv"]) else 0.0)

        hist_other = [float(row["historical_cp_loss"] or 0.0), float(row["historical_avg_move_time"] or 0.0), h_cv * 10.0]
        rec_other = [float(row["recent_cp_loss"] or 0.0), float(row["recent_avg_move_time"] or 0.0), r_cv * 10.0]
        hist_disp = [f"{hist_other[0]:.1f}", f"{hist_other[1]:.2f}s", f"{h_cv:.3f}"]
        rec_disp = [f"{rec_other[0]:.1f}", f"{rec_other[1]:.2f}s", f"{r_cv:.3f}"]

        x2 = np.arange(len(other_labels))
        b2_h = ax2.bar(x2 - w / 2, hist_other, w, color=TEXT_SECONDARY, alpha=0.75, label="Historical")
        b2_r = ax2.bar(x2 + w / 2, rec_other, w, color=rec_color, label="Recent")

        pad2 = max(hist_other + rec_other + [10.0]) * 0.025
        for bar, txt in zip(b2_h, hist_disp):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + pad2, txt, ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=7.8)
        for bar, txt in zip(b2_r, rec_disp):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + pad2, txt, ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=7.8)

        ax2.set_xticks(x2)
        ax2.set_xticklabels(other_labels, color=TEXT_PRIMARY, fontsize=8.5)
        ax2.set_ylim(0, max(hist_other + rec_other + [10.0]) * 1.22)
        ax2.set_title("Error & Clock Pacing Shift", color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")

        flag_str = " | BEHAVIOR SHIFT FLAGGED" if flagged else " | Stable / Normal Variance"
        fig.suptitle(
            f"Self-Baseline ({speed_lbl}) - {self.last_username} | Temporal Score: {t_score:.1f}/100{flag_str}",
            color=TEXT_PRIMARY,
            fontsize=10,
            fontweight="bold",
            y=0.98
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        return fig

    def open_player_charts(self):
        if self.last_moves_df is None or self.last_moves_df.empty or not self.last_username:
            messagebox.showinfo("No Data", "Analyze a player first to view their charts.")
            return

        win = tk.Toplevel(self.root)
        win.title(f"Player Diagnostics - {self.last_username}")
        win.geometry("780x520")
        win.configure(bg=BG_COLOR)

        notebook = ttk.Notebook(win)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)

        tab_quad = ttk.Frame(notebook, style="Dark.TFrame")
        tab_time = ttk.Frame(notebook, style="Dark.TFrame")
        tab_acc = ttk.Frame(notebook, style="Dark.TFrame")
        tab_temp = ttk.Frame(notebook, style="Dark.TFrame")

        notebook.add(tab_quad, text="Signature Quadrant")
        notebook.add(tab_time, text="Move-Time (0-35s)")
        notebook.add(tab_acc, text="Accuracy vs. Bracket")
        notebook.add(tab_temp, text="Self-Baseline (Hist vs. Rec)")

        for fig_builder, parent_tab in [
            (self._build_quadrant_figure, tab_quad),
            (self._build_movetime_figure, tab_time),
            (self._build_accuracy_figure, tab_acc),
            (self._build_temporal_figure, tab_temp),
        ]:
            canvas = FigureCanvasTkAgg(fig_builder(), master=parent_tab)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

    def start_analysis(self):
        username = self.user_entry.get().strip()
        if not username:
            messagebox.showwarning("Missing Username", "Please enter a Lichess username.")
            return

        try:
            games = int(self.games_spin.get())
        except ValueError:
            games = 30

        self.run_btn.config(state="disabled")
        self.chart_btn.config(state="disabled")
        self.status_var.set(f"Fetching up to {games} games for '{username}' and running Stockfish...")
        self.set_result_blocks([{
            "header": "Running Engine Evaluation",
            "score": "--",
            "tier": "NORMAL",
            "metrics": "Analyzing... downloading games and computing cross-sectional + personal baselines."
        }])

        threading.Thread(target=self._run_worker, args=(username, games), daemon=True).start()

    def _run_worker(self, username: str, games: int):
        try:
            engine_full_path = cp.resolve_stockfish_path()
            baseline_full_path = os.path.join(BASE_DIR, cp.BASELINE_JSON)
            out_csv_full_path = os.path.join(BASE_DIR, cp.OUT_CUSTOM_CSV)

            pgn_text = cp.fetch_player_pgn(username, games)
            if not pgn_text.strip():
                self.root.after(0, self._on_error, f"No games returned for '{username}'.")
                return

            engine = chess.engine.SimpleEngine.popen_uci(engine_full_path)
            engine.configure({"Threads": 4, "Hash": 256})
            try:
                rows = cp.extract_player_moves(pgn_text, username, games, engine)
            finally:
                engine.quit()

            if not rows:
                self.root.after(0, self._on_error, f"No scorable moves found for '{username}'.")
                return

            moves_df = pd.DataFrame(rows)
            baseline_df = cp.load_baseline_df(baseline_full_path)
            result_df = cp.score_custom_moves(moves_df, baseline_df)

            os.makedirs(os.path.dirname(out_csv_full_path), exist_ok=True)
            if os.path.exists(out_csv_full_path):
                prev = pd.read_csv(out_csv_full_path)
                combined = pd.concat([prev, result_df], ignore_index=True)
            else:
                combined = result_df
            combined.to_csv(out_csv_full_path, index=False)

            blocks = []
            min_req = cp.MIN_HISTORY_GAMES + cp.MIN_RECENT_GAMES
            for _, r in result_df.iterrows():
                tier_str = str(r["risk_tier"])
                t_status = str(r.get("temporal_status", "INSUFFICIENT_HISTORY"))

                if t_status == "SUFFICIENT_HISTORY":
                    t_score = float(r["temporal_anomaly_score"])
                    flagged = bool(r["behavior_change_flag"])
                    flag_txt = "SUDDEN BEHAVIOR SHIFT FLAGGED" if flagged else "No abnormal multi-signal shift"
                    t_header = f"[Self-Baseline] Temporal Score: {t_score:.1f}/100 ({flag_txt})"
                    t_tag = "HIGH_RISK" if flagged else ("MODERATE_SUSPICION" if t_score >= 35.0 else "NORMAL")
                    t_body_tag = ""
                    t_metrics = (
                        f"Window Split : Hist {int(r['historical_games'])}g vs. Recent {int(r['recent_games'])}g\n"
                        f"CP Loss      : {r['historical_cp_loss']} -> {r['recent_cp_loss']} (Improvement: {r['cp_loss_improvement']:+.2f})\n"
                        f"Top-1 Match  : {r['historical_top1_pct']}% -> {r['recent_top1_pct']}% (Improvement: {r['top1_improvement']:+.2f}%)\n"
                        f"Clock CV     : {r['historical_time_cv']} -> {r['recent_time_cv']} (Shift: {r['time_cv_shift']:+.3f})"
                    )
                else:
                    t_header = f"[Self-Baseline] INSUFFICIENT_HISTORY ({int(r['games_analyzed'])}/{min_req} games in {str(r['speed']).upper()})"
                    t_tag = "muted"
                    t_body_tag = "muted"
                    t_metrics = f"Need at least {cp.MIN_HISTORY_GAMES} historical + {cp.MIN_RECENT_GAMES} recent games in this pool."

                blocks.append({
                    "header": f"Pool: {str(r['speed']).upper()} | Peak Elo: {r['max_elo']} | Games: {r['games_analyzed']} ({r['moves_analyzed']} moves)",
                    "score": f"{r['fraud_risk_score']}",
                    "tier": tier_str if tier_str in TIER_COLORS else "NORMAL",
                    "metrics": (
                        f"Cross-Sectional Score: {r['cross_sectional_score']}/100\n"
                        f"Avg CP Loss: {r['avg_cp_loss']} (Peer Baseline: {r['baseline_cp_loss']})\n"
                        f"Top-1 Match: {r['top1_pct']}% (Peer Baseline: {r['baseline_top1_pct']}%)\n"
                        f"Avg Move Time: {r['avg_move_time']}s | Time CV: {r['time_cv']}"
                    ),
                    "temporal_header": t_header,
                    "temporal_tag": t_tag,
                    "temporal_body_tag": t_body_tag,
                    "temporal_metrics": t_metrics,
                })
            self.root.after(0, self._on_success, username, moves_df, result_df, blocks)

        except Exception as exc:
            self.root.after(0, self._on_error, str(exc))

    def _on_success(self, username: str, moves_df: pd.DataFrame, result_df: pd.DataFrame, blocks: list[dict]):
        self.last_username = username
        self.last_moves_df = moves_df
        self.last_result_df = result_df
        self.run_btn.config(state="normal")
        self.chart_btn.config(state="normal")
        self.status_var.set(f"Done: analysis completed for '{username}'.")
        self.set_result_blocks(blocks)

    def _on_error(self, message: str):
        self.run_btn.config(state="normal")
        self.chart_btn.config(state="disabled")
        self.status_var.set("Analysis failed.")
        self.set_result_blocks([{
            "header": "Error",
            "score": "--",
            "tier": "HIGH_RISK",
            "metrics": f"[!] {message}"
        }])


def main():
    root = tk.Tk()
    PlayerCheckerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()