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

# Unified design system palette
BG_COLOR = "#231F20"
CARD_COLOR = "#231F20"
SEC_SURFACE = "#2E2A2B"
BORDER_COLOR = "#374151"
TEXT_PRIMARY = "#F9FAFB"
TEXT_SECONDARY = "#E5E7EB"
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
        self.root.title("Chess Fair-Play Inspector - Player Lookup")
        self.root.geometry("1040x760")
        self.root.minsize(880, 620)
        self.root.configure(bg=BG_COLOR)

        # Latest analyzed player state
        self.last_username: str | None = None
        self.last_moves_df: pd.DataFrame | None = None
        self.last_result_df: pd.DataFrame | None = None
        self.selected_pool_idx: int = 0
        self._embedded_canvases: list[FigureCanvasTkAgg] = []
        self._gauge_canvas: tk.Canvas | None = None
        self._gauge_state: tuple[float, str] = (0.0, "NORMAL")

        self._configure_styles()
        self._build_layout()
        self._render_empty_state(
            title="No Player Analyzed Yet",
            subtitle=(
                "Enter a Lichess username and sample size above, then click Analyze Player "
                "(30+ games recommended to enable Self-Baseline temporal shift checks)."
            ),
            accent=ACCENT_INTERACTION,
        )
        self._render_chart_placeholders()

    # --------------------------------------------------------------------------
    # THEME & LAYOUT CONSTRUCTION
    # --------------------------------------------------------------------------

    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("App.TFrame", background=BG_COLOR)
        style.configure("Card.TFrame", background=CARD_COLOR)

        style.configure(
            "App.TNotebook",
            background=BG_COLOR,
            borderwidth=0,
            tabmargins=[0, 0, 0, 0],
        )
        style.configure(
            "App.TNotebook.Tab",
            background=CARD_COLOR,
            foreground=TEXT_SECONDARY,
            padding=[14, 7],
            font=(UI_FONT, 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "App.TNotebook.Tab",
            background=[("selected", SEC_SURFACE), ("active", SEC_SURFACE)],
            foreground=[("selected", TEXT_PRIMARY), ("active", TEXT_PRIMARY)],
        )

        style.configure(
            "Accent.Horizontal.TProgressbar",
            troughcolor=SEC_SURFACE,
            background=ACCENT_INTERACTION,
            bordercolor=BORDER_COLOR,
            lightcolor=ACCENT_INTERACTION,
            darkcolor=ACCENT_INTERACTION,
            thickness=5,
        )

        style.configure(
            "Dark.Vertical.TScrollbar",
            background=SEC_SURFACE,
            troughcolor=BG_COLOR,
            bordercolor=BG_COLOR,
            arrowcolor=TEXT_SECONDARY,
            relief="flat",
        )
        style.map("Dark.Vertical.TScrollbar", background=[("active", BORDER_COLOR)])

    def _build_layout(self):
        container = tk.Frame(self.root, bg=BG_COLOR, padx=20, pady=16)
        container.pack(fill="both", expand=True)
        container.grid_rowconfigure(2, weight=1)
        container.grid_columnconfigure(0, weight=1)

        # 1. Header bar
        header = tk.Frame(container, bg=BG_COLOR)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.grid_columnconfigure(0, weight=1)

        title_block = tk.Frame(header, bg=BG_COLOR)
        title_block.grid(row=0, column=0, sticky="w")

        tk.Label(
            title_block,
            text="FAIR-PLAY ANALYTICS DESKTOP",
            bg=BG_COLOR,
            fg=ACCENT_INTERACTION,
            font=(UI_FONT, 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="Chess Fair-Play Inspector",
            bg=BG_COLOR,
            fg=TEXT_PRIMARY,
            font=(UI_FONT, 16, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="Evaluate individual Lichess accounts against Elo-bracket peer norms and personal historical baselines",
            bg=BG_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 9),
        ).pack(anchor="w", pady=(2, 0))

        self.dash_btn = self._make_button(
            header,
            text=get_dashboard_button_label(),
            command=self.open_dashboard_html,
            bg=SEC_SURFACE,
            fg=TEXT_PRIMARY,
            hover_bg=BORDER_COLOR,
            border_color=BORDER_COLOR,
            font=(UI_FONT, 9, "bold"),
            padx=12,
            pady=7,
        )
        self.dash_btn.grid(row=0, column=1, sticky="e", padx=(12, 0))

        # 2. Control bar card
        ctrl_border = tk.Frame(container, bg=BORDER_COLOR, padx=1, pady=1)
        ctrl_border.grid(row=1, column=0, sticky="ew", pady=(0, 12))

        ctrl_card = tk.Frame(ctrl_border, bg=CARD_COLOR, padx=16, pady=12)
        ctrl_card.pack(fill="x")
        ctrl_card.grid_columnconfigure(1, weight=1)

        # Input row
        form_row = tk.Frame(ctrl_card, bg=CARD_COLOR)
        form_row.pack(fill="x")

        tk.Label(
            form_row,
            text="LICHESS USERNAME",
            bg=CARD_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 8, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=(0, 14), pady=(0, 4))

        tk.Label(
            form_row,
            text="GAMES (5-100)",
            bg=CARD_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 8, "bold"),
        ).grid(row=0, column=1, sticky="w", padx=(0, 14), pady=(0, 4))

        self.user_entry = tk.Entry(
            form_row,
            width=28,
            bg=SEC_SURFACE,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_INTERACTION,
            highlightbackground=BORDER_COLOR,
            highlightcolor=ACCENT_INTERACTION,
            highlightthickness=1,
            relief="flat",
            font=(UI_FONT, 10),
        )
        self.user_entry.grid(row=1, column=0, sticky="w", padx=(0, 14), ipady=5)
        self.user_entry.bind("<Return>", lambda _e: self.start_analysis())

        self.games_spin = tk.Spinbox(
            form_row,
            from_=5,
            to=100,
            width=8,
            bg=SEC_SURFACE,
            fg=TEXT_PRIMARY,
            buttonbackground=CARD_COLOR,
            insertbackground=ACCENT_INTERACTION,
            highlightbackground=BORDER_COLOR,
            highlightcolor=ACCENT_INTERACTION,
            highlightthickness=1,
            relief="flat",
            font=(UI_FONT, 10),
        )
        self.games_spin.grid(row=1, column=1, sticky="w", padx=(0, 14), ipady=4)
        self.games_spin.delete(0, "end")
        self.games_spin.insert(0, "30")

        self.run_btn = self._make_button(
            form_row,
            text="Analyze Player",
            command=self.start_analysis,
            bg=ACCENT_INTERACTION,
            fg=BG_COLOR,
            hover_bg="#8BBCE8",
            border_color=ACCENT_INTERACTION,
            font=(UI_FONT, 9, "bold"),
            padx=16,
            pady=6,
        )
        self.run_btn.grid(row=1, column=2, sticky="w", padx=(0, 10))

        self.chart_btn = self._make_button(
            form_row,
            text="Pop Out Charts",
            command=self.open_player_charts,
            bg=SEC_SURFACE,
            fg=ACCENT_INTERACTION,
            hover_bg=BORDER_COLOR,
            border_color=BORDER_COLOR,
            font=(UI_FONT, 9, "bold"),
            padx=14,
            pady=6,
            state="disabled",
        )
        self.chart_btn.grid(row=1, column=3, sticky="w")

        # Status & progress strip
        tk.Frame(ctrl_card, bg=BORDER_COLOR, height=1).pack(fill="x", pady=(11, 8))

        status_row = tk.Frame(ctrl_card, bg=CARD_COLOR)
        status_row.pack(fill="x")

        self.status_dot = tk.Canvas(status_row, width=10, height=10, bg=CARD_COLOR, highlightthickness=0)
        self.status_dot.pack(side="left", padx=(0, 7))
        self._status_dot_oval = self.status_dot.create_oval(1, 1, 9, 9, fill=TEXT_SECONDARY, outline="")

        self.status_var = tk.StringVar(value="Ready to analyze (30+ games recommended for Self-Baseline).")
        self.status_label = tk.Label(
            status_row,
            textvariable=self.status_var,
            bg=CARD_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 9),
        )
        self.status_label.pack(side="left")

        self.progress_bar = ttk.Progressbar(
            status_row,
            style="Accent.Horizontal.TProgressbar",
            mode="indeterminate",
            length=180,
        )

        # 3. Main tabbed workspace
        self.notebook = ttk.Notebook(container, style="App.TNotebook")
        self.notebook.grid(row=2, column=0, sticky="nsew")

        self.tab_overview = tk.Frame(self.notebook, bg=BG_COLOR)
        self.tab_quad = tk.Frame(self.notebook, bg=BG_COLOR, padx=4, pady=8)
        self.tab_time = tk.Frame(self.notebook, bg=BG_COLOR, padx=4, pady=8)
        self.tab_acc = tk.Frame(self.notebook, bg=BG_COLOR, padx=4, pady=8)
        self.tab_temp = tk.Frame(self.notebook, bg=BG_COLOR, padx=4, pady=8)

        self.notebook.add(self.tab_overview, text="  Overview  ")
        self.notebook.add(self.tab_quad, text="  Signature Quadrant  ")
        self.notebook.add(self.tab_time, text="  Move-Time (0-35s)  ")
        self.notebook.add(self.tab_acc, text="  Accuracy vs. Bracket  ")
        self.notebook.add(self.tab_temp, text="  Self-Baseline  ")

        # Scrollable canvas inside Overview tab
        self.overview_canvas = tk.Canvas(self.tab_overview, bg=BG_COLOR, highlightthickness=0)
        self.overview_scroll = ttk.Scrollbar(
            self.tab_overview,
            orient="vertical",
            command=self.overview_canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.overview_inner = tk.Frame(self.overview_canvas, bg=BG_COLOR, pady=10)
        self._overview_win = self.overview_canvas.create_window((0, 0), window=self.overview_inner, anchor="nw")

        self.overview_canvas.configure(yscrollcommand=self.overview_scroll.set)
        self.overview_canvas.pack(side="left", fill="both", expand=True)
        self.overview_scroll.pack(side="right", fill="y")

        self.overview_inner.bind(
            "<Configure>",
            lambda _e: self.overview_canvas.configure(scrollregion=self.overview_canvas.bbox("all")),
        )
        self.overview_canvas.bind(
            "<Configure>",
            lambda e: self.overview_canvas.itemconfigure(self._overview_win, width=e.width),
        )
        self.overview_canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.overview_inner.bind("<MouseWheel>", self._on_mousewheel)

    def _on_mousewheel(self, event):
        if event.delta:
            self.overview_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _make_button(
        self,
        parent,
        text: str,
        command,
        bg: str,
        fg: str,
        hover_bg: str,
        border_color: str,
        font: tuple,
        padx: int = 12,
        pady: int = 6,
        state: str = "normal",
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover_bg,
            activeforeground=fg,
            disabledforeground=TEXT_SECONDARY,
            highlightbackground=border_color,
            highlightcolor=ACCENT_INTERACTION,
            highlightthickness=1,
            relief="flat",
            bd=0,
            font=font,
            padx=padx,
            pady=pady,
            cursor="hand2",
            state=state,
        )

        def on_enter(_e):
            if str(btn["state"]) != "disabled":
                btn.configure(bg=hover_bg)

        def on_leave(_e):
            btn.configure(bg=bg)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    def _set_status(self, message: str, mode: str = "idle"):
        dot_map = {
            "idle": (TEXT_SECONDARY, TEXT_SECONDARY),
            "running": (ACCENT_INTERACTION, ACCENT_INTERACTION),
            "success": (TIER_COLORS["NORMAL"], TEXT_PRIMARY),
            "error": (TIER_COLORS["HIGH_RISK"], TIER_COLORS["HIGH_RISK"]),
        }
        dot_col, txt_col = dot_map.get(mode, (TEXT_SECONDARY, TEXT_SECONDARY))
        self.status_dot.itemconfig(self._status_dot_oval, fill=dot_col)
        self.status_label.configure(fg=txt_col)
        self.status_var.set(message)

        if mode == "running":
            self.progress_bar.pack(side="right", padx=(10, 0))
            self.progress_bar.start(12)
        else:
            self.progress_bar.stop()
            self.progress_bar.pack_forget()

    def _clear_widget(self, widget):
        for child in widget.winfo_children():
            child.destroy()

    def _get_selected_row(self) -> pd.Series | None:
        if self.last_result_df is None or self.last_result_df.empty:
            return None
        idx = max(0, min(self.selected_pool_idx, len(self.last_result_df) - 1))
        return self.last_result_df.iloc[idx]

    # --------------------------------------------------------------------------
    # OVERVIEW RENDERING
    # --------------------------------------------------------------------------

    def _render_empty_state(self, title: str, subtitle: str, accent: str = ACCENT_INTERACTION):
        self._clear_widget(self.overview_inner)
        self._gauge_canvas = None

        outer = tk.Frame(self.overview_inner, bg=BORDER_COLOR, padx=1, pady=1)
        outer.pack(fill="x", pady=(6, 0))
        tk.Frame(outer, bg=accent, height=3).pack(fill="x")

        card = tk.Frame(outer, bg=CARD_COLOR, padx=24, pady=34)
        card.pack(fill="x")

        tk.Label(card, text=title, bg=CARD_COLOR, fg=TEXT_PRIMARY, font=(UI_FONT, 13, "bold")).pack(anchor="center")
        tk.Label(
            card,
            text=subtitle,
            bg=CARD_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 9),
            wraplength=640,
            justify="center",
        ).pack(anchor="center", pady=(6, 0))

    def _select_pool(self, idx: int):
        self.selected_pool_idx = idx
        self._render_overview_results()
        self._render_embedded_charts()

    def _draw_risk_gauge(self, event=None):
        canvas = self._gauge_canvas
        if canvas is None or not canvas.winfo_exists():
            return
        canvas.delete("all")
        w = max(canvas.winfo_width(), 260)
        pad_x = 4
        bar_y0, bar_y1 = 8, 22
        bar_w = max(w - 2 * pad_x, 100)
        score, tier = self._gauge_state
        fill_col = TIER_COLORS.get(tier, ACCENT_INTERACTION)

        # Track
        canvas.create_rectangle(pad_x, bar_y0, pad_x + bar_w, bar_y1, fill=SEC_SURFACE, outline=BORDER_COLOR, width=1)

        # Value fill
        clamped = max(0.0, min(100.0, float(score)))
        fill_w = bar_w * (clamped / 100.0)
        if fill_w > 1:
            canvas.create_rectangle(pad_x + 1, bar_y0 + 1, pad_x + fill_w, bar_y1 - 1, fill=fill_col, outline="")

        # Threshold ticks at 50 (Moderate) and 75 (High Risk) - aligned with batch scoring
        for thresh, col, lbl in [
            (50.0, TIER_COLORS["MODERATE_SUSPICION"], "50 Moderate"),
            (75.0, TIER_COLORS["HIGH_RISK"], "75 High Risk"),
        ]:
            tx = pad_x + bar_w * (thresh / 100.0)
            canvas.create_line(tx, bar_y0 - 4, tx, bar_y1 + 4, fill=col, width=2)
            canvas.create_text(tx, bar_y1 + 14, text=lbl, fill=TEXT_SECONDARY, font=(UI_FONT, 8), anchor="n")

        canvas.create_text(pad_x, bar_y1 + 14, text="0", fill=TEXT_SECONDARY, font=(UI_FONT, 8), anchor="nw")
        canvas.create_text(pad_x + bar_w, bar_y1 + 14, text="100", fill=TEXT_SECONDARY, font=(UI_FONT, 8), anchor="ne")

    def _render_overview_results(self):
        self._clear_widget(self.overview_inner)
        row = self._get_selected_row()
        if row is None:
            return

        # 1. Pool selector bar (when 1+ pools returned)
        pool_bar = tk.Frame(self.overview_inner, bg=BG_COLOR)
        pool_bar.pack(fill="x", pady=(0, 10))

        tk.Label(
            pool_bar,
            text="TIME-CONTROL POOL:",
            bg=BG_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 8, "bold"),
        ).pack(side="left", padx=(0, 10))

        for idx, r in self.last_result_df.iterrows():
            is_active = (idx == self.selected_pool_idx)
            spd_txt = str(r["speed"]).upper()
            sc_txt = f"{float(r['fraud_risk_score']):.1f}"
            tier_col = TIER_COLORS.get(str(r["risk_tier"]), ACCENT_INTERACTION)
            btn_border = ACCENT_INTERACTION if is_active else BORDER_COLOR
            btn_bg = SEC_SURFACE if is_active else CARD_COLOR

            wrap = tk.Frame(pool_bar, bg=btn_border, padx=1, pady=1)
            wrap.pack(side="left", padx=(0, 8))
            btn = tk.Button(
                wrap,
                text=f"  {spd_txt}   |   Score {sc_txt}  ",
                command=lambda i=idx: self._select_pool(i),
                bg=btn_bg,
                fg=TEXT_PRIMARY if is_active else TEXT_SECONDARY,
                activebackground=SEC_SURFACE,
                activeforeground=TEXT_PRIMARY,
                relief="flat",
                bd=0,
                font=(UI_FONT, 9, "bold" if is_active else "normal"),
                padx=8,
                pady=4,
                cursor="hand2",
            )
            btn.pack(side="left")
            tk.Frame(wrap, bg=tier_col, width=4).pack(side="right", fill="y")

        # 2. Hero verdict card
        tier = str(row["risk_tier"])
        tier_col = TIER_COLORS.get(tier, ACCENT_INTERACTION)
        tier_display = tier.replace("_", " ")
        score_val = float(row["fraud_risk_score"])
        speed_lbl = str(row["speed"]).upper()
        elo_txt = str(int(row["max_elo"])) if pd.notna(row.get("max_elo")) else "N/A"

        hero_border = tk.Frame(self.overview_inner, bg=BORDER_COLOR, padx=1, pady=1)
        hero_border.pack(fill="x", pady=(0, 10))
        tk.Frame(hero_border, bg=tier_col, height=3).pack(fill="x")

        hero = tk.Frame(hero_border, bg=CARD_COLOR, padx=18, pady=14)
        hero.pack(fill="x")
        hero.grid_columnconfigure(0, weight=1)

        top_hero = tk.Frame(hero, bg=CARD_COLOR)
        top_hero.pack(fill="x")

        # Left identity
        id_col = tk.Frame(top_hero, bg=CARD_COLOR)
        id_col.pack(side="left", anchor="w")

        name_row = tk.Frame(id_col, bg=CARD_COLOR)
        name_row.pack(anchor="w")
        tk.Label(
            name_row,
            text=str(row["player"]),
            bg=CARD_COLOR,
            fg=TEXT_PRIMARY,
            font=(UI_FONT, 15, "bold"),
        ).pack(side="left")

        spd_pill_border = tk.Frame(name_row, bg=ACCENT_INTERACTION, padx=1, pady=1)
        spd_pill_border.pack(side="left", padx=(10, 0))
        tk.Label(
            spd_pill_border,
            text=f" {speed_lbl} ",
            bg=SEC_SURFACE,
            fg=ACCENT_INTERACTION,
            font=(UI_FONT, 8, "bold"),
            padx=5,
            pady=1,
        ).pack()

        tk.Label(
            id_col,
            text=f"Peak Elo: {elo_txt}   |   {int(row['games_analyzed'])} games evaluated   |   {int(row['moves_analyzed'])} moves",
            bg=CARD_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 9),
        ).pack(anchor="w", pady=(3, 0))

        # Right score & tier pill
        score_col = tk.Frame(top_hero, bg=CARD_COLOR)
        score_col.pack(side="right", anchor="e")

        score_line = tk.Frame(score_col, bg=CARD_COLOR)
        score_line.pack(anchor="e")

        pill_wrap = tk.Frame(score_line, bg=tier_col, padx=1, pady=1)
        pill_wrap.pack(side="right", padx=(12, 0))
        tk.Label(
            pill_wrap,
            text=f"  {tier_display}  ",
            bg=SEC_SURFACE,
            fg=tier_col,
            font=(UI_FONT, 9, "bold"),
            padx=4,
            pady=3,
        ).pack()

        tk.Label(
            score_line,
            text=f"{score_val:.1f} / 100",
            bg=CARD_COLOR,
            fg=TEXT_PRIMARY,
            font=(UI_FONT, 18, "bold"),
        ).pack(side="right")

        tk.Label(
            score_col,
            text="Combined Fraud Risk Score",
            bg=CARD_COLOR,
            fg=TEXT_SECONDARY,
            font=(UI_FONT, 8),
        ).pack(anchor="e", pady=(1, 0))

        # Gauge bar
        self._gauge_state = (score_val, tier)
        self._gauge_canvas = tk.Canvas(hero, height=44, bg=CARD_COLOR, highlightthickness=0)
        self._gauge_canvas.pack(fill="x", pady=(12, 0))
        self._gauge_canvas.bind("<Configure>", self._draw_risk_gauge)
        self.root.after_idle(self._draw_risk_gauge)

        # 3. Cross-sectional 4-KPI grid
        kpi_grid = tk.Frame(self.overview_inner, bg=BG_COLOR)
        kpi_grid.pack(fill="x", pady=(0, 10))
        for c in range(4):
            kpi_grid.grid_columnconfigure(c, weight=1, uniform="kpi")

        crit_txt = f"{float(row['critical_top1_pct']):.1f}%" if pd.notna(row.get("critical_top1_pct")) else "-"
        p3_cp_txt = f"{float(row['peak3_cp_loss']):.2f}" if pd.notna(row.get("peak3_cp_loss")) else "-"
        cv_txt = f"{float(row['time_cv']):.3f}" if pd.notna(row.get("time_cv")) else "-"

        kpi_specs = [
            (
                "CROSS-SECTIONAL SCORE",
                f"{float(row['cross_sectional_score']):.1f} / 100",
                f"Z-Acc: {float(row['z_accuracy_cp']):+.2f} | Z-Top1: {float(row['z_top1_match']):+.2f}",
                ACCENT_INTERACTION,
            ),
            (
                "AVG CENTIPAWN LOSS",
                f"{float(row['avg_cp_loss']):.2f}",
                f"Baseline: {float(row['baseline_cp_loss']):.2f} | Best-3: {p3_cp_txt}",
                BORDER_COLOR,
            ),
            (
                "TOP-1 ENGINE MATCH",
                f"{float(row['top1_pct']):.1f}%",
                f"Baseline: {float(row['baseline_top1_pct']):.1f}% | Crit: {crit_txt}",
                BORDER_COLOR,
            ),
            (
                "CLOCK VARIABILITY (CV)",
                cv_txt,
                f"Avg Time: {float(row['avg_move_time']):.2f}s | Pacing: {float(row['robotic_pacing_score']):.1f}/10",
                BORDER_COLOR,
            ),
        ]

        for col_i, (lbl, val, sub, top_col) in enumerate(kpi_specs):
            pad_r = 0 if col_i == 3 else 8
            k_border = tk.Frame(kpi_grid, bg=BORDER_COLOR, padx=1, pady=1)
            k_border.grid(row=0, column=col_i, sticky="nsew", padx=(0, pad_r))
            tk.Frame(k_border, bg=top_col, height=2).pack(fill="x")
            k_card = tk.Frame(k_border, bg=CARD_COLOR, padx=12, pady=10)
            k_card.pack(fill="both", expand=True)
            tk.Label(k_card, text=lbl, bg=CARD_COLOR, fg=TEXT_SECONDARY, font=(UI_FONT, 7, "bold")).pack(anchor="w")
            tk.Label(k_card, text=val, bg=CARD_COLOR, fg=TEXT_PRIMARY, font=(UI_FONT, 13, "bold")).pack(anchor="w", pady=(4, 2))
            tk.Label(k_card, text=sub, bg=CARD_COLOR, fg=TEXT_SECONDARY, font=(UI_FONT, 8)).pack(anchor="w")

        # 4. Self-Baseline (Temporal Shift) Card
        t_status = str(row.get("temporal_status", "INSUFFICIENT_HISTORY"))
        min_req = cp.MIN_HISTORY_GAMES + cp.MIN_RECENT_GAMES

        temp_border = tk.Frame(self.overview_inner, bg=BORDER_COLOR, padx=1, pady=1)
        temp_border.pack(fill="x", pady=(0, 6))
        temp_card = tk.Frame(temp_border, bg=CARD_COLOR, padx=16, pady=14)
        temp_card.pack(fill="x")

        temp_hdr = tk.Frame(temp_card, bg=CARD_COLOR)
        temp_hdr.pack(fill="x", pady=(0, 10))

        tk.Label(
            temp_hdr,
            text="SELF-BASELINE TEMPORAL ANALYSIS",
            bg=CARD_COLOR,
            fg=TEXT_PRIMARY,
            font=(UI_FONT, 9, "bold"),
        ).pack(side="left")

        if t_status == "SUFFICIENT_HISTORY":
            t_score = float(row["temporal_anomaly_score"])
            flagged = bool(row["behavior_change_flag"])
            badge_col = TIER_COLORS["HIGH_RISK"] if flagged else (
                TIER_COLORS["MODERATE_SUSPICION"] if t_score >= 35.0 else TIER_COLORS["NORMAL"]
            )
            badge_txt = "SUDDEN BEHAVIOR SHIFT FLAGGED" if flagged else "STABLE / NORMAL VARIANCE"

            b_wrap = tk.Frame(temp_hdr, bg=badge_col, padx=1, pady=1)
            b_wrap.pack(side="left", padx=(12, 0))
            tk.Label(b_wrap, text=f" {badge_txt} ", bg=SEC_SURFACE, fg=badge_col, font=(UI_FONT, 7, "bold"), padx=4, pady=1).pack()

            tk.Label(
                temp_hdr,
                text=f"Temporal Anomaly Score: {t_score:.1f} / 100",
                bg=CARD_COLOR,
                fg=TEXT_PRIMARY,
                font=(UI_FONT, 9, "bold"),
            ).pack(side="right")

            # Structured comparison table
            tbl_wrap = tk.Frame(temp_card, bg=BORDER_COLOR, padx=1, pady=1)
            tbl_wrap.pack(fill="x")
            tbl = tk.Frame(tbl_wrap, bg=CARD_COLOR)
            tbl.pack(fill="x")
            for c in range(4):
                tbl.grid_columnconfigure(c, weight=1, uniform="tcol")

            headers = [
                "METRIC",
                f"HISTORICAL ({int(row['historical_games'])} GAMES)",
                f"RECENT ({int(row['recent_games'])} GAMES)",
                "SHIFT / IMPROVEMENT",
            ]
            for c, h_txt in enumerate(headers):
                cell = tk.Frame(tbl, bg=SEC_SURFACE, padx=10, pady=7)
                cell.grid(row=0, column=c, sticky="nsew")
                tk.Label(cell, text=h_txt, bg=SEC_SURFACE, fg=TEXT_SECONDARY, font=(UI_FONT, 8, "bold")).pack(anchor="w")

            h_crit = f"{float(row['historical_critical_top1_pct']):.1f}%" if pd.notna(row.get("historical_critical_top1_pct")) else "-"
            r_crit = f"{float(row['recent_critical_top1_pct']):.1f}%" if pd.notna(row.get("recent_critical_top1_pct")) else "-"
            d_crit = f"{float(row['critical_top1_improvement']):+.2f}%" if pd.notna(row.get("critical_top1_improvement")) else "-"
            h_cv = f"{float(row['historical_time_cv']):.3f}" if pd.notna(row.get("historical_time_cv")) else "-"
            r_cv = f"{float(row['recent_time_cv']):.3f}" if pd.notna(row.get("recent_time_cv")) else "-"
            d_cv = f"{float(row['time_cv_shift']):+.3f}" if pd.notna(row.get("time_cv_shift")) else "-"
            d_time = float(row["recent_avg_move_time"]) - float(row["historical_avg_move_time"])

            cp_imp = float(row["cp_loss_improvement"])
            top1_imp = float(row["top1_improvement"])

            data_rows = [
                (
                    "Avg CP Loss",
                    f"{float(row['historical_cp_loss']):.2f}",
                    f"{float(row['recent_cp_loss']):.2f}",
                    f"{cp_imp:+.2f} CP",
                    TIER_COLORS["HIGH_RISK"] if cp_imp >= 8.0 else TEXT_PRIMARY,
                ),
                (
                    "Top-1 Engine Match",
                    f"{float(row['historical_top1_pct']):.2f}%",
                    f"{float(row['recent_top1_pct']):.2f}%",
                    f"{top1_imp:+.2f}%",
                    TIER_COLORS["HIGH_RISK"] if top1_imp >= 6.0 else TEXT_PRIMARY,
                ),
                (
                    "Critical Top-1 Match",
                    h_crit,
                    r_crit,
                    d_crit,
                    TEXT_PRIMARY,
                ),
                (
                    "Clock Variability (CV)",
                    h_cv,
                    r_cv,
                    d_cv,
                    TIER_COLORS["MODERATE_SUSPICION"] if pd.notna(row.get("time_cv_shift")) and float(row["time_cv_shift"]) >= 0.15 else TEXT_PRIMARY,
                ),
                (
                    "Avg Move Time",
                    f"{float(row['historical_avg_move_time']):.2f}s",
                    f"{float(row['recent_avg_move_time']):.2f}s",
                    f"{d_time:+.2f}s",
                    TEXT_PRIMARY,
                ),
            ]

            for r_i, (m_lbl, h_v, r_v, d_v, d_col) in enumerate(data_rows, start=1):
                row_bg = CARD_COLOR if r_i % 2 == 1 else SEC_SURFACE
                for c, (val_txt, fg_col, font_spec) in enumerate([
                    (m_lbl, TEXT_PRIMARY, (UI_FONT, 9, "bold")),
                    (h_v, TEXT_SECONDARY, (MONO_FONT, 9)),
                    (r_v, TEXT_PRIMARY, (MONO_FONT, 9, "bold")),
                    (d_v, d_col, (MONO_FONT, 9, "bold")),
                ]):
                    cell = tk.Frame(tbl, bg=row_bg, padx=10, pady=6)
                    cell.grid(row=r_i, column=c, sticky="nsew")
                    tk.Label(cell, text=val_txt, bg=row_bg, fg=fg_col, font=font_spec).pack(anchor="w")
        else:
            b_wrap = tk.Frame(temp_hdr, bg=BORDER_COLOR, padx=1, pady=1)
            b_wrap.pack(side="left", padx=(12, 0))
            tk.Label(
                b_wrap,
                text=f" INSUFFICIENT HISTORY ({int(row['games_analyzed'])}/{min_req} games) ",
                bg=SEC_SURFACE,
                fg=TEXT_SECONDARY,
                font=(UI_FONT, 7, "bold"),
                padx=4,
                pady=1,
            ).pack()

            info_box = tk.Frame(temp_card, bg=SEC_SURFACE, padx=12, pady=10)
            info_box.pack(fill="x")
            tk.Label(
                info_box,
                text=(
                    f"Need at least {cp.MIN_HISTORY_GAMES} historical + {cp.MIN_RECENT_GAMES} recent games "
                    f"in {speed_lbl} to compute a personal historical baseline. "
                    "Increase 'Games' to 30-50 and run Analyze Player again."
                ),
                bg=SEC_SURFACE,
                fg=TEXT_SECONDARY,
                font=(UI_FONT, 9),
                justify="left",
                wraplength=760,
            ).pack(anchor="w")

    # --------------------------------------------------------------------------
    # MATPLOTLIB DIAGNOSTIC CHARTS (EMBEDDED + POP-OUT)
    # --------------------------------------------------------------------------

    def _render_chart_placeholders(self):
        self._embedded_canvases.clear()
        for tab, title in [
            (self.tab_quad, "Signature Quadrant"),
            (self.tab_time, "Move-Time Distribution (0-35s)"),
            (self.tab_acc, "Accuracy vs. Elo Bracket Baseline"),
            (self.tab_temp, "Self-Baseline (Historical vs. Recent)"),
        ]:
            self._clear_widget(tab)
            frame = tk.Frame(tab, bg=BORDER_COLOR, padx=1, pady=1)
            frame.pack(fill="both", expand=True)
            inner = tk.Frame(frame, bg=CARD_COLOR)
            inner.pack(fill="both", expand=True)
            tk.Label(inner, text=title, bg=CARD_COLOR, fg=TEXT_PRIMARY, font=(UI_FONT, 11, "bold")).pack(pady=(120, 4))
            tk.Label(
                inner,
                text="Analyze a player in the toolbar above to render diagnostic charts.",
                bg=CARD_COLOR,
                fg=TEXT_SECONDARY,
                font=(UI_FONT, 9),
            ).pack()

    def _render_embedded_charts(self):
        self._embedded_canvases.clear()
        if self.last_moves_df is None or self.last_moves_df.empty:
            self._render_chart_placeholders()
            return

        for fig_builder, parent_tab in [
            (self._build_quadrant_figure, self.tab_quad),
            (self._build_movetime_figure, self.tab_time),
            (self._build_accuracy_figure, self.tab_acc),
            (self._build_temporal_figure, self.tab_temp),
        ]:
            self._clear_widget(parent_tab)
            card_border = tk.Frame(parent_tab, bg=BORDER_COLOR, padx=1, pady=1)
            card_border.pack(fill="both", expand=True)
            canvas = FigureCanvasTkAgg(fig_builder(), master=card_border)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self._embedded_canvases.append(canvas)

    def _style_axis(self, ax):
        ax.set_facecolor(CARD_COLOR)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5)
        ax.set_axisbelow(True)
        ax.grid(True, color=BORDER_COLOR, linestyle="--", linewidth=0.7, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BORDER_COLOR)
        ax.spines["bottom"].set_color(BORDER_COLOR)

    def _build_quadrant_figure(self) -> Figure:
        fig = Figure(figsize=(8.2, 4.7), dpi=100, facecolor=CARD_COLOR)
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

        player_row = self._get_selected_row()
        p_cp = float(player_row["avg_cp_loss"]) if player_row is not None else 0.0
        p_cv = float(player_row["time_cv"]) if player_row is not None and pd.notna(player_row["time_cv"]) else 1.0
        p_score = float(player_row["fraud_risk_score"]) if player_row is not None else 0.0
        p_tier = str(player_row["risk_tier"]) if player_row is not None else "NORMAL"
        p_speed = str(player_row["speed"]).upper() if player_row is not None else ""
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

        ax.axvline(cp_cut, color=TEXT_SECONDARY, linestyle="--", linewidth=1.0, alpha=0.75)
        ax.axhline(cv_cut, color=TEXT_SECONDARY, linestyle="--", linewidth=1.0, alpha=0.75)

        ax.text(2.5, max_cv * 0.04, "ENGINE SIGNATURE ZONE", color=TIER_COLORS["HIGH_RISK"], fontsize=7.5, fontweight="bold")
        ax.text(2.5, max_cv * 0.93, "SELECTIVE ENGINE / DEEP CALC", color=TIER_COLORS["MODERATE_SUSPICION"], fontsize=7.5, fontweight="bold")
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
                        s=34,
                        color=col,
                        alpha=0.45,
                        edgecolors=BG_COLOR,
                        linewidths=0.6,
                        label=label,
                    )

        ax.scatter(
            [p_cp],
            [p_cv],
            s=150,
            color=p_color,
            edgecolors=TEXT_PRIMARY,
            linewidths=1.8,
            zorder=6,
            label=f"{self.last_username} ({p_score:.1f})",
        )
        ax.annotate(
            f"{self.last_username} ({p_speed})\nCP: {p_cp:.1f} | CV: {p_cv:.2f}",
            xy=(p_cp, p_cv),
            xytext=(10, 10),
            textcoords="offset points",
            color=TEXT_PRIMARY,
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=SEC_SURFACE, edgecolor=p_color, lw=1.1),
            zorder=7,
        )

        ax.set_title(
            f"Signature Quadrant - {self.last_username} ({p_speed} | {p_tier.replace('_', ' ')})",
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Average Centipawn Loss (Lower = Engine-Like)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_ylabel("Move-Time CV (Lower = Robotic Pacing)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_xlim(0, max_cp)
        ax.set_ylim(0, max_cv)

        ax.legend(
            facecolor=SEC_SURFACE,
            edgecolor=BORDER_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=8,
            loc="upper right",
        )
        fig.tight_layout()
        return fig

    def _build_movetime_figure(self) -> Figure:
        line_color = ACCENT_INTERACTION
        tier_label = "NORMAL"
        score_val = 0.0
        row = self._get_selected_row()
        if row is not None:
            tier_label = str(row.get("risk_tier", "NORMAL"))
            score_val = float(row.get("fraud_risk_score", 0.0))
            line_color = TIER_COLORS.get(tier_label, ACCENT_INTERACTION)

        fig = Figure(figsize=(8.2, 4.7), dpi=100, facecolor=CARD_COLOR)
        ax = fig.add_subplot(111)
        self._style_axis(ax)

        moves_sub = self.last_moves_df
        selected_speed = str(row.get("speed", "")).lower() if row is not None else ""
        if selected_speed and "speed" in moves_sub.columns:
            filtered = moves_sub[moves_sub["speed"].astype(str).str.lower() == selected_speed]
            if not filtered.empty:
                moves_sub = filtered

        times = moves_sub["move_time"].dropna().clip(0, 35)
        bins = np.arange(0, 36, 1)
        counts, edges = np.histogram(times, bins=bins)
        pct = (counts / max(len(times), 1)) * 100.0
        centers = edges[:-1] + 0.5

        speed_suffix = f" - {selected_speed.upper()}" if selected_speed else ""
        ax.plot(centers, pct, color=line_color, linewidth=2.2, label=f"{self.last_username} ({tier_label.replace('_', ' ')})")
        ax.fill_between(centers, pct, color=line_color, alpha=0.18)

        if len(times) > 0:
            med = float(np.median(times))
            ax.axvline(med, color=ACCENT_INTERACTION, linestyle="--", linewidth=1.3, label=f"Median: {med:.1f}s")

        ax.set_title(
            f"Move-Time Distribution{speed_suffix} - {self.last_username} (Score: {score_val:.1f}/100)",
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Seconds Spent per Move (0-35s)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_ylabel("Share of Moves (%)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_xlim(0, 35)
        ax.set_ylim(0, max(float(pct.max()) * 1.2, 5.0))

        ax.legend(
            facecolor=SEC_SURFACE,
            edgecolor=BORDER_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=8,
            loc="upper right",
        )
        fig.tight_layout()
        return fig

    def _build_accuracy_figure(self) -> Figure:
        fig = Figure(figsize=(8.2, 4.7), dpi=100, facecolor=CARD_COLOR)
        ax = fig.add_subplot(111)
        self._style_axis(ax)

        row = self._get_selected_row()
        if row is None:
            return fig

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
            label=f"{self.last_username} ({tier_label.replace('_', ' ')})",
        )
        bars_b = ax.bar(
            x + width / 2,
            baseline_vals,
            width,
            color=ACCENT_INTERACTION,
            alpha=0.78,
            edgecolor=BG_COLOR,
            label=f"Bracket Avg ({str(row.get('speed', '')).upper()})",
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
                fontsize=8.5,
                fontweight="bold",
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
                fontsize=8.5,
            )

        ax.set_title(
            f"Accuracy vs. Bracket Baseline - {self.last_username} ({str(row.get('speed', '')).upper()})",
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=10,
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
            fontsize=7.5,
        )

        ax.legend(
            facecolor=SEC_SURFACE,
            edgecolor=BORDER_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=8,
            loc="upper right",
        )
        fig.tight_layout()
        return fig

    def _build_temporal_figure(self) -> Figure:
        fig = Figure(figsize=(8.2, 4.7), dpi=100, facecolor=CARD_COLOR)
        row = self._get_selected_row()
        if row is None:
            return fig

        # Fall back to a pool with sufficient history only if the selected pool lacks it
        if str(row.get("temporal_status")) != "SUFFICIENT_HISTORY":
            suff = self.last_result_df[self.last_result_df["temporal_status"] == "SUFFICIENT_HISTORY"]
            if not suff.empty:
                row = suff.iloc[0]

        speed_lbl = str(row.get("speed", "")).upper()

        if str(row.get("temporal_status")) != "SUFFICIENT_HISTORY":
            ax = fig.add_subplot(111)
            self._style_axis(ax)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            min_req = cp.MIN_HISTORY_GAMES + cp.MIN_RECENT_GAMES
            msg = (
                f"INSUFFICIENT HISTORY FOR SELF-BASELINE ({speed_lbl})\n\n"
                f"Games found in {speed_lbl}: {int(row.get('games_analyzed', 0))} "
                f"(Minimum required: {min_req} = {cp.MIN_HISTORY_GAMES} historical + {cp.MIN_RECENT_GAMES} recent)\n"
                "Increase 'Games' to 30-50 and click Analyze Player again to evaluate temporal shifts."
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
        b1_h = ax1.bar(x1 - w / 2, hist_acc, w, color=TEXT_SECONDARY, alpha=0.72, edgecolor=BG_COLOR, label=f"Historical ({n_hist}g)")
        b1_r = ax1.bar(x1 + w / 2, rec_acc, w, color=rec_color, edgecolor=BG_COLOR, label=f"Recent ({n_rec}g)")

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

        other_labels = ["Avg CP Loss", "Move Time (s)", "Time CV (x10)"]
        h_cv = float(row["historical_time_cv"] if pd.notna(row["historical_time_cv"]) else 0.0)
        r_cv = float(row["recent_time_cv"] if pd.notna(row["recent_time_cv"]) else 0.0)

        hist_other = [float(row["historical_cp_loss"] or 0.0), float(row["historical_avg_move_time"] or 0.0), h_cv * 10.0]
        rec_other = [float(row["recent_cp_loss"] or 0.0), float(row["recent_avg_move_time"] or 0.0), r_cv * 10.0]
        hist_disp = [f"{hist_other[0]:.1f}", f"{hist_other[1]:.2f}s", f"{h_cv:.3f}"]
        rec_disp = [f"{rec_other[0]:.1f}", f"{rec_other[1]:.2f}s", f"{r_cv:.3f}"]

        x2 = np.arange(len(other_labels))
        b2_h = ax2.bar(x2 - w / 2, hist_other, w, color=TEXT_SECONDARY, alpha=0.72, edgecolor=BG_COLOR, label="Historical")
        b2_r = ax2.bar(x2 + w / 2, rec_other, w, color=rec_color, edgecolor=BG_COLOR, label="Recent")

        pad2 = max(hist_other + rec_other + [10.0]) * 0.025
        for bar, txt in zip(b2_h, hist_disp):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + pad2, txt, ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=8)
        for bar, txt in zip(b2_r, rec_disp):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + pad2, txt, ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=8)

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
            y=0.97,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        return fig

    def open_player_charts(self):
        if self.last_moves_df is None or self.last_moves_df.empty or not self.last_username:
            messagebox.showinfo("No Data", "Analyze a player first to view their charts.")
            return

        win = tk.Toplevel(self.root)
        win.title(f"Player Diagnostics - {self.last_username}")
        win.geometry("860x560")
        win.minsize(700, 460)
        win.configure(bg=BG_COLOR)

        notebook = ttk.Notebook(win, style="App.TNotebook")
        notebook.pack(fill="both", expand=True, padx=12, pady=12)

        tabs = [
            ("  Signature Quadrant  ", self._build_quadrant_figure),
            ("  Move-Time (0-35s)  ", self._build_movetime_figure),
            ("  Accuracy vs. Bracket  ", self._build_accuracy_figure),
            ("  Self-Baseline (Hist vs. Rec)  ", self._build_temporal_figure),
        ]

        for label, fig_builder in tabs:
            tab_frame = tk.Frame(notebook, bg=BG_COLOR, padx=2, pady=6)
            notebook.add(tab_frame, text=label)
            border = tk.Frame(tab_frame, bg=BORDER_COLOR, padx=1, pady=1)
            border.pack(fill="both", expand=True)
            canvas = FigureCanvasTkAgg(fig_builder(), master=border)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

    # --------------------------------------------------------------------------
    # ACTIONS & BACKGROUND ANALYSIS WORKER
    # --------------------------------------------------------------------------

    def open_dashboard_html(self):
        if not open_file_in_browser(DASHBOARD_HTML):
            messagebox.showwarning("File Not Found", f"Could not find {DASHBOARD_HTML}")

    def start_analysis(self):
        username = self.user_entry.get().strip()
        if not username:
            messagebox.showwarning("Missing Username", "Please enter a Lichess username.")
            return

        try:
            games = max(5, min(100, int(self.games_spin.get())))
        except ValueError:
            games = 30

        self.run_btn.config(state="disabled")
        self.chart_btn.config(state="disabled")
        self.notebook.select(self.tab_overview)
        self._set_status(f"Fetching up to {games} games for '{username}' and running Stockfish...", mode="running")
        self._render_empty_state(
            title=f"Analyzing '{username}'...",
            subtitle="Downloading Lichess games, running Stockfish move evaluations, and computing peer + self-baseline metrics.",
            accent=ACCENT_INTERACTION,
        )

        threading.Thread(target=self._run_worker, args=(username, games), daemon=True).start()

    def _run_worker(self, username: str, games: int):
        try:
            engine_full_path = cp.resolve_stockfish_path()
            baseline_full_path = cp.BASELINE_JSON
            out_csv_full_path = cp.OUT_CUSTOM_CSV

            pgn_text = cp.fetch_player_pgn(username, games)
            if not pgn_text.strip():
                self.root.after(0, self._on_error, f"No games returned for '{username}'.")
                return

            rows = cp.extract_player_moves(
                pgn_text,
                username,
                games,
                engine=None,
                stockfish_path=engine_full_path,
            )

            if not rows:
                self.root.after(0, self._on_error, f"No scorable moves found for '{username}'.")
                return

            moves_df = pd.DataFrame(rows)
            baseline_df = cp.load_baseline_df(baseline_full_path)
            result_df = cp.score_custom_moves(moves_df, baseline_df)

            if result_df.empty:
                self.root.after(
                    0,
                    self._on_error,
                    f"No speed pool reached the minimum of {cp.MIN_EVALUATED_MOVES} evaluated moves for '{username}'.",
                )
                return

            cp.save_custom_player_result(result_df, out_csv_full_path)

            self.root.after(0, self._on_success, username, moves_df, result_df)

        except Exception as exc:
            self.root.after(0, self._on_error, str(exc))

    def _on_success(self, username: str, moves_df: pd.DataFrame, result_df: pd.DataFrame):
        self.last_username = username
        self.last_moves_df = moves_df
        self.last_result_df = result_df
        self.selected_pool_idx = 0
        self.run_btn.config(state="normal")
        self.chart_btn.config(state="normal")
        self._set_status(
            f"Completed analysis for '{username}' ({len(moves_df)} moves across {len(result_df)} pool(s)).",
            mode="success",
        )
        self._render_overview_results()
        self._render_embedded_charts()

    def _on_error(self, message: str):
        self.run_btn.config(state="normal")
        self.chart_btn.config(state="disabled")
        self._set_status("Analysis failed.", mode="error")
        self._render_empty_state(
            title="Analysis Error",
            subtitle=message,
            accent=TIER_COLORS["HIGH_RISK"],
        )
        self._render_chart_placeholders()


def main():
    root = tk.Tk()
    PlayerCheckerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()