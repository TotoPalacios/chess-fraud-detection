/* FairPlay Studio interactive controller (zero-build vanilla JS, offline safe). */

(function () {
  "use strict";

  const THEME_KEY = "fairplay_studio_theme";
  const CONTACT_KEY = "fairplay_studio_contact";
  const PLATFORM_KEY = "fairplay_studio_platform";
  const RECENT_KEY = "fairplay_recent_scans_v1";
  const SAFE_URL_RE = /^https:\/\/(lichess\.org|www\.chess\.com|chess\.com)\//i;
  const HANDLE_RE = /^[a-zA-Z0-9_-]{2,32}$/;

  const state = {
    view: "audit",
    platform: "chesscom",
    period: "12m",
    timeControls: new Set(["ultrabullet", "bullet", "blitz", "rapid", "classical", "daily"]),
    closureFilter: "all",
    lossesOnly: false,
    auditSearch: "",
    auditResult: null,
    samplePlatform: "chesscom",
    selectedRowKeys: new Set(),
    lastCheckedRowIdx: null,
    lastScannedHandle: "",
    scanController: null,
    inputTab: "paste",
    perspective: "white",
    currentGame: null,
    selectedMoveIdx: 0,
    hosCategory: "All",
    hosSearch: "",
    hosSort: "oldest",
    hosGlobe: null,
    hosObserver: null,
    hosVisibleItems: [],
    hosActiveIdx: -1,
    hosLastActiveIdx: -1,
    hosUserIntent: false,
    hosScrollRaf: 0,
    hosManualScrollY: null,
    capabilities: { stockfish_available: false, mode: "zero_stockfish" }
  };

  function normalizeSearchText(str) {
    return String(str || "")
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]+/gu, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function matchesForgivingSearch(haystack, query) {
    const q = normalizeSearchText(query);
    if (!q) return true;
    const h = normalizeSearchText(haystack);
    return q.split(" ").every((tok) => h.includes(tok));
  }

  function el(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    return String(str === null || str === undefined ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeExternalUrl(url) {
    const s = String(url || "").trim();
    return SAFE_URL_RE.test(s) ? s : "";
  }

  function safeHttpsUrl(url) {
    const s = String(url || "").trim();
    return /^https:\/\//i.test(s) ? s : "";
  }

  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    try { localStorage.setItem(THEME_KEY, t); } catch (_err) { /* ignore */ }
    const toggleBtn = el("themeToggle");
    if (toggleBtn) {
      toggleBtn.setAttribute("aria-label", t === "light" ? "Switch to dark theme" : "Switch to light theme");
    }
    const icon = el("themeIcon");
    if (icon) {
      icon.innerHTML = t === "light"
        ? '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>'
        : '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>';
    }
  }

  function toggleThemeAnimated(triggerEl) {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "dark" ? "light" : "dark";
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced || typeof document.startViewTransition !== "function") {
      applyTheme(next);
      return;
    }
    if (triggerEl) {
      const rect = triggerEl.getBoundingClientRect();
      document.documentElement.style.setProperty("--vt-x", `${Math.round(rect.left + rect.width / 2)}px`);
      document.documentElement.style.setProperty("--vt-y", `${Math.round(rect.top + rect.height / 2)}px`);
    }
    document.startViewTransition(() => applyTheme(next));
  }

  function switchView(view, updateHash = true) {
    const allowed = new Set(["audit", "analyzer", "cheatmeter", "hallofshame", "showcase"]);
    const target = allowed.has(view) ? view : "audit";
    state.view = target;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.setAttribute("aria-selected", btn.dataset.view === target ? "true" : "false");
    });
    document.querySelectorAll(".view-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `view-${target}`);
    });
    if (target === "cheatmeter") {
      animateCheatMeterDonut();
    }
    if (target === "hallofshame" && state.hosGlobe) {
      requestAnimationFrame(() => {
        state.hosGlobe.resize();
        const cur = state.hosActiveIdx >= 0 ? (state.hosVisibleItems[state.hosActiveIdx] || null) : null;
        state.hosGlobe.focusEntry(cur, state.hosActiveIdx, state.hosVisibleItems.length, true);
      });
    }
    if (updateHash && history && history.replaceState) {
      history.replaceState(null, "", `#${target}`);
    }
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function refreshCacheStats() {
    const count = window.ChessAuditClient.getCacheCount();
    el("cacheStats").textContent = `${count} cached profile${count === 1 ? "" : "s"}`;
  }

  async function detectCapabilities() {
    if (location.protocol === "file:") return;
    try {
      const resp = await fetch("/api/capabilities", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      state.capabilities = data;
      const badge = el("runtimeBadge");
      if (data.stockfish_available) {
        badge.textContent = "Local Stockfish Connected";
        badge.classList.add("engine-on");
      } else {
        badge.textContent = "Zero-Stockfish Mode";
        badge.classList.remove("engine-on");
      }
    } catch (_err) {
      /* Static hosting or offline file mode */
    }
  }

  /* ================= VIEW 1: OPPONENT BAN AUDIT ================= */

  function renderWdlBar(label, wdl, scorePct) {
    const total = (wdl.win || 0) + (wdl.draw || 0) + (wdl.loss || 0);
    const wp = total ? (wdl.win / total) * 100 : 0;
    const dp = total ? (wdl.draw / total) * 100 : 0;
    const lp = total ? (wdl.loss / total) * 100 : 0;
    const scoreTxt = scorePct === null || scorePct === undefined ? "-" : `${scorePct.toFixed(1)}%`;
    return `
      <div class="wdl-row">
        <span class="wdl-label">${escapeHtml(label)}</span>
        <div class="wdl-track" role="img" aria-label="${escapeHtml(label)}: ${wdl.win} wins, ${wdl.draw} draws, ${wdl.loss} losses">
          <div class="wdl-w" style="width:${wp.toFixed(1)}%"></div>
          <div class="wdl-d" style="width:${dp.toFixed(1)}%"></div>
          <div class="wdl-l" style="width:${lp.toFixed(1)}%"></div>
        </div>
        <span class="wdl-nums">${wdl.win}-${wdl.draw}-${wdl.loss} (${scoreTxt})</span>
      </div>
    `;
  }

  function renderAuditResults() {
    const res = state.auditResult;
    if (!res) return;

    el("auditInitialEmpty").style.display = "none";
    el("sampleUnavailablePanel").style.display = "none";
    el("auditResultsWrap").style.display = "block";
    const banner = el("sampleReportBanner");
    if (banner) {
      banner.style.display = res.isSample && res.sampleMeta ? "flex" : "none";
      if (res.isSample && res.sampleMeta) {
        el("sampleReportMeta").textContent = `${res.username} (${res.platform === "chesscom" ? "Chess.com" : "Lichess"}) | As of ${res.sampleMeta.asOfDate} | ${res.sampleMeta.windowLabel}`;
        document.querySelectorAll("[data-sample-platform]").forEach((btn) => {
          btn.setAttribute("aria-pressed", btn.dataset.samplePlatform === res.platform ? "true" : "false");
        });
      }
    }

    const sum = res.summary;
    const fpOpps = new Set();
    for (const r of sum.rows || []) {
      if (r.closure_category === "fair_play") {
        fpOpps.add(`${r.platform}|${String(r.opponent || "").toLowerCase()}`);
      }
    }
    const fpOppCount = fpOpps.size;
    const fpGames = sum.gamesVsFairPlay || 0;
    const abuseGames = sum.gamesVsAbuse || 0;
    const bWdl = sum.bannedWdl || { win: 0, draw: 0, loss: 0 };

    const headlineEl = el("auditSummaryHeadline");
    if (headlineEl) {
      headlineEl.innerHTML = fpOppCount > 0
        ? `FOUND <span class="signal-num">${fpOppCount}</span> FAIR-PLAY BANNED OPPONENT${fpOppCount === 1 ? "" : "S"}`
        : `NO <span class="signal-num">FAIR-PLAY</span> BANS FOUND IN WINDOW`;
    }
    const badgeEl = el("auditFinishBadge");
    if (badgeEl) {
      badgeEl.textContent = res.isSample ? "SAMPLE REPORT" : "FINISHED";
      badgeEl.className = res.isSample ? "badge badge-elevated mono" : "badge badge-low mono";
    }
    const metaEl = el("auditFinishMeta");
    if (metaEl) {
      metaEl.textContent = `${res.username} · ${sum.totalGamesScanned.toLocaleString("en-US")} games scanned`;
    }

    el("kpiFairPlayOpponents").textContent = String(fpOppCount);
    el("kpiFairPlayGamesSub").textContent = `${fpGames} fair-play game${fpGames === 1 ? "" : "s"}`;
    el("kpiBannedGames").textContent = String(sum.gamesVsBanned);
    el("kpiBannedSub").textContent = `${sum.uniqueBannedOpponents} unique opponent${sum.uniqueBannedOpponents === 1 ? "" : "s"}`;
    el("kpiOtherClosures").textContent = String(abuseGames);
    el("kpiBannedWdl").textContent = `${bWdl.win}-${bWdl.draw}-${bWdl.loss}`;
    el("kpiRatingLost").textContent = sum.ratingPointsLost > 0 ? `-${sum.ratingPointsLost}` : "0";
    el("kpiNetDelta").textContent = `Net delta: ${sum.netRatingDelta > 0 ? "+" : ""}${sum.netRatingDelta}`;
    const bScoreTxt = sum.bannedScorePct !== null ? `${sum.bannedScorePct.toFixed(1)}%` : "-";
    el("kpiUsualScore").textContent = `Score ${bScoreTxt} vs usual ${sum.usualScorePct.toFixed(1)}%`;

    el("auditSubjectLabel").textContent = `${res.platform === "chesscom" ? "Chess.com" : "Lichess"} handle ${res.username} (${res.cacheHits || 0} cached profile hits)${res.isSample ? " - precomputed sample dataset" : ""}`;

    el("wdlBars").innerHTML =
      renderWdlBar("Usual Score (all)", sum.usualWdl, sum.usualScorePct) +
      renderWdlBar("vs. Closed Accounts", sum.bannedWdl, sum.bannedScorePct);

    const sig = res.behavioralSignals || {};
    const tags = [];
    if (sig.longestWinStreak !== undefined) {
      tags.push(`<span class="signal-tag">Max win streak: <strong class="mono">${sig.longestWinStreak}</strong></span>`);
    }
    if (sig.maxRatingSpike30d !== undefined) {
      tags.push(`<span class="signal-tag">Peak 30d climb: <strong class="mono">+${sig.maxRatingSpike30d} Elo</strong></span>`);
    }
    if (sig.accountAgeDays !== null && sig.accountAgeDays !== undefined) {
      tags.push(`<span class="signal-tag">Account age: <strong class="mono">${sig.accountAgeDays}d</strong></span>`);
    }
    (sig.flags || []).forEach((f) => {
      tags.push(`<span class="signal-flag">${escapeHtml(f)}</span>`);
    });
    el("behavioralSignalsStrip").innerHTML = tags.join("") || '<span class="signal-tag">No extreme rating spikes or streak flags detected.</span>';

    renderAuditTableRows();
    playFinishLottieOnce(false);
  }

  function filteredAuditRows() {
    const res = state.auditResult;
    if (!res) return [];
    return res.summary.rows.filter((r) => {
      if (state.closureFilter !== "all" && r.closure_category !== state.closureFilter) return false;
      if (state.lossesOnly && r.result !== "loss") return false;
      if (state.auditSearch && !matchesForgivingSearch(`${r.opponent || ""} ${r.speed || ""} ${r.closure_reason || ""}`, state.auditSearch)) return false;
      return true;
    });
  }

  function rowSelectionKey(r, idx) {
    return `${r.platform || ""}:${r.date || ""}:${r.opponent || ""}:${r.game_url || idx}`;
  }

  function updateSelectionToolbar() {
    const bar = el("selectionToolbar");
    const badge = el("selectionStackBadge");
    const count = state.selectedRowKeys.size;
    if (badge) badge.textContent = `${count} selected`;
    if (bar) bar.hidden = count === 0;
  }

  function renderAuditTableRows() {
    const rows = filteredAuditRows();
    const tbody = el("auditTableBody");
    const emptyEl = el("auditEmptyFiltered");
    const countEl = el("auditMatchCount");
    if (countEl) countEl.textContent = `${rows.length} row${rows.length === 1 ? "" : "s"}`;

    if (!rows.length) {
      tbody.innerHTML = "";
      emptyEl.style.display = "block";
      const selAll = el("auditSelectAll");
      if (selAll) selAll.checked = false;
      updateSelectionToolbar();
      return;
    }
    emptyEl.style.display = "none";

    tbody.innerHTML = rows.map((r, idx) => {
      const rKey = rowSelectionKey(r, idx);
      const checked = state.selectedRowKeys.has(rKey) ? " checked" : "";
      const clsBadge = r.closure_category === "fair_play"
        ? `<span class="badge badge-fairplay"><svg class="ui-icon" width="12" height="12" aria-hidden="true"><use href="#sprite-verdict-seal"/></svg> Fair-play</span>`
        : `<span class="badge badge-abuse"><svg class="ui-icon" width="12" height="12" aria-hidden="true"><use href="#sprite-warning-flag"/></svg> ${escapeHtml(r.closure_reason || "Closed")}</span>`;
      const deltaNum = typeof r.rating_delta === "number" ? r.rating_delta : null;
      const deltaHtml = deltaNum === null
        ? "-"
        : `<span class="mono ${deltaNum < 0 ? "delta-neg" : deltaNum > 0 ? "delta-pos" : ""}">${deltaNum > 0 ? "+" : ""}${deltaNum}</span>`;
      const ratingsTxt = `${r.player_rating ?? "?"} vs ${r.opponent_rating ?? "?"}`;
      const oppSafeUrl = r.platform === "chesscom"
        ? `https://www.chess.com/member/${encodeURIComponent(r.opponent)}`
        : r.platform === "lichess"
          ? `https://lichess.org/@/${encodeURIComponent(r.opponent)}`
          : "";
      const oppHtml = oppSafeUrl && !state.auditResult.isSample
        ? `<a href="${escapeHtml(oppSafeUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(r.opponent)}</a>`
        : `<span>${escapeHtml(r.opponent)}</span>`;

      return `
        <tr>
          <td><input type="checkbox" class="audit-row-cb" data-row-idx="${idx}" data-row-key="${escapeHtml(rKey)}" aria-label="Select game vs ${escapeHtml(r.opponent)}"${checked}></td>
          <td class="mono nowrap">${escapeHtml(r.date || "-")}</td>
          <td class="nowrap">${oppHtml}</td>
          <td style="text-transform:capitalize;">${escapeHtml(r.speed || "-")}</td>
          <td>${clsBadge}</td>
          <td style="text-transform:capitalize;">${escapeHtml(r.result || "-")}</td>
          <td class="mono nowrap">${escapeHtml(ratingsTxt)}</td>
          <td class="nowrap">${deltaHtml}</td>
          <td class="nowrap"><button type="button" class="btn btn-sm btn-ghost" data-analyze-idx="${idx}">Analyze game</button></td>
        </tr>
      `;
    }).join("");

    tbody.querySelectorAll("[data-analyze-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const row = rows[Number(btn.dataset.analyzeIdx)];
        handoffGameToAnalyzer(row);
      });
    });

    const cbs = Array.from(tbody.querySelectorAll(".audit-row-cb"));
    cbs.forEach((cb) => {
      cb.addEventListener("click", (evt) => {
        const idx = Number(cb.dataset.rowIdx);
        if (evt.shiftKey && state.lastCheckedRowIdx !== null) {
          const lo = Math.min(state.lastCheckedRowIdx, idx);
          const hi = Math.max(state.lastCheckedRowIdx, idx);
          for (let i = lo; i <= hi; i++) {
            const k = cbs[i].dataset.rowKey;
            if (cb.checked) state.selectedRowKeys.add(k);
            else state.selectedRowKeys.delete(k);
            cbs[i].checked = cb.checked;
          }
        } else {
          if (cb.checked) state.selectedRowKeys.add(cb.dataset.rowKey);
          else state.selectedRowKeys.delete(cb.dataset.rowKey);
        }
        state.lastCheckedRowIdx = idx;
        const selAll = el("auditSelectAll");
        if (selAll) selAll.checked = cbs.length > 0 && cbs.every((c) => c.checked);
        updateSelectionToolbar();
      });
    });

    const selAll = el("auditSelectAll");
    if (selAll) selAll.checked = cbs.length > 0 && cbs.every((c) => c.checked);
    updateSelectionToolbar();
  }

  function loadSampleAudit() {
    const d = window.SHOWCASE_DATA;
    const rows = d.sampleAuditRows;
    const fp = rows.filter((r) => r.closure_category === "fair_play").length;
    const ab = rows.filter((r) => r.closure_category === "abuse_or_tos").length;
    const bw = rows.filter((r) => r.result === "win").length;
    const bd = rows.filter((r) => r.result === "draw").length;
    const bl = rows.filter((r) => r.result === "loss").length;
    const lost = rows.reduce((acc, r) => acc + (r.rating_delta < 0 ? Math.abs(r.rating_delta) : 0), 0);
    const net = rows.reduce((acc, r) => acc + (r.rating_delta || 0), 0);

    state.auditResult = {
      platform: d.sampleAuditMeta.platform,
      username: d.sampleAuditMeta.username,
      cacheHits: 0,
      isSample: true,
      behavioralSignals: d.sampleAuditMeta.behavioralSignals,
      summary: {
        totalGamesScanned: d.sampleAuditMeta.totalGamesScanned,
        usualWdl: d.sampleAuditMeta.usualWdl,
        usualScorePct: d.sampleAuditMeta.usualScorePct,
        uniqueBannedOpponents: rows.length,
        gamesVsBanned: rows.length,
        gamesVsFairPlay: fp,
        gamesVsAbuse: ab,
        bannedWdl: { win: bw, draw: bd, loss: bl },
        bannedScorePct: Math.round(((bw + 0.5 * bd) / rows.length) * 1000) / 10,
        ratingPointsLost: lost,
        netRatingDelta: net,
        rows
      }
    };
    el("auditStatus").textContent = "Loaded sample audit with 7 closed opponents across 280 games.";
    el("auditStatus").className = "status-msg";
    renderAuditResults();
  }

  function loadRealSampleAudit(platform) {
    const snap = window.SAMPLE_AUDIT_DATA;
    if (!snap || !snap.accounts) {
      loadSampleAudit();
      return;
    }
    const key = platform === "lichess" ? "lichess" : "chesscom";
    state.samplePlatform = key;
    const acct = snap.accounts[key];
    if (!acct || acct.available === false) {
      el("auditInitialEmpty").style.display = "none";
      el("auditResultsWrap").style.display = "none";
      el("sampleUnavailablePanel").style.display = "block";
      el("sampleUnavailableTitle").textContent = `${acct ? acct.username : key} snapshot unavailable`;
      const warn = acct && Array.isArray(acct.warnings) && acct.warnings.length
        ? acct.warnings.join(" ")
        : "API snapshot unavailable. No stats were fabricated.";
      el("sampleUnavailableWarning").textContent = warn;
      el("auditStatus").textContent = warn;
      el("auditStatus").className = "status-msg error";
      return;
    }

    state.auditResult = {
      platform: acct.platform,
      username: acct.username,
      cacheHits: acct.cacheHits || 0,
      isSample: true,
      sampleMeta: {
        asOfDate: snap.asOfDate,
        windowLabel: snap.windowLabel || "last 3 months"
      },
      behavioralSignals: acct.behavioralSignals,
      summary: acct.summary
    };
    const warnSuffix = Array.isArray(acct.warnings) && acct.warnings.length ? ` Note: ${acct.warnings[0]}` : "";
    el("auditStatus").textContent = `Loaded ${acct.username} (${snap.windowLabel}, as of ${snap.asOfDate}).${warnSuffix}`;
    el("auditStatus").className = "status-msg";
    renderAuditResults();
  }

  function setScanStep(activeStep) {
    const order = ["profile", "archives", "opponents", "summary"];
    const activeIdx = order.indexOf(activeStep);
    document.querySelectorAll("#scanStepper .step-item").forEach((li) => {
      const idx = order.indexOf(li.dataset.step);
      li.classList.toggle("is-done", activeIdx > idx || activeStep === "done");
      li.classList.toggle("is-active", idx === activeIdx && activeStep !== "done");
    });
  }

  function validateUsernameInput(showEmptyError = false) {
    const input = el("auditUsername");
    const fb = el("usernameFeedback");
    const val = input.value.trim();
    if (!val) {
      input.classList.remove("is-valid");
      input.classList.toggle("is-invalid", showEmptyError);
      fb.textContent = showEmptyError ? "Enter a Chess.com or Lichess username to scan." : "";
      fb.className = showEmptyError ? "inline-feedback is-error" : "inline-feedback";
      return false;
    }
    if (!HANDLE_RE.test(val)) {
      input.classList.remove("is-valid");
      input.classList.add("is-invalid");
      fb.textContent = "Handles use 2-32 letters, numbers, underscores, or hyphens.";
      fb.className = "inline-feedback is-error";
      return false;
    }
    input.classList.remove("is-invalid");
    input.classList.add("is-valid");
    fb.textContent = `Ready to scan ${val} on ${state.platform === "chesscom" ? "Chess.com" : "Lichess"}`;
    fb.className = "inline-feedback is-valid";
    return true;
  }

  function updateFilterStackBadge() {
    const badge = el("activeFilterStack");
    const tcFb = el("tcFeedback");
    const missing = 6 - state.timeControls.size;
    if (tcFb) {
      tcFb.textContent = state.timeControls.size === 0 ? "Select at least one time control." : "";
      tcFb.className = state.timeControls.size === 0 ? "inline-feedback is-error" : "inline-feedback";
    }
    if (badge) {
      if (missing > 0) {
        badge.style.display = "inline-flex";
        badge.textContent = `${state.timeControls.size}/6 speeds`;
      } else {
        badge.style.display = "none";
      }
    }
  }

  function loadRecentScans() {
    try {
      const raw = localStorage.getItem(RECENT_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr) ? arr.slice(0, 5) : [];
    } catch (_err) {
      return [];
    }
  }

  function saveRecentScan(entry) {
    try {
      const list = loadRecentScans().filter(
        (x) => !(x.platform === entry.platform && String(x.username || "").toLowerCase() === String(entry.username || "").toLowerCase())
      );
      list.unshift(entry);
      localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 5)));
    } catch (_err) {
      /* Ignore storage quota errors */
    }
    renderRecentScans();
  }

  function renderRecentScans() {
    const bar = el("recentScansBar");
    if (!bar) return;
    const list = loadRecentScans();
    if (!list.length) {
      bar.style.display = "none";
      return;
    }
    bar.style.display = "flex";
    bar.innerHTML = `<span>Recent:</span>` + list.map((item, idx) =>
      `<button type="button" class="recent-chip" data-recent-idx="${idx}">${escapeHtml(item.username)} (${item.platform === "chesscom" ? "CC" : "Li"}, ${item.games}g)</button>`
    ).join("");
    bar.querySelectorAll("[data-recent-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = list[Number(btn.dataset.recentIdx)];
        if (!item) return;
        state.platform = item.platform;
        document.querySelectorAll("[data-platform]").forEach((b) => {
          b.setAttribute("aria-pressed", b.dataset.platform === item.platform ? "true" : "false");
        });
        el("auditUsername").value = item.username;
        validateUsernameInput();
        el("auditUsername").focus();
      });
    });
  }

  let finishLottieAnim = null;

  function playFinishLottieOnce(forceRestart = false) {
    const host = el("finishLottieHost");
    if (!host) return;
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const pkg = window.FAIRPLAY_FINISH_LOTTIE;
    if (reduced || !window.lottie || !pkg || !pkg.animation) {
      if (finishLottieAnim) {
        try { finishLottieAnim.destroy(); } catch (_err) { /* ignore */ }
        finishLottieAnim = null;
      }
      host.innerHTML = `<svg class="finish-lottie-fallback" width="28" height="34" aria-hidden="true"><use href="#sprite-king"/></svg>`;
      return;
    }
    if (finishLottieAnim && !forceRestart) {
      return;
    }
    if (finishLottieAnim) {
      try { finishLottieAnim.destroy(); } catch (_err) { /* ignore */ }
      finishLottieAnim = null;
    }
    host.innerHTML = "";
    const meta = (pkg.manifest && pkg.manifest.animations && pkg.manifest.animations[0]) || {};
    finishLottieAnim = window.lottie.loadAnimation({
      container: host,
      renderer: "svg",
      loop: true,
      autoplay: true,
      animationData: pkg.animation,
      rendererSettings: {
        preserveAspectRatio: "xMidYMid slice"
      }
    });
    finishLottieAnim.setSpeed(0.45);
    if (meta.direction === -1) {
      finishLottieAnim.setDirection(-1);
    }
  }

  function scrollToAuditSummary() {
    const section = el("auditSummarySection");
    if (!section) return;
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    section.scrollIntoView({ behavior: reduced ? "instant" : "smooth", block: "start" });
  }

  async function startLiveScan(evt) {
    evt.preventDefault();
    if (!validateUsernameInput(true)) return;
    const username = el("auditUsername").value.trim();
    if (state.timeControls.size === 0) {
      updateFilterStackBadge();
      el("auditStatus").textContent = "Select at least one time control before scanning.";
      el("auditStatus").className = "status-msg error";
      return;
    }

    if (state.scanController) state.scanController.stop();
    const ctrl = window.ChessAuditClient.createScanController();
    state.scanController = ctrl;
    state.selectedRowKeys.clear();
    state.lastCheckedRowIdx = null;
    updateSelectionToolbar();

    el("scanProgress").classList.add("active");
    el("auditSkeleton").style.display = "grid";
    el("auditResultsWrap").style.display = "none";
    el("auditInitialEmpty").style.display = "none";
    el("sampleUnavailablePanel").style.display = "none";
    el("startScanBtn").disabled = true;
    el("pauseScanBtn").textContent = "Pause";
    el("exportPartialBtn").disabled = true;
    el("exportPartialBtn").textContent = "Export partial CSV";
    el("auditStatus").textContent = "";
    el("auditStatus").className = "status-msg";
    el("progressFill").style.transform = "scaleX(0.06)";
    el("progressTelemetry").style.display = "none";
    el("progressLiveNote").style.display = "none";
    el("progressLiveNote").className = "progress-live-state";
    el("progressRealityNote").style.display = "none";
    setScanStep("profile");

    const pace = {
      oppStartAt: 0,
      lastSampleAt: 0,
      lastUncachedDone: 0,
      ewmaRate: 0,
      pausedAt: 0,
      pausedTotalMs: 0,
      lastThrottleAt: 0,
      rateLimitHits: 0
    };
    state.scanPace = pace;

    const formatEta = (sec) => {
      if (!Number.isFinite(sec) || sec <= 0) return "< 1s left";
      if (sec < 60) return `~${Math.max(1, Math.round(sec))}s left`;
      const mins = Math.round(sec / 60);
      if (mins < 60) return `~${mins}m left`;
      const h = Math.floor(mins / 60);
      const m = mins % 60;
      return m > 0 ? `~${h}h ${m}m left` : `~${h}h left`;
    };

    if (state.platform === "chesscom" && (state.period === "all" || state.period === "3y")) {
      el("progressRealityNote").style.display = "block";
      el("progressRealityNote").textContent =
        "Long Chess.com window selected: Chess.com has no batch opponent API and enforces per-IP rate limits. Expect several minutes on uncached accounts. You can Pause, Stop, or export partial CSV results at any time.";
    }

    try {
      const opts = {
        username,
        period: state.period,
        timeControls: Array.from(state.timeControls),
        contact: el("contactInput").value.trim(),
        useProxy: Boolean(state.capabilities.chesscom_proxy_available),
        onProgress: (info) => {
          const { phase, label, done, total, cached, uncachedDone, uncachedTotal, rateLimitHits, rateLimitedNow } = info;
          el("progressLabel").textContent = label;
          el("progressMeta").textContent = `${Number(done || 0).toLocaleString()} / ${Number(total || 0).toLocaleString()}`;
          const ratio = total > 0 ? Math.min(1, done / total) : 0.08;
          el("progressFill").style.transform = `scaleX(${ratio.toFixed(3)})`;

          const low = String(label || "").toLowerCase();
          if (phase === "opponents" || low.includes("opponent")) {
            setScanStep("opponents");
            const now = performance.now();
            if (!pace.oppStartAt) {
              pace.oppStartAt = now;
              pace.lastSampleAt = now;
              pace.lastUncachedDone = uncachedDone || 0;
            }
            if (rateLimitedNow) pace.lastThrottleAt = now;
            if (typeof rateLimitHits === "number") pace.rateLimitHits = rateLimitHits;

            const uDone = Number(uncachedDone || 0);
            const uTotal = Number(uncachedTotal || 0);
            const cHits = Number(cached || 0);
            const tOpps = Number(total || 0);

            const dtSec = (now - pace.lastSampleAt) / 1000;
            const dDone = uDone - pace.lastUncachedDone;
            if (dtSec >= 0.4 && dDone > 0) {
              const instRate = dDone / dtSec;
              pace.ewmaRate = pace.ewmaRate > 0 ? (0.25 * instRate + 0.75 * pace.ewmaRate) : instRate;
              pace.lastSampleAt = now;
              pace.lastUncachedDone = uDone;
            }

            const cachePct = tOpps > 0 ? Math.round((cHits / tOpps) * 100) : 0;
            el("progressTelemetry").style.display = "flex";
            el("telemetryCount").textContent = cHits > 0
              ? `${Number(done || 0).toLocaleString()} / ${tOpps.toLocaleString()} opponents - ${cHits.toLocaleString()} cached (${cachePct}%)`
              : `${Number(done || 0).toLocaleString()} / ${tOpps.toLocaleString()} opponents - 0 cached`;

            const activeElapsedSec = Math.max(0, (now - pace.oppStartAt - pace.pausedTotalMs) / 1000);
            const throttledRecently = rateLimitedNow || (pace.lastThrottleAt > 0 && now - pace.lastThrottleAt < 6000);
            const remaining = Math.max(0, uTotal - uDone);

            if (uTotal === 0) {
              el("telemetryRate").textContent = "all cached";
              el("telemetryEta").textContent = "0s left";
              el("telemetryEta").className = "telemetry-item mono";
            } else if (uDone >= 8 && activeElapsedSec >= 1.5 && pace.ewmaRate > 0) {
              el("telemetryRate").textContent = `${pace.ewmaRate.toFixed(1)} opp/s`;
              const etaBase = formatEta(remaining / pace.ewmaRate);
              el("telemetryEta").textContent = throttledRecently
                ? `${etaBase} (worst-case if rate-limited)`
                : etaBase;
              el("telemetryEta").className = throttledRecently ? "telemetry-item mono is-warn" : "telemetry-item mono";
            } else {
              el("telemetryRate").textContent = "-- opp/s";
              el("telemetryEta").textContent = "calculating pace...";
              el("telemetryEta").className = "telemetry-item mono";
            }

            const liveNote = el("progressLiveNote");
            liveNote.style.display = "block";
            if (ctrl.isPaused()) {
              liveNote.className = "progress-live-state is-paused";
              liveNote.textContent = "Paused by user - click Resume to continue or export partial results below.";
            } else if (throttledRecently) {
              liveNote.className = "progress-live-state is-throttled";
              liveNote.textContent = `Rate-limited by API (HTTP 429, ${pace.rateLimitHits} hits) - backing off automatically, not frozen.`;
            } else if (state.platform === "lichess") {
              liveNote.className = "progress-live-state";
              liveNote.textContent = "Active - batching up to 300 Lichess accounts per request.";
            } else {
              liveNote.className = "progress-live-state";
              liveNote.textContent = pace.rateLimitHits > 0
                ? `Active - adaptive pacing after ${pace.rateLimitHits} rate-limit hits (live results updating below).`
                : "Active - fetching opponent profiles (live results updating below).";
            }

            if (state.platform === "chesscom" && uTotal > 1000) {
              el("progressRealityNote").style.display = "block";
              el("progressRealityNote").textContent =
                `Large scan (${uTotal.toLocaleString()} uncached opponents): Chess.com has no batch profile API and enforces per-IP rate limits. Expect several minutes (longer if 429-throttled). Use 6m for a quick check, or Pause / Stop and export partial CSV at any time.`;
            }
          } else if (phase === "archives" || low.includes("archive") || low.includes("game")) {
            setScanStep("archives");
          } else if (phase === "profile") {
            setScanStep("profile");
          }
        },
        onStatus: (msg, meta) => {
          el("auditStatus").textContent = msg;
          if (meta && meta.state === "throttled") {
            pace.lastThrottleAt = performance.now();
            if (typeof meta.rateLimitHits === "number") pace.rateLimitHits = meta.rateLimitHits;
            const liveNote = el("progressLiveNote");
            liveNote.style.display = "block";
            liveNote.className = "progress-live-state is-throttled";
            liveNote.textContent = msg;
          }
        },
        onPartialUpdate: (partialGames, cacheHits) => {
          const partialSummary = window.ChessAuditClient.summarizeAudit(partialGames, false);
          state.auditResult = {
            platform: state.platform,
            username,
            cacheHits,
            isSample: false,
            behavioralSignals: null,
            summary: partialSummary
          };
          const partialRows = partialSummary.rows.length;
          const partialBtn = el("exportPartialBtn");
          partialBtn.disabled = partialRows === 0;
          partialBtn.textContent = partialRows > 0 ? `Export partial CSV (${partialRows})` : "Export partial CSV";
          el("auditSkeleton").style.display = "none";
          renderAuditResults();
        }
      };

      const raw = state.platform === "chesscom"
        ? await window.ChessAuditClient.scanChessCom(opts, ctrl)
        : await window.ChessAuditClient.scanLichess(opts, ctrl);

      setScanStep("summary");
      const summaryStart = performance.now();
      const summary = window.ChessAuditClient.summarizeAudit(raw.games, false);
      const summaryMs = Math.round(performance.now() - summaryStart);
      state.lastScannedHandle = raw.username;
      state.auditResult = {
        platform: raw.platform,
        username: raw.username,
        cacheHits: raw.cacheHits,
        isSample: false,
        behavioralSignals: raw.behavioralSignals,
        summary
      };
      el("auditSkeleton").style.display = "none";
      const renderStart = performance.now();
      renderAuditResults();
      const renderMs = Math.round(performance.now() - renderStart);
      refreshCacheStats();
      saveRecentScan({ platform: raw.platform, username: raw.username, games: summary.totalGamesScanned, ts: Date.now() });
      el("progressFill").style.transform = "scaleX(1)";
      setScanStep("done");
      el("progressLabel").textContent = "FINISHED";
      el("telemetryEta").textContent = "done";
      el("telemetryEta").className = "telemetry-item mono";
      el("progressLiveNote").className = "progress-live-state";
      el("progressLiveNote").textContent = "Complete - cached opponent profiles saved for future scans.";
      el("exportPartialBtn").disabled = summary.rows.length === 0;
      el("exportPartialBtn").textContent = summary.rows.length > 0 ? `Export partial CSV (${summary.rows.length})` : "Export partial CSV";
      playFinishLottieOnce(true);
      scrollToAuditSummary();

      const t = raw.timings || {};
      const parseMs = (t.parseMs || 0) + summaryMs;
      const totalMs = (t.totalMs || 0) + summaryMs + renderMs;
      const timingsLog = {
        platform: raw.platform,
        username: raw.username,
        games: summary.totalGamesScanned,
        opponentsChecked: raw.opponentsChecked,
        cacheHits: raw.cacheHits,
        archiveCacheHits: t.archiveCacheHits || 0,
        profileMs: t.profileMs || 0,
        archivesMs: t.archivesMs || 0,
        opponentsMs: t.opponentsMs || 0,
        parseMs,
        renderMs,
        totalMs,
        rateLimitHits: t.rateLimitHits || 0
      };
      console.info("[FairPlay Audit Timings]", timingsLog);
      const fmtSec = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`);
      el("auditStatus").textContent =
        `Scanned ${summary.totalGamesScanned} games in ${fmtSec(totalMs)} ` +
        `(archives ${fmtSec(timingsLog.archivesMs)}, opponents ${fmtSec(timingsLog.opponentsMs)}, ` +
        `parse ${fmtSec(parseMs)}, render ${fmtSec(renderMs)}; ${raw.cacheHits} cached profiles).`;
    } catch (err) {
      el("auditSkeleton").style.display = "none";
      if (err.name === "AbortError") {
        el("auditStatus").textContent = "Scan stopped. Any partial results found so far remain below.";
        el("progressLiveNote").style.display = "block";
        el("progressLiveNote").className = "progress-live-state is-paused";
        el("progressLiveNote").textContent = "Stopped by user - partial results remain accessible below.";
      } else {
        el("auditStatus").textContent = `Scan failed: ${err.message}`;
        el("auditStatus").className = "status-msg error";
      }
    } finally {
      el("startScanBtn").disabled = false;
      state.scanController = null;
      state.scanPace = null;
    }
  }

  /* ================= VIEW 2: GAME ANALYZER ================= */

  function handoffGameToAnalyzer(row) {
    if (row.showcase_id) {
      const found = window.SHOWCASE_DATA.games.find((g) => g.id === row.showcase_id);
      if (found) {
        switchView("analyzer");
        renderAnalyzedGame(found);
        el("analyzerStatus").textContent = `Loaded precomputed showcase for ${row.opponent}.`;
        return;
      }
    }
    switchView("analyzer");
    if (row.pgn) {
      el("pgnInput").value = row.pgn;
      state.perspective = row.perspective === "black" ? "black" : "white";
      syncPerspectiveButtons();
      analyzePgnInput(row.pgn);
    } else if (row.game_url) {
      el("gameUrlInput").value = row.game_url;
      setInputTab("url");
      el("analyzerStatus").textContent = "Game handed off. Click Analyze Game to load or paste its PGN.";
    }
  }

  function syncPerspectiveButtons() {
    document.querySelectorAll("[data-side]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.side === state.perspective ? "true" : "false");
    });
  }

  function setInputTab(tab) {
    state.inputTab = tab;
    document.querySelectorAll("[data-input-tab]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.inputTab === tab ? "true" : "false");
    });
    el("inputPanePaste").style.display = tab === "paste" ? "block" : "none";
    el("inputPaneUpload").style.display = tab === "upload" ? "block" : "none";
    el("inputPaneUrl").style.display = tab === "url" ? "block" : "none";
  }

  function parsePgnPreviewLocal(pgnText, perspective) {
    /* shortcut: lightweight regex PGN parser for pure static GitHub Pages mode;
       upgrade trigger: use full python-chess parsing via src/web_server.py whenever hosted locally */
    const header = (k) => {
      const m = new RegExp(`\\[${k}\\s+"([^"]*)"\\]`).exec(pgnText);
      return m ? m[1] : "";
    };
    const white = header("White") || "White";
    const black = header("Black") || "Black";
    const whiteElo = parseInt(header("WhiteElo"), 10) || null;
    const blackElo = parseInt(header("BlackElo"), 10) || null;
    const tc = header("TimeControl") || "Unknown";
    const site = header("Site") || "";
    const inc = tc.includes("+") ? parseFloat(tc.split("+")[1]) || 0 : 0;

    const body = pgnText.replace(/\[[^\]]*\]\s*/g, "").replace(/\r?\n/g, " ");
    const tokens = body.match(/\{[^}]*\}|\d+\.+\s*|[^\s{}]+/g) || [];
    const moves = [];
    let ply = 0;
    let prevClk = { white: null, black: null };
    let lastMove = null;
    let hasClocks = false;
    const times = [];

    for (const tok of tokens) {
      if (tok.startsWith("{")) {
        const cm = /\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]/.exec(tok);
        if (cm && lastMove) {
          hasClocks = true;
          const sec = parseInt(cm[1], 10) * 3600 + parseInt(cm[2], 10) * 60 + parseFloat(cm[3]);
          lastMove.clock_seconds = Math.round(sec * 10) / 10;
          const sideKey = lastMove.ply % 2 === 1 ? "white" : "black";
          if (prevClk[sideKey] !== null) {
            const elapsed = Math.max(0, prevClk[sideKey] + inc - sec);
            lastMove.move_time = Math.round(elapsed * 10) / 10;
            if (sideKey === perspective) times.push(lastMove.move_time);
          }
          prevClk[sideKey] = sec;
        }
        continue;
      }
      if (/^\d+\./.test(tok) || /^(1-0|0-1|1\/2-1\/2|\*)$/.test(tok)) continue;
      ply += 1;
      const mv = {
        ply,
        move_number: Math.floor((ply + 1) / 2),
        san: tok,
        clock_seconds: null,
        move_time: null,
        engine_closeness: null,
        rarity: "Not scored",
        wp_loss: null,
        best_cp: null,
        multipv_gap_cp: null,
        is_top1: false,
        is_forced: false
      };
      lastMove = mv;
      const isWhitePly = ply % 2 === 1;
      if ((perspective === "white" && isWhitePly) || (perspective === "black" && !isWhitePly)) {
        moves.push(mv);
      }
    }

    if (!moves.length) {
      throw new Error("No chess moves found in PGN text.");
    }

    let avgT = null;
    let timeCv = null;
    if (times.length >= 2) {
      avgT = Math.round((times.reduce((a, b) => a + b, 0) / times.length) * 10) / 10;
      if (times.length >= 5 && avgT > 0) {
        const mean = times.reduce((a, b) => a + b, 0) / times.length;
        const variance = times.reduce((a, b) => a + (b - mean) ** 2, 0) / (times.length - 1);
        timeCv = Math.round((Math.sqrt(variance) / mean) * 1000) / 1000;
      }
    }

    const warnings = [];
    if (!hasClocks) warnings.push("No [%clk] timestamps found. Pacing metrics are unavailable.");
    if (whiteElo === null || blackElo === null) warnings.push("Missing player rating; rarity bands default to 1500 Elo.");
    warnings.push("Zero-Stockfish mode active. Start python src/web_server.py on a machine with Stockfish for live engine scoring.");

    const opp = perspective === "white" ? black : white;
    const isCc = site.toLowerCase().includes("chess.com");
    const reportUrl = isCc
      ? `https://www.chess.com/member/${encodeURIComponent(opp)}`
      : `https://lichess.org/report?user=${encodeURIComponent(opp)}`;

    return {
      mode: "zero_stockfish",
      game_url: safeExternalUrl(site),
      report_url: reportUrl,
      white,
      black,
      white_elo: whiteElo,
      black_elo: blackElo,
      time_control: tc,
      speed: tc,
      perspective,
      has_clocks: hasClocks,
      total_moves: moves.length,
      avg_move_time: avgT,
      time_cv: timeCv,
      suspicion_score_pct: null,
      suspicion_tier: "PREVIEW_ONLY",
      warnings,
      moves,
      eval_state_splits: null
    };
  }

  async function analyzePgnInput(pgnText) {
    el("analyzerStatus").textContent = "Analyzing PGN...";
    el("analyzerStatus").className = "status-msg";

    if (location.protocol !== "file:") {
      try {
        const resp = await fetch("/api/analyze-game", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pgn: pgnText, perspective: state.perspective })
        });
        if (resp.ok) {
          const data = await resp.json();
          renderAnalyzedGame(data);
          el("analyzerStatus").textContent = data.mode === "local_stockfish"
            ? "Evaluated via local Stockfish."
            : "Parsed via server in zero-Stockfish mode.";
          return;
        }
      } catch (_err) {
        /* Fallback cleanly to client-side PGN parser */
      }
    }

    try {
      const preview = parsePgnPreviewLocal(pgnText, state.perspective);
      renderAnalyzedGame(preview);
      el("analyzerStatus").textContent = "Parsed locally in zero-Stockfish preview mode.";
    } catch (err) {
      el("analyzerStatus").textContent = err.message;
      el("analyzerStatus").className = "status-msg error";
    }
  }

  function rarityColorVar(rarity) {
    if (rarity === "Common") return "var(--accent)";
    if (rarity === "Plausible") return "var(--warn)";
    if (rarity === "Uncommon") return "var(--danger)";
    return "var(--neutral-bar)";
  }

  function renderScoreRing(scorePct, tier) {
    const svg = el("scoreRingSvg");
    const r = 52;
    const circ = 2 * Math.PI * r;
    const pct = scorePct === null || scorePct === undefined ? 0 : Math.max(0, Math.min(100, scorePct));
    const offset = circ - (pct / 100) * circ;
    const stroke = tier === "High" ? "var(--danger)" : tier === "Elevated" ? "var(--warn)" : tier === "Low" ? "var(--accent)" : "var(--neutral-bar)";
    const label = scorePct === null || scorePct === undefined ? "N/A" : `${pct.toFixed(0)}%`;

    svg.innerHTML = `
      <circle cx="66" cy="66" r="${r}" fill="none" stroke="var(--bg-subtle)" stroke-width="10"/>
      <circle cx="66" cy="66" r="${r}" fill="none" stroke="${stroke}" stroke-width="10"
        stroke-linecap="round" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"
        transform="rotate(-90 66 66)"/>
      <text x="66" y="64" text-anchor="middle" fill="var(--text)" font-family="var(--font-mono)" font-size="26" font-weight="700">${escapeHtml(label)}</text>
      <text x="66" y="84" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-sans)" font-size="11">${scorePct === null ? "No engine" : "Suspicion"}</text>
    `;

    const badge = el("suspicionTierBadge");
    badge.className = "badge";
    if (tier === "High") {
      badge.classList.add("badge-high");
      badge.textContent = "High Suspicion";
    } else if (tier === "Elevated") {
      badge.classList.add("badge-elevated");
      badge.textContent = "Elevated";
    } else if (tier === "Low") {
      badge.classList.add("badge-low");
      badge.textContent = "Low Suspicion";
    } else {
      badge.classList.add("badge-neutral");
      badge.textContent = "Preview Only";
    }
  }

  function renderMoveInspector(mv) {
    const box = el("moveInspector");
    if (!mv) {
      box.innerHTML = '<span style="color:var(--text-muted);">Click a move bar above to inspect its metrics.</span>';
      return;
    }
    const cls = mv.rarity === "Uncommon" ? "badge-high" : mv.rarity === "Plausible" ? "badge-elevated" : mv.rarity === "Common" ? "badge-low" : "badge-neutral";
    box.innerHTML = `
      <div><div class="meta-stat-label">Move</div><div class="meta-stat-value">${mv.move_number}. ${escapeHtml(mv.san)}</div></div>
      <div><div class="meta-stat-label">Rarity Band</div><div><span class="badge ${cls}">${escapeHtml(mv.rarity)}</span></div></div>
      <div><div class="meta-stat-label">Engine Closeness</div><div class="meta-stat-value">${mv.engine_closeness !== null && mv.engine_closeness !== undefined ? `${mv.engine_closeness}%` : "-"}</div></div>
      <div><div class="meta-stat-label">WP Loss</div><div class="meta-stat-value">${mv.wp_loss !== null && mv.wp_loss !== undefined ? `${Number(mv.wp_loss).toFixed(1)}%` : "-"}</div></div>
      <div><div class="meta-stat-label">MultiPV Gap</div><div class="meta-stat-value">${mv.multipv_gap_cp !== null && mv.multipv_gap_cp !== undefined ? `${mv.multipv_gap_cp} CP` : "-"}</div></div>
      <div><div class="meta-stat-label">Clock / Think</div><div class="meta-stat-value">${mv.clock_seconds !== null ? `${mv.clock_seconds}s` : "-"} / ${mv.move_time !== null ? `${mv.move_time}s` : "-"}</div></div>
    `;
  }

  function renderTimeline(game) {
    const svg = el("timelineSvg");
    const moves = game.moves || [];
    const W = 880, H = 220, padL = 36, padR = 14, padT = 16, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const n = Math.max(1, moves.length);
    const step = plotW / n;
    const barW = Math.max(6, Math.min(34, step * 0.72));

    let out = "";
    [0, 25, 50, 75, 100].forEach((tick) => {
      const y = padT + plotH - (tick / 100) * plotH;
      const major = tick === 0 || tick === 50 || tick === 100;
      out += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="${major ? (tick === 50 ? "3 3" : "none") : "2 4"}" stroke-opacity="${major ? "1" : "0.55"}"/>`;
      if (major) {
        out += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${tick}</text>`;
      }
    });

    moves.forEach((mv, i) => {
      const val = mv.engine_closeness !== null && mv.engine_closeness !== undefined ? mv.engine_closeness : 22;
      const h = Math.max(6, (val / 100) * plotH);
      const x = padL + i * step + (step - barW) / 2;
      const y = padT + plotH - h;
      const sel = i === state.selectedMoveIdx ? " selected" : "";
      const fill = rarityColorVar(mv.rarity);
      const opacity = mv.engine_closeness === null ? "0.4" : "1";
      out += `<rect class="timeline-bar${sel}" data-mv-idx="${i}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${fill}" fill-opacity="${opacity}" tabindex="0" role="button" aria-label="Move ${mv.move_number} ${escapeHtml(mv.san)}, ${escapeHtml(mv.rarity)}"/>`;
      if (n <= 24 || i % Math.ceil(n / 14) === 0 || i === n - 1) {
        out += `<text x="${(x + barW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${mv.move_number}</text>`;
      }
    });

    svg.innerHTML = out;
    svg.querySelectorAll(".timeline-bar").forEach((bar) => {
      const select = () => {
        state.selectedMoveIdx = Number(bar.dataset.mvIdx);
        svg.querySelectorAll(".timeline-bar").forEach((b) => b.classList.remove("selected"));
        bar.classList.add("selected");
        renderMoveInspector(moves[state.selectedMoveIdx]);
      };
      bar.addEventListener("click", select);
      bar.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          select();
        }
      });
    });

    renderMoveInspector(moves[state.selectedMoveIdx] || moves[0]);
  }

  function renderEvalSplits(splits) {
    const panel = el("evalSplitsPanel");
    if (!splits || !splits.states) {
      panel.style.display = "none";
      return;
    }
    panel.style.display = "block";
    el("evalSplitsNote").textContent = `Cutoff +/-${splits.cutoff_cp} CP | Skipped ${splits.excluded_opening_moves || 0} opening moves and ${splits.excluded_mate_moves || 0} forced mate-in-1/2 moves`;
    const labels = [
      ["losing", "Losing (< -150 CP)"],
      ["equal", "Equal (-150 to +150 CP)"],
      ["winning", "Winning (> +150 CP)"]
    ];
    el("evalSplitsGrid").innerHTML = labels.map(([k, title]) => {
      const s = splits.states[k] || {};
      const pct = s.top1_pct !== null && s.top1_pct !== undefined ? s.top1_pct : 0;
      return `
        <div class="split-col">
          <div class="split-head">
            <strong style="font-size:0.86rem;">${title}</strong>
            <span class="mono" style="font-size:0.78rem;color:var(--text-muted);">${s.count || 0} moves</span>
          </div>
          <div class="split-bar-track"><div class="split-bar-fill" style="width:${pct}%"></div></div>
          <div class="split-metrics">
            <span>Top-1: ${s.top1_pct !== null && s.top1_pct !== undefined ? `${s.top1_pct}%` : "-"}</span>
            <span>WP loss: ${s.avg_wp_loss !== null && s.avg_wp_loss !== undefined ? `${s.avg_wp_loss}%` : "-"}</span>
            <span>Blunders: ${s.blunder_rate !== null && s.blunder_rate !== undefined ? `${s.blunder_rate}%` : "-"}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  function renderAnalyzedGame(game) {
    state.currentGame = game;
    state.selectedMoveIdx = 0;
    el("analyzerResults").style.display = "block";

    const wLabel = `${game.white} (${game.white_elo ?? "?"})`;
    const bLabel = `${game.black} (${game.black_elo ?? "?"})`;
    el("gameMatchupTitle").textContent = `${wLabel} vs ${bLabel}`;
    el("gameModeSubtitle").textContent = game.mode === "local_stockfish"
      ? "Local Stockfish evaluation"
      : game.mode === "precomputed_demo"
        ? "Precomputed forensic showcase (illustrative)"
        : "Zero-Stockfish PGN preview (connect desktop Stockfish for engine bars)";

    const openLink = el("openGameLink");
    const safeGameUrl = safeExternalUrl(game.game_url);
    if (safeGameUrl) {
      openLink.href = safeGameUrl;
      openLink.style.display = "inline-flex";
    } else {
      openLink.style.display = "none";
    }

    const repLink = el("reportPlayerLink");
    repLink.href = safeExternalUrl(game.report_url) || "https://lichess.org/report";

    renderScoreRing(game.suspicion_score_pct, game.suspicion_tier);

    el("analyzerMetaGrid").innerHTML = `
      <div class="meta-stat"><div class="meta-stat-label">Perspective</div><div class="meta-stat-value" style="text-transform:capitalize;">${escapeHtml(game.perspective)}</div></div>
      <div class="meta-stat"><div class="meta-stat-label">Time Control</div><div class="meta-stat-value">${escapeHtml(game.time_control || "-")}</div></div>
      <div class="meta-stat"><div class="meta-stat-label">Moves Shown</div><div class="meta-stat-value">${game.total_moves}</div></div>
      <div class="meta-stat"><div class="meta-stat-label">Avg Think / CV</div><div class="meta-stat-value">${game.avg_move_time !== null ? `${game.avg_move_time}s` : "-"} / ${game.time_cv !== null ? game.time_cv : "-"}</div></div>
    `;

    el("analyzerWarnings").innerHTML = (game.warnings || []).map((w) =>
      `<div style="font-size:0.8rem;color:var(--text-muted);">${escapeHtml(w)}</div>`
    ).join("");

    renderTimeline(game);
    renderEvalSplits(game.eval_state_splits);
  }

  /* ================= VIEW 3: CHEAT METER ================= */

  function updatePgnLivePreview(pgnText) {
    const strip = el("pgnLivePreview");
    const badge = el("pgnDetectBadge");
    const raw = String(pgnText || "").trim();
    if (!raw) {
      if (strip) strip.style.display = "none";
      if (badge) badge.style.display = "none";
      return;
    }
    const header = (k) => {
      const m = new RegExp(`\\[${k}\\s+"([^"]*)"\\]`).exec(raw);
      return m ? m[1] : "";
    };
    const w = header("White");
    const b = header("Black");
    const wElo = header("WhiteElo");
    const bElo = header("BlackElo");
    const tc = header("TimeControl");
    const hasClk = /\[%clk\s+\d+:\d+:\d+/.test(raw);
    const moveNums = raw.match(/\b\d+\.(?!\.)/g) || [];
    const lastHandle = (state.lastScannedHandle || (state.auditResult && state.auditResult.username) || "").toLowerCase();
    if (lastHandle) {
      if (w && w.toLowerCase() === lastHandle && state.perspective !== "white") {
        state.perspective = "white";
        syncPerspectiveButtons();
      } else if (b && b.toLowerCase() === lastHandle && state.perspective !== "black") {
        state.perspective = "black";
        syncPerspectiveButtons();
      }
    }
    if (badge) {
      badge.style.display = "inline-block";
      badge.textContent = moveNums.length ? `PGN · ${moveNums.length} moves` : "PGN text";
    }
    if (strip) {
      strip.style.display = "flex";
      strip.innerHTML = `
        <span><strong>Live preview:</strong> ${escapeHtml(w || "White")}${wElo ? ` (${escapeHtml(wElo)})` : ""} vs ${escapeHtml(b || "Black")}${bElo ? ` (${escapeHtml(bElo)})` : ""}</span>
        <span class="mono">TC: ${escapeHtml(tc || "Unknown")}</span>
        <span class="mono">Moves: ${moveNums.length || "?"}</span>
        <span class="badge ${hasClk ? "badge-low" : "badge-neutral"}">${hasClk ? "[%clk] present" : "No [%clk]"}</span>
      `;
    }
  }

  function validateGameUrlInput() {
    const val = el("gameUrlInput").value.trim();
    const fb = el("urlValidationMsg");
    const badge = el("pgnDetectBadge");
    if (!val) {
      fb.textContent = "";
      fb.className = "inline-feedback";
      if (badge && state.inputTab === "url") badge.style.display = "none";
      return false;
    }
    if (/^https?:\/\/lichess\.org\/([a-zA-Z0-9]{8})/.test(val)) {
      fb.textContent = "Valid Lichess game URL detected.";
      fb.className = "inline-feedback is-valid";
      if (badge) { badge.style.display = "inline-block"; badge.textContent = "Lichess URL"; }
      return true;
    }
    if (/chess\.com/i.test(val)) {
      fb.textContent = "Chess.com game URLs block browser CORS. Paste the game PGN in the Paste PGN tab instead.";
      fb.className = "inline-feedback is-error";
      if (badge) { badge.style.display = "inline-block"; badge.textContent = "Use PGN paste"; }
      return false;
    }
    fb.textContent = "Enter a Lichess game URL (e.g. https://lichess.org/AbCdEfGh).";
    fb.className = "inline-feedback is-error";
    return false;
  }

  function pawnSilhouetteSvg(cls, width, height) {
    return `<svg class="${cls}" width="${width}" height="${height}" aria-hidden="true"><use href="#sprite-pawn"/></svg>`;
  }

  function renderPawnGrid(total, litIdx, litClass, colsClass, ariaLabel) {
    let cells = "";
    for (let i = 0; i < total; i++) {
      const cls = i === litIdx ? `cm-pawn-svg ${litClass}` : "cm-pawn-svg cm-pawn-muted";
      cells += `<span class="cm-pawn-cell">${pawnSilhouetteSvg(cls, 24, 30)}</span>`;
    }
    return `<div class="cm-pawn-grid ${colsClass}" role="img" aria-label="${escapeHtml(ariaLabel)}">${cells}</div>`;
  }

  function animateCheatMeterDonut() {
    const arc = el("cmDonutArc");
    if (!arc) return;
    const targetOffset = arc.getAttribute("data-target-offset");
    const circ = arc.getAttribute("data-circ");
    if (!targetOffset || !circ) return;
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      arc.setAttribute("stroke-dashoffset", targetOffset);
      return;
    }
    arc.style.transition = "none";
    arc.setAttribute("stroke-dashoffset", circ);
    void arc.getBoundingClientRect();
    arc.style.transition = "";
    arc.setAttribute("stroke-dashoffset", targetOffset);
  }

  function formatMonthlyTooltip(m) {
    const val = (v) => (v === null || v === undefined ? "Not published" : String(v));
    const titledTxt = m.titled === null || m.titled === undefined
      ? "Not published"
      : (m.titledDetail ? `${m.titled} (${m.titledDetail})` : String(m.titled));
    const autoTxt = m.automatedPct === null || m.automatedPct === undefined ? "Not published" : `${m.automatedPct}%`;
    const refTxt = m.refundedPts === null || m.refundedPts === undefined ? "Not published" : Number(m.refundedPts).toLocaleString("en-US");
    return `
      <div class="cm-tooltip-grid">
        <div><div class="cm-tooltip-label">${escapeHtml(m.month)} 2026 Closures</div><div class="cm-tooltip-val">${escapeHtml(m.label)}${m.approx ? " (approx)" : ""}</div></div>
        <div><div class="cm-tooltip-label">Titled Closed</div><div class="cm-tooltip-val">${escapeHtml(titledTxt)}</div></div>
        <div><div class="cm-tooltip-label">Reports Created</div><div class="cm-tooltip-val">${escapeHtml(val(m.reports))}</div></div>
        <div><div class="cm-tooltip-label">Automated %</div><div class="cm-tooltip-val">${escapeHtml(autoTxt)}</div></div>
        <div><div class="cm-tooltip-label">Rating Points Refunded</div><div class="cm-tooltip-val">${escapeHtml(refTxt)}</div></div>
      </div>
    `;
  }

  function renderCheatMeter() {
    const fp = window.FAIRPLAY_DATA;
    if (!fp) return;

    const k = fp.kpis;
    const cb = k.community_benchmark;
    const denomFp = cb.ratioDenominator || 38;
    const denomOther = cb.otherClosureDenominator || 39;

    // 1. Hero Feature Card: 1 IN 38 + 38-pawn pictogram grid
    el("cmCommunityFeature").innerHTML = `
      <article class="cm-feature-card">
        <div class="cm-feature-top">
          <span class="cm-kicker">FOR THE AVERAGE PLAYER</span>
          <span class="badge badge-elevated">${escapeHtml(cb.label)}</span>
        </div>
        <div class="cm-ratio-hero"><span class="cm-one">1</span> IN ${denomFp}</div>
        <p class="cm-feature-desc">opponents was later banned for fair play violations</p>
        ${renderPawnGrid(denomFp, 23, "cm-pawn-signal", "cols-19", `1 in ${denomFp} opponents later banned for fair play violations`)}
        <div class="cm-footnote">
          <span>${cb.avgPct}% of opponents &middot; average across ${cb.players.toLocaleString("en-US")} players</span>
          <span>Source: <a href="${escapeHtml(cb.source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(cb.source.label)}</a> (updated ${escapeHtml(cb.updated)})</span>
        </div>
      </article>
    `;

    // 2. Two-column Companion Row: 95% Glowing Donut Gauge | 1 IN 39 White-Pawn Card
    const r = 58;
    const circ = 2 * Math.PI * r;
    const pct = Math.max(0, Math.min(100, Number(cb.playersFacedBannedPct) || 0));
    const offset = circ - (pct / 100) * circ;
    el("cmCompanionGrid").innerHTML = `
      <article class="cm-companion-card">
        <span class="cm-kicker">EXPOSURE RATE</span>
        <div class="cm-donut-layout">
          <svg class="cm-donut-svg" viewBox="0 0 152 152" role="img" aria-label="${pct}% of players faced at least one opponent later banned for fair play violations">
            <circle cx="76" cy="76" r="${r}" fill="none" stroke="var(--bg-subtle)" stroke-width="11"/>
            <circle id="cmDonutArc" class="cm-donut-arc" cx="76" cy="76" r="${r}" fill="none" stroke-width="11"
              stroke-linecap="round" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"
              data-circ="${circ.toFixed(1)}" data-target-offset="${offset.toFixed(1)}"
              transform="rotate(-90 76 76)"/>
            <text x="76" y="88" text-anchor="middle" fill="var(--text)" font-family="var(--font-display)" font-size="44" font-weight="800">${pct}%</text>
          </svg>
          <div class="cm-donut-copy">
            <div class="cm-donut-title">of players faced at least one opponent later banned for fair play violations</div>
            <div class="cm-footnote"><span>Measured across ${cb.players.toLocaleString("en-US")} checked player histories.</span></div>
          </div>
        </div>
        <div class="cm-footnote">
          <span>${cb.label}</span>
          <span>Updated ${escapeHtml(cb.updated)}</span>
        </div>
      </article>

      <article class="cm-companion-card">
        <div class="cm-feature-top" style="margin-bottom:0;">
          <span class="cm-kicker">NON-FAIR-PLAY CLOSURES</span>
          <span class="badge badge-neutral">Other Reasons</span>
        </div>
        <div>
          <div class="cm-ratio-sub"><span class="cm-one-white">1</span> IN ${denomOther}</div>
          <p class="cm-feature-desc" style="margin-bottom:14px;font-size:0.96rem;">opponents had their account closed for another reason</p>
          ${renderPawnGrid(denomOther, 17, "cm-pawn-white", "cols-13", `1 in ${denomOther} opponents closed for another reason`)}
        </div>
        <div class="cm-footnote">
          <span>Based on ${cb.checks.toLocaleString("en-US")} checks &middot; ${escapeHtml(cb.gamesLabel)} games &middot; ${escapeHtml(cb.opponentsLabel)} opponents</span>
        </div>
      </article>
    `;

    // 3. Official Platform Evidence Band (3-column hairline-divided ledger)
    const officialCells = [
      {
        label: "Chess.com Active Closure Rate",
        val: k.chesscom_active_closure_rate.value,
        cls: "accent",
        sub: `${k.chesscom_active_closure_rate.period} vs ${k.chesscom_active_closure_rate.previousValue} (${k.chesscom_active_closure_rate.previousPeriod}). ${k.chesscom_active_closure_rate.note}.`,
        src: k.chesscom_active_closure_rate.source
      },
      {
        label: `Chess.com ${k.chesscom_latest_month.month} Closures`,
        val: k.chesscom_latest_month.closures.toLocaleString("en-US"),
        cls: "signal",
        sub: `${k.chesscom_latest_month.titled} titled, ${k.chesscom_latest_month.automatedPct}% automated, ${k.chesscom_latest_month.ratingPointsRefunded.toLocaleString("en-US")} pts refunded.`,
        src: k.chesscom_latest_month.source
      },
      {
        label: "Lichess 2025 Fair-Play Actions",
        val: k.lichess_2025.moderationActions.toLocaleString("en-US"),
        cls: "",
        sub: "Unsplit fair-play moderation actions (sandbagging, boosting, and other fair-play violations).",
        src: k.lichess_2025.source
      }
    ];

    el("cmOfficialLedger").innerHTML = officialCells.map((c) => `
      <div class="cm-ledger-cell">
        <div class="kpi-label">${escapeHtml(c.label)}</div>
        <div class="cm-ledger-val ${c.cls}">${escapeHtml(c.val)}</div>
        <div class="kpi-sub">${escapeHtml(c.sub)}</div>
        <div class="cm-kpi-source">
          <a href="${escapeHtml(c.src.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(c.src.label)}</a>
          <span>${escapeHtml(c.src.date)}</span>
        </div>
      </div>
    `).join("");

    // Chart 1: Inline SVG Monthly Closures (Jan-Nov 2026)
    const monthly = fp.chesscomMonthly2026 || [];
    const maxVal = Math.max(...monthly.map((m) => m.closures), 1);
    const niceMax = Math.ceil(maxVal / 100000) * 100000;
    const W = 860, H = 280, padL = 56, padR = 18, padT = 26, padB = 38;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const step = plotW / Math.max(1, monthly.length);
    const barW = Math.min(48, step * 0.64);
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(niceMax * f));

    let svgOut = "";
    ticks.forEach((t) => {
      const y = padT + plotH - (t / niceMax) * plotH;
      const lbl = t === 0 ? "0" : `${Math.round(t / 1000)}k`;
      svgOut += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="${t === 0 ? "none" : "3 3"}"/>`;
      svgOut += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="11" font-family="var(--font-mono)">${lbl}</text>`;
    });

    monthly.forEach((m, i) => {
      const ratio = m.closures / niceMax;
      const h = Math.max(2, ratio * plotH);
      const x = padL + i * step + (step - barW) / 2;
      const y = padT + plotH - h;
      const isSpike = m.month === "Oct" || m.month === "Nov";
      const fill = isSpike ? "var(--signal)" : "var(--accent)";
      const shortLbl = m.approx ? `~${Math.round(m.closures / 1000)}k` : `${Math.round(m.closures / 1000)}k`;
      svgOut += `<rect class="cm-bar${isSpike ? " cm-bar-spike" : ""}" data-cm-idx="${i}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${fill}" tabindex="0" role="button" aria-label="${escapeHtml(m.month)} 2026: ${escapeHtml(m.label)} closures"/>`;
      svgOut += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" fill="var(--text-secondary)" font-size="10" font-family="var(--font-mono)">${escapeHtml(shortLbl)}</text>`;
      svgOut += `<text x="${(x + barW / 2).toFixed(1)}" y="${H - 14}" text-anchor="middle" fill="var(--text-muted)" font-size="11" font-family="var(--font-sans)">${escapeHtml(m.month)}</text>`;
    });

    const chartSvg = el("cmMonthlyChartSvg");
    chartSvg.innerHTML = svgOut;
    const tooltip = el("cmMonthlyTooltip");
    chartSvg.querySelectorAll("[data-cm-idx]").forEach((bar) => {
      const show = () => {
        const m = monthly[Number(bar.dataset.cmIdx)];
        if (m) tooltip.innerHTML = formatMonthlyTooltip(m);
      };
      bar.addEventListener("mouseenter", show);
      bar.addEventListener("focus", show);
    });

    // Chart 2: Horizontal HTML/CSS Time-Control Bars
    const tc = fp.timeControlRates;
    el("cmTcBadge").textContent = tc.label;
    el("cmTcSub").innerHTML = `Share of checked opponents later closed (updated ${escapeHtml(tc.updated)}). <a href="${escapeHtml(tc.source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(tc.source.label)}</a>`;
    const maxRate = Math.max(...tc.rates.map((r) => r.ratePct), 1);
    el("cmTcBars").innerHTML = tc.rates.map((r) => {
      const pctBar = (r.ratePct / maxRate) * 100;
      return `
        <div class="cm-tc-row">
          <span class="cm-tc-label">${escapeHtml(r.speed)}</span>
          <div class="cm-tc-track" role="img" aria-label="${escapeHtml(r.speed)}: ${r.ratePct}% across ${r.players} players">
            <div class="cm-tc-fill" style="width:${pctBar.toFixed(1)}%"></div>
          </div>
          <span class="cm-tc-meta">${r.ratePct.toFixed(1)}% (${r.players.toLocaleString("en-US")})</span>
        </div>
      `;
    }).join("");

    // Detection Speed Ledger
    const ds = fp.detectionSpeed;
    el("cmSpeedSub").innerHTML = `Source: <a href="${escapeHtml(ds.source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(ds.source.label)}</a> (${escapeHtml(ds.source.date)})`;
    el("cmSpeedStrip").innerHTML = `
      <div class="cm-speed-row"><span>${escapeHtml(ds.teamSize)}</span><span class="cm-speed-num">30</span></div>
      <div class="cm-speed-row"><span>${escapeHtml(ds.newAccountShare)}</span><span class="cm-speed-num">~40%</span></div>
      <div class="cm-speed-row"><span>Median games before closure (${escapeHtml(ds.medianGamesNote)})</span><span class="cm-speed-num">${ds.medianGamesBeforeClosure}</span></div>
      <div class="cm-speed-row"><span>Automated in Jul 2025 (${escapeHtml(ds.automatedPctNote)})</span><span class="cm-speed-num">${ds.automatedPctJuly2025}% &rarr; 98%</span></div>
    `;

    // Caveats Footer
    el("cmCaveats").innerHTML = (fp.caveats || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("");
  }

  /* ================= VIEW 4: HALL OF SHAME ================= */

  const HOS_CATEGORY_SPRITES = {
    "Bathroom Phone": "#sprite-cat-phone",
    "Hidden Device": "#sprite-cat-device",
    "Remote / Coded": "#sprite-cat-remote",
    "Paperwork": "#sprite-cat-paperwork",
    "Online": "#sprite-cat-online",
    "Unsolved": "#sprite-cat-unsolved"
  };

  function filterAndSortHallOfShame(entries, category, query, sortMode) {
    const filtered = (entries || []).filter((e) => {
      if (category && category !== "All" && e.category !== category) return false;
      if (query) {
        const hay = `${e.name || ""} ${e.countryOrEvent || ""} ${e.story || ""} ${e.howTheyCheated || ""} ${e.verdict || ""}`;
        if (!matchesForgivingSearch(hay, query)) return false;
      }
      return true;
    });

    const out = filtered.slice();
    out.sort((a, b) => {
      if (sortMode === "newest") return (b.sortYear || 0) - (a.sortYear || 0);
      if (sortMode === "name") return String(a.name || "").localeCompare(String(b.name || ""));
      if (sortMode === "score") {
        const sa = a.shameScore === null || a.shameScore === undefined ? -1 : Number(a.shameScore);
        const sb = b.shameScore === null || b.shameScore === undefined ? -1 : Number(b.shameScore);
        if (sa !== sb) return sb - sa;
        return (b.sortYear || 0) - (a.sortYear || 0);
      }
      return (a.sortYear || 0) - (b.sortYear || 0);
    });
    return out;
  }

  function renderPawnMeter(score) {
    const isNull = score === null || score === undefined;
    const val = isNull ? 0 : Math.max(0, Math.min(5, Number(score)));
    let icons = "";
    for (let i = 1; i <= 5; i++) {
      const filled = !isNull && i <= val;
      if (isNull) {
        icons += `<svg width="15" height="18" viewBox="0 0 24 30" fill="none" stroke="var(--text-muted)" stroke-width="1.6" stroke-dasharray="2.5 2.5" aria-hidden="true"><circle cx="12" cy="7.2" r="4.1"/><path d="M8.5 12.2h7c.6 0 1 .4 1 1s-.4 1-1 1h-.6c.7 3.8 2 6.8 3.6 9.1.4.6 0 1.4-.7 1.4H6.2c-.7 0-1.1-.8-.7-1.4 1.6-2.3 2.9-5.3 3.6-9.1h-.6c-.6 0-1-.4-1-1s.4-1 1-1Z"/><rect x="4.5" y="25.5" width="15" height="2.7" rx="1.2"/></svg>`;
      } else {
        const color = filled ? "var(--signal)" : "var(--pawn-muted)";
        icons += `<span style="color:${color};display:inline-flex;">${pawnSilhouetteSvg("", 15, 18)}</span>`;
      }
    }
    const label = isNull ? "Unsolved" : `Shame ${val}/5`;
    return `<div class="hos-pawn-meter" aria-label="${escapeHtml(label)}"><span class="hos-pawn-icons">${icons}</span><span class="mono">${escapeHtml(label)}</span></div>`;
  }

  function buildHosCalloutHtml(e) {
    const unsolved = e.status === "Unsolved" || e.shameScore === null;
    const verdictCls = unsolved ? "badge-unsolved" : "badge-high";
    const catSprite = HOS_CATEGORY_SPRITES[e.category] || "#sprite-cat-unsolved";
    const geo = e.geo || {};
    const p = geo.primary || {};
    const s = geo.secondary || null;
    const locText = p.city && p.countryName ? `${p.city}, ${p.countryName}` : (e.countryOrEvent || "");
    const onlineBadge = geo.mode === "online" ? `<span class="badge badge-elevated">Online</span>` : "";
    const secLine = s && s.countryName
      ? `<div class="hos-callout-sec">Linked: ${escapeHtml(s.countryName)}${s.label ? ` (${escapeHtml(s.label)})` : ""}</div>`
      : "";
    const sourcesHtml = (e.sources || []).map((src) => {
      const href = safeHttpsUrl(src.url);
      return href ? `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(src.label)}</a>` : "";
    }).filter(Boolean).join("");

    const calloutEl = el("hosCallout");
    if (calloutEl) calloutEl.classList.toggle("is-unsolved", unsolved);

    return `
      <div class="hos-callout-top">
        <span class="hos-callout-loc">${escapeHtml(e.era)} &middot; ${escapeHtml(locText)} ${onlineBadge}</span>
        <span class="badge ${verdictCls}">${escapeHtml(e.verdictBadge)}</span>
      </div>
      <div>
        <h3>${escapeHtml(e.name)}</h3>
        ${secLine}
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
        <span class="badge badge-elevated"><svg class="ui-icon" width="12" height="12" aria-hidden="true"><use href="${catSprite}"/></svg> ${escapeHtml(e.category)}</span>
        ${renderPawnMeter(e.shameScore)}
      </div>
      <p class="hos-callout-story">${escapeHtml(e.story)}</p>
      <div class="hos-meta-block"><strong>How they cheated</strong>${escapeHtml(e.howTheyCheated)}</div>
      <div class="hos-meta-block"><strong>The verdict</strong>${escapeHtml(e.verdict)}</div>
      <div class="hos-callout-footer">
        <div class="hos-sources">${sourcesHtml}</div>
      </div>
    `;
  }

  function ensureHosGlobe() {
    if (state.hosGlobe || !window.HallOfShameGlobe) return state.hosGlobe;
    const stageEl = el("hosGlobeStage");
    const canvas = el("hosGlobeCanvas");
    const leaderSvg = el("hosLeaderSvg");
    const calloutEl = el("hosCallout");
    const counterEl = el("hosStageCounter");
    if (!stageEl || !canvas || !leaderSvg || !calloutEl) return null;
    state.hosGlobe = window.HallOfShameGlobe.create({
      stageEl,
      canvas,
      leaderSvg,
      calloutEl,
      counterEl,
      renderCalloutHtml: buildHosCalloutHtml
    });
    return state.hosGlobe;
  }

  function activateHosRailIndex(idx, immediate) {
    const items = state.hosVisibleItems || [];
    if (!items.length) return;
    if (idx < 0) {
      if (!immediate && state.hosActiveIdx === -1) return;
      state.hosActiveIdx = -1;
      state.hosUserIntent = false;
      document.querySelectorAll("#hosRail .hos-rail-item").forEach((li) => {
        li.classList.remove("is-active");
        li.setAttribute("aria-current", "false");
      });
      const globe = ensureHosGlobe();
      if (globe) globe.focusEntry(null, -1, items.length, Boolean(immediate));
      return;
    }
    const clamped = Math.max(0, Math.min(items.length - 1, idx));
    if (!immediate && clamped === state.hosActiveIdx) return;
    state.hosActiveIdx = clamped;
    state.hosLastActiveIdx = clamped;
    document.querySelectorAll("#hosRail .hos-rail-item").forEach((li) => {
      const isAct = Number(li.dataset.hosIdx) === clamped;
      li.classList.toggle("is-active", isAct);
      li.setAttribute("aria-current", isAct ? "step" : "false");
    });
    const globe = ensureHosGlobe();
    if (globe) globe.focusEntry(items[clamped], clamped, items.length, Boolean(immediate));
  }

  function getHosStageMetrics() {
    const split = el("hosSplitLayout");
    if (!split) return null;
    const splitTop = split.getBoundingClientRect().top;
    const stageEl = el("hosGlobeStage");
    const stageH = stageEl ? stageEl.getBoundingClientRect().height : Math.max(560, window.innerHeight - 96);
    const initialStageBottom = splitTop + stageH;
    const bottomMarginPx = 36;
    const enterThreshold = window.innerHeight + bottomMarginPx;
    const exitThreshold = enterThreshold + 96; // hysteresis prevents boundary flicker
    return { initialStageBottom, enterThreshold, exitThreshold };
  }

  function pickHosRailIndexFromViewport() {
    const nodes = Array.from(document.querySelectorAll("#hosRail .hos-rail-item"));
    if (!nodes.length) return -1;
    // On first entry past the stage bottom, always launch into Case 1 if still visible
    if (state.hosActiveIdx < 0) {
      const firstRect = nodes[0].getBoundingClientRect();
      if (firstRect.bottom > 80) return 0;
    }
    const targetY = Math.min(window.innerHeight * 0.24, 210);
    let bestIdx = -1;
    let bestDist = Infinity;
    for (const node of nodes) {
      const r = node.getBoundingClientRect();
      if (r.bottom < 40 || r.top > window.innerHeight + 20) continue;
      const dist = Math.abs(r.top - targetY);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = Number(node.dataset.hosIdx);
      }
    }
    // Never clear active case on a transient fast-scroll frame
    if (bestIdx >= 0) return bestIdx;
    if (state.hosLastActiveIdx >= 0 && state.hosLastActiveIdx < nodes.length) {
      return state.hosLastActiveIdx;
    }
    return 0;
  }

  function syncHosFromScroll() {
    state.hosScrollRaf = 0;
    if (state.view !== "hallofshame" || !state.hosVisibleItems.length) return;
    const m = getHosStageMetrics();
    if (!m) return;

    if (state.hosActiveIdx < 0) {
      // Static Argentina landing: require explicit scroll/keyboard intent AND bottom edge + margin
      if (!state.hosUserIntent) return;
      if (m.initialStageBottom <= m.enterThreshold) {
        state.hosManualScrollY = null;
        activateHosRailIndex(pickHosRailIndexFromViewport(), false);
      }
      return;
    }

    // Active case state: only return to Argentina well above the landing threshold (hysteresis)
    if (m.initialStageBottom > m.exitThreshold) {
      if (state.hosManualScrollY !== null && Math.abs(window.scrollY - state.hosManualScrollY) <= 12) {
        return;
      }
      state.hosManualScrollY = null;
      activateHosRailIndex(-1, false);
      return;
    }

    const nextIdx = pickHosRailIndexFromViewport();
    if (nextIdx >= 0) {
      state.hosManualScrollY = null;
      activateHosRailIndex(nextIdx, false);
    }
  }

  function scheduleHosScrollSync() {
    if (state.hosScrollRaf) return;
    state.hosScrollRaf = requestAnimationFrame(syncHosFromScroll);
  }

  function renderHallOfShame(activateFirst = false) {
    const fp = window.FAIRPLAY_DATA;
    if (!fp || !fp.hallOfShame) return;
    const hos = fp.hallOfShame;
    el("hosHouseRules").textContent = hos.houseRules || "";

    const items = filterAndSortHallOfShame(hos.entries, state.hosCategory, state.hosSearch, state.hosSort);
    state.hosVisibleItems = items;
    state.hosActiveIdx = activateFirst && items.length ? 0 : -1;
    state.hosLastActiveIdx = state.hosActiveIdx;
    state.hosUserIntent = Boolean(activateFirst && items.length);
    state.hosManualScrollY = activateFirst ? window.scrollY : null;
    el("hosMatchCount").textContent = `${items.length} case${items.length === 1 ? "" : "s"}`;

    if (state.hosObserver) {
      state.hosObserver.disconnect();
      state.hosObserver = null;
    }

    const rail = el("hosRail");
    const split = el("hosSplitLayout");
    const emptyEl = el("hosEmpty");
    const globe = ensureHosGlobe();

    if (!items.length) {
      rail.innerHTML = "";
      split.style.display = "none";
      emptyEl.style.display = "block";
      if (globe) globe.focusEntry(null, 0, 0, true);
      return;
    }

    split.style.display = "grid";
    emptyEl.style.display = "none";

    rail.innerHTML = items.map((e, idx) => {
      const unsolved = e.status === "Unsolved" || e.shameScore === null;
      const catSprite = HOS_CATEGORY_SPRITES[e.category] || "#sprite-cat-unsolved";
      const p = (e.geo && e.geo.primary) || {};
      const locTxt = p.city && p.countryName ? `${p.city}, ${p.countryName}` : (e.countryOrEvent || "");
      const onlineTag = e.geo && e.geo.mode === "online" ? `<span class="badge badge-elevated">Online</span>` : "";
      const isAct = state.hosActiveIdx === idx;
      return `
        <li class="hos-rail-item${isAct ? " is-active" : ""}${unsolved ? " is-unsolved" : ""}" data-hos-idx="${idx}" aria-current="${isAct ? "step" : "false"}">
          <span class="hos-rail-year">${escapeHtml(e.era)}</span>
          <span class="hos-rail-axis" aria-hidden="true"><span class="hos-rail-node"></span></span>
          <div class="hos-rail-body">
            <h3 class="hos-rail-title">${escapeHtml(e.name)}</h3>
            <div class="hos-rail-loc">${escapeHtml(locTxt)} ${onlineTag}</div>
            <div class="hos-rail-meta">
              <span class="badge badge-elevated"><svg class="ui-icon" width="12" height="12" aria-hidden="true"><use href="${catSprite}"/></svg> ${escapeHtml(e.category)}</span>
              ${renderPawnMeter(e.shameScore)}
            </div>
          </div>
        </li>
      `;
    }).join("");

    rail.querySelectorAll(".hos-rail-item").forEach((li) => {
      li.addEventListener("click", () => {
        state.hosUserIntent = true;
        state.hosManualScrollY = window.scrollY;
        activateHosRailIndex(Number(li.dataset.hosIdx), false);
      });
    });

    if (globe) {
      globe.resize();
      if (state.hosActiveIdx >= 0) {
        globe.focusEntry(items[state.hosActiveIdx], state.hosActiveIdx, items.length, true);
      } else {
        globe.focusEntry(null, -1, items.length, true);
      }
    }
  }

  /* ================= VIEW 5: SHOWCASE GALLERY ================= */

  function renderShowcase() {
    const data = window.SHOWCASE_DATA;
    const pieceEmblems = ["#sprite-knight", "#sprite-rook", "#sprite-king"];
    el("showcaseCards").innerHTML = data.games.map((g, idx) => {
      const tierCls = g.suspicion_tier === "High" ? "badge-high" : "badge-low";
      const emblem = pieceEmblems[idx % pieceEmblems.length];
      const sparkMoves = g.moves.slice(0, 20);
      const step = 260 / Math.max(1, sparkMoves.length);
      const barW = Math.max(6, step * 0.72);
      const bars = sparkMoves.map((mv, i) => {
        const x = i * step + (step - barW) / 2;
        const h = Math.max(4, Math.round((mv.engine_closeness / 100) * 46));
        const y = 50 - h;
        return `<rect x="${x.toFixed(1)}" y="${y}" width="${barW.toFixed(1)}" height="${h}" rx="2" fill="${rarityColorVar(mv.rarity)}"/>`;
      }).join("");
      return `
        <article class="showcase-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <span class="badge ${tierCls}">${escapeHtml(g.suspicion_tier)} (${g.suspicion_score_pct}%)</span>
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="mono" style="font-size:0.78rem;color:var(--text-muted);">${escapeHtml(g.time_control)}</span>
              <svg class="showcase-piece-emblem" width="16" height="20" aria-hidden="true"><use href="${emblem}"/></svg>
            </div>
          </div>
          <div>
            <h3>${escapeHtml(g.title)}</h3>
            <div style="font-size:0.82rem;color:var(--text-muted);margin-top:2px;">${escapeHtml(g.subtitle)}</div>
          </div>
          <svg class="mini-spark" viewBox="0 0 260 54" aria-hidden="true">${bars}</svg>
          <p>${escapeHtml(g.description)}</p>
          <div class="showcase-footer">
            <span class="mono" style="font-size:0.78rem;color:var(--text-muted);">CV ${g.time_cv} | ${g.white_elo} Elo</span>
            <button type="button" class="btn btn-sm" data-showcase-id="${escapeHtml(g.id)}">Open in Analyzer</button>
          </div>
        </article>
      `;
    }).join("");

    document.querySelectorAll("[data-showcase-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const found = data.games.find((g) => g.id === btn.dataset.showcaseId);
        if (found) {
          switchView("analyzer");
          renderAnalyzedGame(found);
          el("analyzerStatus").textContent = `Loaded showcase: ${found.title}`;
        }
      });
    });

    el("benchmarkTableBody").innerHTML = data.liveEval.models.map((m) => `
      <tr>
        <td><strong>${escapeHtml(m.label)}</strong></td>
        <td class="mono">${m.roc.toFixed(4)}</td>
        <td class="mono">${m.pr.toFixed(4)}</td>
        <td class="mono">${(m.r1 * 100).toFixed(1)}%</td>
        <td class="mono">${(m.r5 * 100).toFixed(1)}%</td>
        <td class="mono">${m.brier.toFixed(4)}</td>
        <td class="mono">${m.blitz_roc.toFixed(4)}</td>
        <td class="mono">${m.rapid_roc.toFixed(4)}</td>
      </tr>
    `).join("");

    const maxAbs = Math.max(...data.liveEval.lrWeights.map((w) => Math.abs(w.weight)), 0.1);
    el("lrWeightsChart").innerHTML = data.liveEval.lrWeights.map((w) => {
      const widthPct = (Math.abs(w.weight) / maxAbs) * 48;
      const isPos = w.weight >= 0;
      const leftPct = isPos ? 50 : 50 - widthPct;
      return `
        <div class="weight-row">
          <span class="mono" style="font-size:0.8rem;color:var(--text-secondary);">${escapeHtml(w.name)}</span>
          <div class="weight-track">
            <div class="weight-zero"></div>
            <div class="weight-bar ${isPos ? "pos" : "neg"}" style="left:${leftPct.toFixed(1)}%;width:${widthPct.toFixed(1)}%;"></div>
          </div>
          <span class="mono" style="text-align:right;font-size:0.8rem;color:${isPos ? "var(--danger)" : "var(--accent)"};">${isPos ? "+" : ""}${w.weight.toFixed(4)}</span>
        </div>
      `;
    }).join("");
  }

  /* ================= INIT ================= */

  function bindHoldToConfirm(btn, onConfirm) {
    if (!btn) return;
    let timer = null;
    const cancel = () => {
      if (timer) { clearTimeout(timer); timer = null; }
      btn.classList.remove("is-holding");
    };
    const start = () => {
      if (timer) return;
      btn.classList.add("is-holding");
      timer = setTimeout(() => {
        timer = null;
        btn.classList.remove("is-holding");
        onConfirm();
      }, 1100);
    };
    btn.addEventListener("pointerdown", start);
    btn.addEventListener("pointerup", cancel);
    btn.addEventListener("pointerleave", cancel);
    btn.addEventListener("pointercancel", cancel);
    btn.addEventListener("keydown", (e) => {
      if ((e.key === " " || e.key === "Enter") && !e.repeat) {
        e.preventDefault();
        start();
      }
    });
    btn.addEventListener("keyup", (e) => {
      if (e.key === " " || e.key === "Enter") cancel();
    });
    btn.addEventListener("blur", cancel);
  }

  function init() {
    try {
      applyTheme(localStorage.getItem(THEME_KEY) || "dark");
      el("contactInput").value = localStorage.getItem(CONTACT_KEY) || "";
      const savedPlat = localStorage.getItem(PLATFORM_KEY);
      if (savedPlat === "chesscom" || savedPlat === "lichess") {
        state.platform = savedPlat;
        document.querySelectorAll("[data-platform]").forEach((b) => {
          b.setAttribute("aria-pressed", b.dataset.platform === savedPlat ? "true" : "false");
        });
      }
    } catch (_err) {
      applyTheme("dark");
    }

    el("themeToggle").addEventListener("click", () => toggleThemeAnimated(el("themeToggle")));

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.querySelectorAll("[data-platform]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.platform = btn.dataset.platform;
        try { localStorage.setItem(PLATFORM_KEY, state.platform); } catch (_err) { /* ignore */ }
        document.querySelectorAll("[data-platform]").forEach((b) => {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        if (el("auditUsername").value.trim()) validateUsernameInput();
      });
    });

    el("auditUsername").addEventListener("input", () => validateUsernameInput(false));

    el("advancedToggle").addEventListener("click", () => {
      const drawer = el("advancedDrawer");
      const open = drawer.classList.toggle("open");
      drawer.hidden = !open;
      el("advancedToggle").setAttribute("aria-expanded", open ? "true" : "false");
      el("advancedCaret").textContent = open ? "-" : "+";
    });

    document.querySelectorAll("[data-period]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.period = btn.dataset.period;
        document.querySelectorAll("[data-period]").forEach((b) => {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
      });
    });

    document.querySelectorAll("[data-tc]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tc = btn.dataset.tc;
        if (state.timeControls.has(tc)) {
          state.timeControls.delete(tc);
          btn.setAttribute("aria-pressed", "false");
        } else {
          state.timeControls.add(tc);
          btn.setAttribute("aria-pressed", "true");
        }
        updateFilterStackBadge();
      });
    });

    el("contactInput").addEventListener("change", () => {
      try { localStorage.setItem(CONTACT_KEY, el("contactInput").value.trim()); } catch (_err) { /* ignore */ }
    });

    bindHoldToConfirm(el("clearCacheBtn"), () => {
      window.ChessAuditClient.clearCache();
      refreshCacheStats();
      el("auditStatus").textContent = "Local opponent profile cache cleared.";
    });

    el("auditSelectAll").addEventListener("change", (e) => {
      const rows = filteredAuditRows();
      rows.forEach((r, idx) => {
        const k = rowSelectionKey(r, idx);
        if (e.target.checked) state.selectedRowKeys.add(k);
        else state.selectedRowKeys.delete(k);
      });
      renderAuditTableRows();
    });

    el("exportSelectedCsvBtn").addEventListener("click", () => {
      const selected = filteredAuditRows().filter((r, idx) => state.selectedRowKeys.has(rowSelectionKey(r, idx)));
      if (!selected.length) return;
      const csv = window.ChessAuditClient.formatAuditCsv(selected);
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `ban_audit_selected_${selected.length}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });

    el("copySelectedUrlsBtn").addEventListener("click", async () => {
      const urls = filteredAuditRows()
        .filter((r, idx) => state.selectedRowKeys.has(rowSelectionKey(r, idx)))
        .map((r) => r.game_url)
        .filter(Boolean);
      if (!urls.length) return;
      try {
        await navigator.clipboard.writeText(urls.join("\n"));
        el("auditStatus").textContent = `Copied ${urls.length} game URL${urls.length === 1 ? "" : "s"} to clipboard.`;
      } catch (_err) {
        el("auditStatus").textContent = `${urls.length} game URL(s) ready (clipboard permission blocked).`;
      }
    });

    el("clearSelectionBtn").addEventListener("click", () => {
      state.selectedRowKeys.clear();
      state.lastCheckedRowIdx = null;
      renderAuditTableRows();
    });

    el("auditResetFiltersBtn").addEventListener("click", () => {
      state.closureFilter = "all";
      state.lossesOnly = false;
      state.auditSearch = "";
      el("lossesOnlyToggle").checked = false;
      el("opponentSearch").value = "";
      document.querySelectorAll("[data-closure]").forEach((b) => {
        b.setAttribute("aria-pressed", b.dataset.closure === "all" ? "true" : "false");
      });
      renderAuditTableRows();
    });

    el("pgnInput").addEventListener("input", (e) => updatePgnLivePreview(e.target.value));
    el("gameUrlInput").addEventListener("input", validateGameUrlInput);

    el("finishLottieHost").addEventListener("click", () => playFinishLottieOnce(true));
    el("auditForm").addEventListener("submit", startLiveScan);
    el("loadSampleAuditBtn").addEventListener("click", () => loadRealSampleAudit(state.samplePlatform));
    el("emptySampleBtn").addEventListener("click", () => loadRealSampleAudit(state.samplePlatform));
    el("tryFallbackSampleBtn").addEventListener("click", loadSampleAudit);

    document.querySelectorAll("[data-sample-platform]").forEach((btn) => {
      btn.addEventListener("click", () => loadRealSampleAudit(btn.dataset.samplePlatform));
    });

    el("refreshLiveScanBtn").addEventListener("click", () => {
      const res = state.auditResult;
      if (!res) return;
      state.platform = res.platform;
      document.querySelectorAll("[data-platform]").forEach((b) => {
        b.setAttribute("aria-pressed", b.dataset.platform === res.platform ? "true" : "false");
      });
      el("auditUsername").value = res.username;
      startLiveScan({ preventDefault() {} });
    });

    el("pauseScanBtn").addEventListener("click", () => {
      if (!state.scanController) return;
      if (state.scanController.isPaused()) {
        if (state.scanPace && state.scanPace.pausedAt) {
          state.scanPace.pausedTotalMs += performance.now() - state.scanPace.pausedAt;
          state.scanPace.pausedAt = 0;
          state.scanPace.lastSampleAt = performance.now();
        }
        state.scanController.resume();
        el("pauseScanBtn").textContent = "Pause";
        el("progressLiveNote").style.display = "block";
        el("progressLiveNote").className = "progress-live-state";
        el("progressLiveNote").textContent = "Resumed - fetching opponent profiles...";
      } else {
        if (state.scanPace) state.scanPace.pausedAt = performance.now();
        state.scanController.pause();
        el("pauseScanBtn").textContent = "Resume";
        el("progressLiveNote").style.display = "block";
        el("progressLiveNote").className = "progress-live-state is-paused";
        el("progressLiveNote").textContent = "Paused by user - click Resume to continue or export partial results below.";
      }
    });

    el("stopScanBtn").addEventListener("click", () => {
      if (state.scanController) state.scanController.stop();
    });

    el("exportPartialBtn").addEventListener("click", () => {
      if (!state.auditResult || !state.auditResult.summary || !state.auditResult.summary.rows.length) return;
      const rows = state.auditResult.summary.rows;
      const csv = window.ChessAuditClient.formatAuditCsv(rows);
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `ban_audit_partial_${(state.auditResult.username || "player").replace(/[^a-zA-Z0-9_-]/g, "")}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });

    document.querySelectorAll("[data-closure]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.closureFilter = btn.dataset.closure;
        document.querySelectorAll("[data-closure]").forEach((b) => {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        renderAuditTableRows();
      });
    });

    el("lossesOnlyToggle").addEventListener("change", (e) => {
      state.lossesOnly = Boolean(e.target.checked);
      renderAuditTableRows();
    });

    el("opponentSearch").addEventListener("input", (e) => {
      state.auditSearch = e.target.value;
      renderAuditTableRows();
    });

    el("exportCsvBtn").addEventListener("click", () => {
      const rows = filteredAuditRows();
      if (!rows.length) return;
      const csv = window.ChessAuditClient.formatAuditCsv(rows);
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `ban_audit_${(state.auditResult.username || "player").replace(/[^a-zA-Z0-9_-]/g, "")}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });

    document.querySelectorAll("[data-input-tab]").forEach((btn) => {
      btn.addEventListener("click", () => setInputTab(btn.dataset.inputTab));
    });

    document.querySelectorAll("[data-side]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.perspective = btn.dataset.side;
        syncPerspectiveButtons();
      });
    });

    el("pgnFileInput").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const text = await file.text();
      el("pgnInput").value = text;
      setInputTab("paste");
      updatePgnLivePreview(text);
      el("analyzerStatus").textContent = `Loaded ${file.name}. Click Analyze Game.`;
    });

    el("loadDemoGameBtn").addEventListener("click", () => {
      const demo = window.SHOWCASE_DATA.games[1];
      renderAnalyzedGame(demo);
      el("analyzerStatus").textContent = "Loaded illustrative showcase game.";
    });

    el("analyzeGameBtn").addEventListener("click", async () => {
      if (state.inputTab === "url") {
        const rawUrl = el("gameUrlInput").value.trim();
        const lm = /^https?:\/\/lichess\.org\/([a-zA-Z0-9]{8})/.exec(rawUrl);
        if (!lm) {
          el("analyzerStatus").textContent = "Paste a valid Lichess game URL (e.g. https://lichess.org/AbCdEfGh), or paste Chess.com PGN directly.";
          el("analyzerStatus").className = "status-msg error";
          return;
        }
        el("analyzerStatus").textContent = "Fetching Lichess PGN...";
        el("analyzerSkeleton").style.display = "grid";
        try {
          const r = await fetch(`https://lichess.org/game/export/${lm[1]}?clocks=true&evals=false`, {
            headers: { Accept: "application/x-chess-pgn" }
          });
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          const pgn = await r.text();
          el("pgnInput").value = pgn;
          updatePgnLivePreview(pgn);
          await analyzePgnInput(pgn);
        } catch (err) {
          el("analyzerStatus").textContent = `Could not fetch URL (${err.message}). Paste the PGN text instead.`;
          el("analyzerStatus").className = "status-msg error";
        } finally {
          el("analyzerSkeleton").style.display = "none";
        }
        return;
      }
      const pgnText = el("pgnInput").value.trim();
      if (!pgnText) {
        el("analyzerStatus").textContent = "Paste a PGN, upload a .pgn file, or click Load Showcase Example.";
        el("analyzerStatus").className = "status-msg error";
        return;
      }
      await analyzePgnInput(pgnText);
    });

    document.querySelectorAll("[data-hos-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.hosCategory = btn.dataset.hosCat;
        document.querySelectorAll("[data-hos-cat]").forEach((b) => {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        renderHallOfShame(true);
      });
    });

    el("hosSearch").addEventListener("input", (e) => {
      state.hosSearch = e.target.value;
      renderHallOfShame(true);
    });

    el("hosSort").addEventListener("change", (e) => {
      state.hosSort = e.target.value;
      renderHallOfShame(true);
    });

    el("hosResetBtn").addEventListener("click", () => {
      state.hosCategory = "All";
      state.hosSearch = "";
      state.hosSort = "oldest";
      el("hosSearch").value = "";
      el("hosSort").value = "oldest";
      document.querySelectorAll("[data-hos-cat]").forEach((b) => {
        b.setAttribute("aria-pressed", b.dataset.hosCat === "All" ? "true" : "false");
      });
      renderHallOfShame(false);
    });

    window.addEventListener("wheel", (e) => {
      if (state.view === "hallofshame" && e.deltaY > 0) {
        state.hosUserIntent = true;
        scheduleHosScrollSync();
      }
    }, { passive: true });

    window.addEventListener("keydown", (e) => {
      if (state.view !== "hallofshame") return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (["PageDown", "ArrowDown", "End", " "].includes(e.key)) {
        state.hosUserIntent = true;
        scheduleHosScrollSync();
      }
    });

    window.addEventListener("scroll", () => {
      if (state.view !== "hallofshame" || !state.hosVisibleItems.length) return;
      scheduleHosScrollSync();
    }, { passive: true });

    refreshCacheStats();
    renderRecentScans();
    renderCheatMeter();
    renderHallOfShame();
    renderShowcase();
    renderAnalyzedGame(window.SHOWCASE_DATA.games[0]);
    if (window.SAMPLE_AUDIT_DATA) {
      loadRealSampleAudit("chesscom");
    }
    const initHash = String(location.hash || "").replace(/^#/, "").toLowerCase();
    if (initHash && ["audit", "analyzer", "cheatmeter", "hallofshame", "showcase"].includes(initHash)) {
      switchView(initHash, false);
    }
    detectCapabilities();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
