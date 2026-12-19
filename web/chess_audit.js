/* Zero-Stockfish Opponent Ban Audit client for Chess.com and Lichess.
   Features streaming scan, pause/resume/stop, HTTP 429 Retry-After backoff,
   persistent localStorage profile cache, closure separation, and safe CSV export. */

(function () {
  "use strict";

  const CACHE_KEY = "fairplay_audit_profile_cache_v1";
  const TTL_OPEN_MS = 24 * 3600 * 1000;
  const TTL_CLOSED_MS = 7 * 24 * 3600 * 1000;
  const CSV_FORMULA_PREFIXES = ["=", "+", "-", "@", "\t", "\r"];

  function sleep(ms, signal) {
    return new Promise((resolve, reject) => {
      if (signal && signal.aborted) {
        reject(new DOMException("Scan aborted", "AbortError"));
        return;
      }
      const timer = setTimeout(resolve, ms);
      if (signal) {
        signal.addEventListener("abort", () => {
          clearTimeout(timer);
          reject(new DOMException("Scan aborted", "AbortError"));
        }, { once: true });
      }
    });
  }

  function loadCache() {
    try {
      const raw = localStorage.getItem(CACHE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_err) {
      return {};
    }
  }

  function saveCache(cache) {
    try {
      const keys = Object.keys(cache);
      if (keys.length > 2500) {
        keys.sort((a, b) => (cache[a].ts || 0) - (cache[b].ts || 0));
        keys.slice(0, keys.length - 2000).forEach((k) => { delete cache[k]; });
      }
      localStorage.setItem(CACHE_KEY, JSON.stringify(cache));
    } catch (_err) {
      /* Ignore storage quota limits gracefully */
    }
  }

  function getCachedProfile(cache, key) {
    const entry = cache[key];
    if (!entry || !entry.ts) return null;
    const ttl = entry.closure_category && entry.closure_category !== "open" ? TTL_CLOSED_MS : TTL_OPEN_MS;
    if (Date.now() - entry.ts > ttl) {
      delete cache[key];
      return null;
    }
    return entry;
  }

  function clearCache() {
    try {
      localStorage.removeItem(CACHE_KEY);
    } catch (_err) {
      /* Ignore storage errors */
    }
  }

  function getCacheCount() {
    return Object.keys(loadCache()).length;
  }

  function periodCutoffSec(period) {
    const now = Math.floor(Date.now() / 1000);
    if (period === "6m") return now - 183 * 86400;
    if (period === "12m") return now - 365 * 86400;
    if (period === "3y") return now - 3 * 365 * 86400;
    return 0;
  }

  function classifyClosure(platform, profile) {
    if (!profile) return { category: "open", reason: "open" };
    if (platform === "chesscom") {
      const status = String(profile.status || "").toLowerCase();
      if (status.includes("fair_play")) {
        return { category: "fair_play", reason: status };
      }
      if (status.startsWith("closed")) {
        return { category: "abuse_or_tos", reason: status };
      }
      return { category: "open", reason: status || "active" };
    }
    if (platform === "lichess") {
      if (profile.tosViolation) {
        return { category: "fair_play", reason: "tosViolation" };
      }
      if (profile.disabled) {
        return { category: "abuse_or_tos", reason: "disabled (non-ToS)" };
      }
      return { category: "open", reason: "active" };
    }
    return { category: "open", reason: "open" };
  }

  function safeCsvCell(val) {
    if (val === null || val === undefined) return "";
    if (typeof val === "number") return String(val);
    const text = String(val);
    if (text && CSV_FORMULA_PREFIXES.includes(text[0])) {
      return "'" + text;
    }
    return text;
  }

  function formatAuditCsv(rows) {
    const cols = [
      "date", "platform", "speed", "opponent", "closure_reason",
      "closure_category", "result", "player_rating", "opponent_rating",
      "rating_delta", "game_url"
    ];
    const esc = (s) => {
      const val = safeCsvCell(s);
      return /[",\n\r]/.test(val) ? `"${val.replace(/"/g, '""')}"` : val;
    };
    const lines = [cols.join(",")];
    for (const r of rows) {
      lines.push(cols.map((c) => esc(r[c])).join(","));
    }
    return lines.join("\n") + "\n";
  }

  function computeBehavioralSignals(games, createdAtSec) {
    const ordered = games.slice().sort((a, b) => (a.timestamp || 0) - (b.timestamp || 0));
    let curStreak = 0;
    let longestStreak = 0;
    let peakRating = null;
    const pts = [];

    for (const g of ordered) {
      if (g.result === "win") {
        curStreak += 1;
        if (curStreak > longestStreak) longestStreak = curStreak;
      } else {
        curStreak = 0;
      }
      if (typeof g.player_rating === "number" && Number.isFinite(g.player_rating)) {
        peakRating = peakRating === null ? g.player_rating : Math.max(peakRating, g.player_rating);
        if (g.timestamp) pts.push([g.timestamp, g.player_rating]);
      }
    }

    let maxSpike = 0;
    const winSec = 30 * 86400;
    for (let i = 0; i < pts.length; i += 1) {
      for (let j = i + 1; j < pts.length; j += 1) {
        if (pts[j][0] - pts[i][0] > winSec) break;
        const diff = pts[j][1] - pts[i][1];
        if (diff > maxSpike) maxSpike = diff;
      }
    }

    const ageDays = createdAtSec ? Math.max(0, Math.floor((Date.now() / 1000 - createdAtSec) / 86400)) : null;
    const flags = [];
    if (maxSpike >= 150) flags.push(`30-day rating jump +${Math.round(maxSpike)} Elo`);
    if (longestStreak >= 10) flags.push(`${longestStreak}-game win streak`);
    if (ageDays !== null && ageDays <= 120 && peakRating !== null && peakRating >= 1800) {
      flags.push(`New account (${ageDays}d) reached ${Math.round(peakRating)} Elo`);
    }

    return {
      longestWinStreak: longestStreak,
      maxRatingSpike30d: Math.round(maxSpike),
      peakRating: peakRating !== null ? Math.round(peakRating) : null,
      accountAgeDays: ageDays,
      flags
    };
  }

  function summarizeAudit(allGames, lossesOnly) {
    const dedup = new Map();
    for (const g of allGames) {
      const key = `${g.platform}|${g.game_id}`;
      if (g.game_id) dedup.set(key, g);
    }
    const list = Array.from(dedup.values());
    let uw = 0, ud = 0, ul = 0;
    for (const g of list) {
      if (g.result === "win") uw += 1;
      else if (g.result === "draw") ud += 1;
      else if (g.result === "loss") ul += 1;
    }
    const usualPct = list.length ? Math.round(((uw + 0.5 * ud) / list.length) * 1000) / 10 : 0;

    const banned = list.filter((g) => g.closure_category === "fair_play" || g.closure_category === "abuse_or_tos");
    const fpCount = banned.filter((g) => g.closure_category === "fair_play").length;
    const abuseCount = banned.filter((g) => g.closure_category === "abuse_or_tos").length;
    let bw = 0, bd = 0, bl = 0, ratingLost = 0, netDelta = 0;
    const oppSet = new Set();
    for (const g of banned) {
      oppSet.add(`${g.platform}|${String(g.opponent || "").toLowerCase()}`);
      if (g.result === "win") bw += 1;
      else if (g.result === "draw") bd += 1;
      else if (g.result === "loss") bl += 1;
      if (typeof g.rating_delta === "number" && Number.isFinite(g.rating_delta)) {
        netDelta += g.rating_delta;
        if (g.rating_delta < 0) ratingLost += Math.abs(g.rating_delta);
      }
    }
    const bannedPct = banned.length ? Math.round(((bw + 0.5 * bd) / banned.length) * 1000) / 10 : null;
    const visible = banned
      .filter((g) => !lossesOnly || g.result === "loss")
      .sort((a, b) => String(b.date || "").localeCompare(String(a.date || "")));

    return {
      totalGamesScanned: list.length,
      usualWdl: { win: uw, draw: ud, loss: ul },
      usualScorePct: usualPct,
      uniqueBannedOpponents: oppSet.size,
      gamesVsBanned: banned.length,
      gamesVsFairPlay: fpCount,
      gamesVsAbuse: abuseCount,
      bannedWdl: { win: bw, draw: bd, loss: bl },
      bannedScorePct: bannedPct,
      ratingPointsLost: Math.round(ratingLost),
      netRatingDelta: Math.round(netDelta),
      rows: visible
    };
  }

  async function fetchWithBackoff(url, options, signal, onStatus) {
    let delayMs = 1500;
    for (let attempt = 0; attempt < 5; attempt += 1) {
      const resp = await fetch(url, { ...options, signal });
      if (resp.status === 429) {
        const retryAfter = parseInt(resp.headers.get("Retry-After") || "0", 10);
        const waitMs = retryAfter > 0 ? Math.min(retryAfter * 1000, 30000) : delayMs;
        if (onStatus) onStatus(`Rate limited (HTTP 429). Waiting ${Math.ceil(waitMs / 1000)}s...`);
        await sleep(waitMs, signal);
        delayMs = Math.min(delayMs * 2, 30000);
        continue;
      }
      if (resp.status === 404) {
        return resp;
      }
      if (resp.status >= 400 && resp.status < 500) {
        throw new Error(`HTTP ${resp.status}: request rejected for ${url}`);
      }
      if (!resp.ok) {
        if (attempt === 4) throw new Error(`HTTP ${resp.status} after retries`);
        await sleep(delayMs, signal);
        delayMs = Math.min(delayMs * 2, 20000);
        continue;
      }
      return resp;
    }
    throw new Error("Exhausted retry attempts.");
  }

  function mapChessComSpeed(g) {
    const tc = String(g.time_class || "").toLowerCase();
    if (tc === "bullet") {
      const raw = String(g.time_control || "");
      const base = parseInt(raw.split("+")[0], 10);
      if (Number.isFinite(base) && base < 30) return "ultrabullet";
      return "bullet";
    }
    if (["blitz", "rapid", "daily", "classical"].includes(tc)) return tc;
    return "blitz";
  }

  async function scanChessCom(opts, controller) {
    const user = opts.username.trim().toLowerCase();
    const cutoff = periodCutoffSec(opts.period);
    const allowedTc = new Set(opts.timeControls);
    const useProxy = Boolean(opts.useProxy);
    const reqHeaders = { Accept: "application/json" };
    if (useProxy && opts.contact) {
      reqHeaders["X-Chesscom-Contact"] = opts.contact;
    }
    const ccUrl = (apiPath) => useProxy
      ? `/api/chesscom?path=${encodeURIComponent(apiPath)}`
      : `https://api.chess.com${apiPath}`;

    const cache = loadCache();
    let cacheHits = 0;

    opts.onProgress({ label: `Loading ${user} profile and archives...`, done: 0, total: 1 });
    const profResp = await fetchWithBackoff(
      ccUrl(`/pub/player/${encodeURIComponent(user)}`),
      { headers: reqHeaders },
      controller.signal,
      opts.onStatus
    );
    if (profResp.status === 404) throw new Error(`Chess.com user "${user}" was not found.`);
    const playerProfile = await profResp.json();

    const archResp = await fetchWithBackoff(
      ccUrl(`/pub/player/${encodeURIComponent(user)}/games/archives`),
      { headers: reqHeaders },
      controller.signal,
      opts.onStatus
    );
    if (archResp.status === 404) throw new Error(`No game archives found for "${user}".`);
    const archData = await archResp.json();
    let archives = Array.isArray(archData.archives) ? archData.archives.slice().reverse() : [];

    if (cutoff > 0) {
      archives = archives.filter((u) => {
        const m = /\/(\d{4})\/(\d{2})$/.exec(u);
        if (!m) return true;
        const endOfMonth = Date.UTC(parseInt(m[1], 10), parseInt(m[2], 10), 1) / 1000;
        return endOfMonth >= cutoff;
      });
    }

    const scannedGames = [];
    const seenIds = new Set();
    const opponents = new Set();

    for (let i = 0; i < archives.length; i += 1) {
      await controller.waitIfPaused();
      opts.onProgress({
        label: `Scanning archive ${i + 1} of ${archives.length}...`,
        done: i,
        total: archives.length
      });
      const archivePath = archives[i].replace(/^https:\/\/api\.chess\.com/, "");
      const resp = await fetchWithBackoff(
        ccUrl(archivePath),
        { headers: reqHeaders },
        controller.signal,
        opts.onStatus
      );
      if (!resp.ok) continue;
      const data = await resp.json();
      const games = Array.isArray(data.games) ? data.games : [];

      for (const g of games) {
        if (!g.end_time || (cutoff > 0 && g.end_time < cutoff)) continue;
        const speed = mapChessComSpeed(g);
        if (!allowedTc.has(speed)) continue;
        const gid = g.uuid || g.url || "";
        if (!gid || seenIds.has(gid)) continue;
        seenIds.add(gid);

        const isWhite = g.white && String(g.white.username || "").toLowerCase() === user;
        const me = isWhite ? g.white : g.black;
        const opp = isWhite ? g.black : g.white;
        if (!me || !opp || !opp.username) continue;

        const oppName = String(opp.username).toLowerCase();
        opponents.add(oppName);

        let result = "draw";
        const myRes = String(me.result || "").toLowerCase();
        if (myRes === "win") result = "win";
        else if (["checkmated", "timeout", "resigned", "lose", "abandoned", "kingofthehill", "threecheck", "bughousepartnerlose"].includes(myRes)) {
          result = "loss";
        }

        scannedGames.push({
          game_id: gid,
          platform: "chesscom",
          speed,
          rated: g.rated !== false,
          timestamp: g.end_time,
          date: new Date(g.end_time * 1000).toISOString().slice(0, 10),
          opponent: opp.username,
          opponent_key: `chesscom:${oppName}`,
          result,
          player_rating: typeof me.rating === "number" ? me.rating : null,
          opponent_rating: typeof opp.rating === "number" ? opp.rating : null,
          rating_delta: null,
          game_url: g.url || "",
          pgn: g.pgn || "",
          perspective: isWhite ? "white" : "black",
          closure_category: "open",
          closure_reason: "active"
        });
      }
      await sleep(80, controller.signal);
    }

    // Derive approximate rating_delta per speed across consecutive rated games
    const bySpeed = new Map();
    for (const g of scannedGames) {
      if (!g.rated || typeof g.player_rating !== "number") continue;
      if (!bySpeed.has(g.speed)) bySpeed.set(g.speed, []);
      bySpeed.get(g.speed).push(g);
    }
    for (const list of bySpeed.values()) {
      list.sort((a, b) => a.timestamp - b.timestamp);
      for (let i = 1; i < list.length; i += 1) {
        const diff = list[i].player_rating - list[i - 1].player_rating;
        if (Number.isFinite(diff) && Math.abs(diff) <= 80) {
          list[i].rating_delta = diff;
        }
      }
    }

    const oppList = Array.from(opponents);
    for (let i = 0; i < oppList.length; i += 1) {
      await controller.waitIfPaused();
      const oppName = oppList[i];
      const cacheKey = `chesscom:${oppName}`;
      let entry = getCachedProfile(cache, cacheKey);
      if (entry) {
        cacheHits += 1;
      } else {
        opts.onProgress({
          label: `Checking opponent ${i + 1} of ${oppList.length} (${cacheHits} cached)...`,
          done: i + 1,
          total: oppList.length
        });
        try {
          const pResp = await fetchWithBackoff(
            ccUrl(`/pub/player/${encodeURIComponent(oppName)}`),
            { headers: reqHeaders },
            controller.signal,
            opts.onStatus
          );
          if (pResp.ok) {
            const pJson = await pResp.json();
            const cls = classifyClosure("chesscom", pJson);
            entry = { closure_category: cls.category, closure_reason: cls.reason, ts: Date.now() };
            cache[cacheKey] = entry;
            if (i % 15 === 0) saveCache(cache);
          }
        } catch (err) {
          if (err.name === "AbortError") throw err;
        }
        await sleep(60, controller.signal);
      }
    }
    saveCache(cache);

    for (const g of scannedGames) {
      const entry = cache[g.opponent_key];
      if (entry) {
        g.closure_category = entry.closure_category;
        g.closure_reason = entry.closure_reason;
      }
    }

    return {
      username: playerProfile.username || user,
      platform: "chesscom",
      cacheHits,
      games: scannedGames,
      behavioralSignals: computeBehavioralSignals(scannedGames, playerProfile.joined || null)
    };
  }

  async function scanLichess(opts, controller) {
    const user = opts.username.trim().toLowerCase();
    const cutoff = periodCutoffSec(opts.period);
    const allowedTc = new Set(opts.timeControls);
    const perfMap = {
      ultrabullet: "ultraBullet",
      bullet: "bullet",
      blitz: "blitz",
      rapid: "rapid",
      classical: "classical",
      daily: "correspondence"
    };
    const perfTypes = opts.timeControls.map((t) => perfMap[t]).filter(Boolean).join(",");
    const cache = loadCache();
    let cacheHits = 0;

    opts.onProgress({ label: `Fetching Lichess profile for ${user}...`, done: 0, total: 1 });
    const profResp = await fetchWithBackoff(
      `https://lichess.org/api/user/${encodeURIComponent(user)}`,
      { headers: { Accept: "application/json" } },
      controller.signal,
      opts.onStatus
    );
    if (profResp.status === 404) throw new Error(`Lichess user "${user}" was not found.`);
    const playerProfile = await profResp.json();

    const params = new URLSearchParams({
      max: "400",
      clocks: "true",
      pgnInJson: "true",
      opening: "false"
    });
    if (perfTypes) params.set("perfType", perfTypes);
    if (cutoff > 0) params.set("since", String(cutoff * 1000));

    opts.onProgress({ label: `Streaming games for ${user}...`, done: 0, total: 400 });
    const gamesResp = await fetchWithBackoff(
      `https://lichess.org/api/games/user/${encodeURIComponent(user)}?${params.toString()}`,
      { headers: { Accept: "application/x-ndjson" } },
      controller.signal,
      opts.onStatus
    );

    const text = await gamesResp.text();
    const lines = text.split("\n").filter((l) => l.trim().length > 0);
    const scannedGames = [];
    const opponents = new Set();

    for (const line of lines) {
      let g;
      try {
        g = JSON.parse(line);
      } catch (_err) {
        continue;
      }
      const speedRaw = String(g.speed || "").toLowerCase();
      const speed = speedRaw === "correspondence" ? "daily" : speedRaw;
      if (!allowedTc.has(speed)) continue;

      const wUser = g.players && g.players.white && g.players.white.user;
      const bUser = g.players && g.players.black && g.players.black.user;
      if (!wUser || !bUser) continue;

      const isWhite = String(wUser.id || wUser.name || "").toLowerCase() === user;
      const meSide = isWhite ? g.players.white : g.players.black;
      const oppSide = isWhite ? g.players.black : g.players.white;
      const oppObj = oppSide.user;
      const oppId = String(oppObj.id || oppObj.name || "").toLowerCase();
      if (!oppId) continue;

      opponents.add(oppId);
      let result = "draw";
      if (g.winner === "white") result = isWhite ? "win" : "loss";
      else if (g.winner === "black") result = isWhite ? "loss" : "win";

      const tsSec = Math.floor((g.createdAt || Date.now()) / 1000);
      scannedGames.push({
        game_id: g.id,
        platform: "lichess",
        speed,
        timestamp: tsSec,
        date: new Date(tsSec * 1000).toISOString().slice(0, 10),
        opponent: oppObj.name || oppObj.id,
        opponent_key: `lichess:${oppId}`,
        result,
        player_rating: typeof meSide.rating === "number" ? meSide.rating : null,
        opponent_rating: typeof oppSide.rating === "number" ? oppSide.rating : null,
        rating_delta: typeof meSide.ratingDiff === "number" ? meSide.ratingDiff : null,
        game_url: `https://lichess.org/${g.id}`,
        pgn: g.pgn || "",
        perspective: isWhite ? "white" : "black",
        closure_category: "open",
        closure_reason: "active"
      });
    }

    const toFetch = [];
    for (const oppId of opponents) {
      const key = `lichess:${oppId}`;
      if (getCachedProfile(cache, key)) cacheHits += 1;
      else toFetch.push(oppId);
    }

    for (let i = 0; i < toFetch.length; i += 300) {
      await controller.waitIfPaused();
      const batch = toFetch.slice(i, i + 300);
      opts.onProgress({
        label: `Batch-checking opponents ${Math.min(i + batch.length, toFetch.length)} of ${toFetch.length} (${cacheHits} cached)...`,
        done: Math.min(i + batch.length, toFetch.length),
        total: toFetch.length
      });
      const resp = await fetchWithBackoff(
        "https://lichess.org/api/users",
        {
          method: "POST",
          headers: { "Content-Type": "text/plain", Accept: "application/json" },
          body: batch.join(",")
        },
        controller.signal,
        opts.onStatus
      );
      if (resp.ok) {
        const profiles = await resp.json();
        const foundIds = new Set();
        for (const p of profiles) {
          const pid = String(p.id || p.username || "").toLowerCase();
          foundIds.add(pid);
          const cls = classifyClosure("lichess", p);
          cache[`lichess:${pid}`] = {
            closure_category: cls.category,
            closure_reason: cls.reason,
            ts: Date.now()
          };
        }
        for (const id of batch) {
          if (!foundIds.has(id)) {
            cache[`lichess:${id}`] = { closure_category: "open", closure_reason: "unknown", ts: Date.now() };
          }
        }
        saveCache(cache);
      }
      await sleep(120, controller.signal);
    }

    for (const g of scannedGames) {
      const entry = cache[g.opponent_key];
      if (entry) {
        g.closure_category = entry.closure_category;
        g.closure_reason = entry.closure_reason;
      }
    }

    return {
      username: playerProfile.username || user,
      platform: "lichess",
      cacheHits,
      games: scannedGames,
      behavioralSignals: computeBehavioralSignals(
        scannedGames,
        playerProfile.createdAt ? Math.floor(playerProfile.createdAt / 1000) : null
      )
    };
  }

  function createScanController() {
    const abortCtrl = new AbortController();
    let paused = false;
    let resumeResolver = null;
    return {
      signal: abortCtrl.signal,
      isPaused: () => paused,
      pause() {
        paused = true;
      },
      resume() {
        paused = false;
        if (resumeResolver) {
          const r = resumeResolver;
          resumeResolver = null;
          r();
        }
      },
      stop() {
        paused = false;
        if (resumeResolver) {
          const r = resumeResolver;
          resumeResolver = null;
          r();
        }
        abortCtrl.abort();
      },
      async waitIfPaused() {
        while (paused && !abortCtrl.signal.aborted) {
          await new Promise((resolve) => { resumeResolver = resolve; });
        }
        if (abortCtrl.signal.aborted) {
          throw new DOMException("Scan aborted", "AbortError");
        }
      }
    };
  }

  window.ChessAuditClient = {
    scanChessCom,
    scanLichess,
    summarizeAudit,
    formatAuditCsv,
    computeBehavioralSignals,
    createScanController,
    clearCache,
    getCacheCount
  };
})();
