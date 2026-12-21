/* Zero-Stockfish Opponent Ban Audit client for Chess.com and Lichess.
   Features streaming scan, pause/resume/stop, HTTP 429 Retry-After backoff,
   persistent localStorage profile cache, closure separation, and safe CSV export. */

(function () {
  "use strict";

  const CACHE_KEY = "fairplay_audit_profile_cache_v1";
  const ARCHIVE_CACHE_KEY = "fairplay_audit_archive_cache_v1";
  const TTL_OPEN_MS = 24 * 3600 * 1000;
  const TTL_CLOSED_MS = 30 * 24 * 3600 * 1000;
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
      localStorage.removeItem(ARCHIVE_CACHE_KEY);
    } catch (_err) {
      /* Ignore storage errors */
    }
  }

  function loadArchiveCache() {
    try {
      const raw = localStorage.getItem(ARCHIVE_CACHE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_err) {
      return {};
    }
  }

  function saveArchiveCache(ac) {
    try {
      const keys = Object.keys(ac);
      if (keys.length > 24) {
        keys.sort((a, b) => (ac[a].ts || 0) - (ac[b].ts || 0));
        keys.slice(0, keys.length - 18).forEach((k) => { delete ac[k]; });
      }
      localStorage.setItem(ARCHIVE_CACHE_KEY, JSON.stringify(ac));
    } catch (_err) {
      /* Ignore storage quota limits gracefully */
    }
  }

  function isCompletedArchiveMonth(archiveUrl) {
    const m = /\/(\d{4})\/(\d{2})$/.exec(archiveUrl || "");
    if (!m) return false;
    const now = new Date();
    const y = parseInt(m[1], 10);
    const mo = parseInt(m[2], 10);
    return y < now.getUTCFullYear() || (y === now.getUTCFullYear() && mo < now.getUTCMonth() + 1);
  }

  async function runAdaptivePool(items, workerFn, opts) {
    let effectiveMax = opts.maxConcurrency || 6;
    const minConc = opts.minConcurrency || 1;
    let targetConc = Math.min(effectiveMax, opts.initialConcurrency || effectiveMax);
    let active = 0;
    let nextIdx = 0;
    let completed = 0;
    let healthySinceLimit = 0;
    let rateLimits = 0;
    let peakConc = 0;
    let cooldownUntil = 0;
    let abortedErr = null;

    return new Promise((resolve, reject) => {
      if (!items.length) {
        resolve({ rateLimits: 0, peakConc: 0 });
        return;
      }

      const pump = () => {
        if (abortedErr) return;
        if (completed >= items.length) {
          resolve({ rateLimits, peakConc });
          return;
        }
        const now = Date.now();
        if (cooldownUntil > now) {
          setTimeout(pump, Math.min(cooldownUntil - now, 250));
          return;
        }
        while (active < targetConc && nextIdx < items.length) {
          const idx = nextIdx++;
          active += 1;
          if (active > peakConc) peakConc = active;
          Promise.resolve(workerFn(items[idx], idx))
            .then((res) => {
              if (res && res.rateLimited) {
                rateLimits += 1;
                healthySinceLimit = 0;
                targetConc = Math.max(minConc, targetConc - 1);
                if (rateLimits >= 2) {
                  effectiveMax = Math.max(minConc, targetConc);
                }
                cooldownUntil = Math.max(cooldownUntil, Date.now() + (res.cooldownMs || 800));
              } else {
                healthySinceLimit += 1;
                if (targetConc < effectiveMax && healthySinceLimit >= 40) {
                  targetConc += 1;
                  healthySinceLimit = 0;
                }
              }
            })
            .catch((err) => {
              if (err && err.name === "AbortError") {
                abortedErr = err;
                reject(err);
              }
            })
            .finally(() => {
              active -= 1;
              completed += 1;
              if (!abortedErr) pump();
            });
        }
      };
      pump();
    });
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

  async function fetchWithBackoff(url, options, signal, onStatus, stats) {
    let delayMs = 1200;
    for (let attempt = 0; attempt < 5; attempt += 1) {
      const resp = await fetch(url, { ...options, signal });
      if (resp.status === 429) {
        if (stats) stats.rateLimitHits = (stats.rateLimitHits || 0) + 1;
        const retryAfter = parseInt(resp.headers.get("Retry-After") || "0", 10);
        const waitMs = retryAfter > 0 ? Math.min(retryAfter * 1000, 30000) : delayMs;
        const waitSec = Math.max(1, Math.ceil(waitMs / 1000));
        if (onStatus) {
          onStatus(
            `Rate-limited (HTTP 429, hit #${stats ? stats.rateLimitHits : attempt + 1}) - retrying in ${waitSec}s (not frozen)...`,
            { state: "throttled", waitSec, rateLimitHits: stats ? stats.rateLimitHits : attempt + 1 }
          );
        }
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
    const tTotal0 = performance.now();
    const timings = {
      profileMs: 0,
      archivesMs: 0,
      parseMs: 0,
      opponentsMs: 0,
      totalMs: 0,
      archiveCacheHits: 0,
      opponentsFetched: 0,
      rateLimitHits: 0,
      concurrencyPeak: 1
    };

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
    const archiveCache = loadArchiveCache();
    let cacheHits = 0;

    opts.onProgress({
      phase: "profile",
      label: `Loading ${user} profile and archives...`,
      done: 0,
      total: 1
    });
    const tProf0 = performance.now();
    const [profResp, archResp] = await Promise.all([
      fetchWithBackoff(ccUrl(`/pub/player/${encodeURIComponent(user)}`), { headers: reqHeaders }, controller.signal, opts.onStatus, timings),
      fetchWithBackoff(ccUrl(`/pub/player/${encodeURIComponent(user)}/games/archives`), { headers: reqHeaders }, controller.signal, opts.onStatus, timings)
    ]);
    if (profResp.status === 404) throw new Error(`Chess.com user "${user}" was not found.`);
    if (archResp.status === 404) throw new Error(`No game archives found for "${user}".`);
    const [playerProfile, archData] = await Promise.all([profResp.json(), archResp.json()]);
    timings.profileMs = Math.round(performance.now() - tProf0);

    let archives = Array.isArray(archData.archives) ? archData.archives.slice().reverse() : [];
    if (cutoff > 0) {
      archives = archives.filter((u) => {
        const m = /\/(\d{4})\/(\d{2})$/.exec(u);
        if (!m) return true;
        const endOfMonth = Date.UTC(parseInt(m[1], 10), parseInt(m[2], 10), 1) / 1000;
        return endOfMonth >= cutoff;
      });
    }

    // Parallel monthly archive fetch (concurrency 4) + immutable past-month cache
    const tArch0 = performance.now();
    const archiveResults = new Array(archives.length);
    let archivesDone = 0;
    await runAdaptivePool(
      archives,
      async (archUrl, idx) => {
        await controller.waitIfPaused();
        const cacheKey = `cc_arch:${archUrl}`;
        const immutable = isCompletedArchiveMonth(archUrl);
        if (immutable && archiveCache[cacheKey] && Array.isArray(archiveCache[cacheKey].games)) {
          archiveResults[idx] = archiveCache[cacheKey].games;
          timings.archiveCacheHits += 1;
        } else {
          const archivePath = archUrl.replace(/^https:\/\/api\.chess\.com/, "");
          const resp = await fetchWithBackoff(ccUrl(archivePath), { headers: reqHeaders }, controller.signal, opts.onStatus, timings);
          if (resp.ok) {
            const data = await resp.json();
            const rawList = Array.isArray(data.games) ? data.games : [];
            // Strip bulky fields before storing immutable month summaries
            const slim = rawList.map((g) => ({
              uuid: g.uuid || "",
              url: g.url || "",
              end_time: g.end_time || 0,
              time_class: g.time_class || "",
              time_control: g.time_control || "",
              rated: g.rated !== false,
              white: g.white ? { username: g.white.username, rating: g.white.rating, result: g.white.result } : null,
              black: g.black ? { username: g.black.username, rating: g.black.rating, result: g.black.result } : null,
              pgn: g.pgn || ""
            }));
            archiveResults[idx] = slim;
            if (immutable && slim.length <= 600) {
              // Cache without PGN to stay far below localStorage quota
              archiveCache[cacheKey] = {
                ts: Date.now(),
                games: slim.map((s) => ({ ...s, pgn: "" }))
              };
            }
          } else {
            archiveResults[idx] = [];
          }
        }
        archivesDone += 1;
        opts.onProgress({
          label: `Loaded ${archivesDone} of ${archives.length} monthly archives...`,
          done: archivesDone,
          total: archives.length
        });
      },
      { maxConcurrency: 4, initialConcurrency: 4, minConcurrency: 1 }
    );
    saveArchiveCache(archiveCache);
    timings.archivesMs = Math.round(performance.now() - tArch0);

    // Parse & deduplicate games
    const tParse0 = performance.now();
    const scannedGames = [];
    const seenIds = new Set();
    const opponents = new Set();

    for (const games of archiveResults) {
      if (!Array.isArray(games)) continue;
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
    timings.parseMs = Math.round(performance.now() - tParse0);

    // Split cached vs uncached opponents so cached ones cost 0ms
    const tOpp0 = performance.now();
    const uncachedOpps = [];
    for (const oppName of opponents) {
      const cacheKey = `chesscom:${oppName}`;
      if (getCachedProfile(cache, cacheKey)) {
        cacheHits += 1;
      } else {
        uncachedOpps.push(oppName);
      }
    }

    let checkedUncached = 0;
    let lastSaveAt = Date.now();
    let lastPartialEmitAt = 0;
    const totalOpps = opponents.size;

    opts.onProgress({
      phase: "opponents",
      label: `Checking opponent profiles...`,
      done: cacheHits,
      total: totalOpps,
      cached: cacheHits,
      uncachedDone: 0,
      uncachedTotal: uncachedOpps.length,
      rateLimitHits: timings.rateLimitHits,
      rateLimitedNow: false
    });

    const poolStats = await runAdaptivePool(
      uncachedOpps,
      async (oppName) => {
        await controller.waitIfPaused();
        const cacheKey = `chesscom:${oppName}`;
        const prev429 = timings.rateLimitHits;
        try {
          const pResp = await fetchWithBackoff(
            ccUrl(`/pub/player/${encodeURIComponent(oppName)}`),
            { headers: reqHeaders },
            controller.signal,
            opts.onStatus,
            timings
          );
          if (pResp.ok) {
            const pJson = await pResp.json();
            const cls = classifyClosure("chesscom", pJson);
            cache[cacheKey] = { closure_category: cls.category, closure_reason: cls.reason, ts: Date.now() };
          } else if (pResp.status === 404) {
            cache[cacheKey] = { closure_category: "open", closure_reason: "not_found", ts: Date.now() };
          }
          timings.opponentsFetched += 1;
        } catch (err) {
          if (err.name === "AbortError") throw err;
        }
        checkedUncached += 1;
        const now = Date.now();
        if (now - lastSaveAt > 3000) {
          saveCache(cache);
          lastSaveAt = now;
        }
        const hit429 = timings.rateLimitHits > prev429;
        if (checkedUncached % 4 === 0 || checkedUncached === uncachedOpps.length || hit429) {
          opts.onProgress({
            phase: "opponents",
            label: `Checking opponent profiles...`,
            done: cacheHits + checkedUncached,
            total: totalOpps,
            cached: cacheHits,
            uncachedDone: checkedUncached,
            uncachedTotal: uncachedOpps.length,
            rateLimitHits: timings.rateLimitHits,
            rateLimitedNow: hit429
          });
        }
        if (opts.onPartialUpdate && now - lastPartialEmitAt > 900) {
          lastPartialEmitAt = now;
          for (const g of scannedGames) {
            const e = cache[g.opponent_key];
            if (e) { g.closure_category = e.closure_category; g.closure_reason = e.closure_reason; }
          }
          opts.onPartialUpdate(scannedGames, cacheHits);
        }
        return { rateLimited: hit429, cooldownMs: 800 };
      },
      { maxConcurrency: 5, initialConcurrency: 4, minConcurrency: 2 }
    );
    saveCache(cache);
    timings.opponentsMs = Math.round(performance.now() - tOpp0);
    timings.concurrencyPeak = Math.max(timings.concurrencyPeak, poolStats.peakConc);

    for (const g of scannedGames) {
      const entry = cache[g.opponent_key];
      if (entry) {
        g.closure_category = entry.closure_category;
        g.closure_reason = entry.closure_reason;
      }
      // Drop PGN on non-banned games to minimize memory footprint
      if (g.closure_category === "open") g.pgn = "";
    }

    timings.totalMs = Math.round(performance.now() - tTotal0);
    return {
      username: playerProfile.username || user,
      platform: "chesscom",
      cacheHits,
      opponentsChecked: opponents.size,
      timings,
      games: scannedGames,
      behavioralSignals: computeBehavioralSignals(scannedGames, playerProfile.joined || null)
    };
  }

  async function scanLichess(opts, controller) {
    const tTotal0 = performance.now();
    const timings = {
      profileMs: 0,
      archivesMs: 0,
      parseMs: 0,
      opponentsMs: 0,
      totalMs: 0,
      opponentsFetched: 0,
      rateLimitHits: 0,
      concurrencyPeak: 1
    };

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

    const liHeaders = { Accept: "application/json" };
    const ndHeaders = { Accept: "application/x-ndjson" };
    if (opts.lichessToken) {
      liHeaders.Authorization = `Bearer ${opts.lichessToken}`;
      ndHeaders.Authorization = `Bearer ${opts.lichessToken}`;
    }

    const params = new URLSearchParams({
      max: "1000",
      clocks: "true",
      pgnInJson: "true",
      opening: "false"
    });
    if (perfTypes) params.set("perfType", perfTypes);
    if (cutoff > 0) params.set("since", String(cutoff * 1000));

    opts.onProgress({ label: `Fetching Lichess profile & streaming games for ${user}...`, done: 0, total: 1000 });
    const tProf0 = performance.now();
    const [profResp, gamesResp] = await Promise.all([
      fetchWithBackoff(`https://lichess.org/api/user/${encodeURIComponent(user)}`, { headers: liHeaders }, controller.signal, opts.onStatus, timings),
      fetchWithBackoff(`https://lichess.org/api/games/user/${encodeURIComponent(user)}?${params.toString()}`, { headers: ndHeaders }, controller.signal, opts.onStatus, timings)
    ]);
    if (profResp.status === 404) throw new Error(`Lichess user "${user}" was not found.`);
    const playerProfile = await profResp.json();
    timings.profileMs = Math.round(performance.now() - tProf0);

    const tArch0 = performance.now();
    const text = await gamesResp.text();
    timings.archivesMs = Math.round(performance.now() - tArch0);

    const tParse0 = performance.now();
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
    timings.parseMs = Math.round(performance.now() - tParse0);

    const tOpp0 = performance.now();
    const toFetch = [];
    for (const oppId of opponents) {
      const key = `lichess:${oppId}`;
      if (getCachedProfile(cache, key)) cacheHits += 1;
      else toFetch.push(oppId);
    }

    const batchHeaders = { "Content-Type": "text/plain", Accept: "application/json" };
    if (opts.lichessToken) batchHeaders.Authorization = `Bearer ${opts.lichessToken}`;

    const totalLichessOpps = opponents.size;
    for (let i = 0; i < toFetch.length; i += 300) {
      await controller.waitIfPaused();
      const batch = toFetch.slice(i, i + 300);
      const batchDone = Math.min(i + batch.length, toFetch.length);
      opts.onProgress({
        phase: "opponents",
        label: `Batch-checking Lichess opponents (up to 300/req)...`,
        done: cacheHits + batchDone,
        total: totalLichessOpps,
        cached: cacheHits,
        uncachedDone: batchDone,
        uncachedTotal: toFetch.length,
        rateLimitHits: timings.rateLimitHits,
        rateLimitedNow: false
      });
      const resp = await fetchWithBackoff(
        "https://lichess.org/api/users",
        {
          method: "POST",
          headers: batchHeaders,
          body: batch.join(",")
        },
        controller.signal,
        opts.onStatus,
        timings
      );
      if (resp.ok) {
        const profiles = await resp.json();
        timings.opponentsFetched += batch.length;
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
      if (i + 300 < toFetch.length) await sleep(80, controller.signal);
    }
    timings.opponentsMs = Math.round(performance.now() - tOpp0);

    for (const g of scannedGames) {
      const entry = cache[g.opponent_key];
      if (entry) {
        g.closure_category = entry.closure_category;
        g.closure_reason = entry.closure_reason;
      }
      if (g.closure_category === "open") g.pgn = "";
    }

    timings.totalMs = Math.round(performance.now() - tTotal0);
    return {
      username: playerProfile.username || user,
      platform: "lichess",
      cacheHits,
      opponentsChecked: opponents.size,
      timings,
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
