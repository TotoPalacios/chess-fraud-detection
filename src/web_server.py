"""Lightweight stdlib web server for the zero-build Web Studio under web/.

Works with zero Stockfish installed (serves web/, returns graceful zero-Stockfish PGN previews).
When Stockfish is installed on a desktop machine, POST /api/analyze-game auto-hooks the local
engine via chess_fairplay.engine.evaluate_target_player_game.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import functools
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess.engine
import chess.pgn

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import (
    BASE_DIR,
    DATA_PROCESSED_DIR,
    MULTIPV,
    NODE_LIMIT,
    OPENING_PLY_CUTOFF,
    USER_AGENT,
    WORKER_HASH_MB,
    WORKER_THREADS,
    resolve_stockfish_path,
)
from chess_fairplay.engine import evaluate_target_player_game
from chess_fairplay.game_analysis import (
    build_zero_stockfish_game_preview,
    classify_move_rarity,
    compute_eval_state_splits,
    engine_closeness_pct,
)

WEB_DIR = BASE_DIR / "web"
MAX_BODY_BYTES = 512 * 1024
CHESSCOM_PATH_RE = re.compile(r"^/pub/player/[a-zA-Z0-9_-]{1,64}(?:/games/(?:archives|\d{4}/\d{2}))?$")
_ARCHIVE_MONTH_RE = re.compile(r"/games/(\d{4})/(\d{2})$")
_PROXY_CACHE_MAX = 5000
_PROXY_CACHE: collections.OrderedDict[str, tuple[float, int, bytes]] = collections.OrderedDict()
_PROXY_CACHE_LOCK = threading.Lock()


def _proxy_cache_ttl(api_path: str, status: int) -> int:
    """Return TTL in seconds for cacheable Chess.com PubAPI responses."""
    if status not in (200, 404):
        return 0
    if api_path.endswith("/games/archives"):
        return 300
    m = _ARCHIVE_MONTH_RE.search(api_path)
    if m:
        now = _dt.datetime.now(_dt.timezone.utc)
        yr, mo = int(m.group(1)), int(m.group(2))
        if yr < now.year or (yr == now.year and mo < now.month):
            return 7 * 86400  # Immutable completed month archive
        return 300
    return 86400  # Player profile / status


def sanitize_user_agent(raw: str | None) -> str:
    """Return a safe printable-ASCII User-Agent string capped at 160 chars."""
    candidate = (raw or "").strip()
    if not candidate:
        candidate = os.getenv("CHESSCOM_USER_AGENT", "").strip()
    cleaned = "".join(ch for ch in candidate if 32 <= ord(ch) <= 126).strip()[:160]
    return cleaned or USER_AGENT


def fetch_chesscom_proxy(api_path: str, contact_header: str | None = None) -> tuple[int, bytes, dict[str, str]]:
    """Forward an allowlisted Chess.com PubAPI GET with configurable User-Agent and TTL cache."""
    if not CHESSCOM_PATH_RE.match(api_path or ""):
        return HTTPStatus.BAD_REQUEST, json.dumps({"error": "Invalid Chess.com API path."}).encode("utf-8"), {}

    cache_key = api_path.lower()
    now = time.monotonic()
    with _PROXY_CACHE_LOCK:
        cached = _PROXY_CACHE.get(cache_key)
        if cached is not None:
            exp, cached_status, cached_body = cached
            if exp > now:
                _PROXY_CACHE.move_to_end(cache_key)
                return cached_status, cached_body, {"X-Proxy-Cache": "HIT"}
            del _PROXY_CACHE[cache_key]

    target_url = f"https://api.chess.com{api_path}"
    req = urllib.request.Request(
        target_url,
        headers={
            "Accept": "application/json",
            "User-Agent": sanitize_user_agent(contact_header),
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            status = int(resp.status)
            body = resp.read()
            extra = {"X-Proxy-Cache": "MISS"}
            ra = resp.headers.get("Retry-After")
            if ra:
                extra["Retry-After"] = ra
            ttl = _proxy_cache_ttl(cache_key, status)
            if ttl > 0:
                with _PROXY_CACHE_LOCK:
                    _PROXY_CACHE[cache_key] = (time.monotonic() + ttl, status, body)
                    _PROXY_CACHE.move_to_end(cache_key)
                    while len(_PROXY_CACHE) > _PROXY_CACHE_MAX:
                        _PROXY_CACHE.popitem(last=False)
            return status, body, extra
    except urllib.error.HTTPError as exc:
        extra = {"X-Proxy-Cache": "MISS"}
        if exc.headers and exc.headers.get("Retry-After"):
            extra["Retry-After"] = exc.headers["Retry-After"]
        body = exc.read() or json.dumps({"error": f"Upstream HTTP {exc.code}"}).encode("utf-8")
        status = int(exc.code)
        ttl = _proxy_cache_ttl(cache_key, status)
        if ttl > 0:
            with _PROXY_CACHE_LOCK:
                _PROXY_CACHE[cache_key] = (time.monotonic() + ttl, status, body)
                _PROXY_CACHE.move_to_end(cache_key)
                while len(_PROXY_CACHE) > _PROXY_CACHE_MAX:
                    _PROXY_CACHE.popitem(last=False)
        return status, body, extra
    except urllib.error.URLError as exc:
        return HTTPStatus.BAD_GATEWAY, json.dumps({"error": f"Upstream error: {exc.reason}"}).encode("utf-8"), {}


def get_capabilities() -> dict:
    """Inspect local runtime capabilities without ever launching Stockfish."""
    sf_available = False
    try:
        resolve_stockfish_path()
        sf_available = True
    except FileNotFoundError:
        sf_available = False
    return {
        "stockfish_available": sf_available,
        "chesscom_proxy_available": True,
        "mode": "local_stockfish" if sf_available else "zero_stockfish",
        "eval_cache_exists": (DATA_PROCESSED_DIR / "eval_cache.sqlite").is_file(),
    }


def _suspicion_band(score_pct: float) -> str:
    if score_pct >= 70.0:
        return "High"
    if score_pct >= 40.0:
        return "Elevated"
    return "Low"


def analyze_game_payload(
    pgn_text: str,
    perspective: str = "white",
    *,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    allow_stockfish: bool = True,
) -> dict:
    """Analyze a single PGN, auto-hooking Stockfish only when available and permitted."""
    preview = build_zero_stockfish_game_preview(pgn_text, perspective=perspective)
    if not allow_stockfish:
        return preview

    try:
        sf_path = resolve_stockfish_path()
    except FileNotFoundError:
        return preview

    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return preview

    target_user = preview["black"] if preview["perspective"] == "black" else preview["white"]
    player_elo = preview["black_elo"] if preview["perspective"] == "black" else preview["white_elo"]
    safe_nodes = max(1000, min(int(node_limit), 120000))
    safe_mpv = max(2, min(int(multipv), 3))

    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    try:
        engine.configure({"Threads": WORKER_THREADS, "Hash": WORKER_HASH_MB})
        rows = evaluate_target_player_game(
            game,
            target_user=target_user.lower(),
            group="web_analyze",
            is_cheater=0,
            engine=engine,
            api_order=0,
            node_limit=safe_nodes,
            multipv=safe_mpv,
            opening_ply=OPENING_PLY_CUTOFF,
        )
    finally:
        engine.quit()

    row_by_ply = {int(r["move_number"]) * 2 - (1 if preview["perspective"] == "white" else 0): r for r in rows}
    timeline = []
    scorable_wp = []
    uncommon_top1 = 0
    scorable_count = 0

    for mv in preview["moves"]:
        eval_row = row_by_ply.get(mv["ply"])
        if eval_row is None:
            timeline.append(mv)
            continue
        is_scorable = eval_row.get("is_scorable", 0) == 1
        is_forced = eval_row.get("is_forced", 0) == 1
        is_top1 = bool(eval_row.get("top1_match", 0))
        wp_loss = eval_row.get("wp_loss")
        gap = eval_row.get("multipv_gap_cp")
        rarity = classify_move_rarity(
            player_elo,
            wp_loss if is_scorable else None,
            is_top1,
            multipv_gap_cp=gap,
            is_forced=is_forced or not is_scorable,
        )
        if is_scorable and wp_loss is not None:
            scorable_count += 1
            scorable_wp.append(float(wp_loss))
            if is_top1 and rarity == "Uncommon":
                uncommon_top1 += 1
        timeline.append({
            **mv,
            "engine_closeness": engine_closeness_pct(wp_loss) if is_scorable else None,
            "rarity": rarity,
            "wp_loss": wp_loss,
            "best_cp": eval_row.get("best_cp"),
            "multipv_gap_cp": gap,
            "is_top1": is_top1,
            "is_forced": is_forced,
            "is_scorable": eval_row.get("is_scorable", 0),
        })

    if scorable_count > 0:
        avg_wp = sum(scorable_wp) / scorable_count
        uncommon_rate = uncommon_top1 / scorable_count
        # Simple transparent single-game heuristic, explicitly marked noisy
        raw_pct = max(0.0, min(100.0, (12.0 - avg_wp) * 6.5 + uncommon_rate * 85.0))
        score_pct = round(raw_pct, 1)
        tier = _suspicion_band(score_pct)
    else:
        score_pct = None
        tier = "PREVIEW_ONLY"

    splits = compute_eval_state_splits(
        [
            {
                "ply": r.get("move_number", 0) * 2 - (1 if preview["perspective"] == "white" else 0),
                "is_scorable": r.get("is_scorable", 0),
                "best_cp": r.get("best_cp"),
                "wp_loss": r.get("wp_loss"),
                "top1_match": r.get("top1_match", 0),
            }
            for r in rows
        ]
    )

    preview.update({
        "mode": "local_stockfish",
        "moves": timeline,
        "suspicion_score_pct": score_pct,
        "suspicion_tier": tier,
        "eval_state_splits": splits,
    })
    return preview


class StudioHandler(SimpleHTTPRequestHandler):
    """Serve static web/ files alongside local JSON endpoints."""

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_raw(status, body, "application/json; charset=utf-8")

    def _send_raw(self, status: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/api/capabilities":
            self._send_json(HTTPStatus.OK, get_capabilities())
            return
        if parsed.path == "/api/chesscom":
            params = urllib.parse.parse_qs(parsed.query)
            api_path = (params.get("path") or [""])[0]
            contact = self.headers.get("X-Chesscom-Contact")
            status, body, extra = fetch_chesscom_proxy(api_path, contact_header=contact)
            self._send_raw(status, body, "application/json; charset=utf-8", extra)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/analyze-game":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be between 1 byte and 512 KB."})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
            return
        pgn_text = str(payload.get("pgn", "")).strip()
        perspective = str(payload.get("perspective", "white")).lower()
        if not pgn_text:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing PGN text."})
            return
        try:
            result = analyze_game_payload(pgn_text, perspective=perspective)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Analysis failed: {exc}"})
            return
        self._send_json(HTTPStatus.OK, result)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def create_server(host: str = "127.0.0.1", port: int = 8765, directory: Path = WEB_DIR) -> ThreadingHTTPServer:
    handler = functools.partial(StudioHandler, directory=str(directory))
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the zero-Stockfish Chess Fair-Play Web Studio.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser tab automatically")
    args = parser.parse_args()

    caps = get_capabilities()
    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"[*] Chess Fair-Play Web Studio running at {url} (mode: {caps['mode']})")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Stopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
