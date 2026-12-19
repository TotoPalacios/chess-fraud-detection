import json
import time
import threading
from itertools import cycle
from urllib.parse import quote
import requests
from tqdm import tqdm

from chess_fairplay.config import USER_AGENT, load_lichess_token

API_BASE = "https://lichess.org/api"


def tqdm_spinner(iterable, desc: str = ""):
    """Minimalist CLI progress loader with Braille spinner and spaced king bar."""
    items = list(iterable)
    total = len(items) or 1
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    spinner = cycle(frames)
    stop_event = threading.Event()
    label = f"{desc:<22}"
    width = 14

    pbar = tqdm(total=total, bar_format="{desc}", leave=True)

    def render(frame):
        pct = min(pbar.n / total, 1.0)
        filled = int(width * pct)
        bar_str = ("♔ " * filled) + ("· " * (width - filled))
        pbar.set_description_str(f"{frame} {label} {bar_str} {pct*100:3.0f}%", refresh=False)
        pbar.refresh()

    def spin():
        while not stop_event.is_set():
            render(next(spinner))
            time.sleep(0.08)

    t = threading.Thread(target=spin, daemon=True)
    t.start()
    try:
        for item in items:
            yield item
            pbar.n += 1
    finally:
        stop_event.set()
        t.join()
        pbar.n = total
        render("✔")
        pbar.close()


def iter_pgn_games(response):
    """Yield complete PGN game texts from a streamed HTTP response."""
    buffer = []
    in_movetext = False

    for line in response.iter_lines(decode_unicode=True):
        if line is None:
            continue
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")

        if line.strip():
            buffer.append(line)
            if not line.startswith("["):
                in_movetext = True
        elif in_movetext and buffer:
            yield "\n".join(buffer) + "\n\n"
            buffer = []
            in_movetext = False

    if buffer and in_movetext:
        yield "\n".join(buffer) + "\n\n"


class LichessClient:
    """Shared Lichess HTTP client with retry, 429 Retry-After backoff, and polite rate limiting."""

    def __init__(
        self,
        token: str | None = None,
        min_interval: float = 0.25,
        max_retries: int = 5,
    ):
        self.token = load_lichess_token() if token is None else token
        self.min_interval = float(min_interval)
        self.max_retries = int(max_retries)
        self._last_req_ts = 0.0
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
        })

    def _throttle(self):
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

    def request(
        self,
        method: str,
        url: str,
        *,
        params=None,
        data=None,
        headers=None,
        stream: bool = False,
        timeout=(10, 45),
        raise_for_status: bool = False,
    ) -> requests.Response | None:
        """Execute an HTTP request with retry handling for 429, 5xx, and transient network errors."""
        resp = None
        for attempt in range(self.max_retries):
            self._throttle()
            self._last_req_ts = time.monotonic()
            try:
                resp = self.session.request(
                    method=method,
                    url=url,
                    params=params,
                    data=data,
                    headers=headers,
                    stream=stream,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                if attempt == self.max_retries - 1:
                    if raise_for_status:
                        raise
                    tqdm.write(f"[API ERROR] {type(exc).__name__}: {exc}")
                    return None
                time.sleep(min(20, 2 ** attempt))
                continue

            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                try:
                    wait = max(5, int(retry_after))
                except (TypeError, ValueError):
                    wait = min(60, 5 * (attempt + 1))
                resp.close()
                tqdm.write(f"[RATE LIMIT] Waiting {wait}s...")
                time.sleep(wait)
                resp = None
                continue

            if resp.status_code in (500, 502, 503, 504):
                resp.close()
                resp = None
                time.sleep(min(30, 3 * (attempt + 1)))
                continue

            break

        if resp is not None and raise_for_status:
            # Raise deterministic 4xx outside the retry loop so typos/404s never stall
            resp.raise_for_status()
        return resp

    def get(self, url: str, **kwargs) -> requests.Response | None:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs) -> requests.Response | None:
        return self.request("POST", url, **kwargs)

    def fetch_user_pgn(
        self,
        username: str,
        max_games: int = 30,
        perf_type: str = "blitz,rapid",
        opening: bool = True,
        rated: bool | None = None,
    ) -> str:
        """Download recent Blitz/Rapid games with clock timestamps for one Lichess player."""
        params = {
            "max": max_games,
            "perfType": perf_type,
            "clocks": "true",
            "evals": "false",
            "opening": "true" if opening else "false",
        }
        if rated is not None:
            params["rated"] = "true" if rated else "false"

        safe_user = quote(username.strip().lower(), safe="")
        resp = self.get(
            f"{API_BASE}/games/user/{safe_user}",
            params=params,
            headers={"Accept": "application/x-chess-pgn"},
            timeout=(10, 45),
            raise_for_status=True,
        )
        return resp.text if resp is not None else ""

    def fetch_users_batch(self, usernames: list[str], show_progress: bool = False) -> list[dict]:
        """Fetch user profile dicts in batches of up to 300 users."""
        profiles = []
        batches = [usernames[i:i + 300] for i in range(0, len(usernames), 300)]
        iterator = tqdm_spinner(batches, desc="Fetching user profiles") if show_progress else batches
        for batch in iterator:
            resp = self.post(
                f"{API_BASE}/users",
                data=",".join(batch),
                headers={"Accept": "application/json"},
                timeout=(10, 30),
            )
            if resp is not None and resp.status_code == 200:
                try:
                    profiles.extend(resp.json())
                except ValueError:
                    pass
        return profiles

    def fetch_rating_history(self, username: str) -> list:
        """Fetch rating history list for a user, returning [] on non-200 or decode error."""
        safe_user = quote(username.strip(), safe="")
        resp = self.get(
            f"{API_BASE}/user/{safe_user}/rating-history",
            headers={"Accept": "application/json"},
            timeout=(10, 20),
        )
        if resp is None or resp.status_code != 200:
            return []
        try:
            data = resp.json()
            return data if isinstance(data, list) else []
        except ValueError:
            return []

    def fetch_tournaments(self) -> dict:
        """Fetch current/recent Arena tournaments metadata."""
        resp = self.get(
            f"{API_BASE}/tournament",
            headers={"Accept": "application/json"},
            timeout=(10, 20),
            raise_for_status=True,
        )
        return resp.json() if resp is not None else {}

    def fetch_tournament_results(self, tournament_id: str, nb: int = 300) -> list[dict]:
        """Fetch NDJSON standings rows for a tournament."""
        resp = self.get(
            f"{API_BASE}/tournament/{tournament_id}/results",
            params={"nb": nb},
            headers={"Accept": "application/x-ndjson"},
            timeout=(10, 25),
        )
        if resp is None or resp.status_code != 200:
            return []
        rows = []
        for line in resp.text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows
