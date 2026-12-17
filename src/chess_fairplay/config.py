import os
import sys
import shutil
from pathlib import Path


# ==============================================================================
# CANONICAL PROJECT PATHS
# ==============================================================================

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
BASE_DIR = SRC_DIR.parent

DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_REF_DIR = DATA_DIR / "reference"
REPORTS_DIR = BASE_DIR / "reports"

BASELINE_JSON = DATA_REF_DIR / "baseline_stats.json"
MOVES_PARQUET = DATA_PROCESSED_DIR / "moves_dataset.parquet"
SCORED_PARQUET = DATA_PROCESSED_DIR / "scored_moves.parquet"
RANKING_CSV = DATA_PROCESSED_DIR / "player_risk_ranking.csv"
CUSTOM_CHECK_CSV = DATA_PROCESSED_DIR / "custom_player_check.csv"
CLASSIFIER_EVAL_JSON = DATA_PROCESSED_DIR / "classifier_eval.json"
CLASSIFIER_MODEL_PATH = DATA_PROCESSED_DIR / "classifier.joblib"
DASHBOARD_HTML = REPORTS_DIR / "fraud_dashboard.html"


# ==============================================================================
# DOMAIN & ENGINE CONSTANTS
# ==============================================================================

NODE_LIMIT = 40000
MULTIPV = 2
OPENING_PLY_CUTOFF = 16
DECIDED_CP_CUTOFF = 350
FORCED_GAP_CP = 200
CRITICAL_CP_CUTOFF = 150
CRITICAL_GAP_CP = 120
TIME_SCRAMBLE_CLOCK_SEC = 30.0
FAST_RECAPTURE_SEC = 2.0

CP_LOSS_CAP = 150.0
WP_LOSS_CAP = 50.0
BLUNDER_WP_LOSS_THRESHOLD = 15.0
MIN_EVALUATED_MOVES = 25
MIN_CRITICAL_MOVES = 10
MIN_PACING_MOVES = 10
MAX_EFF_MOVES = 120
MAX_PEAK3_MOVES = 60.0

HIGH_RISK_THRESHOLD = 75.0
MODERATE_SUSPICION_THRESHOLD = 50.0

VALID_SPEEDS = ("blitz", "rapid")
ELO_BRACKETS = (
    "under_1200",
    "1200_1499",
    "1500_1799",
    "1800_2099",
    "2100_2399",
    "2400_plus",
)

WORKER_THREADS = 1
WORKER_HASH_MB = 64
DEFAULT_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))

USER_AGENT = "ChessFairPlayResearch/2.0 (https://github.com/TotoPalacios/chess-fraud-detection)"


# ==============================================================================
# ENVIRONMENT & BINARY RESOLUTION
# ==============================================================================

def read_env_value(key: str, env_path: str | Path) -> str:
    """Read a single key from a .env file, handling BOM, export prefix, quotes, and inline comments."""
    env_file = Path(env_path)
    if not env_file.is_file():
        return ""
    with env_file.open("r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            k, val = line.split("=", 1)
            if k.strip() != key:
                continue
            val = val.strip()
            if val and val[0] in ('"', "'"):
                quote = val[0]
                end = val.find(quote, 1)
                val = val[1:end] if end != -1 else val[1:]
            else:
                val = val.split("#", 1)[0].strip()
            return val.strip()
    return ""


def load_lichess_token(env_path: str | Path | None = None) -> str:
    """Read LICHESS_TOKEN from environment or project-root .env file."""
    token = os.getenv("LICHESS_TOKEN", "").strip().strip('"').strip("'")
    if token:
        return token
    dot_env = Path(env_path) if env_path is not None else (BASE_DIR / ".env")
    return read_env_value("LICHESS_TOKEN", dot_env)


def resolve_stockfish_path(
    env_path: str | Path | None = None,
    base_dir: str | Path | None = None,
    platform: str | None = None,
) -> str:
    """Locate the Stockfish executable across Windows, macOS, and Linux."""
    project_root = Path(base_dir) if base_dir is not None else BASE_DIR
    dot_env = Path(env_path) if env_path is not None else (project_root / ".env")
    plat = platform or sys.platform

    # 1. Explicit configuration via environment variable or .env
    configured = os.getenv("STOCKFISH_PATH", "").strip().strip('"').strip("'")
    if not configured:
        configured = read_env_value("STOCKFISH_PATH", dot_env)

    if configured:
        expanded = Path(os.path.expanduser(configured))
        candidate = expanded if expanded.is_absolute() else (project_root / expanded)
        if candidate.is_file():
            return str(candidate.resolve())
        raise FileNotFoundError(
            f"Configured STOCKFISH_PATH not found: {candidate}. "
            "Update STOCKFISH_PATH in your environment or .env file."
        )

    # 2. Project-local stockfish/ directory
    searched = []
    local_names = ("stockfish.exe", "stockfish") if plat.startswith("win") else ("stockfish",)
    for name in local_names:
        local_path = project_root / "stockfish" / name
        searched.append(str(local_path))
        if local_path.is_file():
            return str(local_path.resolve())

    # 3. System PATH lookup
    which_names = ("stockfish.exe", "stockfish") if plat.startswith("win") else ("stockfish",)
    for name in which_names:
        found = shutil.which(name)
        if found and os.path.isfile(found):
            return os.path.abspath(found)

    # 4. Common Unix / macOS install locations
    if plat == "darwin":
        os_candidates = ("/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish")
    elif not plat.startswith("win"):
        os_candidates = ("/usr/games/stockfish", "/usr/local/bin/stockfish", "/usr/bin/stockfish")
    else:
        os_candidates = ()

    for path in os_candidates:
        searched.append(path)
        if os.path.isfile(path):
            return os.path.abspath(path)

    raise FileNotFoundError(
        "Stockfish executable not found. Searched: "
        + ", ".join(searched)
        + " and system PATH. "
        "Set STOCKFISH_PATH in your environment or .env file, or place the binary in the project's stockfish/ folder."
    )


def sql_escape_path(path: str | Path) -> str:
    """Convert a filesystem path to POSIX format with single quotes escaped for DuckDB SQL literals."""
    return Path(path).resolve().as_posix().replace("'", "''")
