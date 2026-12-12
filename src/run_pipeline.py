import subprocess
import sys
from pathlib import Path

# resolve project root and source directory whether placed at project root or inside src/
SCRIPT_DIR = Path(__file__).resolve().parent
if SCRIPT_DIR.name == "src":
    BASE_DIR = SCRIPT_DIR.parent
    SRC_DIR = SCRIPT_DIR
else:
    BASE_DIR = SCRIPT_DIR
    SRC_DIR = BASE_DIR / "src" if (BASE_DIR / "src").exists() else BASE_DIR

SCRIPTS = [
    SRC_DIR / "01a_fetch_suspects.py",
    SRC_DIR / "01b_fetch_cheaters.py",
    SRC_DIR / "02_extract_features.py",
    SRC_DIR / "03_risk_scoring.py",
    SRC_DIR / "04_visualize_analysis.py",
]


def main():
    """run the end-to-end fraud detection pipeline sequentially."""
    python_exe = sys.executable

    for script in SCRIPTS:
        if not script.exists():
            print(f"[!] Could not find {script}. Please check the file name.")
            sys.exit(1)

        print(f"\n{'=' * 60}")
        print(f"Running: {script.name}")
        print(f"{'=' * 60}")

        result = subprocess.run([python_exe, str(script)], cwd=str(BASE_DIR))
        if result.returncode != 0:
            print(f"\n[X] {script.name} failed (exit code {result.returncode}). Stopping execution.")
            sys.exit(result.returncode)

    print("\n[OK] Full pipeline completed with no errors.")


if __name__ == "__main__":
    main()