import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src" if (BASE_DIR / "src").exists() else BASE_DIR

SCRIPTS = [
    SRC_DIR / "00_build_baseline.py",
    SRC_DIR / "01a_fetch_suspects.py",
    SRC_DIR / "01b_fetch_cheaters.py",
    SRC_DIR / "02_extract_features.py",
    SRC_DIR / "03_risk_scoring.py",
    SRC_DIR / "04_visualize_analysis.py",
]


def main():
    python_exe = sys.executable

    for script in SCRIPTS:
        if not script.exists():
            print(f"[!] No se encontró {script}. Revisá el nombre del archivo.")
            sys.exit(1)

        print(f"\n{'=' * 60}")
        print(f"Ejecutando: {script.name}")
        print(f"{'=' * 60}")

        result = subprocess.run([python_exe, str(script)], cwd=str(BASE_DIR))
        if result.returncode != 0:
            print(f"\n[X] Falló {script.name} (código {result.returncode}). Se corta la ejecución.")
            sys.exit(result.returncode)

    print("\n[OK] Pipeline completo finalizado sin errores.")


if __name__ == "__main__":
    main()