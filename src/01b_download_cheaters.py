import os
import time
import json
import requests

os.makedirs("data/raw", exist_ok=True)

HEADERS_PGN = {
    "Accept": "application/x-chess-pgn",
    "User-Agent": "FraudDetectionPortfolioProject/1.0"
}
HEADERS_JSON = {
    "Accept": "application/json",
    "User-Agent": "FraudDetectionPortfolioProject/1.0"
}

def find_cheaters_from_older_tournaments(target_cheaters: int = 8):
    """Busca torneos de hace unos días donde Lichess ya procesó los baneos de Fair Play."""
    print("[*] Buscando torneos de días anteriores para encontrar cuentas con tosViolation...")
    
    # Retrocedemos 4 días en milisegundos para agarrar torneos ya auditados por Lichess
    four_days_ago_ms = int((time.time() - 4 * 86400) * 1000)
    resp = requests.get(f"https://lichess.org/api/tournament?before={four_days_ago_ms}", headers=HEADERS_JSON)
    
    if resp.status_code != 200:
        print("Error al consultar torneos.")
        return []

    tournaments = resp.json().get("finished", [])
    cheaters = []

    for t in tournaments:
        if t.get("perf", {}).get("key") not in ["blitz", "rapid"]:
            continue

        t_id = t["id"]
        print(f"[*] Revisando torneo pasado: {t.get('fullName')} ({t_id})...")
        res_url = f"https://lichess.org/api/tournament/{t_id}/results?nb=200"
        r = requests.get(res_url, headers={"Accept": "application/x-ndjson"})
        if r.status_code != 200:
            continue

        for line in r.text.strip().split("\n"):
            if not line:
                continue
            player = json.loads(line)
            username = player.get("username")
            rating = player.get("rating", 0)
            is_cheater = player.get("tosViolation", False)

            if is_cheater and username not in cheaters:
                cheaters.append(username)
                print(f"    [!] Tramposo confirmado: {username} (Rating: {rating})")
                if len(cheaters) >= target_cheaters:
                    return cheaters

        time.sleep(1)

    return cheaters

def download_cheater_games(username: str, max_games: int = 25):
    filepath = f"data/raw/cheater_{username}.pgn"
    if os.path.exists(filepath):
        return

    print(f"[*] Descargando partidas de '{username}' (cheater)...")
    url = f"https://lichess.org/api/games/user/{username}"
    params = {
        "max": max_games,
        "perfType": "blitz,rapid",
        "clocks": "true",
        "evals": "false",
        "opening": "true",
        "rated": "true"
    }

    resp = requests.get(url, params=params, headers=HEADERS_PGN, stream=True)
    if resp.status_code == 200:
        with open(filepath, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"    -> Guardado en {filepath}")
    else:
        print(f"    -> Error HTTP {resp.status_code}")

if __name__ == "__main__":
    cheaters = find_cheaters_from_older_tournaments(target_cheaters=8)
    print(f"\nTotal tramposos encontrados: {len(cheaters)}\n")

    for user in cheaters:
        download_cheater_games(user, max_games=25)
        time.sleep(1.5)