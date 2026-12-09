import os
import time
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

def find_users_from_tournaments(target_cheaters: int = 8, target_legit: int = 8):
    """Escanea torneos recientes de Lichess para encontrar cuentas baneadas (tosViolation) y legítimas."""
    print("[*] Buscando torneos recientes en Lichess...")
    resp = requests.get("https://lichess.org/api/tournament", headers=HEADERS_JSON)
    if resp.status_code != 200:
        print("Error al consultar torneos.")
        return [], []

    tournaments = resp.json().get("finished", [])
    cheaters = []
    legits = []

    for t in tournaments:
        if t.get("perf", {}).get("key") not in ["blitz", "rapid"]:
            continue

        t_id = t["id"]
        print(f"[*] Revisando torneo: {t.get('fullName')} ({t_id})...")
        # Pedimos los primeros 100 resultados del torneo (en formato ndjson)
        res_url = f"https://lichess.org/api/tournament/{t_id}/results?nb=100"
        r = requests.get(res_url, headers={"Accept": "application/x-ndjson"})
        if r.status_code != 200:
            continue

        for line in r.text.strip().split("\n"):
            if not line:
                continue
            import json
            player = json.loads(line)
            username = player.get("username")
            rating = player.get("rating", 0)
            is_cheater = player.get("tosViolation", False)

            if is_cheater and username not in cheaters and len(cheaters) < target_cheaters:
                cheaters.append(username)
                print(f"    [+] Tramposo encontrado: {username} (Rating: {rating})")

            elif not is_cheater and 1400 <= rating <= 1800 and username not in legits and len(legits) < target_legit:
                legits.append(username)
                print(f"    [+] Legítimo (1400-1800) encontrado: {username} (Rating: {rating})")

            if len(cheaters) >= target_cheaters and len(legits) >= target_legit:
                return legits, cheaters

        time.sleep(1)

    return legits, cheaters

def download_user_games(username: str, is_cheater: bool, max_games: int = 25):
    tag = "cheater" if is_cheater else "legit"
    filepath = f"data/raw/{tag}_{username}.pgn"
    if os.path.exists(filepath):
        return

    print(f"[*] Descargando partidas de '{username}' ({tag})...")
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
    legits, cheaters = find_users_from_tournaments(target_cheaters=8, target_legit=8)
    print(f"\nResumen encontrado -> Legítimos: {len(legits)} | Baneados: {len(cheaters)}\n")

    for user in legits:
        download_user_games(user, is_cheater=False, max_games=25)
        time.sleep(1.5)

    for user in cheaters:
        download_user_games(user, is_cheater=True, max_games=25)
        time.sleep(1.5)