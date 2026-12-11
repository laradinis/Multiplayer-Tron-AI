"""Torneio recomeçável para otimização do Flood Fill++.

Executar na raiz do projeto:
    python -m experiencias.floodfill_torneio

Cada partida concluída é acrescentada imediatamente a games.csv.
Se o processo for interrompido, voltar a executar o mesmo comando para
continuar a partir das partidas ainda não registadas.
"""

import csv
import hashlib
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path
from engine.tron_engine import play_game
from agents.floodfill_variants import make_flood_fill_plus_plus_agent
from engine.resultados import resumo, gravar_csv

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "experiencias" / "floodfill_config" / "configurations.json"
OUTPUT_DIR = ROOT / "results" / "floodfill_optimization"
GAMES_FILE = OUTPUT_DIR / "games.csv"
SUMMARY_FILE = OUTPUT_DIR / "resumo.csv"
PROGRESS_FILE = OUTPUT_DIR / "progress.json"
BEST_FILE = OUTPUT_DIR / "best_config.json"

NUM_GAMES = 30
BOARD_SIZE = 128
MAX_TURNS = 20000
START_SEED = 1200
WORKERS = 6

GAME_FIELDS = [
    "game", "seed", "configuration", "rank", "survival",
    "is_winner", "turns", "decision_calls", "avg_decision_ms",
]


def load_configurations():
    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        configurations = json.load(file)
    if not configurations:
        raise ValueError("Não existem configurações em configurations.json")
    return configurations


def config_fingerprint(configurations):
    raw = json.dumps(configurations, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_one(payload):
    game, configurations = payload
    names = [item["name"] for item in configurations]
    agents_by_name = {}
    for item in configurations:
        params = dict(item)
        params.pop("name", None)
        agents_by_name[item["name"]] = make_flood_fill_plus_plus_agent(**params)

    seed = START_SEED + game
    random.seed(seed)
    shift = game % len(names)
    ordered_names = names[shift:] + names[:shift]
    agents = [agents_by_name[name] for name in ordered_names]

    death_turn, turns, _ = play_game(
        agents, size=BOARD_SIZE, max_turns=MAX_TURNS, seed=seed, record=False
    )
    survival = [turns + 1 if death is None else death for death in death_turn]

    ranks = []
    for score in survival:
        better = sum(value > score for value in survival)
        tied = sum(value == score for value in survival)
        ranks.append(1 + better + (tied - 1) / 2)

    records = []
    for index, name in enumerate(ordered_names):
        agent = agents_by_name[name]
        calls = agent.calls
        avg_ms = (agent.total_decision_seconds / calls * 1000) if calls else 0.0
        records.append({
            "game": game,
            "seed": seed,
            "configuration": name,
            "rank": ranks[index],
            "survival": survival[index],
            "is_winner": int(ranks[index] == 1),
            "turns": turns,
            "decision_calls": calls,
            "avg_decision_ms": round(avg_ms, 6),
        })
    return game, records


def completed_games():
    if not GAMES_FILE.exists():
        return set()
    done = set()
    with open(GAMES_FILE, "r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file, delimiter=";"):
            done.add(int(row["game"]))
    return done


def append_game_records(records):
    new_file = not GAMES_FILE.exists()
    with open(GAMES_FILE, "a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=GAME_FIELDS, delimiter=";")
        if new_file:
            writer.writeheader()
        writer.writerows(records)
        file.flush()


def write_json_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
    temporary.replace(path)


def load_all_records():
    if not GAMES_FILE.exists():
        return []
    with open(GAMES_FILE, "r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file, delimiter=";"))


def update_summary(configurations):
    records = load_all_records()
    summary = []
    for config in configurations:
        name = config["name"]
        rows = [row for row in records if row["configuration"] == name]
        if not rows:
            continue
        ranks = [float(row["rank"]) for row in rows]
        survival = [float(row["survival"]) for row in rows]
        times = [float(row["avg_decision_ms"]) for row in rows]
        # colunas comuns a todas as experiências (engine/resultados.py) + as deste torneio
        params = {key: value for key, value in config.items() if key != "name"}
        summary.append(resumo(name, ranks, survival,
                              Tempo_decisao_medio_ms=round(sum(times) / len(times), 1),
                              **params))

    summary.sort(key=lambda row: (row["Classificacao_media"], -row["Sobrevivencia_media"]))
    if summary:
        gravar_csv(SUMMARY_FILE, summary)

        best = summary[0]
        best_config = next(item for item in configurations if item["name"] == best["Agente"])
        write_json_atomic(BEST_FILE, {
            "configuration": best_config,
            "current_results": {
                "games_completed": best["Jogos"],
                "average_rank": best["Classificacao_media"],
                "win_rate_percent": best["Taxa_vitoria_%"],
                "average_survival": best["Sobrevivencia_media"],
                "average_decision_ms": best["Tempo_decisao_medio_ms"],
            },
            "note": "Melhor configuração provisória; só considerar final após todos os jogos.",
        })
    return summary


def run_tournament():
    configurations = load_configurations()
    fingerprint = config_fingerprint(configurations)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, "r", encoding="utf-8") as file:
            progress = json.load(file)
        if progress.get("config_fingerprint") != fingerprint:
            raise RuntimeError(
                "As configurações mudaram desde o torneio anterior. "
                "Para iniciar uma experiência nova, arquiva/apaga a pasta "
                "results/floodfill_optimization e volta a executar."
            )
    else:
        write_json_atomic(PROGRESS_FILE, {
            "config_fingerprint": fingerprint,
            "num_games": NUM_GAMES,
            "board_size": BOARD_SIZE,
            "start_seed": START_SEED,
            "completed_games": [],
        })

    done_games = completed_games()
    pending = [game for game in range(NUM_GAMES) if game not in done_games]
    print("\n====== OTIMIZAÇÃO FLOOD FILL++ ======")
    print(f"{len(configurations)} configurações | {NUM_GAMES} jogos | {BOARD_SIZE}x{BOARD_SIZE}")
    print(f"Já concluídos: {len(done_games)} | Em falta: {len(pending)}")
    if not pending:
        print("O torneio já está completo.")
        update_summary(configurations)
        return

    started = time.time()
    with Pool(WORKERS) as pool:
        for completed_count, (game, records) in enumerate(
            pool.imap_unordered(run_one, [(game, configurations) for game in pending]), start=1
        ):
            append_game_records(records)
            done_games.add(game)
            write_json_atomic(PROGRESS_FILE, {
                "config_fingerprint": fingerprint,
                "num_games": NUM_GAMES,
                "board_size": BOARD_SIZE,
                "start_seed": START_SEED,
                "completed_games": sorted(done_games),
                "last_completed_game": game,
            })
            summary = update_summary(configurations)
            best_name = summary[0]["Agente"] if summary else "—"
            print(
                f"[{len(done_games)}/{NUM_GAMES}] Jogo {game + 1} concluído | "
                f"melhor provisório: {best_name} | "
                f"{time.time() - started:.1f}s nesta sessão",
                flush=True,
            )

    print("\nTorneio concluído.")
    print(f"Partidas individuais: {GAMES_FILE}")
    print(f"Resumo atualizado: {SUMMARY_FILE}")
    print(f"Melhor configuração provisória/final: {BEST_FILE}")


if __name__ == "__main__":
    run_tournament()
