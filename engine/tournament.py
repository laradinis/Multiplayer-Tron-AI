"""
Executa várias partidas para comparar os agentes Tron,
registando vitórias, classificação e tempo de sobrevivência.
Os jogos correm em paralelo (um por worker). Exporta os resultados para CSV.
"""
# Para correr: python -m engine.tournament


import os
import pickle
import random
import time
from functools import partial
from multiprocessing import Pool

from engine.tron_engine import play_game
from engine.resultados import pasta, resumo, gravar_csv

from agents.analysis_agents import (
    flood_fill_plus_agent,
    flood_fill_plus_plus_agent,
    bfs_agent,
    voronoi_fast_agent,
    voronoi_plus_plus_agent,
)
from agents.net_agent import play as net_agent, play_locais as rede_locais, play_oficiais as rede_oficiais
from agents.minimax_agent import minimax_agent
from agents.mcts_agents import mcts_agent
from agents.hibrido_agent import hibrido_agent
from agents.super_agent import play as super_agent
from agents.super_max import play_max as super_max, play_max2 as super_max2, play_max3 as super_max3

TEMPO = 1.2   # limite oficial: 1.5 s por jogada; 1.2 deixa folga
# vencedor do experiencias/mcts_testes.py
BASE_MCTS = dict(c=0.5, rollout_depth=20, policy="random_safe", limit=60, k=2, radius=30)
# heurísticas que ajudaram no experiencias/mcts_heuristicas.py
MELHORES_HEURISTICAS = dict(encurralado=True, ordenar=True, evitar_frente=True, avaliacao_isolada=True)

AGENTS = {
    "Super Max": super_max,                     # agente final (play.py)
    "Super Max 2": super_max2,
    "Super Max 3": super_max3,                  # 17.º agente (apaga esta linha se quiseres 16)
    "Super": super_agent,
    "MCTS (melhor)": partial(mcts_agent, **BASE_MCTS, **MELHORES_HEURISTICAS, tempo=TEMPO),
    "MCTS (base)": partial(mcts_agent, **BASE_MCTS, tempo=TEMPO),
    "Minimax afinado": partial(minimax_agent, tempo=TEMPO, profundidade=3, k=4,
                               radius=30, max_steps=None),
    "Minimax (base)": partial(minimax_agent, tempo=TEMPO),
    "Híbrido": hibrido_agent,
    "Rede B (oficiais)": rede_oficiais,
    "Rede A (locais)": rede_locais,
    "Neural Network": net_agent,
    "Flood Fill++": flood_fill_plus_plus_agent,
    "Voronoi rápido": voronoi_fast_agent,
    "Flood Fill+": flood_fill_plus_agent,
    "Voronoi++": voronoi_plus_plus_agent,
    "BFS": bfs_agent,
}

# Configurações do torneio
NUM_GAMES = 60
BOARD_SIZE = 128
MAX_TURNS = 20000
START_SEED = 1100 # seeds novas (300-329, 400-489 já usadas)
WORKERS = 10             


def calculate_ranks(death_turn, turns):
    """
    Calcula a classificação de cada agente.
    Em caso de empate, atribui a classificação média.
    """

    survival = [
        turns + 1 if death is None else death
        for death in death_turn
    ]

    ranks = []

    for score in survival:
        better = sum(x > score for x in survival)
        tied = sum(x == score for x in survival)

        rank = 1 + better + (tied - 1) / 2
        ranks.append(rank)

    return survival, ranks


def run_one(game):
    """Joga UM jogo (chamado por cada worker) e devolve o resultado."""

    seed = START_SEED + game
    random.seed(seed)

    # Rodar a ordem dos agentes para variar
    # as posições iniciais atribuídas a cada estratégia
    names = list(AGENTS.keys())
    shift = game % len(names)
    ordered_names = names[shift:] + names[:shift]

    agents = [AGENTS[name] for name in ordered_names]

    death_turn, turns, history= play_game(
        agents,
        size=BOARD_SIZE,
        max_turns=MAX_TURNS,
        seed=seed,
        record=True
    )


     # gravar o jogo para o poder ver depois
    pasta_jogos = os.path.join(pasta("torneio"), "jogos")
    os.makedirs(pasta_jogos, exist_ok=True)
    with open(os.path.join(pasta_jogos, f"jogo_{game + 1}.pkl"), "wb") as f:
        pickle.dump({"history": history, "death_turn": death_turn,
                     "names": ordered_names, "size": BOARD_SIZE}, f)


    return game, ordered_names, death_turn, turns


def run_tournament():

    names = list(AGENTS.keys())

    # Resultados individuais de cada agente
    results = {
        name: {
            "wins": 0,
            "ranks": [],
            "survival": [],
            "last_places": 0
        }
        for name in names
    }

    print("\n========== TORNEIO TRON ==========\n")
    print(f"{NUM_GAMES} jogos, {BOARD_SIZE}x{BOARD_SIZE}, {WORKERS} workers\n")
    t0 = time.time()
    done = 0

    with Pool(WORKERS) as pool:
        # imap_unordered: devolve cada jogo assim que acaba (para mostrar o progresso)
        for game, ordered_names, death_turn, turns in pool.imap_unordered(run_one, range(NUM_GAMES)):

            survival, ranks = calculate_ranks(death_turn, turns)

            # Associar os resultados aos nomes originais
            game_results = {}

            for i, name in enumerate(ordered_names):
                game_results[name] = {
                    "survival": survival[i],
                    "rank": ranks[i]
                }

            # Guardar estatísticas
            for name in names:

                rank = game_results[name]["rank"]
                survived = game_results[name]["survival"]

                results[name]["ranks"].append(rank)
                results[name]["survival"].append(survived)

                if rank == 1:
                    results[name]["wins"] += 1

                if rank == max(ranks):
                    results[name]["last_places"] += 1

            winner = [
                name for name in names
                if game_results[name]["rank"] == 1
            ]

            done += 1
            print(
                f"[{done:02d}/{NUM_GAMES}] jogo {game + 1:02d} | "
                f"Turnos: {turns} | "
                f"Vencedor(es): {', '.join(winner)} | "
                f"{time.time() - t0:.0f}s",
                flush=True
            )

    # Calcular médias finais
    summary = []

    for name in names:

        data = results[name]
        n = len(data["ranks"])
        # colunas comuns a todas as experiências (engine/resultados.py) + as deste torneio
        summary.append(resumo(name, data["ranks"], data["survival"],
                              Ultimos_lugares=data["last_places"],
                              **{"Taxa_ultimo_lugar_%": round(data["last_places"] / n * 100, 2)}))

    # Ordenar pela classificação média
    summary.sort(key=lambda x: x["Classificacao_media"])

    # Mostrar resultados
    print("\n========== RESULTADOS FINAIS ==========\n")

    for row in summary:
        print(
            f"{row['Agente']:15} | "
            f"Vitórias: {row['Vitorias']:2} | "
            f"Classificação média: {row['Classificacao_media']:.2f} ± {row['IC95']:.2f} | "
            f"Sobrevivência média: {row['Sobrevivencia_media']:.1f} | "
            f"Últimos lugares: {row['Ultimos_lugares']}"
        )

    # Exportar para CSV
    output_file = os.path.join(pasta("torneio"), "resumo.csv")
    gravar_csv(output_file, summary)

    print(f"\nResultados guardados em: {output_file}  ({time.time() - t0:.0f}s no total)")


if __name__ == "__main__":
    print("A iniciar torneio...")
    run_tournament()