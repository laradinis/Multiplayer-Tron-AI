"""Gera dados de treino: jogos no simulador, com o rótulo sempre dado pelo professor.

Cada jogo é gravado no seu próprio ficheiro (pasta --out), assim que acaba:
se algo parar a meio, só se perdem os jogos que estavam a decorrer.

Exemplo (ronda 1 do DAgger: a rede v1 joga em alguns riders):
  python -m training.generate_data --teacher agents.analysis_agents:voronoi_fast_agent \
      --opponents agents.net_agent:play agents.random_safe:play agents.analysis_agents:flood_fill_agent \
      --size 128 --riders 14 --games 150 --keep 0.4 --workers 10 --seed 2000 --out data/v2_ronda1
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from multiprocessing import Pool

from engine.tron_engine import play_game, compute_ranks
from tron.features import encode, global_features
from tron.geometry import legal_moves

MOVE_IDX = {"forward": 0, "left": 1, "right": 2}


def make_recorder(teacher, player, rider, buffer, rng, epsilon, keep_prob):
    """Agente de um rider: joga como `player` e grava o rótulo do `teacher`."""
    def agent(board, position, opponent_heads):
        # 1) decidir já se este turno vai ser gravado
        keep = rng.random() < keep_prob

        # 2) a jogada a fazer e o rótulo a guardar
        if player is teacher:
            move = teacher(board, position, opponent_heads)
            label = move
        else:
            move = player(board, position, opponent_heads)
            label = teacher(board, position, opponent_heads) if keep else None

        # 3) gravar: janela, features globais e rótulo
        if keep:
            x = encode(board, position, opponent_heads)
            g = global_features(board, position, opponent_heads)
            buffer.append((rider, x.astype(np.uint8), g, MOVE_IDX[label]))

        # 4) às vezes, jogar uma jogada segura ao calhar
        if rng.random() < epsilon:
            safe = legal_moves(board, position)
            if safe:
                return safe[rng.integers(len(safe))]
        return move

    return agent


def rank_to_value(rank, n):
    """1.º -> +1, último -> -1."""
    return 1 - 2 * (rank - 1) / (n - 1)


def generate_game(args):
    """Joga um jogo, grava-o em <out_dir>/jogo_<seed>.npz e devolve (nº exemplos, nº do professor)."""
    teacher, opponents, seed, size, n_riders, teacher_share, epsilon, keep_prob, out_dir = args
    rng = np.random.default_rng(seed + 10_000)
    buffer = []

    # 1) quantos riders são o professor
    n_teacher = n_riders if not opponents else max(1, round(n_riders * teacher_share))

    # 2) papéis baralhados: True = professor, False = adversário
    roles = np.array([True] * n_teacher + [False] * (n_riders - n_teacher))
    rng.shuffle(roles)

    # 3) um agente por rider
    agents = []
    for i in range(n_riders):
        if roles[i]:
            player = teacher
        else:
            player = opponents[rng.integers(len(opponents))]
        agents.append(make_recorder(teacher, player, i, buffer, rng, epsilon, keep_prob))

    # 4) jogar
    death_turn, turns, _ = play_game(agents, size=size, seed=seed, max_turns=20000)

    # 5) valor final de cada rider
    ranks = compute_ranks(death_turn, turns)
    values = [rank_to_value(r, n_riders) for r in ranks]

    # 6) converter o buffer em arrays
    X = np.stack([x for _, x, _, _ in buffer])
    G = np.stack([g for _, _, g, _ in buffer])
    y_move = np.array([m for _, _, _, m in buffer], dtype=np.int64)
    y_value = np.array([values[r] for r, _, _, _ in buffer], dtype=np.float32)
    is_teacher = np.array([roles[r] for r, _, _, _ in buffer], dtype=bool)

    # 7) gravar este jogo já
    path = os.path.join(out_dir, f"jogo_{seed}.npz")
    np.savez_compressed(path, X=X, G=G, y_move=y_move, y_value=y_value, is_teacher=is_teacher)
    print(f"jogo seed {seed} terminou: {turns} turnos, {len(X)} exemplos", flush=True)
    return len(X), int(is_teacher.sum())


def generate(teacher, opponents, n_games, out_dir, size=128, n_riders=14,
             teacher_share=0.5, epsilon=0.1, keep_prob=0.4, first_seed=0, workers=4):
    """Gera n_games jogos em paralelo; cada um fica num ficheiro dentro de out_dir."""
    os.makedirs(out_dir, exist_ok=True)

    jobs = []
    for g in range(n_games):
        seed = first_seed + g
        # salta jogos que já existem (permite retomar uma geração interrompida)
        if os.path.exists(os.path.join(out_dir, f"jogo_{seed}.npz")):
            continue
        jobs.append((teacher, opponents, seed, size, n_riders,
                     teacher_share, epsilon, keep_prob, out_dir))
    print(f"{len(jobs)} jogos a gerar ({n_games - len(jobs)} já existiam)", flush=True)

    t0 = time.time()
    total = from_teacher = 0
    with Pool(workers) as pool:
        for n, nt in pool.imap_unordered(generate_game, jobs):
            total += n
            from_teacher += nt
    print(f"{total} exemplos novos ({from_teacher} do professor) em {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    import argparse
    import importlib

    def load(spec):
        """'agents.random_safe:play' -> a função play do módulo agents.random_safe"""
        module_name, func_name = spec.split(":")
        module = importlib.import_module(module_name)
        return getattr(module, func_name)

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--opponents", nargs="*", default=[])
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--riders", type=int, default=14)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--keep", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/teste_v2")
    a = ap.parse_args()

    teacher = load(a.teacher)
    opponents = [load(s) for s in a.opponents]
    generate(teacher, opponents, a.games, a.out, size=a.size, n_riders=a.riders,
             teacher_share=a.share, epsilon=a.epsilon, keep_prob=a.keep,
             first_seed=a.seed, workers=a.workers)