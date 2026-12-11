"""Cria dados de treino a partir de JOGOS JÁ JOGADOS: as jogadas de TODOS os riders.

Fontes aceites (podem misturar-se):
  - jogos gravados pelos nossos torneios:  results/jogos_*/jogo_*.pkl
  - transcrições das corridas oficiais:    transcripts/2026-*/NN.txt

Para cada turno guardado e cada rider vivo, grava:
  X        -> a janela 31x31 que a rede vê (igual ao treino antigo)
  G        -> as 14 features globais (igual ao treino antigo)
  y_move   -> a jogada que esse rider fez (0 forward, 1 left, 2 right)
  y_value  -> o lugar final desse rider: +1 = 1.º lugar, -1 = último
  w        -> o PESO do exemplo: quanto mais bem classificado, mais pesa
  is_teacher -> sempre True (o valor é treinado com todos)

O peso de um rider que acabou em `lugar` de `n`:
  "linear"   : w = (n - lugar) / (n - 1)           1.º -> 1.0, último -> 0.0
  "quadrado" : w = ((n - lugar) / (n - 1)) ** 2    dá ainda mais peso aos primeiros
  "top3"     : w = 1 se lugar <= 3, senão 0         só aprende com os 3 primeiros
  "igual"    : w = 1 para todos                    imitação simples de toda a gente

Exemplo:
  python -m training.dados_jogos --fontes results/jogos_* transcripts/2026-* \\
      --keep 0.08 --workers 10 --out data/todos
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import pickle
import time
import numpy as np
from multiprocessing import Pool

from tron.features import encode, global_features
from tron.geometry import MOVES, step
from tools.replay_transcript import parse_transcript, rebuild


MOVE_IDX = {"forward": 0, "left": 1, "right": 2}


# ------------------------------------------------------------------ ler um jogo

def ler_jogo(path):
    """Devolve (history, death_turn, nomes, tamanho) de um .pkl ou de uma transcrição .txt.
    history[t][i] = (linha, coluna, direção) do rider i no turno t."""
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            jogo = pickle.load(f)
        return jogo["history"], jogo["death_turn"], jogo["names"], jogo.get("size", 128)
    size, nomes, start, moves, deaths = parse_transcript(path)
    history, death_turn = rebuild(size, nomes, start, moves, deaths)
    return history, death_turn, nomes, size


def lugares(history, death_turn):
    """Lugar final de cada rider (empates ficam com a média, como no torneio)."""
    turnos = len(history) - 1
    surv = [turnos + 1 if d is None else d for d in death_turn]
    return [1 + sum(x > s for x in surv) + (sum(x == s for x in surv) - 1) / 2 for s in surv]


def peso(lugar, n, modo):
    q = (n - lugar) / (n - 1)
    if modo == "linear":
        return q
    if modo == "quadrado":
        return q * q
    if modo == "top3":
        return 1.0 if lugar <= 3 else 0.0
    return 1.0


def jogada_feita(antes, depois, shape):
    """Que jogada leva de `antes` a `depois`? (None se nenhuma bate certo)"""
    for m in MOVES:
        if step(antes[0], antes[1], antes[2], m, shape)[:2] == depois[:2]:
            return m
    return None


# ------------------------------------------------------------------ processar um jogo

def processar(args):
    path, keep, modo, seed, out_dir = args
    nome_out = os.path.join(out_dir, os.path.basename(os.path.dirname(path)) + "_" +
                            os.path.splitext(os.path.basename(path))[0] + ".npz")
    if os.path.exists(nome_out):
        return 0
    rng = np.random.default_rng(seed)
    history, death_turn, nomes, size = ler_jogo(path)
    n = len(nomes)
    lug = lugares(history, death_turn)
    shape = (size, size)

    board = np.zeros(shape, dtype=np.int8)
    for r, c, _ in history[0]:
        board[r, c] = 1

    X, G, ym, yv, W = [], [], [], [], []
    for t in range(1, len(history)):
        # vivos ANTES da jogada t (o board ainda não tem as jogadas do turno t)
        vivos = [i for i in range(n) if death_turn[i] is None or death_turn[i] >= t]
        if rng.random() < keep:
            for i in vivos:
                w = peso(lug[i], n, modo)
                if w <= 0:
                    continue
                m = jogada_feita(history[t - 1][i], history[t][i], shape)
                if m is None:
                    continue
                pos = history[t - 1][i]
                outros = [history[t - 1][k] for k in vivos if k != i]
                X.append(encode(board, pos, outros).astype(np.uint8))
                G.append(global_features(board, pos, outros))
                ym.append(MOVE_IDX[m])
                yv.append(1 - 2 * (lug[i] - 1) / (n - 1))
                W.append(w)
        # aplicar as jogadas do turno t
        for i in vivos:
            r, c, _ = history[t][i]
            board[r, c] = 1

    if not X:
        return 0
    np.savez_compressed(nome_out, X=np.stack(X), G=np.stack(G).astype(np.float32),
                        y_move=np.array(ym, dtype=np.int64),
                        y_value=np.array(yv, dtype=np.float32),
                        w=np.array(W, dtype=np.float32),
                        is_teacher=np.ones(len(X), dtype=bool))
    print(f"{nome_out}: {len(X)} exemplos", flush=True)
    return len(X)


def main(fontes, out_dir, keep=0.08, modo="quadrado", workers=4):
    os.makedirs(out_dir, exist_ok=True)
    ficheiros = []
    for f in fontes:
        if os.path.isdir(f):
            ficheiros += sorted(glob.glob(os.path.join(f, "*.pkl")) + glob.glob(os.path.join(f, "*.txt")))
        else:
            ficheiros.append(f)
    print(f"{len(ficheiros)} jogos, keep={keep}, peso={modo}", flush=True)
    jobs = [(f, keep, modo, 1000 + k, out_dir) for k, f in enumerate(ficheiros)]
    t0 = time.time()
    total = 0
    with Pool(workers) as pool:
        for nex in pool.imap_unordered(processar, jobs):
            total += nex
    print(f"{total} exemplos novos em {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fontes", nargs="+", required=True, help="pastas com .pkl/.txt ou ficheiros")
    ap.add_argument("--out", default="data/todos")
    ap.add_argument("--keep", type=float, default=0.08, help="fração de turnos guardados")
    ap.add_argument("--peso", default="quadrado", choices=["linear", "quadrado", "top3", "igual"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    main(a.fontes, a.out, a.keep, a.peso, a.workers)
