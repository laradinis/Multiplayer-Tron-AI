"""Mostra no replay os jogos gravados pelo torneio.

Uso:
  python -m tools.ver_jogo -> todos, um a seguir ao outro
  python -m tools.ver_jogo 7 -> só o jogo 7
  python -m tools.ver_jogo 7 12 -> do jogo 7 até ao fim

Fecha a janela (ou Esc) para passar ao jogo seguinte. Ctrl+C no terminal para parar.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle

from engine.replay import show

PASTA = "results/torneio/jogos"


def numero(ficheiro):
    """'jogo_12.pkl' -> 12 (para ordenar 1, 2, ..., 10 e não 1, 10, 2)."""
    return int(ficheiro[len("jogo_"):-len(".pkl")])


ficheiros = [f for f in os.listdir(PASTA) if f.startswith("jogo_") and f.endswith(".pkl")]
ficheiros.sort(key=numero)

# escolher que jogos mostrar
if len(sys.argv) == 2:
    ficheiros = [f for f in ficheiros if numero(f) == int(sys.argv[1])]
elif len(sys.argv) == 3:
    ficheiros = [f for f in ficheiros if numero(f) >= int(sys.argv[1])]

for f in ficheiros:
    with open(os.path.join(PASTA, f), "rb") as fich:
        jogo = pickle.load(fich)

    # quem ganhou (sobreviveu mais tempo)
    turns = len(jogo["history"]) - 1
    surv = [turns + 1 if d is None else d for d in jogo["death_turn"]]
    vencedor = jogo["names"][surv.index(max(surv))]
    print(f"jogo {numero(f)}: {turns} turnos, vencedor {vencedor}")

    show(jogo["history"], jogo["death_turn"], jogo["size"], names=jogo["names"])