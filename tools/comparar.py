"""Compara dois agentes jogo a jogo, a partir dos jogos gravados.

Uso:  python -m tools.comparar "Super" "Super v1"
      python -m tools.comparar "Super" "Super v1" results/torneio/jogos
"""
import os
import sys
import math
import pickle

a, b = sys.argv[1], sys.argv[2]
pastas = sys.argv[3:] or ["results/torneio/jogos"]

diferencas = []
for pasta, f in [(p, f) for p in pastas for f in os.listdir(p)]:
    with open(os.path.join(pasta, f), "rb") as fich:
        jogo = pickle.load(fich)
    nomes = jogo["names"]
    turns = len(jogo["history"]) - 1
    surv = [turns + 1 if d is None else d for d in jogo["death_turn"]]
    ranks = [1 + sum(x > s for x in surv) + (sum(x == s for x in surv) - 1) / 2 for s in surv]
    diferencas.append(ranks[nomes.index(b)] - ranks[nomes.index(a)])

n = len(diferencas)
media = sum(diferencas) / n
var = sum((d - media) ** 2 for d in diferencas) / (n - 1)
ic = 1.96 * math.sqrt(var / n)

print(f"{n} jogos")
print(f"{a} fica em média {media:.2f} ± {ic:.2f} posições à frente de {b}")
print(f"{a} melhor em {sum(d > 0 for d in diferencas)} jogos, "
      f"pior em {sum(d < 0 for d in diferencas)}, empate em {sum(d == 0 for d in diferencas)}")