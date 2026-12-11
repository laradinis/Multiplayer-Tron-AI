"""Junta os jogos do torneio final (várias pastas) e mostra a tabela e as comparações.

Uso (na pasta do projeto):
    python -m tools.analise_final
    python -m tools.analise_final results/torneio/jogos_gui results/torneio/jogos_bea ...

Sem argumentos usa as 4 pastas de results/torneio/. Grava a tabela em
results/torneio/resumo_final.csv. 
"""
import csv
import glob
import math
import os
import pickle
import sys

PASTAS = ["results/torneio/jogos_gui", "results/torneio/jogos_bea",
          "results/torneio/jogos_lara", "results/torneio/jogos_miguel"]

COMPARACOES = [
    ("Super Max 2", "Super Max"), ("Super Max 2", "Super Max 3"), ("Super Max", "Super Max 3"),
    ("Super Max 2", "Super"), ("Super Max", "Super"), ("Super Max 3", "Super"),
    ("Rede A (locais)", "Neural Network"), ("Rede B (oficiais)", "Neural Network"),
    ("Rede B (oficiais)", "Rede A (locais)"),
    ("MCTS (melhor)", "MCTS (base)"), ("Minimax afinado", "Minimax (base)"),
    ("Voronoi++", "Voronoi rápido"),
]


def lugares(jogo):
    """Lugar de cada agente (1 = sobreviveu mais; empates ficam com a média), como no torneio."""
    turnos = len(jogo["history"]) - 1
    surv = [turnos + 1 if d is None else d for d in jogo["death_turn"]]
    rank = [1 + sum(x > s for x in surv) + (sum(x == s for x in surv) - 1) / 2 for s in surv]
    return dict(zip(jogo["names"], rank)), dict(zip(jogo["names"], [min(s, turnos) for s in surv]))


def media_ic(valores):
    n = len(valores)
    m = sum(valores) / n
    var = sum((v - m) ** 2 for v in valores) / (n - 1)
    return m, 1.96 * math.sqrt(var / n)


def main():
    pastas = sys.argv[1:] or PASTAS
    jogos, inicios, listas = [], {}, set()
    for pasta in pastas:
        ficheiros = sorted(glob.glob(os.path.join(pasta, "*.pkl")))
        print(f"{pasta}: {len(ficheiros)} jogos")
        for f in ficheiros:
            with open(f, "rb") as fich:
                jogo = pickle.load(fich)
            inicio = tuple(map(tuple, jogo["history"][0]))   # posições iniciais = a seed
            if inicio in inicios:
                print(f"  AVISO: {f} repete {inicios[inicio]} (mesma seed). Ignorado.")
                continue
            inicios[inicio] = f
            listas.add(tuple(sorted(jogo["names"])))
            jogos.append(lugares(jogo))

    print(f"\nTotal: {len(jogos)} jogos")
    if len(listas) > 1:
        print("AVISO: nem todos os jogos têm a mesma lista de agentes!")

    nomes = sorted({n for r, _ in jogos for n in r})
    linhas = []
    for nome in nomes:
        r = [rk[nome] for rk, _ in jogos if nome in rk]
        s = [sv[nome] for rk, sv in jogos if nome in rk]
        ultimos = sum(1 for rk, _ in jogos if nome in rk and rk[nome] == max(rk.values()))
        m, ic = media_ic(r)
        v = sum(1 for x in r if x == 1)
        linhas.append({"Agente": nome, "Jogos": len(r), "Vitorias": v,
                       "Taxa_vitoria_%": round(100 * v / len(r), 2),
                       "Classificacao_media": round(m, 2), "IC95": round(ic, 2),
                       "Sobrevivencia_media": round(sum(s) / len(s), 1), "Ultimos_lugares": ultimos})
    linhas.sort(key=lambda l: l["Classificacao_media"])

    print("\n========== TABELA FINAL ==========")
    for l in linhas:
        print(f"{l['Agente']:20} | {l['Classificacao_media']:5.2f} ± {l['IC95']:.2f} | "
              f"vitórias {l['Taxa_vitoria_%']:5.1f}% | sobrevivência {l['Sobrevivencia_media']:6.0f} | "
              f"últimos {l['Ultimos_lugares']}")

    print("\n========== COMPARAÇÕES JOGO A JOGO ==========")
    print("(positivo = o primeiro fica à frente; * = significativo a 95%)")
    for a, b in COMPARACOES:
        d = [rk[b] - rk[a] for rk, _ in jogos if a in rk and b in rk]
        if len(d) < 2:
            continue
        m, ic = media_ic(d)
        sig = "*" if abs(m) > ic else " "
        print(f"{a:18} vs {b:18}: {m:+.2f} ± {ic:.2f} {sig}  "
              f"(melhor {sum(x > 0 for x in d)}, pior {sum(x < 0 for x in d)}, {len(d)} jogos)")

    saida = os.path.join("results", "torneio", "resumo_final.csv")
    os.makedirs(os.path.dirname(saida), exist_ok=True)
    with open(saida, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=linhas[0].keys(), delimiter=";")
        w.writeheader()
        w.writerows(linhas)
    print(f"\nTabela guardada em {saida}")


if __name__ == "__main__":
    main()