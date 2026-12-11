"""Analisa a família Super nos dois torneios locais em que jogaram todas as versões
(Super v1, Super, Super Max, Super Max 2 e Super Max 3): 2 x 60 jogos, 15-16 agentes.
São os dados da Tabela IV do relatório e do slide da família Super.

Uso (na pasta do projeto):
    python -m tools.analise_super
    python -m tools.analise_super pasta1 pasta2 ...

Sem argumentos usa results/jogos_60max3 e results/jogos_zip.
 Grava em results/super_versoes/:
    resumo.csv       -> lugar médio, desvio padrão, IC95, vitórias e sobrevivência por versão
    comparacoes.csv  -> comparações jogo a jogo (diferença média de lugar e IC95)
"""
import csv
import glob
import math
import os
import pickle
import sys

from tools.analise_final import lugares, media_ic

PASTAS = ["results/jogos_60max3", "results/jogos_zip"]
VERSOES = ["Super v1", "Super", "Super Max", "Super Max 2", "Super Max 3"]
COMPARACOES = [
    ("Super Max 2", "Super v1"), ("Super Max 2", "Super"), ("Super Max 2", "Super Max"),
    ("Super Max 2", "Super Max 3"), ("Super Max 3", "Super"), ("Super Max", "Super"),
]


def guardar(caminho, linhas):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=linhas[0].keys(), delimiter=";")
        w.writeheader()
        w.writerows(linhas)
    print(f"Guardado em {caminho}")


def main():
    pastas = sys.argv[1:] or PASTAS
    jogos, inicios = [], set()
    for pasta in pastas:
        ficheiros = sorted(glob.glob(os.path.join(pasta, "*.pkl")))
        print(f"{pasta}: {len(ficheiros)} jogos")
        for f in ficheiros:
            with open(f, "rb") as fich:
                jogo = pickle.load(fich)
            inicio = tuple(map(tuple, jogo["history"][0]))
            if inicio in inicios:
                continue
            inicios.add(inicio)
            jogos.append(lugares(jogo))
    print(f"Total: {len(jogos)} jogos\n")

    resumo = []
    for nome in VERSOES:
        r = [rk[nome] for rk, _ in jogos if nome in rk]
        s = [sv[nome] for rk, sv in jogos if nome in rk]
        if len(r) < 2:
            continue
        m, ic = media_ic(r)
        dp = math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1))
        v = sum(1 for x in r if x == 1)
        resumo.append({"Versao": nome, "Jogos": len(r), "Classificacao_media": round(m, 2),
                       "Desvio_padrao": round(dp, 2), "IC95": round(ic, 2),
                       "Taxa_vitoria_%": round(100 * v / len(r), 1),
                       "Sobrevivencia_media": round(sum(s) / len(s))})
        print(f"{nome:12} | {m:5.2f} (dp {dp:.2f}, IC95 ±{ic:.2f}) | vitórias {100*v/len(r):5.1f}% | "
              f"sobrevivência {sum(s)/len(s):5.0f}")

    print("\nComparações jogo a jogo (positivo = o primeiro fica à frente; * = significativo a 95%)")
    comp = []
    for a, b in COMPARACOES:
        d = [rk[b] - rk[a] for rk, _ in jogos if a in rk and b in rk]
        if len(d) < 2:
            continue
        m, ic = media_ic(d)
        sig = abs(m) > ic
        comp.append({"Versao": a, "Contra": b, "Jogos": len(d), "Diferenca_media": round(m, 2),
                     "IC95": round(ic, 2), "Significativo": "sim" if sig else "não",
                     "Jogos_a_frente": sum(x > 0 for x in d), "Jogos_atras": sum(x < 0 for x in d)})
        print(f"{a:12} vs {b:12}: {m:+.2f} ± {ic:.2f} {'*' if sig else ' '} "
              f"(à frente {sum(x > 0 for x in d)}, atrás {sum(x < 0 for x in d)})")

    print()
    guardar(os.path.join("results", "super_versoes", "resumo.csv"), resumo)
    guardar(os.path.join("results", "super_versoes", "comparacoes.csv"), comp)


if __name__ == "__main__":
    main()
