import os
from collections import Counter
from tools.oponentes_dados import jogadas_por_equipa

ULTIMOS_DIAS = 10 # quantos dias recentes analisar


def estilo_da_equipa(jogos):
    """jogos = lista com as jogadas de UMA equipa, um jogo por lista.
    Devolve quantas jogadas fez, a percentagem de cada tipo e duas medidas de padrão."""
    todas = [m for jogo in jogos for m in jogo] # junta as jogadas de todos os jogos numa só lista
    contagem = Counter(todas) # conta quantas vezes cada jogada aparece
    n = len(todas) # total de jogadas

    pares = 0 # pares de jogadas seguidas (dentro do mesmo jogo)
    repetidas = 0 # quantas vezes a jogada seguinte foi igual à anterior
    depois_de_virar = 0 # vezes em que a jogada anterior foi uma viragem
    virou_outra_vez = 0 # e a seguinte também foi uma viragem
    for jogo in jogos:
        for antes, depois in zip(jogo, jogo[1:]): # zip junta cada jogada com a seguinte
            pares += 1
            if depois == antes:
                repetidas += 1
            if antes != "forward":
                depois_de_virar += 1
                if depois != "forward":
                    virou_outra_vez += 1

    return {
        "n": n,
        "forward": round(100 * contagem["forward"] / n, 1),
        "left": round(100 * contagem["left"] / n, 1),
        "right": round(100 * contagem["right"] / n, 1),
        "repete": round(repetidas / pares, 2) if pares else 0.0,
        "vira_vira": round(virou_outra_vez / depois_de_virar, 2) if depois_de_virar else 0.0,
    }


def tabela(dados):
    """Imprime o estilo de cada equipa, da que tem mais jogadas para a que tem menos."""
    print(f"{'equipa':<28}{'jogos':>6}{'jogadas':>9}{'fwd%':>7}{'esq%':>7}{'dir%':>7}{'repete':>8}{'vira-vira':>10}")
    for equipa in sorted(dados, key=lambda e: -sum(len(j) for j in dados[e])): # mais jogadas primeiro
        e = estilo_da_equipa(dados[equipa])
        print(f"{equipa:<28}{len(dados[equipa]):>6}{e['n']:>9}{e['forward']:>7}{e['left']:>7}{e['right']:>7}"
              f"{e['repete']:>8}{e['vira_vira']:>10}")

def abertura(dados, n=25):
    """Estilo de cada equipa só nas primeiras n jogadas de cada jogo."""
    print(f"\nPrimeiras {n} jogadas de cada jogo")
    print(f"{'equipa':<28}{'fwd%':>7}{'esq%':>7}{'dir%':>7}{'repete':>8}{'vira-vira':>10}")
    for equipa in sorted(dados):
        e = estilo_da_equipa([jogo[:n] for jogo in dados[equipa]]) # corta cada jogo às primeiras n jogadas
        print(f"{equipa:<28}{e['forward']:>7}{e['left']:>7}{e['right']:>7}{e['repete']:>8}{e['vira_vira']:>10}")

if __name__ == "__main__":
    dias = sorted(os.listdir("transcripts"))[-ULTIMOS_DIAS:] # os últimos dias
    print(f"Dias analisados: {dias[0]} a {dias[-1]}")
    tabela(jogadas_por_equipa(dias=dias))
    abertura(jogadas_por_equipa(dias=dias))