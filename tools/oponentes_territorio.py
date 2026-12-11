import glob
import os
import numpy as np
from collections import defaultdict
from tools.replay_transcript import parse_transcript, rebuild
from tron.voronoi_rapido import distancias_adversarios

TURNOS = (0, 2, 5, 10, 25) # em que turnos medir o território de cada rider

def territorio_nos_turnos(caminho, turnos=TURNOS):
    """Para um jogo, devolve {equipa: {turno: território}}, onde território é o nº de células
    que o rider alcança primeiro, a dividir pela média dos riders vivos nesse turno
    (1.0 = na média; 1.2 = 20% acima). Só conta os riders vivos nesse turno."""
    size, teams, start, moves, deaths = parse_transcript(caminho)
    history, death_turn = rebuild(size, teams, start, moves, deaths)
    resultado = defaultdict(dict)
    board = np.zeros((size, size), dtype=bool) # True = célula ocupada
    for t in range(max(turnos) + 1):
        if t >= len(history): # o jogo acabou antes deste turno
            break
        for r, c, d in history[t]:
            board[r, c] = True
        if t in turnos:
            vivos = [i for i in range(len(teams)) if death_turn[i] is None or death_turn[i] > t]
            cabecas = [history[t][i] for i in vivos]
            _, quem = distancias_adversarios(~board, cabecas, None) # quem[r, c] = o rider que lá chega primeiro
            areas = [int((quem == k).sum()) for k in range(1, len(vivos) + 1)]
            media = sum(areas) / len(areas)
            for i, area in zip(vivos, areas):
                resultado[teams[i]][t] = area / media
    return resultado


def territorio_relativo(dias):
    """{equipa: {turno: lista com o território relativo em cada jogo}} nos dias dados."""
    por_equipa = defaultdict(lambda: defaultdict(list))
    for caminho in sorted(glob.glob("transcripts/*/*.txt")):
        if os.path.basename(os.path.dirname(caminho)) not in dias:
            continue
        for equipa, por_turno in territorio_nos_turnos(caminho).items():
            for t, v in por_turno.items():
                por_equipa[equipa][t].append(v)
    return por_equipa


if __name__ == "__main__":
    dias = sorted(os.listdir("transcripts"))[-10:]
    print(f"Dias analisados: {dias[0]} a {dias[-1]}")
    dados = territorio_relativo(dias)
    print("Território relativo à média do jogo (1.00 = na média), média ± erro padrão")
    print(f"{'equipa':<28}" + "".join(f"{'t=' + str(t):>14}" for t in TURNOS))
    for equipa in sorted(dados, key=lambda e: -np.mean(dados[e][25])): # ordena pelo turno 50
        linha = ""
        for t in TURNOS:
            v = np.array(dados[equipa][t])
            linha += f"{v.mean():>8.2f}±{v.std(ddof=1) / np.sqrt(len(v)):.2f}"
        print(f"{equipa:<28}{linha}")