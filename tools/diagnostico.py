import numpy as np
import glob
import os
import statistics

from tools.replay_transcript import parse_transcript, rebuild
from tron.analysis.floodfill import flood_fill_count
from tron.fim_de_jogo import regiao_isolada


def tabuleiro_no_turno(size, history, t):
    """Tabuleiro (0 = livre, 1 = ocupado) depois do turno t:
    uma célula está ocupada se algum rider já passou por ela."""
    board = np.zeros((size, size), dtype=np.int8)

    for turno in range(0, t+1):
        for row, col, direction in history[turno]:
            board[row, col] = 1
    return board

def estado_antes_da_morte(size, teams, history, death_turn, equipa, atras=1):
    """Estado (board, position, opponent_heads, t) um turno antes de `equipa` morrer.
    Devolve None se a equipa não morreu."""
    i = teams.index(equipa) # posição da equipa na lista
    if death_turn[i] is None: return None

    t = death_turn[i] - atras # `atras` turnos antes da morte
    if t < 0: return None
    board = tabuleiro_no_turno(size, history, t)

    position = history[t][i] # (row, col, direction) da equipa nesse turno
    opponent_heads = []

    for j, rider in enumerate(teams):
        if j != i and (death_turn[j] is None or death_turn[j] > t):
            opponent_heads.append(history[t][j])

    return board, position, opponent_heads, t

def espaco_antes_da_morte(caminho, equipa, atras=(1, 2, 5, 10, 20, 50, 100)):
    """Para cada k em `atras`: o espaço alcançável e o tamanho da região isolada, k turnos antes da morte.
    Devolve uma lista de (k, espaco, isolada). `isolada` é None se não estiver isolado."""
    size, teams, start, moves, deaths = parse_transcript(caminho)
    history, death_turn = rebuild(size, teams, start, moves, deaths)
    resultado = []

    for k in atras:
        estado = estado_antes_da_morte(size, teams, history, death_turn, equipa, k)
        if estado is None: continue

        board, position, opponent_heads, t = estado
        espaco, _ = flood_fill_count(board, position) # nº de células livres alcançáveis a partir da cabeça
        isolada = regiao_isolada(board, position, opponent_heads)
        resultado.append((k, espaco, isolada))

    return resultado

def turno_de_selamento(caminho, equipa):
    """Primeiro turno em que `equipa` fica isolada numa região fechada.
    Devolve (turno, tamanho_da_regiao), ou None se nunca ficou isolada antes de morrer."""
    size, teams, start, moves, deaths = parse_transcript(caminho)
    history, death_turn = rebuild(size, teams, start, moves, deaths)
    i = teams.index(equipa)

    def isolada_em(t):
        """Tamanho da região isolada no turno t ou None"""
        board, position, opponent_heads, _ = estado_antes_da_morte(size, teams, history, death_turn, equipa, death_turn[i] - t)
        return regiao_isolada(board, position, opponent_heads)

    morte = death_turn[i]
    if isolada_em(morte - 1) is None: return None # não está isolada no último turno (morte - 1), devolve None
    
    # Pesquisa binária
    a = 0
    b = morte - 1
    while a < b:
        meio = (a + b) // 2
        if isolada_em(meio) is not None: b = meio # Se está isolada a meio do jogo, então este passa a ser o limite superior
        else: a = meio + 1

    return (a, isolada_em(a))

def diagnosticar(equipa, dias):
    """Para uma equipa, devolve (selamentos, regioes, eficiencias, sem_isolamento) nos dias dados.
    Só conta os jogos em que a equipa morreu (quem sobrevive até ao fim fica de fora)."""
    selamentos, regioes, eficiencias = [], [], []
    sem_isolamento = 0 # mortes sem nunca ficar isolado (luta)
    for caminho in sorted(glob.glob("transcripts/*/*.txt")):
        if os.path.basename(os.path.dirname(caminho)) not in dias:
            continue
        size, teams, start, moves, deaths = parse_transcript(caminho)
        if equipa not in teams or equipa not in deaths:
            continue
        turno, causa = deaths[equipa]
        selamento = turno_de_selamento(caminho, equipa)
        if selamento is None:
            sem_isolamento += 1
            continue
        t_sel, regiao = selamento
        selamentos.append(t_sel)
        regioes.append(regiao)
        eficiencias.append(min(1.0, (turno - t_sel) / regiao) if regiao else 0.0)
    return selamentos, regioes, eficiencias, sem_isolamento

if __name__ == "__main__":
    ULTIMOS_DIAS = 10
    dias = sorted(os.listdir("transcripts"))[-ULTIMOS_DIAS:]
    print(f"Dias analisados: {dias[0]} a {dias[-1]}")

    # todas as equipas que jogaram nesses dias
    equipas = set()
    for caminho in sorted(glob.glob("transcripts/*/*.txt")):
        if os.path.basename(os.path.dirname(caminho)) in dias:
            equipas.update(parse_transcript(caminho)[1])

    linhas = []
    for equipa in sorted(equipas):
        sel, reg, efi, sem = diagnosticar(equipa, dias)
        if not reg:
            continue
        linhas.append((statistics.median(reg), equipa, len(reg) + sem, sem,
                       statistics.median(sel), 100 * sum(efi) / len(efi)))
    print(f"{'equipa':<28}{'mortes':>7}{'luta':>6}{'isolados em':>12}{'região mediana':>16}{'aproveit.':>10}")
    for regiao, equipa, mortes, sem, t_sel, efi in sorted(linhas, reverse=True): # maior região primeiro
        print(f"{equipa:<28}{mortes:>7}{sem:>6}{t_sel:>12.0f}{regiao:>16.0f}{efi:>9.0f}%")