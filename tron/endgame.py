"""Fase final: quando o agente fica sozinho numa região.

regiao -> células livres alcançáveis a partir da cabeça
isolado -> True se nenhum adversário consegue entrar na minha região
encher -> escolhe o movimento para encher a região (longest path aproximado)

Aqui vão entrar também o espaço útil e o limite do xadrez (super agente).
"""
from tron.geometry import MOVES, step, neighbors, legal_moves, is_free
from tron.analysis.floodfill import flood_fill_count
from tron.space import espaco_xadrez, espaco_util
from tron.fim_de_jogo import celulas_isoladas
import time


def regiao(board, r, c):
    """Conjunto das células livres alcançáveis a partir dos vizinhos de (r, c)."""
    celulas = set()
    for v in neighbors(r, c, board.shape):
        if is_free(board, v[0], v[1]) and v not in celulas:
            _, alcancaveis = flood_fill_count(board, v)# função do analysis.py
            celulas.add(v)
            celulas |= alcancaveis
    return celulas


def isolado(board, position, opponent_heads):
    """True se nenhum adversário consegue entrar na minha região."""
    return celulas_isoladas(board, position, opponent_heads) is not None




def encher(board, position, limit=None):
    """Modo sozinho: ir para onde consigo MESMO percorrer mais células,
    e em caso de empate andar colado às paredes.

    limit -> hora (time.perf_counter()) a partir da qual pára e devolve o melhor até agora.
    """
    r, c, d = position
    melhor = None
    melhor_nota = None
    for move in legal_moves(board, position):
        nr, nc, _ = step(r, c, d, move, board.shape)

        board[nr, nc] = 1 # experimentar
        celulas = regiao(board, nr, nc)
        espaco = espaco_util(celulas, (nr, nc), board.shape)
        board[nr, nc] = 0 # desfazer

        paredes = 0
        for v in neighbors(nr, nc, board.shape):
            if not is_free(board, v[0], v[1]):
                paredes += 1

        nota = (espaco, paredes)
        if melhor_nota is None or nota > melhor_nota:
            melhor_nota = nota
            melhor = move

        # sem tempo? fica com o melhor que já viu
        if limit is not None and time.perf_counter() > limit:
            break
    return melhor