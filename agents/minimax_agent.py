import time
from functools import partial         # para criar um minimax com parâmetros já fixados

from tron.search import State, select_relevant, iterative_deepening


def minimax_agent(board, position, opponent_heads, tempo=1.1, profundidade=4, k=2, radius=30, max_steps=None):
    """Minimax paranoico com iterative deepening, para competir com os outros agentes.
    Esta construção permite definir vários agentes com diferentes configurações de:
    - tempo: segundos por jogada
    - profundidade: profundidade máxima da busca
    - k: quantos adversários (os mais próximos) entram na busca
    - radius: distância máxima a que um adversário conta
    - max_steps: raio máximo do Voronoi na avaliação (None = sem limite)"""
    prazo = time.perf_counter() + tempo
    relevantes = select_relevant(position, opponent_heads, board.shape, k, radius)
    state = State(board, position, relevantes, max_steps)
    return iterative_deepening(state, prazo, max_depth=profundidade)


# Finalistas do torneio de eliminação (80 variantes, 11 rondas + final de 30 jogos).
# A ordem é a do ranking da final (rank médio entre parênteses).
VARIANTES = {
    "MM1": partial(minimax_agent, tempo=1.1, profundidade=3, k=4, radius=60, max_steps=60),
    "MM2": partial(minimax_agent, tempo=1.1, profundidade=4, k=6, radius=90, max_steps=60),
    "MM3": partial(minimax_agent, tempo=1.1, profundidade=9, k=4, radius=90, max_steps=60),
    "MM4": partial(minimax_agent, tempo=1.1, profundidade=9, k=6, radius=90, max_steps=60),
    "MM5": partial(minimax_agent, tempo=1.1, profundidade=4, k=6, radius=30, max_steps=60),
}