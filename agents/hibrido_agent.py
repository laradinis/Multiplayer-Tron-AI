from functools import partial
from agents.minimax_agent import minimax_agent
from tron.fim_de_jogo import regiao_isolada, jogada_de_preenchimento


# o minimax que usamos fora do fim de jogo: o melhor finalista do torneio (MM1)
_minimax = partial(minimax_agent, tempo=1.1, profundidade=3, k=4, radius=60, max_steps=60)

def hibrido_agent(board, position, opponent_heads):
    """Minimax enquanto há contacto; preenchimento quando a minha região fica isolada."""
    if regiao_isolada(board, position, opponent_heads) is not None:
        # devolve inteiro (n.º de células na área isolada)
        # ou None se não exisitr uma área isolada
        jogada = jogada_de_preenchimento(board, position)       # retorna uma direção
        if jogada is not None: return jogada
    return _minimax(board, position, opponent_heads)       # retorna a jogada escolhida pelo minimax
    