"""A rede neuronal (CNN) como 'prior' do MCTS.

A saída de política da rede dá uma probabilidade a cada jogada (forward, left, right).
O MCTS usa essas probabilidades para explorar primeiro as jogadas que a rede acha boas
(ver Node.uct_child em tron/mcts.py).

Versões:
  "v1" -> rede só com a janela 31x31: rápida (pode ser chamada em cada nó da árvore)
  "v3" -> rede com features globais: melhor, mas as features custam ~50 ms por chamada
          (por isso só se usa na raiz)

O torch só é importado quando a rede é mesmo usada: o MCTS sem prior continua a
funcionar num computador sem torch.

Para medir quanto custa cada chamada no teu computador:
    python -m tron.rede_prior
"""
import os
import numpy as np

from tron.features import encode, global_features
from tron.geometry import MOVES

PASTA_PESOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
FICHEIROS = {"v1": "imitation_v1.pt", "v3": "imitation_v3.pt",
             "locais": "imitation_locais.pt", "oficiais": "imitation_oficiais.pt"}
_redes = {} # versão -> rede já carregada (carrega-se uma vez por processo)


def get_rede(versao):
    """Carrega a rede (só na primeira vez) e devolve-a."""
    if versao not in _redes:
        try:
            from agents.net_agent import load_net # importa o torch (e põe 1 thread)
            _redes[versao] = load_net(os.path.join(PASTA_PESOS, FICHEIROS[versao]))
        except Exception as e:
            # o mcts_agent apanha os erros e joga a jogada de segurança sem avisar,
            # por isso avisamos aqui, para não parecer que o MCTS com rede joga mal
            print(f"[aviso] não consegui carregar a rede {versao}: {e}", flush=True)
            raise
    return _redes[versao]


def probabilidades(board, position, opponents, legal, versao):
    """{jogada: probabilidade} para as jogadas legais (somam 1).
    board, position, opponents -> como os agentes recebem (opponents = cabeças dos adversários)."""
    rede = get_rede(versao) # primeiro: se o torch faltar, é aqui que aparece o aviso
    import torch
    x = torch.from_numpy(encode(board, position, opponents)).unsqueeze(0)
    g = None
    if rede.n_global:
        g = torch.from_numpy(global_features(board, position, opponents)).unsqueeze(0)
    with torch.inference_mode():
        logits, _ = rede(x, g)
    logits = logits[0].numpy()
    # softmax só sobre as jogadas legais (as ilegais não contam)
    v = np.array([logits[MOVES.index(m)] for m in legal], dtype=float)
    p = np.exp(v - v.max())
    p /= p.sum()
    return dict(zip(legal, p))


if __name__ == "__main__": # mede o tempo de cada chamada
    import time
    from tron.geometry import legal_moves
    board = np.zeros((128, 128), np.int8)
    board[30:90, 60] = 1
    me = (10, 10, "east")
    opps = [(20, 15, "north"), (40, 40, "west"), (12, 30, "south"), (100, 100, "east")]
    legal = legal_moves(board, me)
    for versao in FICHEIROS:
        probabilidades(board, me, opps, legal, versao) # 1.ª chamada carrega a rede
        t = time.perf_counter()
        for _ in range(20):
            p = probabilidades(board, me, opps, legal, versao)
        ms = (time.perf_counter() - t) / 20 * 1000
        print(f"{versao}: {ms:.1f} ms por chamada | {p}")
