"""Agente que joga só com a rede neuronal treinada (PyTorch), sem pesquisa.

Funciona com a rede v1 (só janela) e com redes com features globais (v2+):
o ficheiro de pesos diz qual é. Para mudar de rede, muda WEIGHTS.
"""
import os

import torch

from tron.features import encode, global_features
from tron.geometry import legal_moves, MOVES
from tron.endgame import isolado, encher
from training.model import TronNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "tron", "weights", "imitation_v3.pt")

torch.set_num_threads(1) # rede pequena: 1 thread é mais rápido e mais previsível

# rede treinada com as jogadas de TODOS os agentes / corridas (training/dados_jogos.py)
WEIGHTS_TODOS = os.path.join(ROOT, "tron", "weights", "imitation_todos.pt")
# rede A: só jogos dos nossos torneios; rede B: só corridas oficiais (pesos lineares pela classificação)
WEIGHTS_LOCAIS = os.path.join(ROOT, "tron", "weights", "imitation_locais.pt")
WEIGHTS_OFICIAIS = os.path.join(ROOT, "tron", "weights", "imitation_oficiais.pt")

_nets = {} # cada ficheiro de pesos só é carregado uma vez

def load_net(path):
    """Carrega a rede. Aceita o formato antigo (só pesos) e o novo (com n_global)."""
    ckpt = torch.load(path, map_location="cpu")
    if "state_dict" in ckpt:
        net = TronNet(n_global=ckpt["n_global"])
        net.load_state_dict(ckpt["state_dict"])
    else: # rede v1, gravada só com os pesos
        net = TronNet()
        net.load_state_dict(ckpt)
    net.eval()
    return net


def get_net(path=WEIGHTS):
    if path not in _nets:
        _nets[path] = load_net(path)
    return _nets[path]


def play(board, position, opponent_heads, weights=WEIGHTS):
    legal = legal_moves(board, position)
    if not legal:
        return "forward"
    if len(legal) == 1:
        return legal[0]

    board = board.copy()
    if isolado(board, position, opponent_heads):
        move = encher(board, position)
        if move is not None:
            return move

    net = get_net(weights)
    x = torch.from_numpy(encode(board, position, opponent_heads)).unsqueeze(0)
    g = None
    if net.n_global:
        g = torch.from_numpy(global_features(board, position, opponent_heads)).unsqueeze(0)

    with torch.inference_mode():
        logits, _ = net(x, g)
    logits = logits[0]
    return max(legal, key=lambda m: logits[MOVES.index(m)].item())


def play_todos(board, position, opponent_heads):
    """A mesma rede, mas com os pesos treinados com as jogadas de todos os agentes."""
    return play(board, position, opponent_heads, WEIGHTS_TODOS)


def play_locais(board, position, opponent_heads):
    """Rede A: treinada com as jogadas de todos os riders dos nossos torneios."""
    return play(board, position, opponent_heads, WEIGHTS_LOCAIS)


def play_oficiais(board, position, opponent_heads):
    """Rede B: treinada com as jogadas de todos os grupos nas corridas oficiais."""
    return play(board, position, opponent_heads, WEIGHTS_OFICIAIS)
