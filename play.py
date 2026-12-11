import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.super_max import play as _agent
from tron.geometry import legal_moves


def play(board, position, opponent_heads):
    try:
        move = _agent(board, position, opponent_heads)
        if move in ("forward", "left", "right"):
            return move
    except Exception:
        pass

    # se o Super falhar por algum motivo, joga um movimento seguro
    moves = legal_moves(board, position)
    if moves:
        return moves[0]
    return "forward"