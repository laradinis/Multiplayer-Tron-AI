import random
from tron.geometry import legal_moves

def play(board, position, opponent_heads):
    moves = legal_moves(board, position)
    if not moves:
        return "forward"
    return random.choice(moves)