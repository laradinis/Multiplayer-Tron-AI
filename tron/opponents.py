import numpy as np
from tron.analysis.bfs import bfs_distances
from tron.analysis.floodfill import flood_fill_limited
from tron.geometry import neighbors, legal_moves, step, torus_distance
from tron.fim_de_jogo import jogada_de_preenchimento
from tron.voronoi_rapido import distancias

def select_relevant(my_head, opp_heads, board, k, radius):
    """Os k adversários mais próximos (a no máximo 'radius' passos pelas células livres)
    e os restantes. Devolve (relevantes, restantes)."""
    dist = distancias(board == 0, my_head[:2], radius)   # BFS vetorizada, só até 'radius'
    dist[my_head[0], my_head[1]] = 0
    selected = []
    rest = []
    for opp in opp_heads:
        r, c, _ = opp
        d = min(int(dist[n]) for n in neighbors(r, c, board.shape)) + 1
        if d <= radius: selected.append((opp, d))
        else: rest.append(opp)
    selected.sort(key=lambda x: x[1])
    relevant = [opp for opp, _ in selected[:k]]
    rest += [opp for opp, _ in selected[k:]]
    return relevant, rest


def random_safe_move(board, position, rng):
    moves = legal_moves(board, position)
    if not moves: return None
    move = moves[rng.integers(len(moves))]
    return move

def floodfill_move(board, position, limit):
    moves = legal_moves(board, position)
    if not moves: return None
    max = 0
    chosen_move = moves[0]
    row, col, dir = position
    for m in moves:
       new_pos = step(row, col, dir, m, board.shape)
       space = flood_fill_limited(board, new_pos, limit)
       if(space > max):
           max = space 
           chosen_move = m
    return chosen_move

PROB_FLOODFILL_MISTO = 0.2 # na política "misto": probabilidade de usar o floodfill
EPSILON_GREEDY = 0.1 # na política "egreedy": probabilidade de jogar ao acaso


def defensivo_move(board, position, outros, rng):
    """Política 'defensivo' (Den Teuling & Winands): afasta-se do rider mais próximo.
    Escolhe ao acaso entre as jogadas que aumentam a distância a esse rider;
    se nenhuma aumentar (ou não houver outros riders), joga ao acaso."""
    moves = legal_moves(board, position)
    if not moves: return None
    if not outros: return moves[rng.integers(len(moves))]
    row, col, d = position
    perto = min(outros, key=lambda o: torus_distance((row, col), o[:2], board.shape))
    atual = torus_distance((row, col), perto[:2], board.shape)
    afastam = [m for m in moves
               if torus_distance(step(row, col, d, m, board.shape)[:2], perto[:2], board.shape) > atual]
    escolha = afastam if afastam else moves
    return escolha[rng.integers(len(escolha))]


def predict_move(board, position, policy, rng, limit, outros=None):
    """Jogada de um rider segundo uma política (usada nos rollouts do MCTS).
    policy:
      "random_safe" -> jogada legal ao acaso (muito rápida, joga mal)
      "floodfill" -> jogada com mais espaço à frente (realista, mas lenta)
      "misto" -> floodfill com probabilidade PROB_FLOODFILL_MISTO, senão random_safe
      "preenchimento"-> "colar às paredes": vai para a célula livre com menos saídas (quase tão rápida como a aleatória e enche bem o espaço)
      "defensivo" -> afasta-se do rider mais próximo (precisa de 'outros')
      "egreedy" -> preenchimento com probabilidade 1 - EPSILON_GREEDY, senão ao acaso
    outros -> cabeças dos outros riders vivos (só usado pela política "defensivo")
    As políticas "defensivo", "egreedy" e "preenchimento" (= wall-following) vêm de
    Den Teuling & Winands, "Monte-Carlo Tree Search for the Simultaneous Move Game Tron"."""
    if policy == "random_safe": return random_safe_move(board, position, rng)
    elif policy == "floodfill": return floodfill_move(board, position, limit)
    elif policy == "misto":
        if rng.random() < PROB_FLOODFILL_MISTO: return floodfill_move(board, position, limit)
        return random_safe_move(board, position, rng)
    elif policy == "preenchimento": return jogada_de_preenchimento(board, position)
    elif policy == "defensivo": return defensivo_move(board, position, outros, rng)
    elif policy == "egreedy":
        if rng.random() < EPSILON_GREEDY: return random_safe_move(board, position, rng)
        return jogada_de_preenchimento(board, position)
    raise ValueError(f"Política desconhecida: {policy}")