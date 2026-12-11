import numpy as np

DIRS = ("north", "east", "south", "west") #direções
DELTA = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)} #o que cada direção faz, na prática
MOVES = ("forward", "left", "right") #movimentos possíveis
TURN = {("north", "forward"): "north", ("north", "left"): "west", ("north", "right"): "east", 
        ("east", "forward"): "east", ("east", "left"): "north", ("east", "right"): "south",
        ("south", "forward"): "south", ("south", "left"): "east", ("south", "right"): "west",
        ("west", "forward"): "west", ("west", "left"): "south", ("west", "right"): "north",}

def turn(direction, move):
    return TURN[(direction, move)]

def step(row, col, direction, move, shape):
    new_dir = turn(direction, move)
    dr, dc = DELTA[new_dir]
    new_row = (row + dr) % shape[0]
    new_col = (col + dc) % shape[1]

    return (new_row, new_col, new_dir)

def is_free(board, row, col):
    return board[row, col] == 0

def legal_moves(board, position):
    valid_moves = []
    row, col, direction = position
    for m in MOVES:
        new_row, new_col, _ = step(row, col, direction, m, board.shape)
        if is_free(board, new_row, new_col): valid_moves.append(m)
    return valid_moves

def neighbors(row, col, shape):
    neighbor1 = ((row-1) % shape[0], col)
    neighbor2 = (row, (col+1)%shape[1])
    neighbor3 = ((row+1) % shape[0], col)
    neighbor4 = (row, (col-1)%shape[1])
    return (neighbor1, neighbor2, neighbor3, neighbor4)

def torus_distance(a, b, shape): #calcula a distância de manhattan em duas posições (a e b)
    #É umportante notar que como o tabuleiro "não tem bordas" (entra por um lado e sai pelo outro), há duas distâncias possíveis para cada eixo (retornamos a menor)
    dr = abs(a[0] - b[0])
    dr = min(dr, shape[0] - dr)
    dc = abs(a[1] - b[1])
    dc = min(dc, shape[1] - dc)
    return dr + dc
    

    
