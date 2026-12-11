from collections import deque

import numpy as np

from tron.geometry import step, MOVES, neighbors, torus_distance
from tron.voronoi_rapido import voronoi_rapido

R = 15 # raio da janela: a janela tem 2*R+1 = 31 células de lado

# quantas rotações de 90° (sentido anti-horário) são precisas para ficar virado para cima
ROT = {"north": 0, "east": 1, "south": 2, "west": 3}


def window(grid, row, col):
    """Recorta uma janela (2R+1)x(2R+1) de `grid` centrada em (row, col), com wrap.

    Recebe: grid (array 2D HxW), row e col (posição do centro)
    Devolve: array (2R+1)x(2R+1); o centro [R, R] é a célula (row, col)
    """
    H, W = grid.shape

    # 1) deslocamentos em relação ao centro: [-R, ..., -1, 0, 1, ..., R]
    offsets = np.arange(-R, R + 1) # np.arange(-R, R + 1)

    # 2) linhas que entram na janela: centro + deslocamentos, com wrap
    # ex.: row = 0, R = 1  ->  [-1, 0, 1] % H  ->  [H-1, 0, 1]
    rows = (row + offsets) % H # (row + offsets) % H

    # 3) o mesmo para as colunas
    cols = (col + offsets) % W

    # 4) tirar a submatriz "estas linhas × estas colunas"
    return grid[np.ix_(rows, cols)] # grid[np.ix_(rows, cols)]


def encode(board, position, opponent_heads):
    """Transforma o estado do jogo na entrada da rede.

    Recebe: os mesmos argumentos que o play
    Devolve: array (3, 2R+1, 2R+1) em float32:
        canal 0 -> células ocupadas
        canal 1 -> cabeças dos adversários
        canal 2 -> células onde um adversário pode entrar no próximo turno
    centrado na minha cabeça e rodado para eu estar virado para cima
    """
    row, col, direction = position
    H, W = board.shape

    # canal 0: obstáculos (1 = ocupado, 0 = livre)
    occ = (board != 0).astype(np.float32) # usa float porque a rede tem que ter floats como input

    # canal 1: cabeças dos adversários
    heads = np.zeros((H, W), dtype=np.float32)
    for r, c, d in opponent_heads:
        heads[r,c] = 1 # pôr 1 na célula da cabeça

    # canal 2: perigo de colisão frontal
    danger = np.zeros((H, W), dtype=np.float32)
    for r, c, d in opponent_heads:
        for m in MOVES:
            # para onde iria este adversário com a jogada m?
            nr, nc, _ = step(r,c,d,m, board.shape)                        
            # se a célula estiver livre, é perigosa para mim
            if board[nr,nc] == 0:
                danger[nr,nc] = 1                      

    # recortar a janela de cada canal e rodá-la para eu ficar virado para cima
    k = ROT[direction]
    channels = []
    for grid in (occ, heads, danger):
        w = window(grid, row, col) # window(grid, row, col)
        w = np.rot90(w, k) # roda o tabuleiro para a direcao ser sempre para a frente
        channels.append(w)

    # juntar os 3 canais num só array (3, 31, 31)
    return np.stack(channels)                         

# ---------------------------------------------------------------- features globais
N_GLOBAL = 14 # 3 jogadas x 4 números + 2 números gerais
SPACE_CAP = 1500 # o flood fill para aqui (chega para distinguir "pouco" de "muito")


def reachable(board, r, c, cap=SPACE_CAP):
    """Nº de células livres alcançáveis a partir de (r, c), com wrap, até `cap`."""
    if board[r, c] != 0:
        return 0
    seen = {(r, c)}
    queue = deque([(r, c)])
    while queue and len(seen) < cap:
        a, b = queue.popleft()
        for na, nb in neighbors(a, b, board.shape):
            if board[na, nb] == 0 and (na, nb) not in seen:
                seen.add((na, nb))
                queue.append((na, nb))
    return len(seen)


def global_features(board, position, opponent_heads):
    """Resumo do tabuleiro INTEIRO, visto a partir de cada uma das 3 jogadas.

    Devolve um vetor de N_GLOBAL números, pela ordem:
      para forward, left, right (4 cada):
        legal -> 1 se a célula está livre
        espaço -> células alcançáveis depois da jogada / SPACE_CAP
        território -> células Voronoi nossas depois da jogada / SPACE_CAP
        perigo -> 1 se um adversário pode entrar na mesma célula
      gerais:
        adversários vivos / 16
        distância ao adversário mais próximo / 64
    A ordem forward, left, right é a mesma da policy: espelhar = trocar left com right.
    """
    row, col, direction = position

    danger = set()
    for r, c, d in opponent_heads:
        for m in MOVES:
            nr, nc, _ = step(r, c, d, m, board.shape)
            danger.add((nr, nc))

    out = []
    for m in MOVES:
        nr, nc, nd = step(row, col, direction, m, board.shape)
        if board[nr, nc] != 0:
            out += [0.0, 0.0, 0.0, 0.0]
            continue
        b2 = board.copy()
        b2[nr, nc] = 1
        best_space = 0
        for na, nb in neighbors(nr, nc, board.shape):
            best_space = max(best_space, reachable(b2, na, nb))
        terr = voronoi_rapido(board, (nr, nc, nd), opponent_heads)["our_territory"]
        out += [1.0,
                min(best_space, SPACE_CAP) / SPACE_CAP,
                min(terr, SPACE_CAP) / SPACE_CAP,
                1.0 if (nr, nc) in danger else 0.0]

    nearest = min((torus_distance((row, col), (r, c), board.shape) for r, c, _ in opponent_heads), default=64)
    out += [len(opponent_heads) / 16, min(nearest, 64) / 64]
    return np.array(out, dtype=np.float32)
