from collections import deque
from tron.geometry import MOVES, step, is_free, neighbors
from tron.analysis.floodfill import danger_cells as celulas_dos_adversarios



def celulas_isoladas(board, position, opponent_heads, max_celulas=None, perigo_fixo=()):
    """Células da minha região se nenhum adversário lá conseguir entrar; senão None.

    max_celulas -> desiste (None) se a região passar deste tamanho (para ser barato)
    perigo_fixo -> células marcadas como parede por onde um adversário pode entrar
                   (os adversários distantes no tabuleiro do MCTS)
    Pára assim que toca numa célula onde um adversário pode entrar."""
    perigo = celulas_dos_adversarios(board, opponent_heads)
    inicio = []
    for v in neighbors(position[0], position[1], board.shape):
        if v in perigo_fixo:
            return None
        if is_free(board, v[0], v[1]):
            inicio.append(v)

    visitadas = set(inicio) # células já descobertas
    fila = deque(inicio) # células por explorar
    while fila:
        cel = fila.popleft()
        if cel in perigo:
            return None # um adversário pode entrar: não está isolada
        if max_celulas is not None and len(visitadas) > max_celulas:
            return None # grande demais: desiste
        for v in neighbors(cel[0], cel[1], board.shape):
            if v in perigo_fixo:
                return None
            if v not in visitadas and is_free(board, v[0], v[1]):
                visitadas.add(v)
                fila.append(v)
    return visitadas


def regiao_isolada(board, position, opponent_heads):
    """Se nenhum adversário consegue chegar à minha região, devolve o nº de células
    dessa região. Se algum consegue (ou pode vir a conseguir), devolve None."""
    celulas = celulas_isoladas(board, position, opponent_heads)
    return None if celulas is None else len(celulas)

def saidas_livres(board, row, col):
    """Nº de vizinhos livres da célula (row, col)."""
    total = 0
    for vizinho in neighbors(row, col, board.shape):
        if is_free(board, vizinho[0], vizinho[1]): total += 1    
    return total # <= 3

def jogada_de_preenchimento(board, position):
    """Escolhe a jogada que vai para a célula livre com menos saídas."""
    row, col, direction = position
    melhor_jogada = None
    menos_saidas = 5 # maior que o máximo possível (3), e que o pior possivel (0 -> 4) para qualquer jogada ganhar e não sair None

    for move in MOVES:
        prox_row, prox_col, prox_dir = step(row, col, direction, move, board.shape)
        if not is_free(board, prox_row, prox_col): continue # jogada ilegal, salta
        n = saidas_livres(board, prox_row, prox_col) # <= 3
        if n == 0: n = 4 # evita o risco de sair None (todas as saídas serem um beco)
        if n < menos_saidas: 
            melhor_jogada = move
            menos_saidas = n

    return melhor_jogada

def simular_preenchimento(board, position):
    """Joga sozinho com jogada_de_preenchimento até ficar preso.
    Devolve o nº de jogadas feitas (= células preenchidas)."""
    board = board.copy() # trabalha numa cópia, para não estragar o tabuleiro original
    row, col, direction = position
    jogadas = 0

    while True:
        move = jogada_de_preenchimento(board, (row, col, direction))
        if move is None: break # está preso
        row, col, direction = step(row, col, direction, move, board.shape) # avança uma célula
        board[row, col] = 1 # ocupa a célula
        jogadas += 1

    return jogadas