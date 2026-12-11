import numpy as np
from collections import deque
from tron.geometry import (step, legal_moves, DIRS, DELTA)

# ______________________________________________________
# BFS: Calcular distâncias mínimas 
# ______________________________________________________

def bfs_distances(board, start):
    """
    Calcula as distâncias mínimas através de BFS,
    respeitando a orientação e os movimentos legais do Tron.

    Cada estado é representado por:
        (row, column, direction)

    Assim, a mesma célula pode ser alcançada com
    orientações diferentes.
    """

    rows, cols = board.shape

    r, c, direction = start

    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError("Posição inicial fora do tabuleiro")

    # Fila de estados por explorar
    queue = deque([start])

    # Distância inicial
    distances = {start: 0}

    while queue:

        current_position = queue.popleft()

        current_distance = distances[current_position]

        # Obter apenas os movimentos permitidos pelo Tron
        moves = legal_moves(board, current_position)

        for move in moves:

            # Calcular a posição seguinte
            next_position = step(
                current_position[0],
                current_position[1],
                current_position[2],
                move,
                board.shape
            )

            # Ignorar estados já visitados
            if next_position in distances:
                continue

            # Registar a distância mínima
            distances[next_position] = current_distance + 1

            # Adicionar à fila
            queue.append(next_position)

    return distances

def evaluate_bfs(distances):
    """
    Avalia o espaço alcançável através das distâncias
    calculadas pelo BFS direcional.

    Conta cada célula apenas uma vez, mesmo que
    seja alcançada com orientações diferentes.
    """

    # Identificar a posição inicial
    start_state = next(
        state for state, distance in distances.items()
        if distance == 0
    )

    start_cell = start_state[:2]

    # Guardar a menor distância para cada célula
    cell_distances = {}

    for state, distance in distances.items():

        row, col, direction = state
        cell = (row, col)

        # Excluir a posição inicial
        if cell == start_cell:
            continue

        if cell not in cell_distances:
            cell_distances[cell] = distance

        else:
            cell_distances[cell] = min(
                cell_distances[cell],
                distance
            )

    # Número de células distintas alcançáveis
    reachable_count = len(cell_distances)

    # Distância média
    if cell_distances:
        average_distance = (
            sum(cell_distances.values()) / reachable_count
        )
    else:
        average_distance = 0

    # Distância máxima
    if cell_distances:
        max_distance = max(cell_distances.values())
    else:
        max_distance = 0

    return {
        "reachable_cells": reachable_count,
        "average_distance": average_distance,
        "max_distance": max_distance
    }

# _____________________________________________________________
def _minimum_cell_distance_array(directional_distances, shape):
    """
    Converte as distâncias direcionais num array 2D,
    mantendo a distância mínima de cada célula.
    """
    rows, cols = shape

    distances = np.full(
        (rows, cols),
        np.inf,
        dtype=np.float32
    )

    if not directional_distances:
        return distances

    states = list(directional_distances.keys())

    r = np.fromiter(
        (state[0] for state in states),
        dtype=np.intp,
        count=len(states)
    )

    c = np.fromiter(
        (state[1] for state in states),
        dtype=np.intp,
        count=len(states)
    )

    values = np.fromiter(
        directional_distances.values(),
        dtype=np.float32,
        count=len(states)
    )

    np.minimum.at(distances, (r, c), values)

    return distances


def directional_distance_array(board, start):
    """
    Versão NumPy (rápida) do BFS direcional.

    Dá exatamente o mesmo que
        _minimum_cell_distance_array(bfs_distances(board, start), board.shape)
    mas avança todas as células ao mesmo tempo, com uma camada
    por direção (o rider não pode fazer marcha-atrás).
    """
    rows, cols = board.shape
    free = board == 0
    r, c, direction = start
    d0 = DIRS.index(direction)

    visited = np.zeros((4, rows, cols), dtype=bool)   # (direção, linha, coluna)
    frontier = np.zeros((4, rows, cols), dtype=bool)  # estados do último passo
    visited[d0, r, c] = True
    frontier[d0, r, c] = True

    distances = np.full((rows, cols), np.inf, dtype=np.float32)
    distances[r, c] = 0

    current_distance = 0
    while frontier.any():
        current_distance += 1
        new_frontier = np.zeros_like(frontier)

        for nd in range(4):
            # chegar à direção nd vindo de qualquer direção menos a oposta
            origin = frontier[nd] | frontier[(nd + 1) % 4] | frontier[(nd + 3) % 4]
            if not origin.any():
                continue
            dr, dc = DELTA[DIRS[nd]]
            target = np.roll(origin, (dr, dc), axis=(0, 1))
            new_frontier[nd] = target & free & ~visited[nd]

        visited |= new_frontier
        frontier = new_frontier

        reached = new_frontier.any(axis=0) & np.isinf(distances)
        distances[reached] = current_distance

    return distances


def evaluate_distance_array(distances, start):
    """
    Igual a evaluate_bfs, mas a partir do array de distâncias
    devolvido por directional_distance_array.
    """
    reachable = np.isfinite(distances)
    reachable[start[0], start[1]] = False

    reachable_count = int(reachable.sum())
    if reachable_count == 0:
        return {"reachable_cells": 0, "average_distance": 0, "max_distance": 0}

    values = distances[reachable]
    return {
        "reachable_cells": reachable_count,
        "average_distance": float(values.astype(np.float64).sum()) / reachable_count,
        "max_distance": int(values.max())
    }

