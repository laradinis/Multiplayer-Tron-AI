import numpy as np
from collections import deque
from tron.geometry import (step, legal_moves, neighbors, is_free, MOVES)
from tron.analysis.bfs import (directional_distance_array,evaluate_distance_array)

# ______________________________________________________
# FLOOD FILL: Determinar quanto espaço temos disponível
# ______________________________________________________

def flood_fill_count(board, start):
    """
    Conta o número de células livres alcançáveis
    a partir de uma posição inicial e devolve as respetivas coordenadas.

    Parameters
    ----------
    board : np.ndarray
        Matriz do tabuleiro:
        0 = célula livre
        1 = célula ocupada

    start : tuple
        Posição inicial (row, column).

    Returns
    -------
    tuple
        count: número de células livres alcançáveis.
        reachable: conjunto de coordenadas alcançáveis.
    """

    rows, cols = board.shape

    # Posição inicial
    r, c = start[:2]

    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError("Posição inicial fora do tabuleiro")

    # Fila de posições por explorar
    queue = deque([(r, c)])

    # Posições já visitadas
    visited = {(r, c)}

    while queue:

        current_r, current_c = queue.popleft()

        # Obter as quatro células vizinhas através do geometry.py
        for nr, nc in neighbors(current_r, current_c, board.shape):

            # Ignorar posições já visitadas
            if (nr, nc) in visited:
                continue

            # Verificar se a célula está livre através do geometry.py
            if not is_free(board, nr, nc):
                continue

            # Marcar como visitada
            visited.add((nr, nc))

            # Adicionar à fila
            queue.append((nr, nc))

    # Excluir a posição inicial
    reachable = visited - {(r, c)}

    # Contar células alcançáveis
    count = len(reachable)

    return count, reachable

# Qual a direção que oferece mais espaço livre 

def evaluate_available_space(board, position):
    """
    Avalia o espaço livre alcançável após cada
    movimento legal possível.
    """

    moves = legal_moves(board, position)
    results = {}

    for move in moves:

        # Calcular a nova posição
        new_position = step(
            position[0],
            position[1],
            position[2],
            move,
            board.shape
        )

        new_row, new_col, new_direction = new_position

        # Criar uma cópia do tabuleiro
        simulated_board = board.copy()

        # Simular a ocupação da nova posição
        simulated_board[new_row, new_col] = 1

        # Calcular o espaço disponível
        count, reachable = flood_fill_count(
            simulated_board,
            (new_row, new_col)
        )

        results[move] = count

    return results

# ____________________________________________________________________________________________________________
# FLOOD FILL+: Determinar quanto espaço temos disponível + quantos movimentos legais teremos depois de avançar
# ____________________________________________________________________________________________________________

def evaluate_available_space_plus(board, position):
    """
    Flood Fill melhorado: avalia o espaço disponível
    e as possibilidades de continuação após dois movimentos.
    """

    moves = legal_moves(board, position)
    results = {}

    for move in moves:

        # Simular o primeiro movimento
        next_position = step(
            position[0],
            position[1],
            position[2],
            move,
            board.shape
        )

        r1, c1, _ = next_position

        board_after_first = board.copy()
        board_after_first[r1, c1] = 1

        # Espaço disponível após o primeiro movimento
        space_first, _ = flood_fill_count(
            board_after_first,
            next_position
        )

        # Verificar possibilidades do movimento seguinte
        second_moves = legal_moves(
            board_after_first,
            next_position
        )

        future_spaces = []

        for second_move in second_moves:

            second_position = step(
                next_position[0],
                next_position[1],
                next_position[2],
                second_move,
                board.shape
            )

            r2, c2, _ = second_position

            board_after_second = board_after_first.copy()
            board_after_second[r2, c2] = 1

            future_space, _ = flood_fill_count(
                board_after_second,
                second_position
            )

            future_spaces.append(future_space)

        # Se não existir continuação, atribuir valor muito baixo
        if future_spaces:
            best_future_space = max(future_spaces)
        else:
            best_future_space = -1

        results[move] = {
            "space": space_first,
            "next_moves": len(second_moves),
            "future_space": best_future_space
        }

    return results

# ____________________________________________________________________________________________________________________________________________
# FLOOD FILL++: Determinar quanto espaço temos disponível + quantos movimentos legais teremos depois de avançar + analisar componentes de saída
# ____________________________________________________________________________________________________________________________________________

def analyze_exit_components(board, position):
    """
    Analisa as regiões livres adjacentes a uma posição
    que já foi ocupada.

    Devolve o número de regiões separadas e o tamanho
    de cada uma.
    """

    r, c = position[:2]

    visited = set()
    component_sizes = []

    for nr, nc in neighbors(r, c, board.shape):

        if not is_free(board, nr, nc):
            continue

        if (nr, nc) in visited:
            continue

        count, reachable = flood_fill_count(
            board,
            (nr, nc)
        )

        component = reachable | {(nr, nc)}

        visited.update(component)
        component_sizes.append(len(component))

    component_sizes.sort(reverse=True)

    return {
        "number_of_components": len(component_sizes),
        "component_sizes": component_sizes
    }


def evaluate_real_path_mobility(board, position, max_depth=8, max_nodes=1200):
    """
    Analisa a mobilidade através de trajetórias reais do Tron.

    Usa backtracking sobre um único tabuleiro: ao entrar num ramo,
    ocupa a nova célula; ao terminar esse ramo, liberta-a. Assim evita
    copiar a matriz do tabuleiro em cada nó da pesquisa.

    max_depth limita o horizonte de análise e max_nodes limita o custo
    computacional por movimento candidato.
    """

    # Cada frame contém [posição, profundidade, movimentos, próximo índice].
    # A célula da posição de cada frame (exceto a raiz) fica ocupada
    # enquanto esse frame estiver ativo na pilha.
    root_moves = list(reversed(legal_moves(board, position)))
    stack = [[position, 0, root_moves, 0]]

    expanded_nodes = 0
    leaf_depths = []
    branching_values = []
    dead_end_leaves = 0
    cutoff_paths = 0
    survival_depth = 0

    while stack and expanded_nodes < max_nodes:
        current_position, depth, moves, next_index = stack[-1]
        survival_depth = max(survival_depth, depth)

        # Atingimos o horizonte: esta trajetória sobreviveu até aqui.
        if depth >= max_depth:
            leaf_depths.append(depth)
            cutoff_paths += 1
            stack.pop()
            if stack:
                r, c, _ = current_position
                board[r, c] = 0
            continue

        # Não existem movimentos legais: fim real da trajetória.
        if not moves:
            leaf_depths.append(depth)
            dead_end_leaves += 1
            stack.pop()
            if stack:
                r, c, _ = current_position
                board[r, c] = 0
            continue

        # Registar a expansão apenas na primeira visita ao frame.
        if next_index == 0:
            expanded_nodes += 1
            branching_values.append(len(moves))

        # Todos os movimentos deste frame foram explorados.
        if next_index >= len(moves):
            stack.pop()
            if stack:
                r, c, _ = current_position
                board[r, c] = 0
            continue

        # Atualizar o índice do pai antes de descer para o próximo ramo.
        move = moves[next_index]
        stack[-1][3] += 1

        next_position = step(
            current_position[0],
            current_position[1],
            current_position[2],
            move,
            board.shape
        )
        next_row, next_col, _ = next_position

        # O movimento é válido no estado atual. Ocupamos a célula e
        # exploramos o ramo; será libertada quando o frame terminar.
        board[next_row, next_col] = 1
        next_moves = list(reversed(legal_moves(board, next_position)))
        stack.append([next_position, depth + 1, next_moves, 0])

    # Se o orçamento de nós foi atingido, os frames ainda ativos e os
    # ramos por explorar são contabilizados como interrompidos pelo limite.
    if stack:
        # O DFS original mantinha na pilha cada irmão ainda não explorado.
        # Contabilizamos esses ramos pendentes sem criar cópias do tabuleiro.
        pending_depths = [stack[-1][1]]
        for frame in stack[:-1]:
            pending_depths.extend(
                [frame[1] + 1] * (len(frame[2]) - frame[3])
            )
        cutoff_paths += len(pending_depths)
        leaf_depths.extend(pending_depths)

    # Garantir que o tabuleiro fica exatamente como estava à entrada.
    # Todos os frames descendentes ativos correspondem a células ocupadas
    # por esta pesquisa; a raiz é preservada.
    while len(stack) > 1:
        current_position, _, _, _ = stack.pop()
        r, c, _ = current_position
        board[r, c] = 0

    total_leaves = len(leaf_depths)

    dead_end_ratio = (
        dead_end_leaves / total_leaves if total_leaves else 0.0
    )
    average_leaf_depth = (
        sum(leaf_depths) / total_leaves if total_leaves else 0.0
    )
    average_branching = (
        sum(branching_values) / len(branching_values)
        if branching_values else 0.0
    )

    # Alcance direcional real a partir da posição candidata.
    distances = directional_distance_array(board, position)
    reachability = evaluate_distance_array(distances, position)

    return {
        "survival_depth": survival_depth,
        "horizon_ratio": survival_depth / max_depth if max_depth else 0.0,
        "dead_end_ratio": dead_end_ratio,
        "average_leaf_depth": average_leaf_depth,
        "average_branching": average_branching,
        "reachable_cells": reachability["reachable_cells"],
        "cutoff_paths": cutoff_paths,
        "expanded_nodes": expanded_nodes
    }


def evaluate_available_space_plus_plus(board, position, max_depth=10, max_nodes=2400):
    """
    Flood Fill++:
    combina análise espacial com pesquisa de trajetórias reais.

    Para cada primeiro movimento considera:
    - Regiões livres adjacentes e respetivas dimensões;
    - Mobilidade imediata;
    - Sobrevivência em sequências reais até oito movimentos;
    - Risco de becos sem saída;
    - Profundidade e ramificação das trajetórias;
    - Espaço alcançável por BFS direcional.
    """

    moves = legal_moves(board, position)
    results = {}

    for move in moves:
        # Simular o primeiro movimento candidato.
        next_position = step(
            position[0],
            position[1],
            position[2],
            move,
            board.shape
        )

        r1, c1, _ = next_position
        board_after_first = board.copy()
        board_after_first[r1, c1] = 1

        # Manter a análise das componentes espaciais.
        components = analyze_exit_components(
            board_after_first,
            next_position
        )
        component_sizes = components["component_sizes"]
        largest_component = component_sizes[0] if component_sizes else 0

        # Mobilidade imediatamente disponível após o primeiro movimento.
        second_moves = legal_moves(board_after_first, next_position)

        # Preservar a métrica de espaço futuro já usada nas versões anteriores.
        future_spaces = []
        for second_move in second_moves:
            second_position = step(
                next_position[0],
                next_position[1],
                next_position[2],
                second_move,
                board.shape
            )

            r2, c2, _ = second_position
            board_after_second = board_after_first.copy()
            board_after_second[r2, c2] = 1

            future_space, _ = flood_fill_count(
                board_after_second,
                second_position
            )
            future_spaces.append(future_space)

        best_future_space = max(future_spaces) if future_spaces else -1

        # Pesquisa de trajetórias reais a partir da posição candidata.
        mobility = evaluate_real_path_mobility(
            board_after_first,
            next_position,
            max_depth=max_depth,
            max_nodes=max_nodes
        )

        results[move] = {
            "space": largest_component,
            "number_of_components": components["number_of_components"],
            "component_sizes": component_sizes,
            "next_moves": len(second_moves),
            "future_space": best_future_space,
            **mobility
        }

    return results

# ____________________________________________________________
# FUNCOES AUXILIARES: FLOOD FILL LIMITADO E CELULAS DE PERIGO
# ____________________________________________________________

def flood_fill_limited(board, start, limit):
    """
    Conta as células livres alcançáveis até atingir um limite.

    Usa conectividade espacial de quatro vizinhos, tal como
    flood_fill_count. Não substitui o BFS direcional do Tron.
    """
    if limit <= 0:
        return 0

    rows, cols = board.shape
    r, c = start[:2]

    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError("Posição inicial fora do tabuleiro")

    queue = deque([(r, c)])
    visited = {(r, c)}

    while queue:
        current_r, current_c = queue.popleft()

        for nr, nc in neighbors(current_r, current_c, board.shape):
            if (nr, nc) in visited:
                continue
            if not is_free(board, nr, nc):
                continue

            visited.add((nr, nc))
            count = len(visited) - 1

            if count >= limit:
                return limit

            queue.append((nr, nc))

    return len(visited) - 1


def danger_cells(board, opponent_positions):
    """
    Devolve as células livres para as quais os adversários
    se podem deslocar num único movimento.

    Cada posição adversária tem o formato (row, column, direction).
    Identifica ameaças imediatas; não simula respostas futuras.
    """
    danger = set()

    for opponent in opponent_positions:
        row, col, direction = opponent

        for move in MOVES:
            nr, nc, _ = step(row, col, direction, move, board.shape)
            if is_free(board, nr, nc):
                danger.add((nr, nc))

    return danger
