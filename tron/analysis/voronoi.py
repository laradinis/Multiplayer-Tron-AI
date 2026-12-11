import numpy as np
from tron.geometry import (step, legal_moves, MOVES, DIRS, DELTA, torus_distance)
from tron.analysis.bfs import directional_distance_array
from tron.analysis.floodfill import danger_cells
from tron.voronoi_rapido import (distancias as _distancias,distancias_adversarios as _distancias_adversarios,SEM_CAMINHO as _SEM_CAMINHO)
from tron.voronoi_rapido import voronoi_rapido, distancias, SEM_CAMINHO


def _voronoi_from_board(board, player_position, opponent_positions):
    """Avaliação territorial com o Voronoi rápido (tron/voronoi_rapido.py).

    Em vez de 16 BFS (um por jogador), faz só 2: um a partir de nós e um a
    partir de TODOS os adversários ao mesmo tempo, guardando qual deles chega
    primeiro a cada célula. Dá os mesmos resultados que a versão com um BFS
    direcional por jogador, cerca de 10x mais depressa.
    """

    v = voronoi_rapido(board, player_position, opponent_positions)

    livre = (board == 0)
    for r, c, _ in [player_position] + list(opponent_positions):
        livre[r, c] = False
    alcance = distancias(livre, player_position, None) < SEM_CAMINHO

    return {
        "our_territory": v["our_territory"],
        "our_reachable_cells": int(alcance.sum()),
        "opponent_territories": v["opponent_territories"],
        "total_opponent_territory": v["total_opponent_territory"],
        "contested_cells": v["contested_cells"],
        "unclaimed_cells": v["unclaimed_cells"],
        "territory_difference": v["territory_difference"]
    }


def voronoi_evaluation(board, player_position, opponent_positions):
    """
    Voronoi com atribuição territorial.

    Mantém as regras de território e BFS direcional, com processamento
    NumPy em lote para o jogador e todos os adversários.
    """
    return _voronoi_from_board(board, player_position, opponent_positions)

# ___________________________________________________________________________________________________________________
# VORONOI+: Que parte do espaço conseguimos conquistar antes do adversário + possíveis fugas + segurança nas escolhas
# ___________________________________________________________________________________________________________________


def _voronoi_plus_core(simulated_board, player_position, opponent_positions):
    """Núcleo do Voronoi+ com avaliação territorial NumPy em lote.

    simulated_board: tabuleiro com a posição atual do jogador já ocupada.
    Não deixa o tabuleiro alterado à saída.
    """

    # 1. Avaliação territorial
    territory = _voronoi_from_board(
        simulated_board, player_position, opponent_positions
    )

    # 2. Movimentos imediatamente disponíveis
    next_moves = legal_moves(simulated_board, player_position)

    future_exits = []
    future_reachable_spaces = []

    # 3. Analisar cada possível movimento seguinte
    for move in next_moves:

        second_position = step(
            player_position[0],
            player_position[1],
            player_position[2],
            move,
            simulated_board.shape
        )

        r2, c2, _ = second_position

        # 4. Saídas após esse movimento (ocupa a célula e liberta no fim)
        simulated_board[r2, c2] = 1
        exits = legal_moves(simulated_board, second_position)
        simulated_board[r2, c2] = 0

        future_exits.append(len(exits))

        # 5. Espaço realmente alcançável a partir daí
        # BFS direcional NumPy para o cenário após o segundo movimento.
        future_board = simulated_board.copy()
        future_board[r2, c2] = 1
        future_distances = directional_distance_array(future_board, second_position)
        future_reachable_spaces.append(int(np.isfinite(future_distances).sum()) - 1)

    # 6. Avaliar os resultados
    if future_exits:

        max_future_exits = max(future_exits)
        min_future_exits = min(future_exits)

        avg_future_exits = (
            sum(future_exits) / len(future_exits)
        )

        safe_future_moves = sum(
            exits > 0 for exits in future_exits
        )

        dead_end_moves = sum(
            exits == 0 for exits in future_exits
        )

        safe_future_ratio = (
            safe_future_moves / len(future_exits)
        )

        best_future_reachable = max(
            future_reachable_spaces
        )

        worst_future_reachable = min(
            future_reachable_spaces
        )

        avg_future_reachable = (
            sum(future_reachable_spaces) /
            len(future_reachable_spaces)
        )

    else:

        max_future_exits = 0
        min_future_exits = 0
        avg_future_exits = 0

        safe_future_moves = 0
        dead_end_moves = 0
        safe_future_ratio = 0

        best_future_reachable = 0
        worst_future_reachable = 0
        avg_future_reachable = 0

    # 7. Devolver avaliação completa
    return {
        **territory,

        # Mobilidade imediata
        "next_moves": len(next_moves),

        # Mobilidade futura
        "max_future_exits": max_future_exits,
        "min_future_exits": min_future_exits,
        "avg_future_exits": avg_future_exits,

        # Segurança
        "safe_future_moves": safe_future_moves,
        "dead_end_moves": dead_end_moves,
        "safe_future_ratio": safe_future_ratio,

        # Espaço realmente alcançável
        "best_future_reachable": best_future_reachable,
        "worst_future_reachable": worst_future_reachable,
        "avg_future_reachable": avg_future_reachable,

        # Informação individual
        "future_reachable_spaces": future_reachable_spaces,
        "future_exits": future_exits
    }


def voronoi_plus_evaluation(board, player_position, opponent_positions):
    """
    Voronoi+:
    Avalia território, mobilidade e espaço efetivamente
    alcançável através de BFS direcional.

    Considera:
    - Vantagem territorial;
    - Movimentos imediatamente disponíveis;
    - Saídas após o movimento seguinte;
    - Número de alternativas futuras seguras;
    - Células realmente alcançáveis;
    - Melhor, pior e média do espaço futuro.
    """
    # Simular a ocupação da posição atual
    simulated_board = board.copy()
    r, c = player_position[:2]
    simulated_board[r, c] = 1

    return _voronoi_plus_core(
        simulated_board, player_position, opponent_positions
    )

def directional_distance_array_batch(boards, starts):
    """BFS direcional vetorizado para vários tabuleiros/cenários em simultâneo.

    boards: array (N, linhas, colunas)
    starts: sequência de posições (linha, coluna, direção), uma por cenário.
    Devolve distâncias com forma (N, linhas, colunas).
    """
    boards = np.asarray(boards)
    starts = list(starts)
    if boards.ndim != 3 or len(starts) != boards.shape[0]:
        raise ValueError("boards e starts têm de representar o mesmo número de cenários")

    n, rows, cols = boards.shape
    free = boards == 0
    visited = np.zeros((n, 4, rows, cols), dtype=bool)
    frontier = np.zeros_like(visited)
    distances = np.full((n, rows, cols), np.inf, dtype=np.float32)

    batch_idx = np.arange(n)
    start_rows = np.fromiter((pos[0] for pos in starts), dtype=np.intp, count=n)
    start_cols = np.fromiter((pos[1] for pos in starts), dtype=np.intp, count=n)
    start_dirs = np.fromiter((DIRS.index(pos[2]) for pos in starts), dtype=np.intp, count=n)

    visited[batch_idx, start_dirs, start_rows, start_cols] = True
    frontier[batch_idx, start_dirs, start_rows, start_cols] = True
    distances[batch_idx, start_rows, start_cols] = 0

    current_distance = 0
    while frontier.any():
        current_distance += 1
        new_frontier = np.zeros_like(frontier)

        for nd in range(4):
            origin = (
                frontier[:, nd]
                | frontier[:, (nd + 1) % 4]
                | frontier[:, (nd + 3) % 4]
            )
            if not origin.any():
                continue
            dr, dc = DELTA[DIRS[nd]]
            target = np.roll(origin, (dr, dc), axis=(1, 2))
            new_frontier[:, nd] = target & free & ~visited[:, nd]

        visited |= new_frontier
        frontier = new_frontier
        reached = new_frontier.any(axis=1) & np.isinf(distances)
        distances[reached] = current_distance

    return distances


def _voronoi_territory_batch(
    boards,
    player_positions,
    opponent_positions_by_case,
    player_distances=None
):
    """Calcula a diferença territorial para vários cenários em lote.

    Pode reutilizar as distâncias do jogador principal se já tiverem sido
    calculadas pelo BFS em lote usado na avaliação de espaço.
    """
    boards = np.asarray(boards)
    player_positions = list(player_positions)
    opponent_positions_by_case = list(opponent_positions_by_case)
    n = len(player_positions)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    if player_distances is None:
        player_distances = directional_distance_array_batch(
            boards, player_positions
        )

    all_distances = [player_distances]
    opponent_count = len(opponent_positions_by_case[0])

    for opponent_index in range(opponent_count):
        starts = [case[opponent_index] for case in opponent_positions_by_case]
        all_distances.append(directional_distance_array_batch(boards, starts))

    distances = np.stack(all_distances, axis=1)  # (cenário, jogador, linha, coluna)
    min_distances = np.min(distances, axis=1)
    closest = distances == min_distances[:, np.newaxis, :, :]
    closest_count = np.sum(closest, axis=1)
    reachable = (boards == 0) & np.isfinite(min_distances)

    our_territory = np.sum(
        reachable & (closest_count == 1) & closest[:, 0],
        axis=(1, 2)
    )
    opponent_territory = np.zeros(n, dtype=np.int64)
    for i in range(opponent_count):
        opponent_territory += np.sum(
            reachable & (closest_count == 1) & closest[:, i + 1],
            axis=(1, 2)
        )

    return our_territory.astype(np.int64) - opponent_territory


# ______________________________________________________________________________________
# VORONOI++: TERRITORIO + MOBILIDADE + SAIDAS + RISCO E BLOQUEIO ADVERSARIO
# ______________________________________________________________________________________

# Voronoi++: só os adversários a esta distância (ou menos) entram na simulação
# de respostas. None = todos (resultados iguais à versão original, mas ~1-3 s por jogada).
RAIO_RESPOSTAS = 10


def voronoi_plus_plus_evaluation(board, player_position, opponent_positions):
    """Voronoi++ com simulação de respostas adversárias e BFS direcional NumPy em lote.

    Preserva a avaliação base e a análise one-ply individual de cada resposta.
    Cada resposta adversária é só "libertar um bit" no bitboard base: não há
    cópias de tabuleiros nem arrays NumPy no ciclo principal.
    """
    board_after_us = board.copy()
    player_row, player_col = player_position[:2]
    board_after_us[player_row, player_col] = 1

    # Avaliação base com BFS direcional NumPy em lote.
    base_evaluation = _voronoi_plus_core(
        board_after_us, player_position, opponent_positions
    )

    base_reachable_cells = base_evaluation["our_reachable_cells"]
    base_next_moves = legal_moves(board_after_us, player_position)
    immediate_danger_cells = danger_cells(board, opponent_positions)

    response_count = 0
    collision_responses = 0
    blocking_responses = 0

    reachable_after_responses = []
    exits_after_responses = []
    territory_after_responses = []

    worst_case_reachable = base_reachable_cells
    worst_case_next_moves = len(base_next_moves)
    worst_case_territory_difference = base_evaluation["territory_difference"]

    for opponent_index, opponent_position in enumerate(opponent_positions):
        # Só simulamos as respostas dos adversários próximos: um adversário
        # longe não nos consegue bloquear numa jogada, e cada resposta custa
        # um Voronoi completo. None = simular todos (versão original, lenta).
        if RAIO_RESPOSTAS is not None and torus_distance(
            player_position[:2], opponent_position[:2], board.shape
        ) > RAIO_RESPOSTAS:
            continue
        for opponent_move in legal_moves(board, opponent_position):
            response_count += 1
            new_position = step(
                opponent_position[0], opponent_position[1],
                opponent_position[2], opponent_move, board.shape
            )

            if new_position[:2] == player_position[:2]:
                # O adversário colide connosco.
                collision_responses += 1
                blocking_responses += 1
                reachable_count = 0
                exits_count = 0
                territory_difference = -int(board.size)
            else:
                nr, nc = new_position[0], new_position[1]

                # Saídas imediatas depois desta resposta.
                board_after_us[nr, nc] = 1
                exits_count = len(legal_moves(board_after_us, player_position))
                board_after_us[nr, nc] = 0

                # Cenário: a mesma base, com a célula do adversário ocupada.
                response_board = board_after_us.copy()
                response_board[nr, nc] = 1
                response_opponents = list(opponent_positions)
                response_opponents[opponent_index] = new_position
                response_positions = [player_position] + response_opponents

                # Voronoi rápido: 2 BFS (nós + todos os adversários de uma vez)
                # em vez de um BFS direcional por jogador. Mesmos resultados.
                livre = (response_board == 0)
                for pr, pc, _ in response_positions:
                    livre[pr, pc] = False
                minha = _distancias(livre, player_position, None)
                deles, quem = _distancias_adversarios(livre, response_opponents, None)
                alcanco = minha < _SEM_CAMINHO
                reachable_count = int(alcanco.sum())

                melhor = np.minimum(minha, deles)
                alguem = (melhor < _SEM_CAMINHO) & livre
                eu_primeiro = alguem & (minha == melhor)
                eles_primeiro = alguem & (deles == melhor)
                ours = int((eu_primeiro & ~eles_primeiro).sum())
                opponents_territory = int((eles_primeiro & ~eu_primeiro & (quem > 0)).sum())
                territory_difference = ours - opponents_territory

                if (
                    exits_count < len(base_next_moves)
                    or reachable_count < base_reachable_cells - 1
                ):
                    blocking_responses += 1

            reachable_after_responses.append(reachable_count)
            exits_after_responses.append(exits_count)
            territory_after_responses.append(territory_difference)

            worst_case_reachable = min(worst_case_reachable, reachable_count)
            worst_case_next_moves = min(worst_case_next_moves, exits_count)
            worst_case_territory_difference = min(
                worst_case_territory_difference, territory_difference
            )

    if response_count:
        blocking_response_ratio = blocking_responses / response_count
        avg_reachable_after_responses = float(np.mean(reachable_after_responses))
        avg_exits_after_responses = float(np.mean(exits_after_responses))
        avg_territory_after_responses = float(np.mean(territory_after_responses))
    else:
        blocking_response_ratio = 0.0
        avg_reachable_after_responses = base_reachable_cells
        avg_exits_after_responses = len(base_next_moves)
        avg_territory_after_responses = base_evaluation["territory_difference"]

    return {
        **base_evaluation,
        "base_reachable_cells": base_reachable_cells,
        "base_next_moves": len(base_next_moves),
        "opponent_threat_cells": len(immediate_danger_cells),
        "opponent_responses_evaluated": response_count,
        "blocking_responses": blocking_responses,
        "blocking_response_ratio": blocking_response_ratio,
        "collision_responses": collision_responses,
        "worst_case_reachable": worst_case_reachable,
        "worst_case_next_moves": worst_case_next_moves,
        "worst_case_territory_difference": worst_case_territory_difference,
        "avg_reachable_after_responses": avg_reachable_after_responses,
        "avg_exits_after_responses": avg_exits_after_responses,
        "avg_territory_after_responses": avg_territory_after_responses,
        "reachable_after_responses": reachable_after_responses,
        "exits_after_responses": exits_after_responses,
        "territory_after_responses": territory_after_responses
    }
