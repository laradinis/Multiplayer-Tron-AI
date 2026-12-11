import random
from tron.geometry import legal_moves, step
from tron.analysis.bfs import bfs_distances, evaluate_bfs
from tron.analysis.floodfill import (
    evaluate_available_space,
    evaluate_available_space_plus,
)
from agents.floodfill_variants import make_flood_fill_plus_plus_agent
from tron.analysis.voronoi import (
    voronoi_evaluation,
    voronoi_plus_evaluation,
    voronoi_plus_plus_evaluation,)


def flood_fill_agent(board, position, opponent_heads):
    """
    Escolhe a jogada com maior espaço acessível.
    Em caso de empate, dá prioridade ao movimento forward.
    """

    results = evaluate_available_space(board, position)

    if not results:
        return "forward"

    best_score = max(results.values())

    # Identificar os movimentos com melhor resultado
    best_moves = [
        move for move, score in results.items()
        if score == best_score
    ]

    # Se forward estiver entre os melhores,
    # escolher sempre forward
    if "forward" in best_moves:
        return "forward"

    # Caso contrário, escolher aleatoriamente
    # entre os movimentos com melhor resultado
    return random.choice(best_moves)


def flood_fill_plus_agent(board, position, opponent_heads):
    """
    Flood Fill melhorado com avaliação de dois movimentos.
    """

    results = evaluate_available_space_plus(board, position)

    if not results:
        return "forward"

    best_move = max(
        results,
        key=lambda move: (
            results[move]["space"],
            results[move]["next_moves"],
            results[move]["future_space"],
            move == "forward"
        )
    )

    return best_move

# a configuração vencedora do torneio do Flood Fill++ (ver agents/floodfill_variants.py)
_flood_fill_pp_vencedor = make_flood_fill_plus_plus_agent(max_depth=10, max_nodes=2400)


def flood_fill_plus_plus_agent(board, position, opponent_heads):
    """
    Flood Fill++:
    privilegia a conquista de espaço, usando a pesquisa de trajetórias
    reais como mecanismo de segurança e desempate.

    Prioridades:
    1. Evitar movimentos sem saída imediata;
    2. Maximizar o espaço da maior componente disponível;
    3. Maximizar o espaço futuro após o movimento seguinte;
    4. Maximizar o alcance direcional real;
    5. Evitar fragmentar o espaço em demasiadas componentes;
    6. Reduzir a frequência de becos sem saída na pesquisa;
    7. Maximizar a profundidade e a qualidade das trajetórias;
    8. Usar o movimento forward como último desempate.

    A pesquisa DFS mantém-se como análise de sobrevivência. O agente
    não utiliza Voronoi nem simulação territorial dos adversários.
    """
    return _flood_fill_pp_vencedor(board, position, opponent_heads)


def bfs_agent(board, position, opponent_heads):
    """Escolhe a jogada com melhor avaliação BFS direcional."""

    moves = legal_moves(board, position)

    if not moves:
        return "forward"

    results = {}

    for move in moves:

        # Simular o movimento
        new_position = step(
            position[0],
            position[1],
            position[2],
            move,
            board.shape
        )

        # Criar uma cópia do tabuleiro
        simulated_board = board.copy()

        # Marcar a nova posição como ocupada
        r, c, _ = new_position
        simulated_board[r, c] = 1

        # Calcular distâncias com BFS direcional
        distances = bfs_distances(
            simulated_board,
            new_position
        )

        # Avaliar o espaço alcançável
        evaluation = evaluate_bfs(distances)

        results[move] = evaluation

    # Primeiro: maximizar células alcançáveis.
    # Segundo: minimizar distância média.
    # Terceiro: maximizar distância máxima.
    best_move = max(
        moves,
        key=lambda move: (
            results[move]["reachable_cells"],
            -results[move]["average_distance"],
            results[move]["max_distance"]
        )
    )

    return best_move


def voronoi_agent(board, position, opponent_heads):
    """Escolhe a jogada com maior vantagem territorial."""

    moves = legal_moves(board, position)

    if not moves:
        return "forward"

    results = {}

    for move in moves:
        new_position = step(
            position[0],
            position[1],
            position[2],
            move,
            board.shape
        )

        # Simular a ocupação da nova posição antes de calcular
        # o território, tal como já acontece no Voronoi+.
        simulated_board = board.copy()
        new_row, new_col, _ = new_position
        simulated_board[new_row, new_col] = 1

        evaluation = voronoi_evaluation(
            simulated_board,
            new_position,
            opponent_heads
        )

        results[move] = evaluation

    best_move = max(
        moves,
        key=lambda move: (
            results[move]["territory_difference"],
            results[move]["our_territory"],
            -results[move]["contested_cells"]
        )
    )

    return best_move


def voronoi_plus_agent(board, position, opponent_heads):
    """
    Voronoi+:
    Equilibra sobrevivência, espaço alcançável,
    mobilidade e vantagem territorial.

    Prioridades:
    1. Não escolher movimentos sem continuação;
    2. Maximizar o espaço futuro alcançável;
    3. Maximizar a média do espaço futuro;
    4. Maximizar alternativas seguras;
    5. Evitar becos sem saída;
    6. Maximizar a vantagem territorial.
    """

    moves = legal_moves(board, position)

    if not moves:
        return "forward"

    results = {}

    for move in moves:

        new_position = step(
            position[0],
            position[1],
            position[2],
            move,
            board.shape
        )

        evaluation = voronoi_plus_evaluation(
            board,
            new_position,
            opponent_heads
        )

        results[move] = evaluation

    best_move = max(
        moves,
        key=lambda move: (
            results[move]["next_moves"] > 0,

            results[move]["best_future_reachable"],

            results[move]["avg_future_reachable"],

            results[move]["safe_future_moves"],

            results[move]["safe_future_ratio"],

            results[move]["min_future_exits"],

            -results[move]["dead_end_moves"],

            results[move]["territory_difference"],

            results[move]["our_territory"],

            move == "forward"
        )
    )

    return best_move


def voronoi_plus_plus_agent(board, position, opponent_heads):
    """
    Voronoi++:
    Avalia território, mobilidade, espaço futuro
    e as possíveis respostas dos adversários.

    Prioridades:
    1. Evitar situações de colisão;
    2. Evitar ficar sem saídas;
    3. Maximizar a mobilidade no pior cenário;
    4. Maximizar o espaço alcançável no pior cenário;
    5. Reduzir o risco de bloqueio;
    6. Maximizar a vantagem territorial.
    """

    moves = legal_moves(board, position)

    if not moves:
        return "forward"

    results = {}

    for move in moves:

        new_position = step(
            position[0],
            position[1],
            position[2],
            move,
            board.shape
        )

        evaluation = voronoi_plus_plus_evaluation(
            board,
            new_position,
            opponent_heads
        )

        results[move] = evaluation

    best_move = max(
        moves,
        key=lambda move: (
            results[move]["collision_responses"] == 0,

            results[move]["worst_case_next_moves"] > 0,

            results[move]["worst_case_next_moves"],

            results[move]["worst_case_reachable"],

            -results[move]["blocking_response_ratio"],

            results[move]["worst_case_territory_difference"],

            results[move]["best_future_reachable"],

            results[move]["avg_future_reachable"],

            results[move]["territory_difference"],

            results[move]["our_territory"],

            move == "forward"
        )
    )

    return best_move



# ---------- Voronoi rápido (vetorizado) ----------
from tron.voronoi_rapido import voronoi_rapido


def voronoi_fast_agent(board, position, opponent_heads):
    """Mesmo critério do Voronoi, mas com o Voronoi vetorizado (muito mais rápido)."""
    moves = legal_moves(board, position)
    if not moves:
        return "forward"
    results = {}
    for move in moves:
        new_position = step(position[0], position[1], position[2], move, board.shape)
        results[move] = voronoi_rapido(board, new_position, opponent_heads)
    return max(moves, key=lambda m: (results[m]["territory_difference"],results[m]["our_territory"], -results[m]["contested_cells"]))