"""Variantes experimentais do Flood Fill++ com limites DFS configuráveis."""

from tron.analysis.floodfill import evaluate_available_space_plus_plus

def make_flood_fill_plus_plus_agent(max_depth=10, max_nodes=2400):
    """Cria uma variante com a política lexicográfica vencedora do torneio."""
    def agent(board, position, opponent_heads):
        results = evaluate_available_space_plus_plus(
            board, position, max_depth=max_depth, max_nodes=max_nodes
        )
        if not results:
            return "forward"
        return max(
            results,
            key=lambda move: (
                results[move]["next_moves"] > 0,
                results[move]["space"],
                results[move]["future_space"],
                results[move]["reachable_cells"],
                -results[move]["number_of_components"],
                -results[move]["dead_end_ratio"],
                results[move]["survival_depth"],
                results[move]["horizon_ratio"],
                results[move]["average_leaf_depth"],
                results[move]["average_branching"],
                move == "forward",
            ),
        )
    agent.__name__ = f"flood_fill_pp_d{max_depth}_n{max_nodes}"
    return agent
