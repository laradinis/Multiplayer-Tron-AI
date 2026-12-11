"""Super agente: Voronoi em luta (evitando frontais), encher quando isolado."""
from tron.geometry import legal_moves, step
from tron.endgame import isolado, encher
from tron.voronoi_rapido import voronoi_rapido
from tron.analysis.floodfill import danger_cells as celulas_perigo

RISCO = 3 # só arrisca uma casa perigosa se der mais do RISCO x território



def avaliar(board, position, move, opponent_heads):
    """Nota Voronoi de UM movimento."""
    r, c, d = position
    nova = step(r, c, d, move, board.shape)
    v = voronoi_rapido(board, nova, opponent_heads)
    return (v["territory_difference"], v["our_territory"], -v["contested_cells"])


def melhor_voronoi(board, position, moves, opponent_heads):
    """De uma LISTA de movimentos, o melhor e o território dele."""
    melhor = None
    melhor_nota = None
    for move in moves:
        nota = avaliar(board, position, move, opponent_heads)
        if melhor_nota is None or nota > melhor_nota:
            melhor_nota = nota
            melhor = move
    territorio = melhor_nota[1]
    return melhor, territorio


def play(board, position, opponent_heads):
    legal = legal_moves(board, position)
    if not legal:
        return "forward"
    if len(legal) == 1:
        return legal[0]

    board = board.copy()

    # 1) sozinho -> encher
    if isolado(board, position, opponent_heads):
        move = encher(board, position)
        if move is not None:
            return move

    # 2) separar seguros e perigosos
    perigo = celulas_perigo(board, opponent_heads)
    r, c, d = position
    seguros = []
    perigosos = []
    for move in legal:
        nr, nc, _ = step(r, c, d, move, board.shape)
        if (nr, nc) in perigo:
            perigosos.append(move)
        else:
            seguros.append(move)

    # 3) só há perigosos
    if not seguros:
        move, _ = melhor_voronoi(board, position, perigosos, opponent_heads)
        return move

    # 4) só há seguros
    move_seguro, terr_seguro = melhor_voronoi(board, position, seguros, opponent_heads)
    if not perigosos:
        return move_seguro

    # 5) há dos dois: arriscar só se compensar muito
    move_perigoso, terr_perigoso = melhor_voronoi(board, position, perigosos, opponent_heads)
    if terr_perigoso > RISCO * terr_seguro:
        return move_perigoso
    return move_seguro