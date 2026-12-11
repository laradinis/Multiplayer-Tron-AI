import numpy as np
from tron.geometry import step, DIRS
import math

def create_board(size=128):
    board = np.zeros((size, size), dtype = np.int8)
    return board    

def place_riders(board, n, rng):
    """Coloca n riders numa grelha regular, cada um na sua linha e coluna.

    Recebe: board (é alterado), n (nº de riders), rng (np.random.default_rng)
    Devolve: lista de (row, col, direção)
    """
    size = board.shape[0]

    # 1) grelha k x k com lugares suficientes (14 riders -> k = 4 -> 16 lugares)
    k = math.ceil(math.sqrt(n))

    # 2) deslocamento aleatório da grelha inteira (muda em cada jogo)
    shift_r = int(rng.integers(size))
    shift_c = int(rng.integers(size))

    # 3) calcular os k*k lugares
    cells = []
    for gi in range(k): # linha da grelha
        for gj in range(k):# coluna da grelha
            # espaçamento principal: size // k  (128 // 4 = 32 células)
            # desvio pequeno: size // (k*k) (128 // 16 = 8 células), para que
            # dois lugares nunca partilhem a mesma linha ou a mesma coluna
            r = (gi * size // k + gj * size // (k * k) + shift_r) % size
            c = (gj * size // k + gi * size // (k * k) + shift_c) % size
            cells.append((r, c))

    # 4) escolher n lugares diferentes, ao calhar
    chosen = rng.choice(len(cells), size=n, replace=False)

    # 5) criar os riders
    positions = []
    for idx in chosen:
        r, c = cells[idx]
        direction = str(DIRS[int(rng.integers(4))])
        board[r, c] = 1
        positions.append((r, c, direction))
    return positions


def resolve_turn(board, positions, alive, moves):
    # 1) calcular a célula nova de cada rider vivo
    new_positions = {}
    for i in range(len(positions)):
        if not alive[i]:
            continue
        row, col, direction = positions[i]
        new_positions[i] = step(row, col, direction, moves[i], board.shape)

    # 2) contar quantos riders querem cada célula
    count = {}
    for i, (r, c, d) in new_positions.items():
        count[(r, c)] = count.get((r, c), 0) + 1 # count.get((r, c), 0) + 1

    # 3) decidir quem morre (SEM mexer ainda no board)
    dead = []
    for i, (r, c, d) in new_positions.items():
        if board[r, c] == 1 or count[(r, c)] > 1: # célula ocupada  OU  mais de um rider a querê-la
            dead.append(i)

    # 4) só agora marcar todas as células novas (incluindo as dos mortos)
    for i, (r, c, d) in new_positions.items():
        board[r,c] = 1 # board[r, c] = 1
        positions[i] = (r,c,d) # a nova posição

    # 5) marcar os mortos
    for i in dead:
       
       alive[i] = False # alive[i] = False

    return dead


def play_game(agents, size=128, max_turns=10000, seed=0, record=False):
    # agents -> lista de funções play, uma por rider
    # record -> se True, guarda o histórico para a interface
    rng = np.random.default_rng(seed)
    board = create_board(size)
    n = len(agents)
    positions = place_riders(board,n,rng)  # place_riders(board, n, rng)
    alive = [True] * n # lista de n True
    death_turn = [None] * n # lista de n None (turno em que cada um morreu)

    history = [] # historico
    if record:
        history.append(list(positions)) # posições iniciais (turno 0)

    turn = 0
    while turn < max_turns and sum(alive) > 1: # enquanto houver mais de 1 vivo
        turn += 1
        if turn % 20 == 0:
            print(f"Turno: {turn}. Vivos: {alive}")

        # 1) pedir a jogada a cada rider vivo
        moves = {}
        for i in range(n):
            if not alive[i]:
                continue
            opponents = [positions[j] for j in range(n) if alive[j] and j != i] # posições dos OUTROS riders vivos
            moves[i] = agents[i](board.copy(), positions[i], opponents)

        # 2) aplicar o turno
        dead = resolve_turn(board, positions, alive, moves) # resolve_turn(board, positions, alive, moves)

        # 3) guardar quando morreram
        for i in dead:
            death_turn[i] = turn

        # 4) guardar o fotograma
        if record:
            history.append(list(positions))

    return death_turn, turn, history

def compute_ranks(death_turn, turns):
    """Rank de cada rider (1 = melhor). Sobreviventes contam como turns + 1;
    empates partilham a média das posições."""
    surv = [turns + 1 if d is None else d for d in death_turn]
    return [sum(x > s for x in surv) + (sum(x == s for x in surv) + 1) / 2 for s in surv]



if __name__ == "__main__":
    from agents.random_safe import play as random_safe
    death_turn, turns, history = play_game([random_safe] * 4, size=20, seed=0, record=True)
    print("morreram nos turnos:", death_turn)
    print("o jogo durou", turns, "turnos")
    print("fotogramas:", len(history))



