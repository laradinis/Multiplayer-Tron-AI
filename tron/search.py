from tron.geometry import step, torus_distance
from tron.voronoi_rapido import voronoi_rapido
import time

class TimeUp(Exception):
    """Levantada quando o prazo acaba a meio da busca."""
    pass

class State:
    """Tabuleiro + cabeças, com apply/undo para a busca (sem copiar o tabuleiro em cada nó)."""
    def __init__(self, board, me, opponents, max_steps=None):
        self.board = board
        self.me = me # (row, col, direction)
        self.opponents = opponents # lista de (row, col, direction)
        self.max_steps = max_steps # raio do Voronoi na avaliação (None = sem limite)
        self.historico = []

    def apply(self, who, move):
        """Move o rider 'who' (0 = eu, 1..k = adversários).
        Devolve True se sobrevive, False se morre.
        Guarda no historico o que for preciso para o undo."""
        row, col, direction = self.me if who == 0 else self.opponents[who - 1]
        new_row, new_col, new_dir = step(row, col, direction, move, self.board.shape)

        antes = self.board[new_row, new_col] # 0 livre, 1 ocupado
        self.historico.append((who, (row, col, direction), new_row, new_col, antes))
        
        self.board[new_row, new_col] = 1
        nova_cabeca = (new_row, new_col, new_dir)
        if who == 0: self.me = nova_cabeca
        else: self.opponents[who - 1] = nova_cabeca

        return antes == 0
        

    def undo(self):
        """Desfaz a última chamada a apply."""
        who, cabeca_antiga, row, col, antes = self.historico.pop()
        self.board[row, col] = antes
        if who == 0: self.me = cabeca_antiga
        else: self.opponents[who - 1] = cabeca_antiga

def select_relevant(my_head, opp_heads, shape, k=2, radius=30):
    """Devolve as k cabeças adversárias mais próximas de mim,
    ignorando as que estão a mais de 'radius' células."""
    distancias = []
    for head in opp_heads:
        dist = torus_distance(my_head, head, shape)
        if dist <= radius: distancias.append((dist, head))
    distancias.sort()
    return [head for dist, head in distancias[:k]]

def evaluate(state):
    """Nota do estado do ponto de vista do meu jogador (maior = melhor)."""
    resultado = voronoi_rapido(state.board, state.me, state.opponents, max_steps=state.max_steps)
    return resultado["territory_difference"]


from tron.geometry import MOVES
MORTE = -1000000

def alpha_beta(state, depth, alpha, beta, who, deadline):
    """Valor do estado, com 'who' a jogar a seguir (0 = eu, 1..k = adversários)."""
    if time.perf_counter() > deadline: raise TimeUp
    if depth == 0: return evaluate(state)

    # (who + 1) -> cabeça seguinte
    # resto com o total de jogadores (dá a volta)
    proximo = (who + 1) % (1 + len(state.opponents))

    if who == 0:
        melhor = -float("inf")
        for move in MOVES:
            vivo = state.apply(who, move)
            if not vivo: valor = MORTE - depth
            else: valor = alpha_beta(state, depth-1, alpha, beta, proximo, deadline)
            state.undo()

            melhor = max(melhor, valor)
            alpha = max(melhor, alpha)
            if alpha >= beta: break
        return melhor
    else:
        pior = float("inf")
        for move in MOVES:
            vivo = state.apply(who, move)
            if not vivo:
                if state.opponents[who - 1][:2] == state.me[:2]: # Morremos os 2
                    valor = MORTE - depth
                else: valor = -MORTE + depth
            else: valor = alpha_beta(state, depth-1, alpha, beta, proximo, deadline)
            state.undo()

            pior = min(pior, valor)
            beta = min(pior, beta)
            if beta <= alpha: break
        return pior

def best_move(state, depth, deadline):
    """Devolve a melhor jogada para mim, olhando 'depth' camadas à frente."""
    melhor_jogada = "forward"
    melhor_valor = -float("inf")
    proximo = (0 + 1) % (1 + len(state.opponents))

    for move in MOVES:
        vivo = state.apply(0, move)
        if not vivo: valor = MORTE - depth
        else: valor = alpha_beta(state, depth - 1, -float("inf"), float("inf"), proximo, deadline)
        state.undo()

        if valor > melhor_valor:
            melhor_valor = valor
            melhor_jogada = move
    return melhor_jogada

def iterative_deepening(state, deadline, max_depth=20):
    """Devolve a melhor jogada da última profundidade completa."""
    melhor_jogada = "forward"
    n0 = len(state.historico) # quantos apply havia antes de começar
    for depth in range(1, max_depth + 1):
        try: melhor_jogada = best_move(state, depth, deadline)# best_move com esta profundidade e o prazo
        except TimeUp:
            while len(state.historico) > n0: state.undo()# repor o estado
            break
    return melhor_jogada