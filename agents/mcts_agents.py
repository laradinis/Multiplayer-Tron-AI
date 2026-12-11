import time
from tron.opponents import floodfill_move, select_relevant
from tron.analysis.floodfill import danger_cells
import numpy as np
from tron.search import State
from tron.mcts import mcts_search
from tron.geometry import legal_moves
from tron.fim_de_jogo import regiao_isolada
from tron.endgame import encher


def mcts_agent(board, position, opponent_heads, tempo=0.75, k=2, radius=30, c=1.4, rollout_depth=30, policy="floodfill", limit=60, seed=None,
               encurralado=False, ordenar=False, evitar_frente=False, avaliacao_isolada=False,
               prior_rede=None, peso_prior=1.0,
               selecao="uct", corte_rollout=0, expansao_preditiva=False):
    """Heurísticas opcionais (todas desligadas por defeito = MCTS original):
      encurralado  -> se nenhum adversário consegue chegar à minha região, não corre o MCTS e enche a região com o encher() do endgame (como o Super)
      ordenar  -> expande primeiro as jogadas com mais espaço à frente
      evitar_frente  -> nos rollouts, evita células onde um adversário pode entrar já a seguir
      avaliacao_isolada -> no fim do rollout, se estiver isolada, conta só o espaço que consigo mesmo percorrer (espaco_util) em vez de todas as células
      prior_rede -> usa a rede neuronal para explorar primeiro as jogadas que ela prefere: "v3_raiz" = rede v3 só na raiz; "v1" = rede v1 em todos os nós
      peso_prior -> quanto pesa a opinião da rede na seleção (1.0 = tanto como o UCT)
      selecao -> "uct" (original) ou "ucb1_tuned" (Lanctot et al.: exploração pela variância dos resultados; ignora o c)
      corte_rollout -> 0 = desligado; N = de N em N turnos, se o rollout chegar a uma posição isolada, pára e avalia pelo espaço (Den Teuling & Winands)
      expansao_preditiva-> nó novo já isolado é avaliado logo e fica terminal (Den Teuling & Winands)
      policy também aceita "misto", "preenchimento", "defensivo" e "egreedy" (ver tron/opponents.py)"""
    deadline = time.perf_counter() + tempo
    safe = floodfill_move(board, position, limit) or "forward"
    try:
        if encurralado and regiao_isolada(board, position, opponent_heads) is not None:
            # sozinha numa região: o que conta é aproveitar o máximo de espaço
            return encher(board, position, deadline) or safe
        board = board.copy() #porque vamos marcar as células de erigo
        rng = np.random.default_rng(seed)
        relevant, rest = select_relevant(position, opponent_heads, board, k, radius)
        cells = danger_cells(board, rest)
        if cells:
            rows, cols = zip(*cells) # [(1, 2), (3, 4)] -> (1, 3) e (2, 4)
            board[rows, cols] = 1
        if not legal_moves(board, position):
            return safe
        state = State(board, position, relevant)
        state.perigo_fixo = set(cells) #para o teste de isolamento saber dos adversários distantes
        move, n_sims = mcts_search(state, deadline, c, rollout_depth, policy, rng, limit,
                                   ordenar, evitar_frente, avaliacao_isolada,
                                   prior_rede, peso_prior,
                                   selecao, corte_rollout, expansao_preditiva)
        return move
    except Exception:
        return safe