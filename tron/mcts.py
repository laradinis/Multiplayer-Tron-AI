import math
from tron.opponents import predict_move      # absoluta, como no resto do projeto
from tron.geometry import legal_moves
from tron.voronoi_rapido import voronoi_rapido
from tron.analysis.floodfill import flood_fill_limited
from tron.fim_de_jogo import celulas_dos_adversarios, celulas_isoladas
from tron.geometry import neighbors, is_free
from tron.space import espaco_util, espaco_xadrez
from tron.geometry import step
import time

# avaliacao_isolada: só se usa em regiões até este nº de células. Acima disso, o teste e o
# espaco_util ficam caros e a região é grande o suficiente para não haver aperto.
MAX_CELULAS_UTIL = 1500
# corte do rollout e expansão preditiva: o teste de isolamento corre muitas vezes, por isso
# só se procuram regiões pequenas (o artigo usa tabuleiros 13x13 = 169 células).
MAX_CELULAS_PREVISAO = 500



def ordenar_jogadas(board, position, legal, limit):
    """Heurística 'ordenar': ordena as jogadas pelo espaço à frente (flood fill), da pior
    para a melhor. Como a expansão faz untried.pop() (tira do fim), a melhor é expandida
    primeiro. Com poucas simulações por jogada, isto faz diferença."""
    row, col, d = position
    def espaco(m):
        r, c, _ = step(row, col, d, m, board.shape)
        return flood_fill_limited(board, (r, c), limit)
    return sorted(legal, key=espaco)


def jogadas_iniciais(state, ordenar, limit):
    """Jogadas legais a partir do estado atual, ordenadas se a heurística estiver ligada."""
    legal = legal_moves(state.board, state.me)
    return ordenar_jogadas(state.board, state.me, legal, limit) if ordenar else legal


class Node:
    def __init__(self, parent, move, legal):
        self.parent = parent #nó pai
        self.move = move #jogada que levou do nó pai a este nó
        self.children = {} #dicionário com as moves como chaves e valores como os nós filhos se aplicada a correspondente jogada
        self.untried = list(legal) #jogadas legais ainda por expandir
        self.visits = 0 #quantas visitas passaram por este nó
        self.total_value = 0.0 #a soma dos resultados (valores entre 0 e 1) de todas essas simulações
        self.prior = {} #probabilidade que a rede dá a cada jogada a partir deste nó (vazio = sem rede)
        self.total_sq = 0.0 #soma dos quadrados dos resultados (para a variância do UCB1-Tuned)
        self.valor_fixo = None #expansão preditiva: valor já conhecido (nó terminal, sem rollouts)

    def uct_score(self, c):
        return (self.total_value/self.visits) + c*math.sqrt(math.log(self.parent.visits)/self.visits)

    def ucb1_tuned_score(self):
        """UCB1-Tuned (Lanctot et al., a melhor seleção no artigo): em vez da constante c,
        usa a variância observada dos resultados deste filho (com teto de 1/4, a variância
        máxima de valores em [0, 1]). Filhos com resultados estáveis são menos explorados."""
        media = self.total_value / self.visits
        log_pai = math.log(self.parent.visits)
        variancia = max(0.0, self.total_sq / self.visits - media * media)
        var_ucb = variancia + math.sqrt(2 * log_pai / self.visits)
        return media + math.sqrt(log_pai / self.visits * min(0.25, var_ucb))

    def uct_child(self, c, peso_prior=0.0, selecao="uct"): #c é a constante de exploração
        if not self.children: return None
        max_uct = -float("inf")
        winner = None
        for child in self.children.values():
            uct = child.ucb1_tuned_score() if selecao == "ucb1_tuned" else child.uct_score(c)
            if self.prior: #progressive bias: soma o que a rede acha da jogada, e o efeito desaparece com as visitas
                uct += peso_prior * self.prior.get(child.move, 0.0) / (1 + child.visits)
            if uct > max_uct:
                max_uct = uct
                winner = child

        return winner

    def is_fully_expanded(self):
        return len(self.untried) == 0



def adversarios_vivos(state, dead):
    """Cabeças dos adversários que ainda estão vivos na simulação."""
    return [state.opponents[i - 1] for i in range(1, len(state.opponents) + 1) if i not in dead]


def valor_se_isolada(state, dead):
    """Se a minha região estiver isolada (e tiver no máximo MAX_CELULAS_PREVISAO células),
    devolve o valor da posição; senão, None. Usado pelo corte do rollout e pela expansão
    preditiva (Den Teuling & Winands).
    Como no artigo, o meu espaço é estimado pelo xadrez: M = Z - |pretas - brancas|
    (barato, ao contrário do espaco_util). O dos adversários vem do Voronoi, como sempre."""
    vivos = adversarios_vivos(state, dead)
    celulas = celulas_isoladas(state.board, state.me, vivos, MAX_CELULAS_PREVISAO, getattr(state, "perigo_fixo", ()))
    if celulas is None:
        return None
    nossa = espaco_xadrez(celulas, state.me[:2]) if celulas else 0
    adversarios = voronoi_rapido(state.board, state.me, vivos, max_steps=30)["opponent_territories"]
    return valor_de_territorio(nossa, adversarios)


def aplicar_prior(node, state, dead, versao):
    """Heurística 'prior_rede': pede à rede as probabilidades das jogadas deste nó.
    Guarda-as em node.prior (usadas na seleção) e ordena node.untried para a jogada que a
    rede prefere ser expandida primeiro (a expansão tira do fim da lista)."""
    if len(node.untried) < 2:
        return    # 0 ou 1 jogada: não há nada a escolher, poupa a chamada à rede
    from tron.rede_prior import probabilidades   # só importa (e carrega o torch) se for usada
    vivos = [state.opponents[i - 1] for i in range(1, len(state.opponents) + 1) if i not in dead]
    node.prior = probabilidades(state.board, state.me, vivos, node.untried, versao)
    node.untried.sort(key=lambda m: node.prior[m])


def simulate_turn(state, my_move, dead, policy, rng, limit):
    moves = {} #dicionário em que a chaves são os opponents vivos (índices) e os valores são as suas respetivas próximas jogadas
    for i in range(1, len(state.opponents)+1):
        if i in dead: continue
        outros = None
        if policy == "defensivo": #a política defensiva precisa de saber onde estão os outros
            outros = [state.me] + [o for j, o in enumerate(state.opponents, 1) if j != i and j not in dead]
        m = predict_move(state.board, state.opponents[i-1], policy, rng, limit, outros)
        moves[i] = m if m is not None else "forward" ##encurralado: vai bater

    n_applies = 1
    i_survive = state.apply(0, my_move)
    for i, m in moves.items():
        lives = state.apply(i, m)
        if not lives: dead.add(i)
        n_applies +=1
        if(state.opponents[i-1][:2] == state.me[:2]):
            i_survive = False

    return (i_survive, n_applies)


def evaluate_to_value(state, dead, turns_survived, died, depth, avaliacao_isolada=False):

    """Converte o fim de um rollout num valor entre 0 e 1 para o MCTS.

    Porque é precisa:
    - O rollout pára ao fim de 'depth' turnos, sem fim de jogo, por isso
      a posição é estimada com o Voronoi (mais território, mais sobrevivência).
    - Morte e sobrevivência têm de dar um só número comparável, porque o
      backpropagate soma valores e o UCT usa médias.
    - O UCT (c ~ sqrt(2)) assume valores em [0, 1]; o territory_difference
      em bruto anularia o termo de exploração.

    Escolhas (pontos de partida, a afinar):
    - Morte em [0, 0.3] e sobrevivência em [0.3, 1]: qualquer sobrevivência
      vale mais do que qualquer morte, como no rank do torneio.
      O 0.3 é arbitrário.
    - Morte: 0.3 * turns_survived / depth, para morrer mais tarde valer mais.
    - Sobrevivência: sigmoide do territory_difference (0 dá 0.5), monótona
      e limitada.
    - escala = 200: com max_steps=30, as diferenças relevantes são da ordem
      das centenas de células (+200 dá ~0.73, +600 dá ~0.95).
    - max_steps = 30: mais barato, e o território distante é incerto com
      muitos riders; acompanha a ordem de grandeza do rollout_depth.
    - Só os adversários vivos contam: um morto não reclama território.
    """

    if died: return 0.3 * turns_survived / depth
    vivos = []
    for i in range(1, len(state.opponents) + 1):
        if i not in dead:
            vivos.append(state.opponents[i-1])

    dict_voronoi = voronoi_rapido(state.board, state.me, vivos, max_steps=30)
    nossa = dict_voronoi["our_territory"]
    adversarios = dict_voronoi["opponent_territories"]

    # Heurística 'avaliacao_isolada': se nenhum adversário vivo consegue entrar na minha
    # região, o território dela é todo meu, mas nem todas as células se conseguem percorrer
    # (becos, salas ligadas por portas, cores do xadrez). O espaco_util conta só as que
    # consigo MESMO percorrer, o que distingue uma região boa de uma cheia de becos.
    if avaliacao_isolada:
        celulas = celulas_isoladas(state.board, state.me, vivos, MAX_CELULAS_UTIL, getattr(state, "perigo_fixo", ()))
        if celulas:
            nossa = espaco_util(celulas, state.me[:2], state.board.shape)
    return valor_de_territorio(nossa, adversarios)


def valor_de_territorio(nossa, adversarios):
    """Sobrevivência -> valor em [0.3, 1] (ver evaluate_to_value)."""
    diff = nossa - max(adversarios, default=0)
    escala = 200
    sigmoide = 1 / (1 + math.exp(-diff / escala))
    return 0.3 + 0.7 * sigmoide
    
    

def evitar_cabecas(state, dead, my_move, rng):
    """Heurística 'evitar_frente': se a minha jogada vai para uma célula onde uma cabeça
    adversária viva também pode entrar no próximo turno (choque de frente), troca-a por uma
    jogada legal que não vá para lá, se existir."""
    vivos = [state.opponents[i - 1] for i in range(1, len(state.opponents) + 1) if i not in dead]
    perigo = celulas_dos_adversarios(state.board, vivos)
    row, col, d = state.me
    if step(row, col, d, my_move, state.board.shape)[:2] not in perigo:
        return my_move
    seguras = [m for m in legal_moves(state.board, state.me)
               if step(row, col, d, m, state.board.shape)[:2] not in perigo]
    return seguras[rng.integers(len(seguras))] if seguras else my_move


def rollout(state, dead, depth, policy, rng, limit, evitar_frente=False, avaliacao_isolada=False,
            corte_rollout=0):
    turns_survived = 0
    total_applies = 0
    died = False
    while turns_survived < depth:
        # Heurística 'corte_rollout' (play-out cut-off, Den Teuling & Winands): de N em N
        # turnos, se já estou isolada, o resto do rollout não traz informação nova: pára e
        # avalia pelo espaço que consigo percorrer.
        if corte_rollout and turns_survived and turns_survived % corte_rollout == 0:
            v = valor_se_isolada(state, dead)
            if v is not None:
                return v, total_applies
        outros = adversarios_vivos(state, dead) if policy == "defensivo" else None
        m = predict_move(state.board, state.me, policy, rng, limit, outros)
        my_move = m if m is not None else "forward" 
        if evitar_frente:
            my_move = evitar_cabecas(state, dead, my_move, rng)
        i_survive, n_applies = simulate_turn(state, my_move, dead, policy, rng, limit)
        total_applies += n_applies
        if not i_survive: 
            died = True
            break
        turns_survived +=1

    value = evaluate_to_value(state, dead, turns_survived, died, depth, avaliacao_isolada)

    return value, total_applies


def backpropagate(node, value):
    cur_node = node
    while cur_node is not None:
        cur_node.visits += 1
        cur_node.total_value += value
        cur_node.total_sq += value * value
        cur_node = cur_node.parent


def mcts_search(state, deadline, c, rollout_depth, policy, rng, limit,
                ordenar=False, evitar_frente=False, avaliacao_isolada=False,
                prior_rede=None, peso_prior=1.0,
                selecao="uct", corte_rollout=0, expansao_preditiva=False):
    """prior_rede: None = sem rede; "v3_raiz" = rede v3 só na raiz (1 chamada por jogada);
    "v1" = rede v1 em todos os nós novos da árvore.
    selecao: "uct" (o original) ou "ucb1_tuned".
    corte_rollout: 0 = desligado; N = de N em N turnos, pára o rollout se estiver isolada.
    expansao_preditiva: ao criar um nó, se estiver isolada, avalia-o já e torna-o terminal."""
    if selecao not in ("uct", "ucb1_tuned"): raise ValueError(f"selecao desconhecida: {selecao}")
    n0 = len(state.historico) #para depois sabermos até onde fazer undo
    legal = jogadas_iniciais(state, ordenar, limit)
    raiz = Node(None, None, legal)
    if not legal: return ("forward" ,0)
    so_raiz = prior_rede is not None and prior_rede.endswith("_raiz")   # rede só na raiz?
    rede = prior_rede[:-len("_raiz")] if so_raiz else prior_rede         # qual rede
    if rede is not None:
        from tron.rede_prior import FICHEIROS
        if rede not in FICHEIROS: raise ValueError(f"prior_rede desconhecido: {prior_rede}")
        aplicar_prior(raiz, state, set(), rede)
    n_simulations = 0
    while time.perf_counter() < deadline:
        # expansão preditiva: se todas as jogadas da raiz já têm valor fixo, não há mais nada a aprender
        if expansao_preditiva and not raiz.untried and raiz.children and \
                all(f.valor_fixo is not None for f in raiz.children.values()):
            break
        dead = set()
        node = raiz
        alive = True

        #Seleção: descer pela parte da árvore que já existe
        while not node.untried and node.children:
            node = node.uct_child(c, peso_prior, selecao)
            alive, _ = simulate_turn(state, node.move, dead, policy, rng, limit)
            if not alive: break

        #Expansão: acrescentar um nó novo
        if alive and node.untried:
            move = node.untried.pop()
            alive, _ = simulate_turn(state, move, dead, policy, rng, limit)
            child = Node(node, move, jogadas_iniciais(state, ordenar, limit))
            node.children[move] = child
            node = child
            if rede is not None and not so_raiz and alive: aplicar_prior(node, state, dead, rede)
            # Heurística 'expansao_preditiva' (Predictive Expansion Strategy, Den Teuling &
            # Winands): se neste nó já estou isolada, o valor dele não depende dos adversários.
            # Avalia-se uma vez, o nó fica terminal e nunca mais faz rollouts.
            if expansao_preditiva and alive:
                v = valor_se_isolada(state, dead)
                if v is not None:
                    node.valor_fixo = v
                    node.untried = []

        #Avaliação
        if not alive:
            value = evaluate_to_value(state, dead, 0, True, rollout_depth)

        elif node.valor_fixo is not None: #nó terminal da expansão preditiva
            value = node.valor_fixo

        else:
            value, _ = rollout(state, dead, rollout_depth, policy, rng, limit,
                               evitar_frente, avaliacao_isolada, corte_rollout)

        #retropropagação e limpeza
        backpropagate(node, value)
        while len(state.historico) > n0: state.undo()
        n_simulations +=1

    if raiz.children and all(f.valor_fixo is not None for f in raiz.children.values()):
        melhor = max(raiz.children.values(), key=lambda f: f.valor_fixo) #todos terminais: o de maior valor
        return (melhor.move, n_simulations)

    winner_child = None #O filho escolhido é o que tem mais visitas
    max_visits = 0
    for child in raiz.children.values():
        if child.visits > max_visits:
            max_visits = child.visits
            winner_child = child
    if winner_child:
        return (winner_child.move, n_simulations)
    else: #o prazo acabou antes da primeira simulação
        return (legal[0], n_simulations) #devolve a primeira jogada legal