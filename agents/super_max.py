"""Super Max: o agente final dos Encurralados (e as versões anteriores, para comparação).

Escolhe-se a versão na linha VERSAO, logo abaixo. Todas jogam assim:

  1) Sozinho numa zona  -> ENCHER (tron/endgame.py): percorre a zona colado às
                            paredes, usando salas, portas e o xadrez.
  2) Rival(is) a <= PERTO casas -> PESQUISA (minimax com alpha-beta e aprofundamento
                                   iterativo até acabar o TEMPO). O(s) rival(is) responde(m)
                                   sempre da pior maneira para nós. As posições no fim
                                   de cada linha (as "folhas") recebem uma nota de ESPAÇO
                                   ÚTIL: só conta o espaço que dá mesmo para percorrer.
  3) Ninguém perto -> uma jogada à frente (Super ou Fecho, conforme a versão).

As versões:
  "max": pesquisa contra o rival mais perto; folhas com espaço útil;
           sem rival perto joga como o Super Fecho.  (fez 4.º na corrida de 05/12)
  "max2": igual ao "max", mas sem rival perto joga como o Super.
  "max3": Best-Reply Search contra até 3 rivais próximos; folhas com a árvore de salas
          com zonas de batalha (ideia do vencedor do Google AI Challenge 2010);
          sem rival perto joga como o Super.
"""
import time
import numpy as np

from tron.geometry import legal_moves, step, MOVES, neighbors, torus_distance
from tron.endgame import isolado, encher, regiao
from tron.voronoi_rapido import distancias, distancias_adversarios, SEM_CAMINHO
from tron.space import articulacoes, salas, espaco_util, tamanho_xadrez
import agents.super_agent as super_normal

# ----------------------------------------------------------------------------
VERSAO = "max" # "max", "max2" ou "max3"
# ----------------------------------------------------------------------------

TEMPO = 0.9 # segundos por jogada (limite oficial 1.5 s: deixa folga)
RISCO = 3 # (Fecho) só arrisca uma casa perigosa se der RISCO x mais espaço
MORTE = -100000# eu fico sem saída
CHOQUE = -50000 # eu e um rival vamos para a mesma casa (morremos os dois)

# Configuração interna de cada versão
VERSOES = {
    "max":  dict(rivais=1, perto=12, folhas="util",    sem_rival="fecho", certeza=1.0, rival_morre=50000, prof_max=6),
    "max2": dict(rivais=1, perto=12, folhas="util",    sem_rival="super", certeza=1.0, rival_morre=50000, prof_max=6),
    "max3": dict(rivais=3, perto=14, folhas="batalha", sem_rival="super", certeza=1.1, rival_morre=2000,  prof_max=8),
}


class SemTempo(Exception):
    """Lançada quando o TEMPO acaba a meio da pesquisa."""


# ------------- Território e espaço útil ---------------

def celulas_perigo(board, opponent_heads):
    """Células livres para onde algum adversário pode ir já no próximo turno."""
    return super_normal.celulas_perigo(board, opponent_heads)


def meu_territorio(board, cabeca, adversarios):
    """Voronoi: máscara das células onde chego estritamente antes de todos.
    Devolve também a máscara de livres e as duas matrizes de distâncias."""
    livre = (board == 0)
    for r, c, _ in [cabeca] + list(adversarios):
        livre[r, c] = False
    minha = distancias(livre, cabeca, None)
    deles, _ = distancias_adversarios(livre, list(adversarios), None)
    return livre & (minha < SEM_CAMINHO) & (minha < deles), livre, minha, deles


def para_conjunto(mascara):
    """Máscara NumPy -> conjunto de células (linha, coluna)."""
    return {(int(a), int(b)) for a, b in zip(*np.nonzero(mascara))}


def folha_util(board, eu, adversarios):
    """Nota "util" (versões max e max2): espaço útil da zona fechada, se estou isolado;
    senão, espaço útil do meu território Voronoi."""
    if isolado(board, eu, adversarios):
        zona = regiao(board, eu[0], eu[1])
        return espaco_util(zona, eu[:2], board.shape)
    minhas = meu_territorio(board, eu, adversarios)[0]
    return espaco_util(para_conjunto(minhas), eu[:2], board.shape)


def arvore_salas(celulas, minhas, batalha_cel, cabeca, shape):
    """Árvore de salas (a1k0n): quanto consigo percorrer a partir da cabeça,
    contando só as minhas células (com o limite do xadrez) e sem passar para
    trás de uma zona de batalha. Cada saída da cabeça é avaliada à parte."""
    if not celulas:
        return 0
    portas = articulacoes(celulas, shape)
    lista = salas(celulas, portas, shape)

    no_de, valor, batalha = {}, [], []
    for i, sala in enumerate(lista):
        for c in sala:
            no_de[c] = i
        valor.append(tamanho_xadrez(sala & minhas) if sala & minhas else 0)
        batalha.append(bool(sala & batalha_cel))
    for p in portas:
        no_de[p] = len(valor)
        valor.append(1 if p in minhas else 0)
        batalha.append(p in batalha_cel)

    ligacoes = [set() for _ in valor]
    for c, a in no_de.items():
        for v in neighbors(c[0], c[1], shape):
            b = no_de.get(v)
            if b is not None and b != a:
                ligacoes[a].add(b)

    raizes = {no_de[v] for v in neighbors(cabeca[0], cabeca[1], shape) if v in no_de}
    melhor = 0
    for raiz in raizes: # cada saída da cabeça é uma árvore à parte
        mae = {raiz: None}
        ordem, fila = [], [raiz]
        for no in fila:
            ordem.append(no)
            if batalha[no]: # zona de batalha: não passo para trás dela
                continue
            for outro in ligacoes[no]:
                if outro not in mae and outro not in raizes:
                    mae[outro] = no
                    fila.append(outro)
        filho = {}
        for no in reversed(ordem):
            u = valor[no] + filho.get(no, 0)
            m = mae[no]
            if m is not None:
                filho[m] = max(filho.get(m, 0), u)
            else:
                melhor = max(melhor, u)
    return melhor


def folha_batalha(board, eu, adversarios, certeza):
    """Nota "batalha" (versão max3): zona fechada x certeza, se estou isolado;
    senão, árvore de salas sobre o meu território + células empatadas."""
    livre = (board == 0)
    for r, c, _ in [eu] + list(adversarios):
        livre[r, c] = False
    minha = distancias(livre, eu, None)
    alcanco = minha < SEM_CAMINHO

    # isolado? nenhum adversário consegue entrar no que eu alcanço
    sozinho = True
    for r, c, d in adversarios:
        for m in MOVES:
            nr, nc, _ = step(r, c, d, m, board.shape)
            if alcanco[nr, nc]:
                sozinho = False
                break
        if not sozinho:
            break
    if sozinho:
        return certeza * espaco_util(para_conjunto(alcanco), eu[:2], board.shape)

    deles, _ = distancias_adversarios(livre, list(adversarios), None)
    minhas_m = alcanco & (minha < deles)
    empate_m = alcanco & (minha == deles)
    # zona de batalha: empates + as minhas células encostadas a território inimigo
    inimigo = alcanco & (deles < minha)
    encosta = (np.roll(inimigo, 1, 0) | np.roll(inimigo, -1, 0) |
               np.roll(inimigo, 1, 1) | np.roll(inimigo, -1, 1))
    batalha_m = empate_m | (minhas_m & encosta)

    minhas = para_conjunto(minhas_m)
    return arvore_salas(minhas | para_conjunto(empate_m), minhas,
                        para_conjunto(batalha_m), eu[:2], board.shape)


def nota_folha(board, eu, adversarios, cfg):
    """Nota de uma posição no fim de uma linha da pesquisa."""
    if cfg["folhas"] == "util":
        return folha_util(board, eu, adversarios)
    return folha_batalha(board, eu, adversarios, cfg["certeza"])


# ---------------  Pesquisa: eu escolho o máximo, os rivais o mínimo ----------------
# (com 1 rival é minimax normal; com vários é Best-Reply Search)

def jogadas(board, pos):
    """Movimentos legais a partir de `pos` e a posição a que levam."""
    r, c, d = pos
    res = []
    for m in MOVES:
        nova = step(r, c, d, m, board.shape)
        if board[nova[0], nova[1]] == 0:
            res.append((m, nova))
    return res


def vez_minha(board, eu, advs, rivais, prof, alpha, beta, limite, cfg):
    """A minha vez: escolho a jogada com a nota mais alta."""
    if time.perf_counter() > limite:
        raise SemTempo
    minhas = jogadas(board, eu)
    if not minhas:
        return MORTE
    melhor = MORTE
    for _, minha in minhas:
        v = vez_deles(board, minha, advs, rivais, prof, alpha, beta, limite, cfg)
        melhor = max(melhor, v)
        alpha = max(alpha, v)
        if alpha >= beta:
            break
    return melhor


def vez_deles(board, minha, advs, rivais, prof, alpha, beta, limite, cfg):
    """Eu já escolhi `minha`. UM dos rivais responde, com a jogada pior para mim."""
    # respostas calculadas ANTES de marcar a minha casa: assim o choque de frente aparece
    respostas = [(i, nova) for i in rivais for _, nova in jogadas(board, advs[i])]
    board[minha[0], minha[1]] = 1
    try:
        if not respostas: # nenhum rival tem saída: morrem
            if cfg["rivais"] == 1:
                vivos = [a for k, a in enumerate(advs) if k not in rivais]
            else:
                vivos = advs
            return cfg["rival_morre"] + nota_folha(board, minha, vivos, cfg)
        pior = None
        for i, nova in respostas:
            if time.perf_counter() > limite:
                raise SemTempo
            if nova[:2] == minha[:2]: # choque de frente
                v = CHOQUE
            else:
                board[nova[0], nova[1]] = 1
                novos = list(advs)
                novos[i] = nova
                try:
                    if prof <= 1:
                        v = nota_folha(board, minha, novos, cfg)
                    else:
                        v = vez_minha(board, minha, novos, rivais, prof - 1, alpha, beta, limite, cfg)
                finally:
                    board[nova[0], nova[1]] = 0
            if pior is None or v < pior:
                pior = v
            beta = min(beta, v)
            if alpha >= beta:
                break
        return pior
    finally:
        board[minha[0], minha[1]] = 0


def pesquisa(board, eu, advs, rivais, legal, limite, cfg):
    """Aprofundamento iterativo: profundidade 1, 2, 3, ... até acabar o tempo.
    Devolve a melhor jogada da maior profundidade acabada (None se nem a 1 acabou)."""
    ordem = list(legal)
    escolha = None
    prof = 1
    while True:
        try:
            notas = {}
            alpha = MORTE - 1
            for m in ordem:
                minha = step(eu[0], eu[1], eu[2], m, board.shape)
                notas[m] = vez_deles(board, minha, advs, rivais, prof, alpha, -MORTE + 1, limite, cfg)
                alpha = max(alpha, notas[m])
        except SemTempo:
            break
        ordem = sorted(ordem, key=lambda m: -notas[m]) # a melhor primeiro na próxima volta
        escolha = ordem[0]
        pesquisa.prof = prof
        if prof >= cfg["prof_max"] or notas[escolha] <= MORTE:
            break
        prof += 1
    return escolha


#  ------------- Sem rival perto, versão "max": Super Fecho (uma jogada à frente com espaço útil) -----------------

def fecho_avaliar(board, position, move, opponent_heads):
    """Nota de uma jogada no Fecho: (útil, território, diferença)."""
    nova = step(position[0], position[1], position[2], move, board.shape)
    novo_board = board.copy()
    novo_board[nova[0], nova[1]] = 1
    if isolado(novo_board, nova, opponent_heads):
        zona = regiao(novo_board, nova[0], nova[1])
        return (espaco_util(zona, nova[:2], board.shape), len(zona), len(zona))
    minhas, livre, minha, deles = meu_territorio(board, nova, opponent_heads)
    territorio = int(minhas.sum())
    util = espaco_util(para_conjunto(minhas), nova[:2], board.shape)
    return (util, territorio, territorio - int((livre & (deles < minha)).sum()))


def fecho_melhor(board, position, moves, opponent_heads, limite):
    escolha, nota_escolha = None, None
    for move in moves:
        nota = fecho_avaliar(board, position, move, opponent_heads)
        if nota_escolha is None or nota > nota_escolha:
            escolha, nota_escolha = move, nota
        if time.perf_counter() > limite:
            break
    return escolha, nota_escolha[0]


def jogar_fecho(board, position, opponent_heads):
    """Super Fecho: como o Super, mas com a nota de espaço útil."""
    limite = time.perf_counter() + 1.0
    legal = legal_moves(board, position)
    if not legal:
        return "forward"
    if len(legal) == 1:
        return legal[0]
    board = board.copy()
    if isolado(board, position, opponent_heads):
        move = encher(board, position)
        if move is not None:
            return move
    perigo = celulas_perigo(board, opponent_heads)
    r, c, d = position
    seguros, perigosos = [], []
    for move in legal:
        nr, nc, _ = step(r, c, d, move, board.shape)
        (perigosos if (nr, nc) in perigo else seguros).append(move)
    if not seguros:
        return fecho_melhor(board, position, perigosos, opponent_heads, limite)[0]
    move_seguro, util_seguro = fecho_melhor(board, position, seguros, opponent_heads, limite)
    if not perigosos:
        return move_seguro
    move_perigoso, util_perigoso = fecho_melhor(board, position, perigosos, opponent_heads, limite)
    return move_perigoso if util_perigoso > RISCO * util_seguro else move_seguro


# ------------------ Jogada -------------------------

def play(board, position, opponent_heads, versao=None):
    cfg = VERSOES[versao or VERSAO]
    limite = time.perf_counter() + TEMPO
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

    # 2) rivais perto -> pesquisa
    advs = list(opponent_heads)
    dist = lambda i: torus_distance(position[:2], advs[i][:2], board.shape)
    rivais = [i for i in sorted(range(len(advs)), key=dist) if dist(i) <= cfg["perto"]][:cfg["rivais"]]
    if rivais:
        # casas onde os OUTROS (fora da pesquisa) podem ir: evitar se houver alternativa
        outros = [advs[i] for i in range(len(advs)) if i not in rivais]
        perigo = celulas_perigo(board, outros)
        r, c, d = position
        seguras = [m for m in legal if step(r, c, d, m, board.shape)[:2] not in perigo]
        try:
            move = pesquisa(board, position, advs, rivais, seguras or legal, limite, cfg)
            if move is not None:
                return move
        except Exception:
            pass

    # 3) ninguém perto (ou a pesquisa não acabou a tempo)
    if cfg["sem_rival"] == "fecho":
        return jogar_fecho(board, position, opponent_heads)
    return super_normal.play(board, position, opponent_heads)


# Atalhos para o torneio comparar as versões lado a lado
def play_max(board, position, opponent_heads):
    return play(board, position, opponent_heads, "max")


def play_max2(board, position, opponent_heads):
    return play(board, position, opponent_heads, "max2")


def play_max3(board, position, opponent_heads):
    return play(board, position, opponent_heads, "max3")
