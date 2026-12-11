"""Medidas de espaço para o super agente.

espaco_xadrez -> limite pelo xadrez, a partir da cabeça
tamanho_xadrez -> limite pelo xadrez de uma sala (sem cabeça)
articulacoes -> células-porta (Tarjan)
salas -> bocados da região entre portas
espaco_util -> quantas células consigo MESMO percorrer

"""
from tron.geometry import neighbors

def cor(r, c):
    """0 = preta, 1 = branca (como num tabuleiro de xadrez)."""
    return (r + c) % 2                       


def espaco_xadrez(celulas, cabeca):
    """Limite de quantas células de `celulas` consigo percorrer a partir da cabeça.

    celulas -> conjunto de (r, c) livres (por exemplo o resultado de regiao)
    cabeca -> (r, c) onde estou agora (não está em celulas)
    """
    # 1) contar as pretas e as brancas da região
    pretas = 0
    brancas = 0
    for r, c in celulas:
        if cor(r, c) == 0:
            pretas += 1
        else:
            brancas += 1

    # 2) o primeiro passo é SEMPRE para a cor oposta à da cabeça
    if cor(cabeca[0], cabeca[1]) == 0:
        primeira = brancas # células da cor do 1.º passo
        segunda = pretas # células da outra cor
    else:
        primeira = pretas
        segunda = brancas

    # 3) o caminho alterna: primeira, segunda, primeira, segunda, ...
    # se houver primeiras a mais: no máximo 2*segunda + 1
    # se houver segundas a mais (ou iguais): no máximo 2*primeira
    if primeira > segunda:
        return 2 * segunda + 1
    return 2 * primeira


def tamanho_xadrez(celulas):
    """Quantas células de uma sala dá para percorrer (pelo xadrez).
    Igual ao espaco_xadrez, mas sem saber por que cor se entra."""
    pretas = 0
    brancas = 0
    for r, c in celulas:
        if cor(r, c) == 0:
            pretas += 1
        else:
            brancas += 1
    if pretas == brancas:
        return 2 * pretas # pista: alternar tudo
    return 2 * min(pretas, brancas) + 1

def articulacoes(celulas, shape):
    """Conjunto das células-porta: se ocupadas, partem a região."""
    disc = {} # ordem de chegada de cada célula
    low = {} # até onde ela (ou os de baixo) consegue fugir para trás
    portas = set()
    contador = 0

    for raiz in celulas:
        if raiz in disc: # já visitada noutra DFS
            continue
        disc[raiz] = contador
        low[raiz] = contador
        contador += 1
        filhos_raiz = 0
        pilha = [(raiz, None, iter(neighbors(raiz[0], raiz[1], shape)))]

        while pilha:
            u, mae, vizinhos = pilha[-1]

            # tentar AVANÇAR para um vizinho ainda não visitado
            avancou = False
            for v in vizinhos:
                if v not in celulas or v == mae:
                    continue
                if v in disc:
                    # já visitado e não é a mãe -> ATALHO para trás
                    low[u] = min(low[u], disc[v]) # pista: min entre low[u] e disc[v]
                else:
                    disc[v] = contador
                    low[v] = contador
                    contador += 1
                    if u == raiz:
                        filhos_raiz += 1
                    pilha.append((v, u, iter(neighbors(v[0], v[1], shape))))
                    avancou = True
                    break
            if avancou:
                continue

            # sem mais vizinhos: VOLTAR para trás (para a mãe)
            pilha.pop()
            if mae is not None:
                low[mae] = min(low[mae], low[u]) # a mãe herda o low do filho (min)
                if mae != raiz and low[u] >= disc[mae]:# a regra da porta, com u = filho
                    portas.add(mae)

        if filhos_raiz >= 2: # pista: a exceção da raiz
            portas.add(raiz)
    return portas

def salas(celulas, portas, shape):
    """Lista de salas (conjuntos de células), separadas pelas portas."""
    resto = celulas - portas
    lista = []
    vistas = set()
    for inicio in resto:
        if inicio in vistas:
            continue
        sala = {inicio}
        vistas.add(inicio)
        pilha = [inicio]
        while pilha:
            u = pilha.pop()
            for v in neighbors(u[0], u[1], shape):
                if v in resto and v not in vistas:
                    vistas.add(v)
                    sala.add(v)
                    pilha.append(v)
        lista.append(sala)
    return lista

def espaco_util(celulas, cabeca, shape):
    """Quantas células consigo MESMO percorrer a partir da cabeça."""
    if not celulas:
        return 0
    portas = articulacoes(celulas, shape)
    lista = salas(celulas, portas, shape)

    # 1) cada sala e cada porta vira um nó, com um tamanho
    no_de = {} # célula -> número do nó
    tamanho = [] # tamanho de cada nó
    for i, sala in enumerate(lista):
        for celula in sala:
            no_de[celula] = i
        tamanho.append(tamanho_xadrez(sala))
    for p in portas:
        no_de[p] = len(tamanho)
        tamanho.append(1)

    # 2) ligações entre nós (células vizinhas de nós diferentes)
    ligacoes = [set() for _ in tamanho]
    for celula, a in no_de.items():
        for v in neighbors(celula[0], celula[1], shape):
            if v in no_de and no_de[v] != a:
                ligacoes[a].add(no_de[v])

    # 3) os nós encostados à cabeça são o ponto de partida
    inicio = set()
    for v in neighbors(cabeca[0], cabeca[1], shape):
        if v in no_de:
            inicio.add(no_de[v])

    # 4) BFS na árvore de nós: guardar a mãe de cada nó e a ordem
    mae = {}
    for no in inicio:
        mae[no] = None
    ordem = []
    fila = list(inicio)
    i = 0
    while i < len(fila):
        no = fila[i]
        i += 1
        ordem.append(no)
        for outro in ligacoes[no]:
            if outro not in mae:
                mae[outro] = no
                fila.append(outro)

    # 5) de baixo para cima: útil = o meu tamanho + o MELHOR filho
    melhor_filho = [0] * len(tamanho)
    util = [0] * len(tamanho)
    for no in reversed(ordem):
        util[no] = tamanho[no] + melhor_filho[no]
        m = mae[no]
        if m is not None:
            melhor_filho[m] = max(melhor_filho[m], util[no])
    return max(util[no] for no in inicio)