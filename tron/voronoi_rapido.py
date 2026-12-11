import numpy as np

SEM_CAMINHO = 9999 # distância das células que o rider não consegue alcançar
VARIOS = -1 # em `quem`: mais do que um adversário chega primeiro (empate)


def vizinhos_de(onda):
    """Marca as células que têm pelo menos um vizinho na 'onda'.
    np.roll desloca a matriz uma casa (cima, baixo, esquerda, direita)."""
    cima = np.roll(onda, 1, axis=0)
    baixo = np.roll(onda, -1, axis=0)
    esquerda = np.roll(onda, 1, axis=1)
    direita  = np.roll(onda, -1, axis=1)
    return cima | baixo | esquerda | direita


def distancias(livre, cabeca, max_steps):
    """Distância (em passos) da cabeça a cada célula livre, por BFS.
    A 'onda' são as células atingidas no último passo."""
    dist = np.full(livre.shape, SEM_CAMINHO, dtype=np.int16)
    onda = np.zeros(livre.shape, dtype=bool)
    onda[cabeca[0], cabeca[1]] = True

    passo = 0
    while onda.any() and (max_steps is None or passo < max_steps):
        passo += 1
        ainda_nao_visitada = (dist == SEM_CAMINHO)
        onda = vizinhos_de(onda) & livre & ainda_nao_visitada # a onda avança uma casa
        dist[onda] = passo
    return dist


def distancias_adversarios(livre, cabecas, max_steps):
    """UM só BFS para TODOS os adversários ao mesmo tempo (em vez de um BFS por adversário).

    dist[r, c] -> a menor distância de algum adversário a (r, c)
    quem[r, c] -> o número (1, 2, ...) do ÚNICO adversário que lá chega primeiro, ou VARIOS se chegarem dois ou mais ao mesmo tempo.

    Dá exatamente o mesmo que fazer um BFS por adversário e ficar com o mínimo:
    uma célula herda os adversários das vizinhas por onde a onda chegou;
    se vierem de adversários diferentes, é um empate.
    """
    dist = np.full(livre.shape, SEM_CAMINHO, dtype=np.int16)
    quem = np.zeros(livre.shape, dtype=np.int32)
    onda = np.zeros(livre.shape, dtype=bool)
    for k, (linha, coluna, _) in enumerate(cabecas, start=1):
        dist[linha, coluna] = 0
        if onda[linha, coluna]:
            quem[linha, coluna] = VARIOS
        else:
            quem[linha, coluna] = k
        onda[linha, coluna] = True

    passo = 0
    while onda.any() and (max_steps is None or passo < max_steps):
        passo += 1
        rotulo = np.where(onda, quem, 0) # quem está em cada célula da onda
        menor = np.full(livre.shape, np.iinfo(np.int32).max, dtype=np.int32)
        maior = np.zeros(livre.shape, dtype=np.int32)
        varios = np.zeros(livre.shape, dtype=bool)
        chega = np.zeros(livre.shape, dtype=bool)

        # olhar para os 4 vizinhos: de que adversários vem a onda?
        for deslocamento, eixo in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            vem_de = np.roll(rotulo, deslocamento, axis=eixo)
            tem_onda = np.roll(onda, deslocamento, axis=eixo)
            chega |= tem_onda
            varios |= tem_onda & (vem_de == VARIOS)
            um_so = tem_onda & (vem_de > 0)
            menor = np.where(um_so, np.minimum(menor, vem_de), menor)
            maior = np.where(um_so, np.maximum(maior, vem_de), maior)

        nova = chega & livre & (dist == SEM_CAMINHO) # a onda avança uma casa
        dist[nova] = passo
        empate = varios | ((maior > 0) & (menor != maior))
        quem[nova] = np.where(empate[nova], VARIOS, maior[nova])
        onda = nova
    return dist, quem


def voronoi_rapido(board, player_position, opponent_positions, max_steps=None):
    """Divide as células livres: cada uma fica com o rider que lá chega primeiro.
    Se dois ou mais chegarem ao mesmo tempo, a célula é disputada.
    Devolve o mesmo dicionário que voronoi_evaluation."""
    cabecas = [player_position] + list(opponent_positions)

    # as cabeças contam como ocupadas (a nossa nova cabeça ainda não está no board)
    livre = (board == 0)
    for linha, coluna, _ in cabecas:
        livre[linha, coluna] = False

    # 1) a minha distância a cada célula, e a do adversário mais rápido (um só BFS para todos)
    minha = distancias(livre, player_position, max_steps)
    deles, quem = distancias_adversarios(livre, list(opponent_positions), max_steps)

    # 2) quem chega primeiro a cada célula
    melhor = np.minimum(minha, deles)
    alguem_chega = (melhor < SEM_CAMINHO) & livre
    eu_primeiro = alguem_chega & (minha == melhor)
    eles_primeiro = alguem_chega & (deles == melhor)

    # 3) disputada = eu empatado com eles, ou vários adversários empatados entre si
    disputada = (eu_primeiro & eles_primeiro) | (eles_primeiro & ~eu_primeiro & (quem == VARIOS))

    # 4) territórios: só eu primeiro / só um adversário primeiro
    nossa = int((eu_primeiro & ~eles_primeiro).sum())
    so_um_deles = eles_primeiro & ~eu_primeiro & (quem > 0)
    adversarios = [int((so_um_deles & (quem == k)).sum()) for k in range(1, len(opponent_positions) + 1)]
    total_adv = sum(adversarios)
    # 5) arestas do meu território: cada célula minha conta quantas vizinhas livres tem
    minhas = eu_primeiro & ~eles_primeiro
    vizinhas_livres = (np.roll(livre, 1, axis=0).astype(np.int32) + np.roll(livre, -1, axis=0)
                       + np.roll(livre, 1, axis=1) + np.roll(livre, -1, axis=1))
    arestas = int(vizinhas_livres[minhas].sum())

    return {
        "our_territory": nossa,
        "opponent_territories": adversarios,
        "total_opponent_territory": total_adv,
        "contested_cells": int(disputada.sum()),
        "unclaimed_cells": int((livre & ~alguem_chega).sum()),
        "territory_difference": nossa - total_adv,
        "our_edges": arestas,
    }