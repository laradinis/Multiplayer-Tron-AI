"""Torneio de eliminação entre variantes do minimax.

IDEIA GERAL
    Há muitas combinações possíveis de parâmetros do minimax (profundidade, k, ...).
    Testar todas ao mesmo tempo é demasiado lento, por isso fazemos um torneio por rondas:
      1. Sorteamos N_VARIANTES combinações da grelha.
      2. Em cada ronda jogam GRUPO minimaxs (os que passaram da ronda anterior + novos),
         todos contra os outros agentes do projeto, durante JOGOS_RONDA jogos.
         As rondas usam o tempo curto TEMPO_RONDAS.
      3. Ordenamos pelo rank médio (1 = melhor). Os PASSAM melhores passam à ronda seguinte,
         os outros são eliminados.
      4. Quando já não há minimaxs novos para testar, ficam os FINALISTAS melhores, que
         jogam JOGOS_FINAL jogos novos com o tempo real TEMPO_FINAL, para confirmar a ordem
         (com intervalo de confiança).

Correr a partir da raiz do projeto:
   python -m experiencias.minimax_testes --teste     # teste rápido (alguns minutos)
    python -m experiencias.minimax_testes             # torneio a sério (horas/dias)
    python -m experiencias.minimax_testes --reiniciar # apaga o estado guardado e começa do zero

Os resultados ficam em results/minimax_afinacao/: estado.json (o estado do torneio, guardado depois de
cada ronda), rondas.csv (o rank médio de cada variante em cada ronda) e finalistas.csv
(a final, com as mesmas colunas das outras experiências; ver engine/resultados.py).
Se pararmos (Ctrl+C) e voltarmos a correr, continua da última ronda terminada.
"""
import argparse
import csv                            # para exportar as tabelas # para ler as opções --teste e --reiniciar
import itertools # para gerar todas as combinações da grelha
import json # para guardar/ler o estado do torneio
import os # para trabalhar com ficheiros e pastas
import random # sorteios (ordem das variantes, posição dos riders)
import time # para medir tempos
from functools import partial # para criar um minimax com parâmetros já fixados
from multiprocessing import Pool, cpu_count # para jogar vários jogos ao mesmo tempo

import numpy as np  # para calcular os ranks e o bootstrap
import contextlib
import io

# Para correr de qualquer pasta: põe a raiz do projeto no caminho do
# Python e trabalha a partir dela, para os caminhos "results/..." apontarem sempre para o mesmo sítio.
import os as _os
import sys as _sys
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _RAIZ)
_os.chdir(_RAIZ)

from agents.minimax_agent import minimax_agent # o nosso minimax, com parâmetros
from engine.tron_engine import play_game
from engine.resultados import resumo, gravar_csv  # o motor do jogo


# --------------- CONFIGURAÇÃO -------------------
TAMANHO = 128 # lado do tabuleiro (valor real do jogo)
JOGOS_RONDA = 10 # jogos por ronda (correm todos ao mesmo tempo)
N_VARIANTES = 80 # nº de combinações sorteadas da grelha (se for maior que o nº de # combinações da grelha, testa todas)
GRUPO = 10 # minimaxs por ronda (elite + novos)
PASSAM = 3 # quantos passam à ronda seguinte
FINALISTAS = 5 # fica-se com os 5 melhores
JOGOS_FINAL = 30 # jogos de confirmação dos finalistas
MAX_TURNOS = 3000 # corta jogos eternos (quem sobrevive ganha o mesmo nº de turnos)
SEMENTE_GRELHA = 123 # para a ordem aleatória dos minimaxs ser reprodutível
# O tempo por jogada é medido em tempo real: demasiados processos a competir por CPU
# dão menos tempo útil a cada agente. Não passar dos núcleos físicos.
PROCESSOS = max(1, min(10, cpu_count() - 1))     # nº de jogos em paralelo
FICHEIRO_ESTADO = "results/minimax_afinacao/estado.json"

# ----------------------------------------------------------------------
# TEMPO POR JOGADA (fora da grelha)
# ----------------------------------------------------------------------
# O limite real do jogo é 1.5 s por jogada. O tempo NÃO está na grelha: mais tempo é quase
# sempre melhor, por isso se estivesse lá o torneio só escolheria "o mais lento" e não
# diria nada sobre profundidade, k, radius ou max_steps.
# O tempo decide até que profundidade a pesquisa chega: o iterative deepening pára no prazo
# e joga a melhor jogada da última profundidade completa. Medido num estado a meio do jogo
# (128x128, 15 riders), a pesquisa completa só 2 a 3 plies com 0.4 s e 3 a 5 plies com 1.1 s.
# Por isso as rondas usam 0.8 s: perto do tempo da final, para as variantes serem
# comparadas em condições parecidas, mas com metade do custo de usar o tempo todo.
# O motor chama os agentes um a um, por isso o tempo de um turno é a soma dos tempos de
# todos os riders: com 10 minimaxs a 0.8 s, um turno pode demorar até cerca de 8 s só com
# eles (menos quando a pesquisa acaba antes do prazo, por chegar ao teto de profundidade).
TEMPO_RONDAS = 0.8
# Na final usamos 1.1 s e não 1.5 s: deixa cerca de 25% de folga para os picos do Python e
# para a avaliação Voronoi com max_steps=None (que pode demorar dezenas de ms numa chamada).
# Confirmar o p99 do tempo por jogada do agente final num tabuleiro 128x128.
TEMPO_FINAL = 1.1

GRELHA = {
    # profundidade máxima, em plies (a jogada de um rider = 1 ply). É só um teto: o iterative
    # deepening pára pelo tempo se não chegar lá. Com os tempos que usamos, a pesquisa só chega
    # a cerca de 3 a 5 plies, por isso tetos como 5 ou 7 quase nunca cortam nada e davam
    # variantes iguais. Só os valores abaixo fazem diferença:
    #   3 = teto baixo (o MM1, que foi dos melhores, usava 3), termina cedo e poupa tempo;
    #   4 = teto intermédio, ainda corta a pesquisa a 1.1 s;
    #   9 = na prática "sem teto": o prazo corta antes de lá chegar.
    # Uma volta completa (eu + k adversários) gasta 1+k plies, por isso com k = 4 ou 6 a pesquisa
    # raramente a completa: os últimos adversários não se mexem na busca e só contam no
    # Voronoi da avaliação.
    "profundidade": [3, 4, 9],
    # nº de adversários (os k mais próximos) que entram na busca. 2 = valor atual;
    # 4 e 6 = mais realista com 14-17 riders, mas a árvore cresce muito (3^(1+k) por volta).
    # Como a pesquisa é curta (poucos plies), só os primeiros adversários da ordem chegam a
    # mexer-se na busca; os restantes só influenciam a avaliação.
    # Se houver menos de k adversários dentro do 'radius', usa só os que existirem.
    "k": [2, 4, 6],
    # distância máxima (Manhattan toroidal) a que um adversário conta. A distância máxima
    # possível é o lado do tabuleiro, por isso valores >= TAMANHO não limitam nada.
    # Com os riders numa grelha regular, os vizinhos mais próximos ficam a ~32 e os
    # diagonais a ~64: com radius=30 ninguém conta no início e k alto fica vazio; para ver
    # 6 vizinhos é preciso radius >= 64. As combinações k=6 com radius=30 comportam-se como
    # um k pequeno.
    "radius": [30, 60, 90],
    # raio máximo do Voronoi na avaliação. 30 = barato (a pesquisa chega a mais um ply) mas
    # cego a regiões mais distantes; 60 = compromisso; None = exato, o mais lento e o mais
    # correto. É o parâmetro que mais muda a profundidade atingida, porque cada avaliação
    # custa menos com um raio pequeno.
    "max_steps": [30, 60, None],
}


def nome(p):
    """Transforma um dicionário de parâmetros num nome curto e único.
    Exemplo: {'profundidade': 5, 'k': 2, 'radius': 60, 'max_steps': None}
             -> 'd5 k2 r60 minf'
    O nome serve de identificador do minimax nas tabelas e no ficheiro de estado."""
    ms = "inf" if p["max_steps"] is None else p["max_steps"] # None escreve-se 'inf'
    return f"d{p['profundidade']} k{p['k']} r{p['radius']} m{ms}"


def todas_combinacoes():
    """Devolve uma lista com todas as combinações possíveis de valores da GRELHA.
    Cada elemento é um dicionário {parâmetro: valor}."""
    chaves = list(GRELHA) # nomes dos parâmetros
    # itertools.product percorre todas as combinações de um valor de cada lista
    return [dict(zip(chaves, v)) for v in itertools.product(*GRELHA.values())]


def agente_minimax(p, tempo):
    """Cria um agente minimax com os parâmetros p e o tempo por jogada já fixados.
    O resultado é uma função que o motor chama como agente(board, position, opponent_heads)."""
    return partial(minimax_agent, tempo=tempo, **p)


# -------------------- OUTROS AGENTES DO PROJETO (estão em todas as rondas) --------------------------
def outros_agentes():
    """Devolve a lista de (nome, função) dos agentes que não são minimax.
    Estão em todos os jogos de todas as rondas, como adversários de referência.
    São os melhores agentes não-minimax do projeto (pelo ranking de 84 jogos e pela
    competição oficial), para os minimaxs serem medidos contra adversários fortes:
      - Super : Voronoi em luta + preencher quando isolado (1.º na competição)
      - Voronoi rápido : 1.º no ranking de 84 jogos
      - Flood Fill++: 4.º nesse ranking
      - Flood Fill+: 9.º nesse ranking, serve de referência mais fraca
    Com GRUPO=10 minimaxs mais estes 5, cada jogo tem 15 riders (a competição real tem 14 a 17).
    Os imports estão protegidos: se um agente não existir, avisa e continua sem ele."""
    # (nome a mostrar, módulo onde está, nome da função)
    candidatos = [
        ("Super", "agents.super_agent", "play"),
        ("Voronoi rápido", "agents.analysis_agents", "voronoi_fast_agent"),
        ("Flood Fill++", "agents.analysis_agents", "flood_fill_plus_plus_agent"),
        ("Flood Fill+", "agents.analysis_agents", "flood_fill_plus_agent"),
    ]
    res = []
    for n, mod, fn in candidatos:
        try:
            # __import__ importa o módulo pelo nome em texto; getattr vai buscar a função
            res.append((n, getattr(__import__(mod, fromlist=[fn]), fn)))
        except Exception as e:
            print(f"[aviso] sem agente {n}: {e}")
    return res


# ------------------ UM JOGO (corre num processo-trabalhador) ------------------------
def ranks(sobrevivencia):
    """Calcula o rank de cada rider a partir do tempo que sobreviveu.
    Quem sobrevive mais tem rank 1. Em caso de empate, partilham a média das posições.
        rank = 1 + (nº de riders que sobreviveram mais) + (nº de empatados - 1) / 2
    Exemplo: sobrevivências [10, 20, 20, 5] -> ranks [3, 1.5, 1.5, 4]."""
    s = np.asarray(sobrevivencia, float)
    return [1 + (s > x).sum() + ((s == x).sum() - 1) / 2 for x in s]


def jogar(args):
    """Joga UM jogo completo e devolve o rank de cada agente.
    Corre num processo separado (por isso recebe tudo o que precisa dentro de 'args').
    args = (ronda, seed, nomes dos minimaxs, tamanho do tabuleiro, dicionário nome->parâmetros,
            tempo por jogada, máximo de turnos).
    Devolve (ronda, seed, {nome do agente: rank}, nº de turnos, duração em segundos)."""
    ronda, seed, nomes_mm, tamanho, params_por_nome, tempo, max_turnos = args
    t0 = time.time()
    random.seed(seed) # agentes que usam 'random' ficam reprodutíveis
    agentes = list(outros_agentes()) # os agentes que não são minimax
    for n in nomes_mm: # junta os minimaxs deste grupo
        agentes.append((n, agente_minimax(params_por_nome[n], tempo)))
    rng = random.Random(seed)
    rng.shuffle(agentes) # baralha a ordem: a posição inicial não favorece sempre os mesmos
    # play_game devolve (turno da morte de cada rider, nº de turnos jogados, ...); ficamos com os 2 primeiros
    with contextlib.redirect_stdout(io.StringIO()): # o motor imprime o progresso: silenciar
        morte, turnos = play_game([f for _, f in agentes], size=tamanho, max_turns=max_turnos, seed=seed)[:2]
    # sobrevivência = turno em que morreu; quem não morreu (None) fica com turnos+1 (sobreviveu a todos)
    surv = [turnos + 1 if m is None else m for m in morte]
    r = ranks(surv)
    return (ronda, seed, {n: rk for (n, _), rk in zip(agentes, r)}, turnos, time.time() - t0,
            {n: sv for (n, _), sv in zip(agentes, surv)})


# ------------------ ESTADO / PERSISTÊNCIA ---------------------
def guardar(estado):
    """Guarda o estado do torneio em JSON. Escreve primeiro num ficheiro temporário e só
    depois o troca pelo definitivo, para um corte de energia não deixar o ficheiro a meio."""
    os.makedirs(os.path.dirname(FICHEIRO_ESTADO), exist_ok=True) # cria a pasta results/ se faltar
    tmp = FICHEIRO_ESTADO + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(estado, f)
    os.replace(tmp, FICHEIRO_ESTADO)


def carregar():
    """Lê o estado guardado. Devolve None se não existir ou se estiver corrompido,
    e nesse caso o torneio começa do zero."""
    if os.path.exists(FICHEIRO_ESTADO):
        try:
            with open(FICHEIRO_ESTADO, encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            print("[aviso] ficheiro de estado inválido, a começar do zero")
    return None


def fmt(seg):
    """Converte segundos para texto 'XhYYm' (por exemplo 3725 -> '1h02m')."""
    seg = int(seg)
    return f"{seg // 3600}h{seg % 3600 // 60:02d}m"


def exportar(est, params_por_nome):
    """Grava rondas.csv e finalistas.csv na pasta do estado (results/minimax_afinacao/).
    Num torneio antigo (sem ranks por jogo guardados), as colunas Vitorias, Taxa_vitoria_%
    e Sobrevivencia_media ficam vazias."""
    pasta_res = os.path.dirname(FICHEIRO_ESTADO)
    # rondas.csv: o rank médio de cada variante em cada ronda (mostra a eliminação)
    rondas = [{"Ronda": h["ronda"], "Agente": n, "Classificacao_media": round(m, 2)}
              for h in est["historico"] for m, n in h["medias"]]
    with open(os.path.join(pasta_res, "rondas.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["Ronda", "Agente", "Classificacao_media"], delimiter=";")
        w.writeheader()
        w.writerows(rondas)
    # finalistas.csv: as mesmas colunas das outras experiências + os parâmetros
    linhas = []
    for m, lo, hi, n in est["final"] or []:
        # params_por_nome.get: um estado gravado com uma grelha antiga tem nomes que a grelha
        # atual já não tem; nesse caso as colunas dos parâmetros ficam vazias
        extra = {"IC95_inf": round(lo, 2), "IC95_sup": round(hi, 2), **params_por_nome.get(n, {})}
        ranks = est.get("final_ranks", {}).get(n)
        if ranks:
            linhas.append(resumo(n, ranks, est.get("final_sobrevivencia", {}).get(n),
                                 ic95=(hi - lo) / 2, **extra))
        else:
            linhas.append({"Agente": n, "Jogos": JOGOS_FINAL, "Classificacao_media": round(m, 2),
                           "IC95": round((hi - lo) / 2, 2), **extra})
    if linhas:
        gravar_csv(os.path.join(pasta_res, "finalistas.csv"), linhas)
    print(f"Resultados em {pasta_res}/ (rondas.csv, finalistas.csv)")


# ---------------------- TORNEIO --------------------
def correr(args):
    """Função principal: prepara tudo e corre as rondas e a final."""
    global TAMANHO, JOGOS_RONDA, GRUPO, JOGOS_FINAL, MAX_TURNOS, GRELHA, FICHEIRO_ESTADO
    global TEMPO_RONDAS, TEMPO_FINAL

    # --- modo de teste: tudo pequeno e rápido, só para ver se o programa funciona ---
    if args.teste:
        TAMANHO, JOGOS_RONDA, GRUPO, JOGOS_FINAL, MAX_TURNOS = 32, 2, 4, 3, 80
        TEMPO_RONDAS, TEMPO_FINAL = 0.05, 0.05
        GRELHA = {"profundidade": [3, 4], "k": [1, 2], "radius": [30], "max_steps": [30, None]}
        FICHEIRO_ESTADO = "results/minimax_afinacao_teste/estado.json" # ficheiro separado do real

    # --- --reiniciar: apaga o estado guardado para começar do zero ---
    if args.reiniciar and os.path.exists(FICHEIRO_ESTADO):
        os.remove(FICHEIRO_ESTADO)

    # --- prepara a lista de variantes ---
    combos = todas_combinacoes() # todas as combinações da grelha
    params_por_nome = {nome(p): p for p in combos} # dicionário nome -> parâmetros
    nomes = list(params_por_nome)
    outros = [n for n, _ in outros_agentes()] # nomes dos outros agentes
    print(f"{min(N_VARIANTES, len(nomes))} variantes de minimax | referências: {', '.join(outros)}")
    print(f"Tabuleiro {TAMANHO}x{TAMANHO} | {JOGOS_RONDA} jogos por ronda a {TEMPO_RONDAS} s | "
          f"grupo de {GRUPO} | passam {PASSAM} | {PROCESSOS} processos")

    # --- retoma o torneio guardado, ou cria um novo ---
    est = carregar()
    if est is None:
        ordem = nomes[:]
        random.Random(SEMENTE_GRELHA).shuffle(ordem) # baralha as variantes (sempre igual por causa da semente)
        ordem = ordem[:N_VARIANTES] # fica com as primeiras N_VARIANTES (únicas, porque o shuffle não repete)
        # estado do torneio:
        # por_ver - variantes que ainda não jogaram
        # elite - as que passaram da ronda anterior
        # ronda - nº da última ronda terminada
        # historico - resultados de todas as rondas
        # final - resultados da final (None até acontecer)
        est = {"por_ver": ordem, "elite": [], "ronda": 0, "historico": [], "final": None}
        guardar(est)
    else:
        print(f"A retomar na ronda {est['ronda'] + 1} ({len(est['por_ver'])} variantes por testar)")

    inicio = time.time()

    # O Pool cria PROCESSOS processos; cada um joga um jogo de cada vez
    with Pool(PROCESSOS) as pool:

        # ---------------- rondas de eliminação ----------------
        while est["por_ver"]: # enquanto houver variantes por testar
            r = est["ronda"] + 1

            # o grupo desta ronda = elite (que já passou) + novos para completar GRUPO
            n_novos = max(0, GRUPO - len(est["elite"]))
            novos, est["por_ver"] = est["por_ver"][:n_novos], est["por_ver"][n_novos:]
            grupo = est["elite"] + novos

            soma = {n: 0.0 for n in grupo} # soma dos ranks de cada minimax nesta ronda
            soma_outros = {n: 0.0 for n in outros} # o mesmo para os outros agentes (só referência)
            t_r = time.time()

            # um jogo por tarefa; o seed de cada jogo é único
            # seeds < 900: os 900-929 são da final e os 10000+ são de teste (reservados)
            tarefas = [(r, r * JOGOS_RONDA + j, grupo, TAMANHO, params_por_nome, TEMPO_RONDAS, MAX_TURNOS)
                       for j in range(JOGOS_RONDA)]
            assert all(t[1] < 900 for t in tarefas) # garante que não invadimos os seeds reservados

            # imap_unordered devolve cada jogo logo que acaba (por qualquer ordem)
            for _, seed, rk, turnos, dur, _sv in pool.imap_unordered(jogar, tarefas):
                for n in grupo:
                    soma[n] += rk[n]
                for n in outros:
                    soma_outros[n] += rk[n]

            # rank médio de cada minimax; ordenado do melhor (menor) para o pior
            medias = sorted(((soma[n] / JOGOS_RONDA, n) for n in grupo))
            passam = [n for _, n in medias[:PASSAM]] # os PASSAM melhores passam à ronda seguinte

            # único print de cada ronda: quem passou e o rank médio dos agentes de referência
            print(f"\nRonda {r} ({fmt(time.time() - t_r)}) | faltam {len(est['por_ver'])} variantes por testar")
            print("  Passam (rank médio):")
            for m, n in medias[:PASSAM]:
                print(f"    {m:5.2f}  {n}")
            print("  Referências: " + ", ".join(f"{n} {soma_outros[n] / JOGOS_RONDA:.1f}" for n in outros),
                  flush=True)

            # atualiza e guarda o estado (se pararmos agora, retoma a partir daqui)
            est["elite"] = passam
            est["ronda"] = r
            est["historico"].append({"ronda": r, "medias": medias})
            guardar(est)

        # ---------------- confirmação dos finalistas ----------------
        if est["final"] is None:
            # os finalistas são os melhores da última ronda
            ultima = [n for _, n in est["historico"][-1]["medias"]]
            fin = ultima[:FINALISTAS]
            print(f"\nFinal: {len(fin)} finalistas, {JOGOS_FINAL} jogos a {TEMPO_FINAL} s", flush=True)
            soma = {n: [] for n in fin}
            sobrevivencia = {n: [] for n in fin}         # turnos que cada finalista sobreviveu # lista de ranks de cada finalista
            tarefas = [(0, 900 + j, fin, TAMANHO, params_por_nome, TEMPO_FINAL, MAX_TURNOS)
                       for j in range(JOGOS_FINAL)]
            for _, seed, rk, turnos, dur, sv in pool.imap_unordered(jogar, tarefas):
                for n in fin:
                    soma[n].append(rk[n])
                    sobrevivencia[n].append(sv[n])

            # bootstrap: repete 5000 vezes "tirar jogos ao acaso, com reposição, e calcular a média".
            # Os percentis 2.5 e 97.5 dessas médias dão o intervalo de confiança de 95%.
            rng = np.random.default_rng(0)
            linhas = []
            for n in fin:
                v = np.array(soma[n])
                bs = rng.choice(v, (5000, len(v))).mean(1)
                linhas.append((v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), n))
            linhas.sort() # ordena pelo rank médio (melhor primeiro)
            est["final"] = [[float(a), float(b), float(c), n] for a, b, c, n in linhas]
            est["final_ranks"] = soma                    # para o finalistas.csv
            est["final_sobrevivencia"] = sobrevivencia
            guardar(est)

    # ---------------- resultado ----------------
    print("\nFinalistas (rank médio [IC 95%]):")
    for m, lo, hi, n in est["final"]:
        print(f"  {m:5.2f} [{lo:.2f}, {hi:.2f}]  {n}")
    # imprime os finalistas no formato para colar no código do projeto
    print("\nPara o projeto:")
    for _, _, _, n in est["final"]:
        if n not in params_por_nome:       # estado gravado com uma grelha antiga
            print(f"  {n}  (nome de uma grelha antiga: corre com --reiniciar para refazer)")
            continue
        p = params_por_nome[n]
        print(f"  partial(minimax_agent, tempo={TEMPO_FINAL}, {', '.join(f'{k}={v}' for k, v in p.items())}),")
    exportar(est, params_por_nome)
    print(f"\nTotal: {fmt(time.time() - inicio)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", action="store_true") # modo de teste rápido
    ap.add_argument("--reiniciar", action="store_true")# apaga o estado e recomeça
    correr(ap.parse_args())