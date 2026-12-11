"""Torneio de eliminação entre variantes do MCTS.

Segue a mesma ideia do minimax_testes.py, para os resultados serem comparáveis.

IDEIA GERAL
    Há muitas combinações possíveis de parâmetros do MCTS (c, rollout_depth, policy, ...).
    Testar todas ao mesmo tempo é demasiado lento, por isso fazemos um torneio por rondas:
      1. Sorteamos N_VARIANTES combinações da grelha.
      2. Em cada ronda jogam GRUPO MCTSs (os que passaram da ronda anterior + novos),
         todos contra os outros agentes do projeto, durante JOGOS_RONDA jogos.
      3. Ordenamos pelo rank médio (1 = melhor). Os PASSAM melhores passam à ronda seguinte,
         os outros são eliminados.
      4. Quando já não há MCTSs novos para testar, ficam os FINALISTAS melhores, que
         jogam JOGOS_FINAL jogos novos, já com o tempo real (TEMPO_FINAL), para confirmar
         a ordem (com intervalo de confiança).

DIFERENÇA EM RELAÇÃO AO MINIMAX: o tempo NÃO está na grelha.
    O MCTS gasta sempre o tempo todo (simula até ao prazo), por isso mais tempo é
    quase sempre melhor e não há nada a "afinar" aí. Nas rondas usa-se TEMPO_RONDAS
    (curto, para o torneio não demorar dias) e na final TEMPO_FINAL = 0.75 s (o real).

Correr a partir da raiz do projeto:
    python -m experiencias.mcts_testes --teste     # teste rápido (alguns minutos)
   python -m experiencias.mcts_testes             # torneio a sério (horas)
    python -m experiencias.mcts_testes # apaga o estado guardado e começa do zero

Os resultados ficam em results/mcts_afinacao/: estado.json (o estado do torneio, guardado depois de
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
from functools import partial # para criar um MCTS com parâmetros já fixados
from multiprocessing import Pool, cpu_count # para jogar vários jogos ao mesmo tempo

import numpy as np # para calcular os ranks e o bootstrap

# Para correr de qualquer pasta: põe a raiz do projeto no caminho do
# Python e trabalha a partir dela, para os caminhos "results/..." apontarem sempre para o mesmo sítio.
import os as _os
import sys as _sys
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _RAIZ)
_os.chdir(_RAIZ)

from agents.mcts_agents import mcts_agent # o nosso MCTS, com parâmetros
from engine.tron_engine import play_game
from engine.resultados import resumo, gravar_csv # o motor do jogo



# ------------------CONFIGURAÇÃO ----------------------
TAMANHO = 128 # lado do tabuleiro (valor real do jogo)
JOGOS_RONDA = 5 # jogos por ronda (correm todos ao mesmo tempo)
N_VARIANTES = 60 # nº de combinações únicas sorteadas da grelha
GRUPO = 10  # MCTSs por ronda (elite + novos)
PASSAM = 3 # quantos passam à ronda seguinte
FINALISTAS = 5 # fica-se com os 5 melhores
JOGOS_FINAL = 30 # jogos de confirmação dos finalistas
MAX_TURNOS = 2000 # corta jogos eternos (quem sobrevive ganha o mesmo nº de turnos)
SEMENTE_GRELHA = 123  # para a ordem aleatória dos MCTSs ser reprodutível
# Tempo por jogada. O MCTS usa SEMPRE o tempo todo, e o motor chama os agentes um a um:
# com 10 MCTSs a 0.2 s, cada turno demora pelo menos 2 s. Por isso as rondas usam pouco
# tempo e só a final usa o valor real.
TEMPO_RONDAS = 0.2
TEMPO_FINAL = 0.75
# O tempo por jogada é medido em tempo real: demasiados processos a competir por CPU
# dão menos tempo útil a cada agente (= menos simulações). Não passar dos núcleos físicos.
PROCESSOS = max(1, min(10, cpu_count() - 1))     # nº de jogos em paralelo
FICHEIRO_ESTADO = "results/mcts_afinacao/estado.json"

# ------------------- GRELHA DE PARÂMETROS (cada valor justificado) ----------------------
# Cada chave é um parâmetro do mcts_agent. Cada lista tem os valores a testar.
# As combinações possíveis são o produto de todas as listas: 4*4*2*3*3*2 = 576.
# Sorteamos N_VARIANTES delas (amostragem aleatória cobre melhor uma grelha grande do
# que testar poucas combinações à mão).
GRELHA = {
    # constante de exploração do UCT. 1.4 ~ sqrt(2) é o valor teórico para valores em [0, 1].
    # Mas o evaluate_to_value raramente sai de [0.3, 0.9] (sobreviver já vale 0.3), por isso
    # as médias dos filhos ficam próximas e o termo de exploração pesa mais do que o normal:
    # é provável que um c mais baixo funcione melhor. 0.5 = explora pouco, 2.0 = explora muito.
    "c": [0.5, 1.0, 1.4, 2.0],
    # nº máximo de turnos de cada rollout. Curto = mais simulações mas vê pouco à frente;
    # longo = vê armadilhas mais longe mas cada simulação é mais cara e mais ruidosa.
    # 30 = valor atual (e o max_steps do Voronoi da avaliação também é 30).
    "rollout_depth": [10, 20, 30, 50],
    # política dos rollouts (para mim e para os adversários).
    # floodfill = mais realista mas lenta (um flood fill por jogada);
    # random_safe = muito mais rápida (muitas mais simulações) mas joga mal.
    "policy": ["floodfill", "random_safe"],
    # limite do flood fill (na política floodfill e na jogada de segurança).
    # Pequeno = barato mas não distingue bem um corredor de uma sala; 60 = valor atual.
    # Com policy="random_safe" só afeta a jogada de segurança.
    "limit": [20, 60, 150],
    # nº de adversários (os k mais próximos) simulados na árvore e nos rollouts.
    # Os outros viram "células de perigo". 2 = valor atual; mais = mais realista mas
    # cada simulação fica mais cara (k chamadas a predict_move por turno).
    "k": [1, 2, 4],
    # distância (BFS) a que um adversário conta como relevante. 30 = valor atual.
    "radius": [30, 60],
}


def nome(p):
    """Transforma um dicionário de parâmetros num nome curto e único.
    Exemplo: {'c': 1.4, 'rollout_depth': 30, 'policy': 'floodfill', 'limit': 60, 'k': 2, 'radius': 30} -> 'c1.4 d30 ff L60 k2 r30'
    O nome serve de identificador do MCTS nas tabelas e no ficheiro de estado.
    O tempo não entra no nome (é igual para todos)."""
    pol = {"floodfill": "ff", "random_safe": "rs"}[p["policy"]]
    return f"c{p['c']} d{p['rollout_depth']} {pol} L{p['limit']} k{p['k']} r{p['radius']}"


def todas_combinacoes():
    """Devolve uma lista com todas as combinações possíveis de valores da GRELHA.
    Cada elemento é um dicionário {parâmetro: valor}."""
    chaves = list(GRELHA)                                  # nomes dos parâmetros
    # itertools.product percorre todas as combinações de uma valor de cada lista
    return [dict(zip(chaves, v)) for v in itertools.product(*GRELHA.values())]


def agente_mcts(p, tempo):
    """Cria um agente MCTS com os parâmetros p e o tempo por jogada já fixados.
    O resultado é uma função que o motor chama como agente(board, position, opponent_heads)."""
    return partial(mcts_agent, tempo=tempo, **p)


# ----------------- OUTROS AGENTES DO PROJETO (estão em todas as rondas) -------------------
def outros_agentes():
    """Devolve a lista de (nome, função) dos agentes que não são variantes da grelha.
    Estão em todos os jogos de todas as rondas, como adversários de referência.
    São os mesmos do minimax_testes.py, menos o MCTS: esse entra no jogar() como
    "mcts_atual" (os valores de agora), com o mesmo tempo das variantes, para ver se
    alguma variante o bate numa comparação justa.
    Os imports estão protegidos: se um agente não existir, avisa e continua sem ele."""
    # (nome a mostrar, módulo onde está, nome da função)
    candidatos = [
        ("random_safe", "agents.random_safe", "play"),
        ("flood_fill", "agents.analysis_agents", "flood_fill_agent"),
        ("flood_fill_plus", "agents.analysis_agents", "flood_fill_plus_agent"),
        ("flood_fill_plus_plus", "agents.analysis_agents", "flood_fill_plus_plus_agent"),
        ("bfs", "agents.analysis_agents", "bfs_agent"),
        ("voronoi_fast", "agents.analysis_agents", "voronoi_fast_agent"),
    ]
    res = []
    for n, mod, fn in candidatos:
        try:
            # __import__ importa o módulo pelo nome em texto; getattr vai buscar a função
            res.append((n, getattr(__import__(mod, fromlist=[fn]), fn)))
        except Exception as e:
            print(f"[aviso] sem agente {n}: {e}")
    return res


# ------------------- UM JOGO (corre num processo-trabalhador) ------------------------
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
    args = (ronda, seed, nomes dos MCTSs, tamanho do tabuleiro, dicionário nome->parâmetros, tempo).
    Devolve (ronda, seed, {nome do agente: rank}, nº de turnos, duração em segundos)."""
    ronda, seed, nomes_mc, tamanho, params_por_nome, tempo = args
    t0 = time.time()
    random.seed(seed) # agentes que usam 'random' ficam reprodutíveis
    outros = outros_agentes() # os agentes que não são da grelha
    agentes = [(n, f) for n, f in outros]
    # o MCTS com os valores atuais, com o mesmo tempo das variantes (referência justa)
    agentes.append(("mcts_atual", partial(mcts_agent, tempo=tempo)))
    for n in nomes_mc: # junta os MCTSs deste grupo
        agentes.append((n, agente_mcts(params_por_nome[n], tempo)))
    rng = random.Random(seed)
    rng.shuffle(agentes) # baralha a ordem: a posição inicial não favorece sempre os mesmos
    # play_game devolve (turno da morte de cada rider, nº de turnos jogados, ...); ficamos com os 2 primeiros
    morte, turnos = play_game([f for _, f in agentes], size=tamanho, max_turns=MAX_TURNOS, seed=seed)[:2]
    # sobrevivência = turno em que morreu; quem não morreu (None) fica com turnos+1 (sobreviveu a todos)
    surv = [turnos + 1 if m is None else m for m in morte]
    r = ranks(surv)
    return (ronda, seed, {n: rk for (n, _), rk in zip(agentes, r)}, turnos, time.time() - t0,
            {n: sv for (n, _), sv in zip(agentes, surv)})


# ---------------- ESTADO / PERSISTÊNCIA ----------------------
def guardar(estado):
    """Guarda o estado do torneio em JSON. Escreve primeiro num ficheiro temporário e só
    depois o troca pelo definitivo, para um corte de energia não deixar o ficheiro a meio."""
    os.makedirs(os.path.dirname(FICHEIRO_ESTADO), exist_ok=True)   # cria a pasta results/ se faltar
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
    """Grava rondas.csv e finalistas.csv na pasta do estado (results/mcts_afinacao/).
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


# --------------------- TORNEIO ---------------------------
def correr(args):
    """Função principal: prepara tudo e corre as rondas e a final."""
    global TAMANHO, JOGOS_RONDA, GRUPO, JOGOS_FINAL, MAX_TURNOS, GRELHA, FICHEIRO_ESTADO
    global TEMPO_RONDAS, TEMPO_FINAL

    # --- modo de teste: tudo pequeno e rápido, só para ver se o programa funciona ---
    if args.teste:
        TAMANHO, JOGOS_RONDA, GRUPO, JOGOS_FINAL, MAX_TURNOS = 32, 2, 4, 3, 80
        TEMPO_RONDAS, TEMPO_FINAL = 0.02, 0.03
        GRELHA = {"c": [0.5, 1.4], "rollout_depth": [10], "policy": ["floodfill", "random_safe"],
                  "limit": [20], "k": [1, 2], "radius": [30]}
        FICHEIRO_ESTADO = "results/mcts_afinacao_teste/estado.json"# ficheiro separado do real

    # --- --reiniciar: apaga o estado guardado para começar do zero ---
    if args.reiniciar and os.path.exists(FICHEIRO_ESTADO):
        os.remove(FICHEIRO_ESTADO)

    # --- prepara a lista de variantes ---
    combos = todas_combinacoes() # todas as combinações da grelha
    params_por_nome = {nome(p): p for p in combos} # dicionário nome -> parâmetros
    nomes = list(params_por_nome)
    outros = [n for n, _ in outros_agentes()] + ["mcts_atual"] # nomes dos outros agentes
    print(f"{min(N_VARIANTES, len(nomes))} variantes de MCTS (de {len(nomes)} na grelha) | "
          f"{len(outros)} outros agentes: {', '.join(outros)}")
    print(f"tabuleiro {TAMANHO}x{TAMANHO} | {JOGOS_RONDA} jogos/ronda | grupo de {GRUPO} | "
          f"passam {PASSAM} | {PROCESSOS} processos | tempo {TEMPO_RONDAS}s (final {TEMPO_FINAL}s)")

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
        print(f"[retomar] ronda {est['ronda']}, {len(est['por_ver'])} por ver, elite: {est['elite']}")

    inicio = time.time()
    tempos_ronda = [] # duração de cada ronda, para estimar o tempo que falta

    # O Pool cria PROCESSOS processos; cada um joga um jogo de cada vez
    with Pool(PROCESSOS) as pool:

        # ---------------- rondas de eliminação ----------------
        while est["por_ver"]: # enquanto houver variantes por testar
            r = est["ronda"] + 1

            # o grupo desta ronda = elite (que já passou) + novos para completar GRUPO
            n_novos = max(0, GRUPO - len(est["elite"]))
            novos, est["por_ver"] = est["por_ver"][:n_novos], est["por_ver"][n_novos:]
            grupo = est["elite"] + novos
            falta = len(est["por_ver"]) # quantas ainda esperam depois desta ronda
            restantes = -(-falta // max(1, GRUPO - PASSAM)) # nº estimado de rondas que faltam (divisão por cima)
            print(f"\n=== RONDA {r} === elite {len(est['elite'])} + novos {len(novos)} | "
                  f"por ver depois desta: {falta} (~{restantes} rondas)")
            for n in grupo:
                print(("  ★ " if n in est["elite"] else "    ") + n) # ★ = vem da elite

            soma = {n: 0.0 for n in grupo} # soma dos ranks de cada MCTS nesta ronda
            soma_outros = {n: 0.0 for n in outros} # o mesmo para os outros agentes (só referência)
            t_r = time.time()

            # um jogo por tarefa; o seed de cada jogo é único
            # seeds < 900: os 900-929 são da final e os 10000+ são de teste (reservados)
            tarefas = [(r, r * JOGOS_RONDA + j, grupo, TAMANHO, params_por_nome, TEMPO_RONDAS) for j in range(JOGOS_RONDA)]
            assert all(t[1] < 900 for t in tarefas) # garante que não invadimos os seeds reservados

            feitos = 0
            # imap_unordered devolve cada jogo logo que acaba (por qualquer ordem)
            for _, seed, rk, turnos, dur, _sv in pool.imap_unordered(jogar, tarefas):
                feitos += 1
                for n in grupo:
                    soma[n] += rk[n]
                for n in outros:
                    soma_outros[n] += rk[n]
                dec = time.time() - t_r
                eta = dec / feitos * (JOGOS_RONDA - feitos) # estimativa do que falta nesta ronda
                print(f"  jogo {feitos}/{JOGOS_RONDA} seed {seed} | {turnos} turnos | {dur:.0f}s | "
                      f"decorrido {fmt(dec)} | falta ~{fmt(eta)}", flush=True)

            # rank médio de cada MCTS; ordenado do melhor (menor) para o pior
            medias = sorted(((soma[n] / JOGOS_RONDA, n) for n in grupo))
            passam = [n for _, n in medias[:PASSAM]] # os PASSAM melhores passam à ronda seguinte
            print(f"\n  Resultado ronda {r} (rank médio, menor = melhor):")
            for i, (m, n) in enumerate(medias):
                print(f"   {'★' if n in passam else ' '} {i + 1:2d}. {m:5.2f}  {n}")
            # rank médio dos outros agentes: serve para ver se os MCTSs batem os agentes de referência
            ref = ", ".join(f"{n}={soma_outros[n] / JOGOS_RONDA:.1f}" for n in outros)
            print(f"  referência (outros agentes): {ref}")

            # atualiza e guarda o estado (se pararmos agora, retoma a partir daqui)
            est["elite"] = passam
            est["ronda"] = r
            est["historico"].append({"ronda": r, "medias": medias})
            guardar(est)

            tempos_ronda.append(time.time() - t_r)
            media_r = sum(tempos_ronda) / len(tempos_ronda)
            print(f"  ronda durou {fmt(tempos_ronda[-1])} | total {fmt(time.time() - inicio)} | "
                  f"falta ~{fmt(media_r * restantes)} (estimativa)", flush=True)

        # ---------------- confirmação dos finalistas ----------------
        if est["final"] is None:
            # os finalistas são os melhores da última ronda
            ultima = [n for _, n in est["historico"][-1]["medias"]]
            fin = ultima[:FINALISTAS]
            print(f"\n=== FINAL === {len(fin)} finalistas, {JOGOS_FINAL} jogos novos (seeds 900+), "
                  f"tempo {TEMPO_FINAL}s")
            soma = {n: [] for n in fin}
            sobrevivencia = {n: [] for n in fin}         # turnos que cada finalista sobreviveu # lista de ranks de cada finalista
            tarefas = [(0, 900 + j, fin, TAMANHO, params_por_nome, TEMPO_FINAL)
                       for j in range(JOGOS_FINAL)]
            for k_, (_, seed, rk, turnos, dur, sv) in enumerate(pool.imap_unordered(jogar, tarefas), 1):
                for n in fin:
                    soma[n].append(rk[n])
                    sobrevivencia[n].append(sv[n])
                print(f"  final {k_}/{JOGOS_FINAL} seed {seed} | {turnos} turnos | {dur:.0f}s", flush=True)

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
    print("\n=== FINALISTAS (rank médio [IC95% bootstrap]) ===")
    for m, lo, hi, n in est["final"]:
        print(f"  {m:5.2f} [{lo:.2f}, {hi:.2f}]  {n}")
    # imprime os finalistas no formato para colar no código do projeto
    print("\nFinalistas:")
    for _, _, _, n in est["final"]:
        if n not in params_por_nome:       # estado gravado com uma grelha antiga
            print(f"  {n}  (nome de uma grelha antiga: corre com --reiniciar para refazer)")
            continue
        p = params_por_nome[n]
        args_txt = ", ".join(f"{k}={v!r}" for k, v in p.items())   # !r põe aspas no 'floodfill'
        print(f"  partial(mcts_agent, {args_txt}),")
    exportar(est, params_por_nome)
    print(f"\nTotal: {fmt(time.time() - inicio)}")


# Só corre quando executamos este ficheiro diretamente (e não quando é importado).
# Este bloco é obrigatório no Windows para o multiprocessing funcionar.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", action="store_true") # modo de teste rápido
    ap.add_argument("--reiniciar", action="store_true") # apaga o estado e recomeça
    correr(ap.parse_args())