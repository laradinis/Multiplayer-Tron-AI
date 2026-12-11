"""Estudo de ablação das heurísticas do MCTS.

IDEIA GERAL
    Queremos saber se cada heurística ajuda o MCTS. Para isso:
      1. Fixamos os hiperparâmetros (BASE), de preferência os vencedores do mcts_testes.py.
      2. Criamos uma versão por heurística: a base + UMA heurística ligada (VERSOES).
         Assim, se uma versão é melhor do que a base, sabemos que foi por causa dessa heurística.
      3. Todas as versões jogam nos MESMOS jogos (com os outros agentes do projeto), JOGOS vezes.
      4. Para cada versão, comparamos com a base jogo a jogo (comparação emparelhada):
         em cada jogo, quantas posições ficou à frente da base. Como as duas jogaram o mesmo
         jogo, a sorte do jogo anula-se e chegam menos jogos para ver diferenças pequenas.
    Depois de saber quais ajudam, junta-se as boas numa versão nova (em VERSOES) e corre-se outra vez.

Há dois conjuntos de versões (cada um com a sua pasta de jogos):
    heuristicas -> as nossas heurísticas (VERSOES)
    artigos     -> as estratégias com bons resultados nos dois artigos de Tron (VERSOES_ARTIGOS)

Correr a partir da raiz do projeto:
    python -m experiencias.mcts_heuristicas --teste     # teste rápido (alguns minutos)
    python -m experiencias.mcts_heuristicas             # a sério (horas)
    python -m experiencias.mcts_heuristicas --reiniciar # apaga os jogos guardados e começa do zero
    python -m experiencias.mcts_heuristicas --conjunto artigos [--teste] [--reiniciar]

Cada jogo fica gravado em PASTA_JOGOS assim que acaba. Se pararmos (Ctrl+C) e voltarmos a
correr, os jogos já feitos não se repetem. Também se pode usar o tools/comparar.py:
    python -m tools.comparar "+encurralado" "base" results/mcts_heuristicas/jogos
    python -m tools.comparar "+ucb1_tuned" "base" results/mcts_artigos/jogos

Os resultados ficam em results/mcts_heuristicas/ (ou results/mcts_artigos/): os jogos em
jogos/ e a tabela em resumo.csv, com as mesmas colunas das outras experiências
(ver engine/resultados.py) e, a seguir, a comparação com a base.
"""
import argparse # para ler as opções --teste e --reiniciar
import os # para trabalhar com ficheiros e pastas
import pickle # para gravar cada jogo
import random # baralhar a ordem dos riders
import shutil  # para apagar a pasta dos jogos (--reiniciar)
import time # para medir tempos
from functools import partial # para criar um MCTS com parâmetros já fixados
from multiprocessing import Pool, cpu_count # para jogar vários jogos ao mesmo tempo
import numpy as np # para os intervalos de confiança

# Para correr de qualquer pasta: põe a raiz do projeto no caminho do
# Python e trabalha a partir dela, para os caminhos "results/..." apontarem sempre para o mesmo sítio.
import os as _os
import sys as _sys
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _RAIZ)
_os.chdir(_RAIZ)

from agents.mcts_agents import mcts_agent
from engine.tron_engine import play_game
from engine.resultados import resumo, gravar_csv


#-------------------- CONFIGURAÇÃO ------------------------
TAMANHO = 128 # lado do tabuleiro (valor real do jogo)
JOGOS = 40 # jogos no total (todas as versões jogam em todos)
TEMPO = 0.2 # tempo por jogada de cada MCTS (igual para todos, para ser justo).
# O MCTS gasta sempre o tempo todo: 8 MCTSs a 0.2 s = 1.6 s por turno.
MAX_TURNOS = 2000 # corta jogos eternos (quem sobrevive ganha o mesmo nº de turnos)
SEED_INICIAL = 2000 # seeds novas (as do minimax_testes e do mcts_testes são < 1000)
PROCESSOS = max(1, min(10, cpu_count() - 1))   # não passar dos núcleos físicos (o tempo é real)
PASTA_RESULTADOS = {"heuristicas": "results/mcts_heuristicas", "artigos": "results/mcts_artigos", "redes": "results/mcts_redes"}

# --------------- HIPERPARÂMETROS FIXOS (iguais em todas as versões) ------------------
#São os valores obtidos do torneio de hiperparâmetros do mcts_testes.py
BASE = dict(c=0.5, rollout_depth=20, policy="random_safe", limit=60, k=2, radius=30)


# ----------------- VERSÕES A COMPARAR: a base + uma heurística de cada vez --------------------
# Cada versão é {nome: parâmetros que mudam em relação à BASE}.
# A "base" tem de existir: é com ela que as outras são comparadas.
VERSOES = {
    "base": {},
    # sozinha numa região -> não corre o MCTS, enche a região (encher() do endgame)
    "+encurralado": {"encurralado": True},
    # expande primeiro as jogadas com mais espaço à frente
    "+ordenar": {"ordenar": True},
    # nos rollouts, evita choques de frente com cabeças adversárias
    "+evitar_frente": {"evitar_frente": True},
    # no fim do rollout, se isolada, conta só o espaço que consigo mesmo percorrer
    "+avaliacao_isolada": {"avaliacao_isolada": True},
    # políticas de rollout novas (substituem a da BASE)
    "+misto": {"policy": "misto"},
    "+preenchimento": {"policy": "preenchimento"},
    # a rede neuronal como prior (precisa do torch)
    "+prior_v3_raiz": {"prior_rede": "v3_raiz"},
    "+prior_v1": {"prior_rede": "v1"},
    # todas as heurísticas ligadas (sem mudar a política)
    "todas": {"encurralado": True, "ordenar": True, "evitar_frente": True,
              "avaliacao_isolada": True},
}


# ---------------- VERSÕES DOS ARTIGOS (python mcts_heuristicas.py --conjunto artigos) ------------------
# Só as estratégias que deram bons resultados:
#  [L] Lanctot, Wittlinger, Winands & Den Teuling (2013), "MCTS for Simultaneous Move Games:
#      A Case Study in the Game of Tron": UCB1-Tuned foi a melhor seleção (62% com o modelo
#      decoupled, 54% no modelo sequencial, que é o nosso).
#  [D] Den Teuling & Winands, "Monte-Carlo Tree Search for the Simultaneous Move Game Tron":
#      política aleatória (= a nossa BASE), defensiva e wall-following foram as melhores;
#      play-out cut-off (54-56% em 2 tabuleiros), expansão preditiva (53%) e as duas juntas
#      (61% com o MCTS-Solver).
VERSOES_ARTIGOS = {
    "base": {},
    "+ucb1_tuned": {"selecao": "ucb1_tuned"}, # [L]
    "+defensivo": {"policy": "defensivo"}, # [D] rollout defensivo
    "+egreedy": {"policy": "egreedy"}, # [D] 90% wall-following
    "+corte_rollout5": {"corte_rollout": 5}, # [D] como no artigo
    "+corte_rollout10": {"corte_rollout": 10}, # [D] mais barato
    "+expansao_preditiva": {"expansao_preditiva": True}, # [D]
    "PDE+PC": {"expansao_preditiva": True, "corte_rollout": 5}, # [D] a melhor combinação
}

# As três redes usam features globais (~50 ms por chamada), por isso só são usadas na raiz.
VERSOES_REDES = {
    "base": {},
    "+prior_v3_raiz": {"prior_rede": "v3_raiz"}, # a rede original (referência)
    "+prior_locais_raiz": {"prior_rede": "locais_raiz"},  # rede A: jogos dos nossos torneios
    "+prior_oficiais_raiz": {"prior_rede": "oficiais_raiz"}, # rede B: corridas oficiais
}

CONJUNTOS = {"heuristicas": VERSOES, "artigos": VERSOES_ARTIGOS, "redes": VERSOES_REDES}

def parametros(nome, conjunto="heuristicas"):
    """Parâmetros completos de uma versão: a BASE com as alterações da versão por cima."""
    return {**BASE, **CONJUNTOS[conjunto][nome]}


# ----------------- OUTROS AGENTES DO PROJETO (os mesmos do minimax_testes.py e do mcts_testes.py) -----------------
def outros_agentes():
    """Lista de (nome, função) dos adversários de referência. Se um não existir, avisa e segue."""
    candidatos = [
        ("random_safe", "agents.random_safe", "play"),
        ("flood_fill", "agents.analysis_agents", "flood_fill_agent"),
        ("flood_fill_plus", "agents.analysis_agents", "flood_fill_plus_agent"),
        ("flood_fill_plus_plus", "agents.analysis_agents", "flood_fill_plus_plus_agent"),
        ("bfs", "agents.analysis_agents", "bfs_agent"),
        ("voronoi_fast", "agents.analysis_agents", "voronoi_fast_agent"),
        ("net", "agents.net_agent", "play"), # a rede sozinha, para comparar com o MCTS + rede
    ]
    res = []
    for n, mod, fn in candidatos:
        try:
            res.append((n, getattr(__import__(mod, fromlist=[fn]), fn)))
        except Exception as e:
            print(f"[aviso] sem agente {n}: {e}")
    return res


# --------------- UM JOGO (corre num processo-trabalhador) -----------------------
def ranks(sobrevivencia):
    """Rank de cada rider (1 = melhor); empates partilham a média das posições."""
    s = np.asarray(sobrevivencia, float)
    return [1 + (s > x).sum() + ((s == x).sum() - 1) / 2 for x in s]


def jogar(args):
    """Joga UM jogo, grava-o em PASTA_JOGOS e devolve (seed, {nome: rank}, turnos, duração).
    O conjunto de versões vai nos args (e não numa variável global) porque no Mac cada
    processo-trabalhador começa do zero e não veria uma global alterada no principal."""
    seed, tamanho, tempo, max_turnos, pasta, conjunto = args
    t0 = time.time()
    random.seed(seed)
    agentes = list(outros_agentes())
    for n in CONJUNTOS[conjunto]:
        agentes.append((n, partial(mcts_agent, tempo=tempo, **parametros(n, conjunto))))
    random.Random(seed).shuffle(agentes) # posições iniciais diferentes em cada jogo
    nomes = [n for n, _ in agentes]
    morte, turnos, history = play_game([f for _, f in agentes], size=tamanho,
                                       max_turns=max_turnos, seed=seed, record=True)
    surv = [turnos + 1 if m is None else m for m in morte]
    r = ranks(surv)
    # grava no formato do engine/tournament.py, para dar para usar o tools/comparar.py e o ver_jogo
    with open(os.path.join(pasta, f"jogo_{seed}.pkl"), "wb") as f:
        pickle.dump({"history": history, "death_turn": morte, "names": nomes, "size": tamanho}, f)
    return seed, dict(zip(nomes, map(float, r))), turnos, time.time() - t0


def ler_jogo(caminho):
    """Lê um jogo gravado e devolve ({nome: rank}, {nome: turnos que sobreviveu})."""
    with open(caminho, "rb") as f:
        jogo = pickle.load(f)
    turnos = len(jogo["history"]) - 1
    surv = [turnos + 1 if d is None else d for d in jogo["death_turn"]]
    return dict(zip(jogo["names"], map(float, ranks(surv)))), dict(zip(jogo["names"], surv))


def intervalo(v):
    """Média e meia-largura do intervalo de confiança a 95% (aproximação normal)."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return v.mean(), float("nan")
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def fmt(seg):
    seg = int(seg)
    return f"{seg // 3600}h{seg % 3600 // 60:02d}m"


# ----------------- PRINCIPAL ------------------------
def correr(args):
    global TAMANHO, JOGOS, TEMPO, MAX_TURNOS

    conjunto = args.conjunto
    versoes = CONJUNTOS[conjunto]
    # cada conjunto tem a sua pasta: results/mcts_heuristicas/ ou results/mcts_artigos/
    pasta_res = PASTA_RESULTADOS[conjunto]
    if args.teste:# tudo pequeno, só para ver se o programa funciona
        TAMANHO, JOGOS, TEMPO, MAX_TURNOS = 32, 4, 0.02, 80
        pasta_res += "_teste"
    PASTA_JOGOS = os.path.join(pasta_res, "jogos")
    FICHEIRO_CSV = os.path.join(pasta_res, "resumo.csv")

    if args.reiniciar and os.path.exists(PASTA_JOGOS):
        shutil.rmtree(PASTA_JOGOS)
    os.makedirs(PASTA_JOGOS, exist_ok=True)

    assert "base" in versoes, "as versões têm de ter uma 'base'"
    outros = [n for n, _ in outros_agentes()]
    print(f"conjunto '{conjunto}': {len(versoes)} versões do MCTS: {', '.join(versoes)}")
    print(f"BASE: {BASE}")
    print(f"adversários: {', '.join(outros)}")
    print(f"tabuleiro {TAMANHO}x{TAMANHO} | {JOGOS} jogos | {TEMPO}s por jogada | {PROCESSOS} processos")

    # jogos já feitos (de uma corrida anterior) não se repetem
    seeds = [SEED_INICIAL + j for j in range(JOGOS)]
    por_fazer = [s for s in seeds if not os.path.exists(os.path.join(PASTA_JOGOS, f"jogo_{s}.pkl"))]
    if len(por_fazer) < len(seeds):
        print(f"[retomar] {len(seeds) - len(por_fazer)} jogos já feitos, faltam {len(por_fazer)}")

    t0 = time.time()
    if por_fazer:
        tarefas = [(s, TAMANHO, TEMPO, MAX_TURNOS, PASTA_JOGOS, conjunto) for s in por_fazer]
        with Pool(PROCESSOS) as pool:
            for i, (seed, rk, turnos, dur) in enumerate(pool.imap_unordered(jogar, tarefas), 1):
                dec = time.time() - t0
                eta = dec / i * (len(por_fazer) - i)
                melhor = min((rk[n], n) for n in versoes)[1]
                print(f"  jogo {i}/{len(por_fazer)} seed {seed} | {turnos} turnos | {dur:.0f}s | "
                      f"melhor MCTS: {melhor} | decorrido {fmt(dec)} | falta ~{fmt(eta)}", flush=True)

    # ---------------- análise: lê todos os jogos desta configuração ----------------
    jogos = [ler_jogo(os.path.join(PASTA_JOGOS, f"jogo_{s}.pkl")) for s in seeds]
    # jogos gravados com outras VERSOES (se mudaste a lista sem --reiniciar) não servem
    jogos = [(rk, sv) for rk, sv in jogos if all(n in rk for n in versoes)]
    n = len(jogos)

    linhas = []
    for v in versoes:
        rk = [j[v] for j, _ in jogos]
        sv = [s[v] for _, s in jogos]
        # diferença emparelhada: rank da base - rank desta versão (positivo = melhor do que a base)
        dif = [j["base"] - j[v] for j, _ in jogos]
        dmedia, dic = intervalo(dif)
        # colunas comuns a todas as experiências (engine/resultados.py) + a comparação com a base
        linhas.append(resumo(v, rk, sv,
                             Vs_base=round(dmedia, 2), Vs_base_IC95=round(dic, 2),
                             Melhor_que_base=sum(d > 0 for d in dif),
                             Pior_que_base=sum(d < 0 for d in dif)))
    linhas.sort(key=lambda l: l["Classificacao_media"])

    print(f"\n=== RESULTADOS ({n} jogos, rank médio: menor = melhor) ===")
    print("  'vs base' = posições à frente da base, em média (positivo = a heurística ajuda)")
    for l in linhas:
        if l["Agente"] == "base":
            veredito = "(referência)"
        else:
            lo, hi = l["Vs_base"] - l["Vs_base_IC95"], l["Vs_base"] + l["Vs_base_IC95"]
            veredito = "AJUDA" if lo > 0 else "PIORA" if hi < 0 else "sem diferença clara"
        print(f"  {l['Agente']:20} rank {l['Classificacao_media']:5.2f} ± {l['IC95']:.2f} | "
              f"vs base {l['Vs_base']:+.2f} ± {l['Vs_base_IC95']:.2f} | "
              f"melhor {l['Melhor_que_base']:2}, pior {l['Pior_que_base']:2} | {veredito}")
    ref = {o: round(float(np.mean([j[o] for j, _ in jogos])), 1) for o in outros}
    print(f"  referência (outros agentes): {ref}")

    gravar_csv(FICHEIRO_CSV, linhas)
    print(f"\nTabela guardada em {FICHEIRO_CSV} | jogos em {PASTA_JOGOS} | {fmt(time.time() - t0)}")


if __name__ == "__main__": # obrigatório para o multiprocessing funcionar (Windows/Mac)
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", action="store_true")
    ap.add_argument("--reiniciar", action="store_true")
    ap.add_argument("--conjunto", choices=list(CONJUNTOS), default="heuristicas")
    correr(ap.parse_args())