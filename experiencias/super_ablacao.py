"""Experiência com as versões do Super, por ordem de desenvolvimento.

As versões (Super v1, Super, Super Max, Super Max 2, Super Max 3) jogam todas nos MESMOS
jogos, com adversários fortes, e cada uma é comparada com o Super Max (o agente final)
jogo a jogo (comparação emparelhada, como no mcts_heuristicas.py). Responde a "cada passo
da evolução até ao agente final ajudou?".
Mede também o tempo de cada jogada: uma versão que passe do limite oficial (1.5 s) perderia
turnos no torneio, por isso o tempo máximo também conta para escolher.

Correr a partir da raiz do projeto:
    python -m experiencias.super_ablacao --teste       # teste rápido
    python -m experiencias.super_ablacao               # a sério (horas)
    python -m experiencias.super_ablacao --reiniciar   # apaga os jogos e recomeça

Os resultados ficam em results/super_historia/: os jogos em jogos/, a tabela em resumo.csv
(mesmas colunas das outras experiências, ver engine/resultados.py) e as versões testadas em
versoes.json. Se a lista de versões ou de adversários mudar, o script recusa continuar e pede
--reiniciar, para não misturar jogos diferentes.
"""

# Para correr de qualquer pasta: põe a raiz do projeto no caminho do
# Python e trabalha a partir dela, para os caminhos "results/..." apontarem sempre para o mesmo sítio.
import os as _os
import sys as _sys
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _RAIZ)
_os.chdir(_RAIZ)

import argparse
import json
import os
import pickle
import random
import shutil
import time
from functools import partial
from importlib import import_module
from multiprocessing import Pool, cpu_count

import numpy as np

from engine.tron_engine import play_game
from engine.resultados import resumo, gravar_csv

# ======================================================================
# CONFIGURAÇÃO
# ======================================================================
TAMANHO = 128         # lado do tabuleiro (valor real do jogo)
JOGOS = 30            # jogos no total (todas as versões jogam em todos)
MAX_TURNOS = 2000     # corta jogos eternos (quem sobrevive ganha o mesmo nº de turnos)
LIMITE_OFICIAL = 1.5  # segundos por jogada no torneio oficial
PROCESSOS = max(1, min(10, cpu_count() - 1))   # não passar dos núcleos físicos (o tempo é real)
SEED_INICIAL = 3500   # seeds novas, diferentes das outras experiências
PASTA_RESULTADOS = "results/super_historia"

# ======================================================================
# VERSÕES
# ======================================================================
# Cada versão é (módulo, função, argumentos).
# as versões por ordem de desenvolvimento; a "base" é o agente final
VERSOES = {
    "Super v1": ("agents.super_v1", "play", {}),
    "Super": ("agents.super_agent", "play", {}),
    "base": ("agents.super_max", "play_max", {}),     # Super Max (o agente final)
    "Super Max 2": ("agents.super_max", "play_max2", {}),
    "Super Max 3": ("agents.super_max", "play_max3", {}),
}


# ======================================================================
# ADVERSÁRIOS (fortes: o Super Max vai jogar contra equipas fortes no torneio oficial)
# ======================================================================
# O MCTS usa sempre o tempo todo; com 0.5 s o torneio fica muito mais rápido do que com 1.2 s.
MCTS_REFERENCIA = dict(c=0.5, rollout_depth=20, policy="preenchimento", limit=60, k=2,
                       radius=30, tempo=0.5)
ADVERSARIOS = {
    "Voronoi rápido": ("agents.analysis_agents", "voronoi_fast_agent", {}),
    "Flood Fill++": ("agents.analysis_agents", "flood_fill_plus_plus_agent", {}),
    "Rede B (oficiais)": ("agents.net_agent", "play_oficiais", {}),
    "MCTS preenchimento": ("agents.mcts_agents", "mcts_agent", MCTS_REFERENCIA),
}


def criar(espec):
    """Cria a função do agente a partir de (módulo, função, argumentos)."""
    modulo, funcao, kwargs = espec
    f = getattr(import_module(modulo), funcao)
    return partial(f, **kwargs) if kwargs else f


class Cronometro:
    """Envolve um agente e mede o tempo de cada jogada."""
    def __init__(self, agente):
        self.agente = agente
        self.tempos = []

    def __call__(self, board, position, opponent_heads):
        t = time.perf_counter()
        jogada = self.agente(board, position, opponent_heads)
        self.tempos.append(time.perf_counter() - t)
        return jogada


# ======================================================================
# UM JOGO (corre num processo-trabalhador)
# ======================================================================
def ranks(sobrevivencia):
    """Rank de cada rider (1 = melhor); empates partilham a média das posições."""
    s = np.asarray(sobrevivencia, float)
    return [1 + (s > x).sum() + ((s == x).sum() - 1) / 2 for x in s]


def jogar(args):
    """Joga UM jogo, grava-o na pasta dos jogos e devolve (seed, {nome: rank}, turnos, duração)."""
    seed, tamanho, max_turnos, pasta_jogos = args
    t0 = time.time()
    random.seed(seed)
    agentes = []
    for nome, espec in list(ADVERSARIOS.items()) + list(VERSOES.items()):
        try:
            agentes.append((nome, Cronometro(criar(espec))))
        except Exception as e:     # por exemplo, a rede sem torch: joga sem esse adversário
            print(f"[aviso] sem agente {nome}: {e}", flush=True)
    random.Random(seed).shuffle(agentes)          # posições iniciais diferentes em cada jogo
    nomes = [n for n, _ in agentes]
    morte, turnos, history = play_game([a for _, a in agentes], size=tamanho,
                                       max_turns=max_turnos, seed=seed, record=True)
    surv = [turnos + 1 if m is None else m for m in morte]
    r = ranks(surv)
    tempos = {n: a.tempos for n, a in agentes}
    # grava no formato do engine/tournament.py (dá para usar o tools/comparar.py e o ver_jogo)
    with open(os.path.join(pasta_jogos, f"jogo_{seed}.pkl"), "wb") as f:
        pickle.dump({"history": history, "death_turn": morte, "names": nomes, "size": tamanho,
                     "tempos": tempos}, f)
    return seed, dict(zip(nomes, map(float, r))), turnos, time.time() - t0


def ler_jogo(caminho):
    """Lê um jogo gravado: ({nome: rank}, {nome: sobrevivência}, {nome: [tempos]})."""
    with open(caminho, "rb") as f:
        jogo = pickle.load(f)
    turnos = len(jogo["history"]) - 1
    surv = [turnos + 1 if d is None else d for d in jogo["death_turn"]]
    return (dict(zip(jogo["names"], map(float, ranks(surv)))),
            dict(zip(jogo["names"], surv)), jogo.get("tempos", {}))


def intervalo(v):
    """Média e meia-largura do intervalo de confiança a 95% (aproximação normal)."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return v.mean(), float("nan")
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def fmt(seg):
    seg = int(seg)
    return f"{seg // 3600}h{seg % 3600 // 60:02d}m"


# ======================================================================
# PRINCIPAL
# ======================================================================
def correr(args):
    global TAMANHO, JOGOS, MAX_TURNOS

    versoes = VERSOES
    pasta_res = PASTA_RESULTADOS
    if args.teste:   # tudo pequeno, só para ver se o programa funciona
        TAMANHO, JOGOS, MAX_TURNOS = 32, 3, 80
        pasta_res += "_teste"
    pasta_jogos = os.path.join(pasta_res, "jogos")

    if args.reiniciar and os.path.exists(pasta_res):
        shutil.rmtree(pasta_res)
    os.makedirs(pasta_jogos, exist_ok=True)

    # não misturar jogos de listas de versões diferentes
    ficheiro_versoes = os.path.join(pasta_res, "versoes.json")
    descricao = {"versoes": versoes, "adversarios": ADVERSARIOS}
    texto = json.dumps(descricao, sort_keys=True, ensure_ascii=False, indent=1)
    if os.path.exists(ficheiro_versoes):
        with open(ficheiro_versoes, encoding="utf-8") as f:
            if f.read() != texto:
                raise SystemExit("As versões ou os adversários mudaram desde a última corrida.\n"
                                 "Para começar de novo: python -m experiencias.super_ablacao --reiniciar")
    else:
        with open(ficheiro_versoes, "w", encoding="utf-8") as f:
            f.write(texto)

    assert "base" in versoes, "as versões têm de ter uma 'base'"
    print(f"{len(versoes)} versões: {', '.join(versoes)}")
    print(f"adversários: {', '.join(ADVERSARIOS)}")
    print(f"tabuleiro {TAMANHO}x{TAMANHO} | {JOGOS} jogos | {PROCESSOS} processos")

    seeds = [SEED_INICIAL + j for j in range(JOGOS)]
    por_fazer = [s for s in seeds if not os.path.exists(os.path.join(pasta_jogos, f"jogo_{s}.pkl"))]
    if len(por_fazer) < len(seeds):
        print(f"[retomar] {len(seeds) - len(por_fazer)} jogos já feitos, faltam {len(por_fazer)}")

    t0 = time.time()
    if por_fazer:
        tarefas = [(s, TAMANHO, MAX_TURNOS, pasta_jogos) for s in por_fazer]
        with Pool(PROCESSOS) as pool:
            for i, (seed, rk, turnos, dur) in enumerate(pool.imap_unordered(jogar, tarefas), 1):
                dec = time.time() - t0
                eta = dec / i * (len(por_fazer) - i)
                melhor = min((rk[n], n) for n in versoes if n in rk)[1]
                print(f"  jogo {i}/{len(por_fazer)} seed {seed} | {turnos} turnos | {dur:.0f}s | "
                      f"melhor versão: {melhor} | decorrido {fmt(dec)} | falta ~{fmt(eta)}", flush=True)

    # ---------------- análise ----------------
    jogos = [ler_jogo(os.path.join(pasta_jogos, f"jogo_{s}.pkl")) for s in seeds]
    jogos = [j for j in jogos if all(n in j[0] for n in versoes)]
    n = len(jogos)
    if n == 0:
        raise SystemExit("Não há jogos com todas as versões. Corre com --reiniciar.")

    linhas = []
    for v in list(versoes) + [a for a in ADVERSARIOS if all(a in j[0] for j in jogos)]:
        rk = [j[0][v] for j in jogos]
        sv = [j[1][v] for j in jogos]
        tempos = [t for j in jogos for t in j[2].get(v, [])]
        extra = {}
        if v in versoes:
            # diferença emparelhada: rank da base - rank desta versão (positivo = melhor do que a base)
            dif = [j[0]["base"] - j[0][v] for j in jogos]
            dmedia, dic = intervalo(dif)
            extra.update(Vs_base=round(dmedia, 2), Vs_base_IC95=round(dic, 2),
                         Melhor_que_base=sum(d > 0 for d in dif), Pior_que_base=sum(d < 0 for d in dif))
        else:
            extra["Tipo"] = "adversário"
        if tempos:
            extra.update(Tempo_medio_ms=round(1000 * float(np.mean(tempos)), 1),
                         Tempo_max_ms=round(1000 * max(tempos), 1),
                         Jogadas_acima_do_limite=sum(t > LIMITE_OFICIAL for t in tempos))
        linhas.append(resumo(v, rk, sv, **extra))
    linhas.sort(key=lambda l: (l.get("Tipo", "") == "adversário", l["Classificacao_media"]))

    print(f"\n=== RESULTADOS ({n} jogos, rank médio: menor = melhor) ===")
    print("  'vs base' = posições à frente da base, em média (positivo = melhor do que a base)")
    for l in linhas:
        if l.get("Tipo") == "adversário":
            veredito = "(adversário)"
        elif l["Agente"] == "base":
            veredito = "(referência)"
        else:
            lo, hi = l["Vs_base"] - l["Vs_base_IC95"], l["Vs_base"] + l["Vs_base_IC95"]
            veredito = "MELHOR" if lo > 0 else "PIOR" if hi < 0 else "sem diferença clara"
        vs = (f"vs base {l['Vs_base']:+.2f} ± {l['Vs_base_IC95']:.2f} | "
              if "Vs_base" in l else " " * 26)
        tempo = (f"tempo máx {l['Tempo_max_ms']:6.0f} ms ({l['Jogadas_acima_do_limite']} acima de "
                 f"{LIMITE_OFICIAL} s)" if "Tempo_max_ms" in l else "")
        print(f"  {l['Agente']:20} rank {l['Classificacao_media']:5.2f} ± {l['IC95']:.2f} | "
              f"{vs}{veredito:20} | {tempo}")

    ficheiro_csv = os.path.join(pasta_res, "resumo.csv")
    gravar_csv(ficheiro_csv, linhas)
    print(f"\nTabela guardada em {ficheiro_csv} | jogos em {pasta_jogos} | {fmt(time.time() - t0)}")


if __name__ == "__main__":   # obrigatório para o multiprocessing funcionar (Windows/Mac)
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", action="store_true")
    ap.add_argument("--reiniciar", action="store_true")
    correr(ap.parse_args())