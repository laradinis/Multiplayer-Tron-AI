"""Formato comum dos resultados das experiências.

Todas as experiências gravam em results/<experiência>/ (ou results/<experiência>_teste/
no modo --teste) e o resumo de cada uma começa pelas mesmas colunas (COLUNAS), para as
tabelas e os gráficos do relatório se fazerem da mesma maneira. Cada experiência pode
acrescentar colunas suas a seguir a estas.
"""
import csv
import math
import os

COLUNAS = ["Agente", "Jogos", "Vitorias", "Taxa_vitoria_%",
           "Classificacao_media", "IC95", "Sobrevivencia_media"]


def pasta(experiencia, teste=False):
    """Pasta dos resultados de uma experiência (criada se não existir)."""
    caminho = os.path.join("results", experiencia + ("_teste" if teste else ""))
    os.makedirs(caminho, exist_ok=True)
    return caminho


def resumo(agente, ranks, sobrevivencias=None, ic95=None, **extra):
    """Uma linha do resumo a partir dos ranks (1 = melhor) de um agente em cada jogo.
    ic95: meia-largura do intervalo de confiança; se não for dada, usa a aproximação normal.
    extra: colunas próprias da experiência (ficam depois das COLUNAS)."""
    n = len(ranks)
    media = sum(ranks) / n
    if ic95 is None:
        variancia = sum((r - media) ** 2 for r in ranks) / max(1, n - 1)
        ic95 = 1.96 * math.sqrt(variancia / n)
    vitorias = sum(1 for r in ranks if r == 1)
    linha = {
        "Agente": agente,
        "Jogos": n,
        "Vitorias": vitorias,
        "Taxa_vitoria_%": round(vitorias / n * 100, 2),
        "Classificacao_media": round(media, 2),
        "IC95": round(ic95, 2),
        "Sobrevivencia_media": round(sum(sobrevivencias) / len(sobrevivencias), 1) if sobrevivencias else "",
    }
    linha.update(extra)
    return linha


def gravar_csv(caminho, linhas):
    """Grava as linhas num CSV (separador ';', abre bem no Excel): primeiro as COLUNAS,
    depois as colunas extra pela ordem em que aparecem."""
    colunas = list(COLUNAS)
    for linha in linhas:
        for chave in linha:
            if chave not in colunas:
                colunas.append(chave)
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=colunas, delimiter=";", restval="")
        w.writeheader()
        w.writerows(linhas)
