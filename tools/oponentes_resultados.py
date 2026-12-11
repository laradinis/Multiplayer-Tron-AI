import glob
import os
from collections import defaultdict


def resultados_por_jogo(pasta="transcripts", dias=None):
    """Lê a tabela de resultados do cabeçalho de cada transcrição.
    Devolve uma lista com uma linha por equipa por jogo:
    {"dia", "jogo", "equipa", "rank", "turnos", "ms_medio", "ms_max", "timeouts", "fim"}.
    Os ficheiros mais antigos têm colunas a mais (territory, start); o cabeçalho diz quais."""
    linhas = []
    for caminho in sorted(glob.glob(f"{pasta}/*/*.txt")):
        dia = os.path.basename(os.path.dirname(caminho))
        if dias is not None and dia not in dias:
            continue
        na_tabela = False
        with open(caminho, encoding="utf-8") as f:
            for linha in f:
                if linha.startswith("board") and "team" in linha: # cabeçalho da tabela
                    na_tabela = True
                    desvio = 1 if "territory" in linha else 0 # coluna extra antes do avg ms
                    fim_de = 8 + desvio + (2 if "start" in linha else 0) # onde começa a coluna 'end'
                    continue
                if na_tabela:
                    if not linha.strip(): # linha vazia: acabou a tabela
                        break
                    p = linha.split()
                    linhas.append({
                        "dia": dia, "jogo": os.path.basename(caminho), "equipa": p[1],
                        "rank": float(p[2]), "turnos": int(p[3]),
                        "ms_medio": float(p[4 + desvio]), "ms_max": float(p[5 + desvio]),
                        "timeouts": int(p[6 + desvio]), "fim": " ".join(p[fim_de:]),
                    })
    return linhas


def resumo(linhas):
    """Imprime, por equipa: rank médio, % de vitórias, turnos médios, tempos e como acaba."""
    por_equipa = defaultdict(list)
    for l in linhas:
        por_equipa[l["equipa"]].append(l)
    print(f"{'equipa':<28}{'jogos':>6}{'rank':>7}{'vit%':>6}{'turnos':>8}{'ms med':>8}{'ms max':>8}{'t/o':>5}"
          f"{'sozinho%':>9}{'noutro%':>8}{'frontal%':>9}")
    for equipa, ls in sorted(por_equipa.items(), key=lambda kv: sum(l["rank"] for l in kv[1]) / len(kv[1])):
        n = len(ls)
        vit = sum(l["rank"] == 1 for l in ls) / n * 100
        sozinho = sum(l["fim"] == "self-crash" for l in ls) / n * 100 # bateu no próprio rasto ou parede
        noutro = sum(l["fim"].startswith("crashed into") for l in ls) / n * 100 # bateu no rasto de outro rider
        frontal = sum(l["fim"].startswith("head-on") for l in ls) / n * 100 # choque frontal
        print(f"{equipa:<28}{n:>6}{sum(l['rank'] for l in ls) / n:>7.2f}{vit:>6.0f}"
              f"{sum(l['turnos'] for l in ls) / n:>8.0f}{sum(l['ms_medio'] for l in ls) / n:>8.0f}"
              f"{max(l['ms_max'] for l in ls):>8.0f}{sum(l['timeouts'] for l in ls):>5}"
              f"{sozinho:>9.0f}{noutro:>8.0f}{frontal:>9.0f}")


if __name__ == "__main__":
    dias = sorted(os.listdir("transcripts"))[-10:] # os últimos 5 dias
    print(f"Dias analisados: {dias[0]} a {dias[-1]}")
    resumo(resultados_por_jogo(dias=dias))