import glob
import os
from tools.replay_transcript import parse_transcript


def jogadas_por_equipa(pasta="transcripts", dias=None):
    """Lê as transcrições e devolve {equipa: [jogadas do jogo 1, jogadas do jogo 2, ...]}.

    Cada lista de jogadas é a sequência de 'forward' / 'left' / 'right' que a equipa fez,
    do primeiro turno até morrer.
    Se 'dias' for uma lista de pastas (por exemplo ['2026-12-01', '2026-12-02']),
    só lê esses dias; se for None, lê todos."""
    resultado = dict()
    for caminho in sorted(glob.glob(f"{pasta}/*/*.txt")):
        dia = os.path.basename(os.path.dirname(caminho)) # nome da pasta do dia
        if dias is not None and dia not in dias: # salta os dias que não interessam
            continue
        size, teams, start, moves, death = parse_transcript(caminho)
        for team in teams:
            sequencia = []
            for turno in sorted(moves):
                if team in moves[turno]:
                    sequencia.append(moves[turno][team])
            resultado.setdefault(team, []).append(sequencia) # junta este jogo à lista da equipa
    return resultado