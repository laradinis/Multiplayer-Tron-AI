"""Vê no replay um jogo das corridas oficiais, a partir da transcrição do Moodle.

Uso (a partir da raiz do projeto):
  python -m tools.replay_transcript transcripts/2026-11-12/02.txt
  python -m tools.replay_transcript transcripts/2026-11-12/02.txt --theme neon
  python -m tools.replay_transcript transcripts/2026-11-12/02.txt --info (só o resumo, sem janela)

A transcrição tem as posições iniciais (START) e todas as jogadas (MOVES).
Reconstruímos o jogo com as nossas regras e mostramo-lo no engine/replay.py.
"""
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tron.geometry import step

HEADING = {"N": "north", "E": "east", "S": "south", "W": "west"}


def parse_transcript(path):
    """Lê a transcrição.

    Devolve:
      size -> lado do tabuleiro (ex.: 128)
      teams -> lista de nomes, pela ordem do START
      start -> {equipa: (row, col, direção)}
      moves -> {turno: {equipa: jogada}}
      deaths -> {equipa: (turno, motivo)}
    """
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    size = int(re.search(r"(\d+)x\d+ torus", lines[0]).group(1))

    teams, start, moves, deaths = [], {}, {}, {}
    section = None
    for line in lines:
        if line.startswith("START:"):
            section = "start"
            continue
        if line.startswith("MOVES:"):
            section = "moves"
            continue
        if not line.strip():
            if section == "start":
                section = None
            continue

        if section == "start":
            # " Encurralados 6,91 N"
            name, coords, head = line.split()
            x, y = map(int, coords.split(","))
            teams.append(name)
            start[name] = (y, x, HEADING[head]) # (row, col): y é a linha, x a coluna

        elif section == "moves":
            # "   1 Encurralados forward 205.0  died: self-crash"
            parts = line.split()
            if not parts[0].isdigit(): continue # linhas de aviso
            turn, name, action = int(parts[0]), parts[1], parts[2]
            moves.setdefault(turn, {})[name] = action
            if "died:" in line:
                deaths[name] = (turn, line.split("died:", 1)[1].strip())

    # formato antigo: sem secção START, a posição inicial vem na tabela de resultados
    if not teams:
        for line in lines:
            m = re.match(r"^\S/\S\s+(\S+)\s+.*?\s(\d+),(\d+) ([NESW])\s", line)
            if m:
                name, x, y, head = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
                teams.append(name)
                start[name] = (y, x, HEADING[head])
        teams.sort()

    return size, teams, start, moves, deaths


def rebuild(size, teams, start, moves, deaths):
    """Reconstrói history e death_turn no formato do play_game."""
    positions = [start[t] for t in teams]
    history = [list(positions)]
    death_turn = [deaths[t][0] if t in deaths else None for t in teams]

    last_turn = max(moves) if moves else 0
    for turn in range(1, last_turn + 1):
        for i, team in enumerate(teams):
            move = moves.get(turn, {}).get(team)
            if move is None: # já morto: fica parado
                continue
            r, c, d = positions[i]
            positions[i] = step(r, c, d, move, (size, size))
        history.append(list(positions))
    return history, death_turn


def summary(path, teams, deaths, history):
    print(open(path, encoding="utf-8").read().split("FINAL BOARD")[0].rstrip())
    print(f"\n{len(history) - 1} turnos reconstruídos")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("--theme", default="pixel")
    ap.add_argument("--info", action="store_true")
    a = ap.parse_args()

    size, teams, start, moves, deaths = parse_transcript(a.transcript)
    history, death_turn = rebuild(size, teams, start, moves, deaths)
    summary(a.transcript, teams, deaths, history)

    if not a.info:
        from engine.replay import show
        show(history, death_turn, size, names=teams, theme=a.theme)