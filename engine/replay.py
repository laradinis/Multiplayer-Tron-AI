"""Visualizador de jogos Tron gravados com play_game(..., record=True).

Controlos:
  ESPAÇO      play / pausa
  ← / →       recuar / avançar um turno
  ↑ / ↓       mais rápido / mais lento
  HOME / END  início / fim
  T           mudar para o tema seguinte
  1 a 5       escolher um tema diretamente (pixel, noir, paper, neon, blueprint)
  clique      na barra de tempo para saltar para esse turno
  ESC         sair
"""
import pygame


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------------ temas
# style: "lines" (rasto como linha contínua) ou "cells" (quadrados com espaço)
THEMES = {
    "noir": dict(
        bg="#0b0d12", panel="#0b0d12", divider="#1c2029", text="#e6e8ee", muted="#5d6475",
        track="#1c2029", style="lines", width=0.55, grid=None, glow=False, head="ring",
        palette=["#4cc9f0", "#f72585", "#b5e48c", "#ffd166", "#9d4edd", "#ff8c42",
                 "#06d6a0", "#4361ee", "#ef476f", "#80ffdb", "#f4a261", "#c77dff",
                 "#caffbf", "#ffafcc", "#90e0ef", "#e9c46a", "#e0aaff"]),
    "paper": dict(
        bg="#f6f4ef", panel="#f6f4ef", divider="#e2ded4", text="#1f2328", muted="#8a8f98",
        track="#e2ded4", style="lines", width=0.55, grid=None, glow=False, head="dot",
        palette=["#2a6f97", "#c44536", "#5b8e3e", "#d89a1d", "#6c4f9c", "#e07a2f",
                 "#2a9d8f", "#3d5a80", "#b5485d", "#4f772d", "#8d6e63", "#7b6d8d",
                 "#c9772b", "#577590", "#9c6644", "#43aa8b", "#8f2d56"]),
    "neon": dict(
        bg="#000000", panel="#05060a", divider="#14161f", text="#f1f5ff", muted="#5a6080",
        track="#14161f", style="lines", width=0.35, grid=None, glow=True, head="dot",
        palette=["#00f0ff", "#ff2bd6", "#39ff14", "#fff01f", "#bf5af2", "#ff6b00",
                 "#00ff9f", "#2979ff", "#ff1744", "#1de9b6", "#ffab40", "#b388ff",
                 "#c6ff00", "#ff80ab", "#40c4ff", "#ff9100", "#ea80fc"]),
    "blueprint": dict(
        bg="#0f2a44", panel="#0c2238", divider="#1d3d5e", text="#e8f1fb", muted="#7d9cbc",
        track="#1d3d5e", style="lines", width=0.45, grid="#16354f", glow=False, head="ring",
        palette=["#ffffff", "#ffd166", "#8ecae6", "#ff9e80", "#b9fbc0", "#cdb4db",
                 "#ffc8dd", "#a2d2ff", "#fde68a", "#99f6e4", "#fbcfe8", "#c7d2fe",
                 "#fed7aa", "#bbf7d0", "#e9d5ff", "#fecaca", "#bae6fd"]),
    "pixel": dict(
        bg="#121417", panel="#121417", divider="#22262c", text="#e8e6e3", muted="#6b7078",
        track="#22262c", style="cells", width=0.8, grid=None, glow=False, head="square",
        palette=["#7fb7be", "#d36060", "#a3be8c", "#ebcb8b", "#b48ead", "#d08770",
                 "#88c0d0", "#5e81ac", "#bf616a", "#8fbcbb", "#e5a46b", "#a48fc6",
                 "#c3d88a", "#e0a3b5", "#81a1c1", "#d9b779", "#c49ac9"]),
}
THEME_ORDER = ["pixel", "noir", "paper", "neon", "blueprint"]

BOARD_PX = 768
PANEL_W = 300
PAD = 24
SPEEDS = [1, 2, 5, 10, 20, 40, 80]


class Viewer:
    def __init__(self, history, death_turn, size, names=None, theme="pixel"):
        self.history = history
        self.death_turn = death_turn
        self.size = size
        self.n = len(history[0])
        self.last = len(history) - 1
        self.names = names or [f"Rider {i + 1}" for i in range(self.n)]
        self.cell = BOARD_PX / size

        turns = self.last
        self.surv = [turns + 1 if d is None else d for d in death_turn]
        self.ranks = [sum(x > s for x in self.surv) + (sum(x == s for x in self.surv) + 1) / 2
                      for s in self.surv]

        pygame.init()
        pygame.display.set_caption("Tron")
        self.screen = pygame.display.set_mode((BOARD_PX + PANEL_W, BOARD_PX))
        fam = "segoeui,helveticaneue,helvetica,arial,dejavusans"
        self.f_small = pygame.font.SysFont(fam, 14)
        self.f_med = pygame.font.SysFont(fam, 16)
        self.f_big = pygame.font.SysFont(fam, 40)

        self.t = 0
        self.playing = True
        self.speed_i = 3
        self.set_theme(theme)

    # -------------------------------------------------------------- tema
    def set_theme(self, name):
        self.theme_name = name
        th = THEMES[name]
        self.th = {k: hex2rgb(v) if isinstance(v, str) and v.startswith("#") else v
                   for k, v in th.items()}
        self.colors = [hex2rgb(c) for c in th["palette"]]
        self.trails = pygame.Surface((BOARD_PX, BOARD_PX), pygame.SRCALPHA)
        self.drawn = -1 # até que turno os rastos estão desenhados

    def center(self, r, c):
        return (c + 0.5) * self.cell, (r + 0.5) * self.cell

    # ------------------------------------------- rastos (desenho incremental)
    def _draw_step(self, k):
        """Acrescenta à camada de rastos o que aconteceu no turno k."""
        w = max(1, round(self.cell * self.th["width"]))
        for i in range(self.n):
            if self.surv[i] < k and self.death_turn[i] is not None:
                continue # já estava morto
            r, c, _ = self.history[k][i]
            col = self.colors[i]
            if self.th["style"] == "cells" or k == 0:
                g = (self.cell - w) / 2
                rect = (c * self.cell + g, r * self.cell + g, w, w)
                pygame.draw.rect(self.trails, col, rect, border_radius=max(0, w // 4))
                if self.th["style"] == "cells":
                    continue
            if k == 0:
                continue
            pr, pc, _ = self.history[k - 1][i]
            if abs(pr - r) <= 1 and abs(pc - c) <= 1: # passo normal (sem wrap)
                # segmento como retângulo de centro a centro: cantos limpos, sem falhas
                (ax, ay), (bx, by) = self.center(pr, pc), self.center(r, c)
                x1, y1 = round(min(ax, bx) - w / 2), round(min(ay, by) - w / 2)
                x2, y2 = round(max(ax, bx) + w / 2), round(max(ay, by) + w / 2)
                pygame.draw.rect(self.trails, col, (x1, y1, x2 - x1, y2 - y1))
            else: # atravessou a borda
                x, y = self.center(r, c)
                pygame.draw.rect(self.trails, col, (round(x - w / 2), round(y - w / 2), w, w))

    def _sync_trails(self):
        if self.t < self.drawn: # andou para trás: redesenhar do zero
            self.trails.fill((0, 0, 0, 0))
            self.drawn = -1
        for k in range(self.drawn + 1, self.t + 1):
            self._draw_step(k)
        self.drawn = self.t

    # ------------------------------------------------------------- desenho
    def draw_board(self):
        th = self.th
        self.screen.fill(th["bg"], (0, 0, BOARD_PX, BOARD_PX))
        if th["grid"]:
            step = self.cell * 8
            for k in range(int(BOARD_PX / step) + 1):
                p = round(k * step)
                pygame.draw.line(self.screen, th["grid"], (p, 0), (p, BOARD_PX))
                pygame.draw.line(self.screen, th["grid"], (0, p), (BOARD_PX, p))
        self._sync_trails()
        self.screen.blit(self.trails, (0, 0))
        if th["glow"]: # brilho = rastos desfocados somados por cima
            small = pygame.transform.smoothscale(self.trails, (BOARD_PX // 6, BOARD_PX // 6))
            blur = pygame.transform.smoothscale(small, (BOARD_PX, BOARD_PX))
            self.screen.blit(blur, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        hr = max(3, self.cell * 0.9)
        for i, (r, c, _) in enumerate(self.history[self.t]):
            x, y = self.center(r, c)
            dead = self.death_turn[i] is not None and self.death_turn[i] <= self.t
            if dead:
                k = max(3, self.cell * 0.7)
                pygame.draw.line(self.screen, th["muted"], (x - k, y - k), (x + k, y + k), 2)
                pygame.draw.line(self.screen, th["muted"], (x - k, y + k), (x + k, y - k), 2)
                continue
            col = self.colors[i]
            if th["glow"]:
                for rad, a in ((hr * 3, 30), (hr * 2, 60)):
                    s = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                    pygame.draw.circle(s, col + (a,), (rad, rad), rad)
                    self.screen.blit(s, (x - rad, y - rad))
            if th["head"] == "ring":
                pygame.draw.circle(self.screen, th["bg"], (x, y), hr + 2)
                pygame.draw.circle(self.screen, col, (x, y), hr + 2, 2)
                pygame.draw.circle(self.screen, col, (x, y), hr * 0.45)
            elif th["head"] == "square":
                s = hr * 1.6
                pygame.draw.rect(self.screen, th["text"], (x - s / 2, y - s / 2, s, s), border_radius=2)
            else:
                pygame.draw.circle(self.screen, col, (x, y), hr)
                pygame.draw.circle(self.screen, th["bg"], (x, y), hr * 0.4)

    def draw_panel(self):
        th = self.th
        x0 = BOARD_PX
        self.screen.fill(th["panel"], (x0, 0, PANEL_W, BOARD_PX))
        pygame.draw.line(self.screen, th["divider"], (x0, 0), (x0, BOARD_PX))
        x = x0 + PAD

        def text(s, font, col, pos):
            self.screen.blit(font.render(s, True, col), pos)

        text("TURNO", self.f_small, th["muted"], (x, PAD))
        text(str(self.t), self.f_big, th["text"], (x, PAD + 16))
        text(f"/ {self.last}", self.f_med, th["muted"],
             (x + self.f_big.size(str(self.t))[0] + 8, PAD + 38))

        # barra de tempo (clicável)
        self.bar = pygame.Rect(x, PAD + 76, PANEL_W - 2 * PAD, 4)
        pygame.draw.rect(self.screen, th["track"], self.bar, border_radius=2)
        done = self.bar.copy()
        done.width = int(self.bar.width * self.t / max(1, self.last))
        pygame.draw.rect(self.screen, th["text"], done, border_radius=2)

        alive = sum(1 for d in self.death_turn if d is None or d > self.t)
        state = "a reproduzir" if self.playing else "em pausa"
        text(f"{alive} de {self.n} vivos", self.f_small, th["muted"], (x, PAD + 92))
        sp = f"{state} · {SPEEDS[self.speed_i]}×"
        text(sp, self.f_small, th["muted"], (x0 + PANEL_W - PAD - self.f_small.size(sp)[0], PAD + 92))

        # lista de riders
        y = PAD + 132
        pygame.draw.line(self.screen, th["divider"], (x, y - 12), (x0 + PANEL_W - PAD, y - 12))
        for i in sorted(range(self.n), key=lambda i: self.ranks[i]):
            dead = self.death_turn[i] is not None and self.death_turn[i] <= self.t
            col = th["muted"] if dead else th["text"]
            dot = self.colors[i] if not dead else th["divider"]
            pygame.draw.circle(self.screen, dot, (x + 5, y + 9), 5)
            if dead:
                pygame.draw.circle(self.screen, self.colors[i], (x + 5, y + 9), 5, 1)
            text(self.names[i][:16], self.f_med, col, (x + 18, y))
            right = f"#{self.ranks[i]:g}" if self.t == self.last else (f"† {self.death_turn[i]}" if dead else "")
            text(right, self.f_small, th["muted"],
                 (x0 + PANEL_W - PAD - self.f_small.size(right)[0], y + 2))
            y += 26

        # tema atual + atalhos
        label = f"tema: {self.theme_name}  ({THEME_ORDER.index(self.theme_name) + 1}/{len(THEME_ORDER)})"
        text(label, self.f_small, th["text"], (x, BOARD_PX - PAD - 36))
        text("espaço · ←→ · ↑↓ · T ou 1-5 tema", self.f_small, th["muted"], (x, BOARD_PX - PAD - 14))

    def draw(self):
        self.draw_board()
        self.draw_panel()

    # --------------------------------------------------------------- ciclo
    def handle(self, ev):
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.KEYDOWN:
            k = ev.key
            if k == pygame.K_ESCAPE:
                return False
            if k == pygame.K_SPACE:
                if self.t == self.last:
                    self.t = 0
                self.playing = not self.playing
            elif k == pygame.K_RIGHT:
                self.playing, self.t = False, min(self.last, self.t + 1)
            elif k == pygame.K_LEFT:
                self.playing, self.t = False, max(0, self.t - 1)
            elif k == pygame.K_UP:
                self.speed_i = min(len(SPEEDS) - 1, self.speed_i + 1)
            elif k == pygame.K_DOWN:
                self.speed_i = max(0, self.speed_i - 1)
            elif k == pygame.K_HOME:
                self.t = 0
            elif k == pygame.K_END:
                self.t = self.last
            elif k == pygame.K_t:
                i = THEME_ORDER.index(self.theme_name)
                self.set_theme(THEME_ORDER[(i + 1) % len(THEME_ORDER)])
            elif pygame.K_1 <= k < pygame.K_1 + len(THEME_ORDER):
                self.set_theme(THEME_ORDER[k - pygame.K_1])
        if ev.type == pygame.MOUSEBUTTONDOWN and self.bar.inflate(0, 16).collidepoint(ev.pos):
            frac = (ev.pos[0] - self.bar.x) / self.bar.width
            self.t = int(round(min(1, max(0, frac)) * self.last))
        return True

    def run(self):
        clock = pygame.time.Clock()
        acc = 0.0
        running = True
        self.draw() # cria self.bar antes do primeiro clique
        while running:
            dt = clock.tick(60) / 1000
            for ev in pygame.event.get():
                running = running and self.handle(ev)
            if self.playing:
                acc += dt * SPEEDS[self.speed_i]
                while acc >= 1:
                    acc -= 1
                    self.t = min(self.last, self.t + 1)
                if self.t == self.last:
                    self.playing = False
            self.draw()
            pygame.display.flip()
        pygame.quit()


def show(history, death_turn, size, names=None, theme="pixel"):
    Viewer(history, death_turn, size, names, theme).run()


if __name__ == "__main__":
    import random

    from agents.random_safe import play as random_safe
    from agents.analysis_agents import (
        flood_fill_agent,
        flood_fill_plus_agent,
        flood_fill_plus_plus_agent,
        bfs_agent,
        voronoi_agent,
        voronoi_plus_agent,
        voronoi_plus_plus_agent,
        voronoi_fast_agent,
    )
    from agents.minimax_agent import minimax_agent, VARIANTES
    from agents.mcts_agents import mcts_agent
    from agents.hibrido_agent import hibrido_agent
    from agents.net_agent import play as net_agent
    from agents.super_agent import play as super_agent
    from engine.tron_engine import play_game

    SIZE = 128

    agents = [

        flood_fill_plus_plus_agent,
        bfs_agent,
        random_safe,
        voronoi_plus_plus_agent,
        voronoi_fast_agent,
        VARIANTES["MM1"],
        mcts_agent,
        hibrido_agent,
        net_agent,
        super_agent,
    ]

    names = [

        "Flood Fill++",
        "BFS",
        "Random",
        "Voronoi++",
        "Voronoi rápido",
        "MM1",
        "MCTS",
        "Híbrido",
        "Neural Network",
        "Super Agent",
    ]

    seed = random.randint(0, 1_000_000)
    print("seed:", seed)

    death_turn, turns, history = play_game(
        agents,
        size=SIZE,
        max_turns=20000,
        seed=seed,
        record=True
    )

    show(history, death_turn, SIZE, names=names)