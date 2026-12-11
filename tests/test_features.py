import os
import sys

# permite correr com o ▶ do VS Code: acrescenta a raiz do projeto ao caminho
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tron import features
from tron.features import encode, window
from tron.geometry import step

R = features.R


# ---------- window ----------
features.R = 1                                  # janela 3x3 para ser fácil de verificar à mão
g = np.arange(25).reshape(5, 5)
assert window(g, 2, 2).tolist() == [[6, 7, 8], [11, 12, 13], [16, 17, 18]]     # no meio
assert window(g, 0, 0).tolist() == [[24, 20, 21], [4, 0, 1], [9, 5, 6]]        # no canto (wrap)
assert window(g, 4, 4).tolist() == [[18, 19, 15], [23, 24, 20], [3, 4, 0]]     # no canto oposto
features.R = R                                  # repor o raio original


# ---------- encode: forma e tipo ----------
rng = np.random.default_rng(0)
board = (rng.random((128, 128)) < 0.3).astype(np.int8)
x = encode(board, (40, 70, "north"), [])
assert x.shape == (3, 2 * R + 1, 2 * R + 1)
assert x.dtype == np.float32


# ---------- encode: rotação ----------
# depois de rodar, a frente fica em cima, a esquerda à esquerda e a direita à direita,
# seja qual for a direção e mesmo junto às bordas
for d in ("north", "east", "south", "west"):
    for pos in [(40, 70, d), (0, 0, d), (127, 5, d), (64, 127, d)]:
        x = encode(board, pos, [])
        expected = {"forward": (R - 1, R), "left": (R, R - 1), "right": (R, R + 1)}
        for move, (wr, wc) in expected.items():
            r, c, _ = step(*pos, move, board.shape)
            assert x[0, wr, wc] == board[r, c], (pos, move)
        # o centro da janela é a minha própria célula
        assert x[0, R, R] == board[pos[0], pos[1]], pos


# ---------- encode: cabeças e perigo ----------
b = np.zeros((128, 128), dtype=np.int8)

# adversário 5 células à minha frente, a vir na minha direção
x = encode(b, (50, 50, "north"), [(45, 50, "south")])
assert x[1, R - 5, R] == 1                      # a cabeça dele
assert x[2, R - 4, R] == 1                      # forward dele -> perigo
assert x[2, R - 5, R - 1] == 1                  # as viragens dele também
assert x[2, R - 5, R + 1] == 1
assert x[1].sum() == 1 and x[2].sum() == 3

# o mesmo adversário, mas agora estou virado ao contrário: aparece atrás de mim
x = encode(b, (50, 50, "south"), [(45, 50, "south")])
assert x[1, R + 5, R] == 1

# célula ocupada não conta como perigo
b2 = b.copy()
b2[46, 50] = 1                                  # bloqueia o forward do adversário
x = encode(b2, (50, 50, "north"), [(45, 50, "south")])
assert x[2, R - 4, R] == 0
assert x[2].sum() == 2

# adversário fora da janela não aparece
x = encode(b, (50, 50, "north"), [(50 + R + 5, 50, "east")])
assert x[1].sum() == 0


print("tudo ok")