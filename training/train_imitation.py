"""Treina a TronNet por imitação.

Aceita várias pastas/ficheiros de dados (todas as rondas do DAgger juntas):
  python -m training.train_imitation --data data/v2_ronda1 data/v2_ronda2 --out models/v3.pt --epochs 15
Se os dados tiverem features globais (G), a rede usa-as automaticamente.
Se tiverem pesos (w, de training/dados_jogos.py), cada exemplo conta conforme o seu peso.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import glob
import time
import numpy as np
import torch
import torch.nn.functional as F

from training.model import TronNet

# índices das features globais de left e right (para espelhar: trocam de lugar)
LEFT_G = slice(4, 8)
RIGHT_G = slice(8, 12)


def list_files(paths):
    """Aceita ficheiros .npz e pastas com .npz lá dentro."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.npz")))
        else:
            files.append(p)
    return files


def load_data(paths):
    """Lê e junta todos os ficheiros. G é None se os dados não tiverem features globais."""
    X, G, ym, yv, it, W = [], [], [], [], [], []
    for f in list_files(paths):
        d = np.load(f)
        X.append(d["X"]); ym.append(d["y_move"]); yv.append(d["y_value"]); it.append(d["is_teacher"])
        # peso de cada exemplo (dados de training/dados_jogos.py); sem pesos = todos 1
        W.append(d["w"] if "w" in d.files else np.ones(len(d["y_move"]), dtype=np.float32))
        if "G" in d.files:
            G.append(d["G"])
    G = np.concatenate(G) if G and len(G) == len(X) else None
    print(f"{len(X)} ficheiros lidos")
    return np.concatenate(X), G, np.concatenate(ym), np.concatenate(yv), np.concatenate(it), np.concatenate(W)


def split(n, val_frac, rng):
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    return idx[n_val:], idx[:n_val]


def class_weights(y_move):
    counts = np.bincount(y_move, minlength=3).astype(np.float64)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def mirror(x, g, y):
    """Espelha a janela, troca left <-> right no rótulo e nas features globais."""
    x = torch.flip(x, dims=[3])
    y = y.clone()
    left = y == 1
    right = y == 2
    y[left] = 2
    y[right] = 1
    if g is not None:
        g = g.clone()
        g_left = g[:, LEFT_G].clone()
        g[:, LEFT_G] = g[:, RIGHT_G]
        g[:, RIGHT_G] = g_left
    return x, g, y


def make_batch(X, G, y_move, y_value, is_teacher, W, idx, device, augment):
    x = torch.from_numpy(X[idx]).to(device).float()
    g = torch.from_numpy(G[idx]).to(device) if G is not None else None
    ym = torch.from_numpy(y_move[idx]).to(device)
    yv = torch.from_numpy(y_value[idx]).to(device)
    mt = torch.from_numpy(is_teacher[idx]).to(device).float()
    w = torch.from_numpy(W[idx]).to(device).float()

    if augment:
        flip = torch.rand(len(idx), device=device) < 0.5
        xf, gf, ymf = mirror(x[flip], g[flip] if g is not None else None, ym[flip])
        x[flip] = xf
        ym[flip] = ymf
        if g is not None:
            g[flip] = gf
    return x, g, ym, yv, mt, w


def compute_loss(net, x, g, ym, yv, mt, w, weights, value_weight):
    logits, value = net(x, g)
    # cada exemplo conta conforme o seu peso w (jogadas de quem ficou melhor pesam mais)
    # (sem pesos, w = 1 e isto dá exatamente o mesmo que o cross_entropy normal com weight=weights)
    per_example = F.cross_entropy(logits, ym, weight=weights, reduction="none")
    policy_loss = (per_example * w).sum() / (weights[ym] * w).sum().clamp(min=1e-6)
    value_err = (value - yv) ** 2
    value_loss = (value_err * mt).sum() / mt.sum().clamp(min=1)
    loss = policy_loss + value_weight * value_loss
    return loss, policy_loss, value_loss, logits


@torch.no_grad()
def evaluate(net, X, G, y_move, y_value, is_teacher, W, idx, device, weights, value_weight, batch_size):
    net.eval()
    correct = np.zeros(3)
    total = np.zeros(3)
    policy_sum = value_sum = 0.0
    n_batches = 0
    for start in range(0, len(idx), batch_size):
        b = idx[start:start + batch_size]
        x, g, ym, yv, mt, w = make_batch(X, G, y_move, y_value, is_teacher, W, b, device, augment=False)
        _, p, v, logits = compute_loss(net, x, g, ym, yv, mt, w, weights, value_weight)
        pred = logits.argmax(1)
        for c in range(3):
            mask = ym == c
            total[c] += mask.sum().item()
            correct[c] += (pred[mask] == c).sum().item()
        policy_sum += p.item()
        value_sum += v.item()
        n_batches += 1
    net.train()
    return policy_sum / n_batches, value_sum / n_batches, correct.sum() / total.sum(), correct / np.maximum(total, 1)


def train(data_paths, out_path, epochs=15, batch_size=256, lr=1e-3,
          val_frac=0.1, value_weight=1.0, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X, G, y_move, y_value, is_teacher, W = load_data(data_paths)
    n_global = 0 if G is None else G.shape[1]
    train_idx, val_idx = split(len(X), val_frac, rng)
    weights = class_weights(y_move[train_idx]).to(device)
    print(f"{len(train_idx)} treino, {len(val_idx)} validação, features globais: {n_global}, dispositivo: {device}")

    net = TronNet(n_global=n_global).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        order = rng.permutation(train_idx)
        for start in range(0, len(order), batch_size):
            b = order[start:start + batch_size]
            x, g, ym, yv, mt, w = make_batch(X, G, y_move, y_value, is_teacher, W, b, device, augment=True)
            loss, _, _, _ = compute_loss(net, x, g, ym, yv, mt, w, weights, value_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        pl, vl, acc, per_class = evaluate(net, X, G, y_move, y_value, is_teacher, W, val_idx,
                                          device, weights, value_weight, batch_size)
        total_val = pl + value_weight * vl
        mark = ""
        if total_val < best_val:
            best_val = total_val
            # guardamos também n_global, para o agente saber que rede construir
            torch.save({"n_global": n_global, "state_dict": net.state_dict()}, out_path)
            mark = "  <- guardado"
        print(f"época {epoch:2d} | policy {pl:.3f} | valor {vl:.3f} | acerto {acc:.1%} "
              f"(fwd {per_class[0]:.0%} left {per_class[1]:.0%} right {per_class[2]:.0%}) "
              f"| {time.time() - t0:.0f}s{mark}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="ficheiros .npz e/ou pastas")
    ap.add_argument("--out", default="models/imitation.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--value_weight", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    train(a.data, a.out, a.epochs, a.batch, a.lr, a.val, a.value_weight)