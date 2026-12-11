import torch
import torch.nn as nn
import torch.nn.functional as F


class TronNet(nn.Module):
    """Rede com duas saídas: policy (3 jogadas) e valor (-1 a +1).

    Entradas: janela (N, 3, 31, 31) e, se n_global > 0, features globais (N, n_global)
    Saídas:   (policy_logits (N, 3), value (N,))
    n_global=0 dá exatamente a rede antiga (v1).
    """

    def __init__(self, in_channels=3, channels=32, hidden=64, n_global=0):
        super().__init__()
        self.n_global = n_global
        self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        self.reduce = nn.Conv2d(channels, 16, kernel_size=1)
        # a camada densa recebe a janela achatada + as features globais
        self.fc = nn.Linear(16 * 8 * 8 + n_global, hidden)
        self.policy_head = nn.Linear(hidden, 3)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, x, g=None):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.reduce(x))
        x = x.flatten(1)                           # (N, 1024)
        if self.n_global:
            x = torch.cat([x, g], dim=1)           # (N, 1024 + n_global)
        h = F.relu(self.fc(x))
        policy_logits = self.policy_head(h)
        value = torch.tanh(self.value_head(h))
        return policy_logits, value.squeeze(1)


if __name__ == "__main__":
    net = TronNet(n_global=14)
    p, v = net(torch.zeros(5, 3, 31, 31), torch.zeros(5, 14))
    print(p.shape, v.shape, sum(t.numel() for t in net.parameters()), "parâmetros")