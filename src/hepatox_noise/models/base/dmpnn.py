"""D-MPNN: спрямована мережа передачі повідомлень на молекулярному графі (п. 2.2.1).

Реалізація повторює схему Chemprop [12] (повідомлення на спрямованих зв'язках,
віднімання оберненого повідомлення, агрегація в атомні та молекулярні вектори),
але є самодостатньою на PyTorch — це дає прямий доступ до повної траєкторії
прогнозів за епохами, потрібної для третього блоку ознак (п. 2.3.2).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...data.representations import ATOM_FDIM, BOND_FDIM, MolGraph
from .interface import BaseModel, FoldResult


class BatchMolGraph:
    """Об'єднання кількох молекулярних графів в один набір тензорів (індекс 0 — padding)."""

    def __init__(self, graphs: list[MolGraph], mol_idx: np.ndarray):
        self.mol_idx = np.asarray(mol_idx)
        f_atoms = [[0.0] * ATOM_FDIM]
        f_bonds = [[0.0] * (ATOM_FDIM + BOND_FDIM)]
        a2b: list[list[int]] = [[]]
        b2a = [0]
        b2rev = [0]
        self.a_scope: list[tuple[int, int]] = []
        for g in graphs:
            n_a, n_b = len(f_atoms), len(f_bonds)
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)
            for bonds in g.a2b:
                a2b.append([b + n_b - 1 for b in bonds])
            b2a.extend([a + n_a - 1 for a in g.b2a])
            b2rev.extend([b + n_b - 1 for b in g.b2rev])
            self.a_scope.append((n_a, g.n_atoms))
        max_nb = max(1, max(len(x) for x in a2b))
        self.f_atoms = torch.tensor(f_atoms, dtype=torch.float32)
        self.f_bonds = torch.tensor(f_bonds, dtype=torch.float32)
        self.a2b = torch.tensor([x + [0] * (max_nb - len(x)) for x in a2b], dtype=torch.long)
        self.b2a = torch.tensor(b2a, dtype=torch.long)
        self.b2rev = torch.tensor(b2rev, dtype=torch.long)

    @property
    def n_mols(self) -> int:
        return len(self.a_scope)


def build_batches(graphs: list[MolGraph], batch_size: int, seed: int = 0) -> list[BatchMolGraph]:
    """Фіксоване розбиття набору на батчі (обчислюється один раз на набір і кешується).

    Між епохами перемішується лише порядок батчів, а не їх склад — це дозволяє
    повторно використовувати вже побудовані тензори графів для всіх зашумлених
    копій набору та всіх фолд, що критично для обсягу обчислень.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(graphs))
    return [BatchMolGraph([graphs[i] for i in order[s:s + batch_size]], order[s:s + batch_size])
            for s in range(0, len(order), batch_size)]


class DMPNNEncoder(nn.Module):
    def __init__(self, hidden: int = 128, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        self.depth = depth
        self.W_i = nn.Linear(ATOM_FDIM + BOND_FDIM, hidden, bias=False)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(ATOM_FDIM + hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, b: BatchMolGraph) -> torch.Tensor:
        h0 = F.relu(self.W_i(b.f_bonds))
        h = h0
        for _ in range(self.depth - 1):
            nei = h[b.a2b]                       # (n_atoms, max_nb, hidden)
            a_msg = nei.sum(dim=1)               # агрегація вхідних повідомлень атома
            rev = h[b.b2rev]
            msg = a_msg[b.b2a] - rev             # спрямованість: без «відлуння» назад
            h = self.dropout(F.relu(h0 + self.W_h(msg)))
        nei = h[b.a2b]
        a_msg = nei.sum(dim=1)
        atom_h = self.dropout(F.relu(self.W_o(torch.cat([b.f_atoms, a_msg], dim=1))))
        mols = [atom_h[start:start + size].mean(dim=0) for start, size in b.a_scope]
        return torch.stack(mols)


class DMPNNNet(nn.Module):
    def __init__(self, hidden: int = 128, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        self.enc = DMPNNEncoder(hidden, depth, dropout)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, b: BatchMolGraph) -> torch.Tensor:
        return self.ffn(self.enc(b)).squeeze(-1)


class DMPNNModel(BaseModel):
    """Джерело ознак динаміки навчання та модель із графовим індуктивним зміщенням."""

    name = 'dmpnn'
    is_iterative = True

    def fit_fold(self, bundle, y, train_idx, val_idx) -> FoldResult:
        c = self.cfg.ensemble['dmpnn']
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        n = len(y)
        # Пакети графів належать цій моделі, а не наборові даних, тому їх
        # збирає вона сама й кешує на час життя набору. Параметри беруться з
        # полів набору — ті самі значення, що раніше писалися в його
        # приватний кеш ззовні.
        bs, bseed = int(bundle.batch_size), int(bundle.batch_seed)
        batches = bundle.memo(('dmpnn_batches', bs, bseed),
                              lambda: build_batches(bundle.graphs, bs, bseed))
        yt = torch.tensor(y, dtype=torch.float32)
        is_train = np.zeros(n, dtype=bool)
        is_train[train_idx] = True
        is_val = np.zeros(n, dtype=bool)
        is_val[val_idx] = True

        net = DMPNNNet(int(c['hidden']), int(c['depth']), float(c['dropout']))
        opt = torch.optim.Adam(net.parameters(), lr=float(c['lr']))
        # зважування класів за спостережуваними мітками
        pos = max(float(y[train_idx].sum()), 1.0)
        neg = max(float(len(train_idx) - y[train_idx].sum()), 1.0)
        pos_weight = torch.tensor(neg / pos)

        epochs = int(c['epochs'])
        traj = np.zeros((epochs, n), dtype=np.float32)
        val_curve = np.zeros(epochs, dtype=np.float32)
        train_curve = np.zeros(epochs, dtype=np.float32)
        rng = np.random.default_rng(self.seed)

        for ep in range(epochs):
            net.train()
            for bi in rng.permutation(len(batches)):
                b = batches[bi]
                sel = is_train[b.mol_idx]
                if not sel.any():
                    continue
                logits = net(b)
                m = torch.tensor(sel)
                loss = F.binary_cross_entropy_with_logits(
                    logits[m], yt[b.mol_idx][m], pos_weight=pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                for b in batches:
                    traj[ep, b.mol_idx] = torch.sigmoid(net(b)).numpy()
            p = np.clip(traj[ep], 1e-6, 1 - 1e-6)
            bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            val_curve[ep] = float(bce[is_val].mean())
            train_curve[ep] = float(bce[is_train].mean())

        return FoldResult(val_idx=val_idx, val_prob=traj[-1, val_idx], train_idx=train_idx,
                          train_prob=traj[-1, train_idx], traj=traj,
                          val_loss_curve=val_curve, train_loss_curve=train_curve)
