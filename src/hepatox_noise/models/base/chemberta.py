"""SMILES-трансформер (ChemBERTa) — модель із зовнішнім попереднім знанням (п. 2.2.1).

Проєкт (п. 2.2.1) передбачає трансформер, що **донавчається** на цільовій задачі.
Модуль дає два режими, що реалізують спільний інтерфейс `BaseModel`:

* `ChemBERTaModel` — заморожений кодувальник: вектори представлень обчислюються
  один раз на базовий набір (`data/featurize.py`), а на кожній зашумленій копії
  ітеративно донавчається легка класифікаційна голова. Режим за замовчуванням,
  бо лише він укладається в повний перебір сітки «набір x тип x рівень x
  повторення» на доступному обладнанні (CPU);
* `ChemBERTaFineTuneModel` — донавчання самого трансформера **точно за
  проєктом**: градієнт проходить у тіло моделі, представлення адаптуються до
  цільової задачі. Увімкнення — `ensemble.chemberta.finetune: true`.

Обидва режими дають повну траєкторію прогнозів за епохами, потрібну для
третього блоку поведінкових ознак (п. 2.3.2).

Режими розрізняються ціною, а не правильністю, тому вибір між ними обґрунтовано
не припущенням, а вимірюванням: команда `cmd_chemberta_ablation`
(`analysis/chemberta_ablation.py`) прогоняє обидва режими на одній сітці копій і
порівнює як якість базової моделі, так і — що важливіше для діагностики —
поведінкові ознаки, які з неї постають.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interface import BaseModel, FoldResult


class Head(nn.Module):
    def __init__(self, d_in: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ChemBERTaModel(BaseModel):
    name = 'chemberta'
    is_iterative = True

    def fit_fold(self, bundle, y, train_idx, val_idx) -> FoldResult:
        c = self.cfg.ensemble['chemberta_head']
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        n = len(y)
        X = bundle.emb_std
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)

        net = Head(X.shape[1], int(c['hidden']), float(c['dropout']))
        opt = torch.optim.Adam(net.parameters(), lr=float(c['lr']))
        pos = max(float(y[train_idx].sum()), 1.0)
        neg = max(float(len(train_idx) - y[train_idx].sum()), 1.0)
        pos_weight = torch.tensor(neg / pos)

        epochs, bs = int(c['epochs']), int(c['batch_size'])
        traj = np.zeros((epochs, n), dtype=np.float32)
        val_curve = np.zeros(epochs, dtype=np.float32)
        train_curve = np.zeros(epochs, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        is_val = np.zeros(n, dtype=bool); is_val[val_idx] = True
        is_train = np.zeros(n, dtype=bool); is_train[train_idx] = True

        for ep in range(epochs):
            net.train()
            perm = rng.permutation(train_idx)
            for s in range(0, len(perm), bs):
                idx = perm[s:s + bs]
                loss = F.binary_cross_entropy_with_logits(
                    net(Xt[idx]), yt[idx], pos_weight=pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                traj[ep] = torch.sigmoid(net(Xt)).numpy()
            p = np.clip(traj[ep], 1e-6, 1 - 1e-6)
            bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            val_curve[ep] = float(bce[is_val].mean())
            train_curve[ep] = float(bce[is_train].mean())

        return FoldResult(val_idx=val_idx, val_prob=traj[-1, val_idx], train_idx=train_idx,
                          train_prob=traj[-1, train_idx], traj=traj,
                          val_loss_curve=val_curve, train_loss_curve=train_curve)


# --------------------------------------------------- донавчання за проєктом (п. 2.2.1)


class ChemBERTaFineTuneModel(BaseModel):
    """Донавчання трансформера: градієнт проходить у тіло моделі.

    Відрізняється від `ChemBERTaModel` тим, що представлення **адаптуються** до
    цільової задачі, як і передбачає п. 2.2.1. Вхід — токенізований канонічний
    SMILES (`bundle.token_ids`, четверте представлення п. 2.1.4), а не
    попередньо обчислений ембедінг.

    Обчислювальна вартість на порядки вища: тіло моделі проходиться вперед і
    назад на кожному кроці, а траєкторія ознак третього блоку (п. 2.3.2) вимагає
    ще й прогнозу по **всьому** набору після кожної епохи. Тому передбачено
    параметр `unfreeze_last`: донавчаються лише останні N шарів кодувальника
    (0 — усі). Часткове розморожування — усталений компроміс для малих наборів,
    який до того ж знижує перенавчання на 10^3 прикладах.
    """

    name = 'chemberta'
    is_iterative = True

    def _build(self, n_labels: int = 1):
        from transformers import AutoModelForSequenceClassification, logging as hf_logging

        c = self._cfg_ft()
        hf_logging.set_verbosity_error()
        model = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.data['chemberta']['model'], num_labels=n_labels)

        unfreeze = int(c.get('unfreeze_last', 0) or 0)
        if unfreeze > 0:
            base = model.base_model
            for p in base.parameters():
                p.requires_grad = False
            layers = base.encoder.layer
            for layer in layers[-unfreeze:]:
                for p in layer.parameters():
                    p.requires_grad = True
        return model

    def _cfg_ft(self) -> dict:
        c = dict(self.cfg.ensemble.get('chemberta', {}) or {})
        c.setdefault('epochs', 6)
        c.setdefault('lr', 2e-5)
        c.setdefault('batch_size', 16)
        c.setdefault('unfreeze_last', 4)
        c.setdefault('eval_batch_size', 64)
        return c

    def fit_fold(self, bundle, y, train_idx, val_idx) -> FoldResult:
        import torch
        from transformers import AutoTokenizer

        c = self._cfg_ft()
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)

        tok = AutoTokenizer.from_pretrained(self.cfg.data['chemberta']['model'])
        pad_id = int(tok.pad_token_id or 0)
        ids_np = np.asarray(bundle.token_ids, dtype=np.int64)
        ids = torch.tensor(ids_np)
        attn = torch.tensor((ids_np != pad_id).astype(np.int64))
        yt = torch.tensor(y, dtype=torch.float32)

        net = self._build()
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=float(c['lr']))
        pos = max(float(y[train_idx].sum()), 1.0)
        neg = max(float(len(train_idx) - y[train_idx].sum()), 1.0)
        pos_weight = torch.tensor(neg / pos)

        n = len(y)
        epochs, bs, ebs = int(c['epochs']), int(c['batch_size']), int(c['eval_batch_size'])
        traj = np.zeros((epochs, n), dtype=np.float32)
        val_curve = np.zeros(epochs, dtype=np.float32)
        train_curve = np.zeros(epochs, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        is_val = np.zeros(n, dtype=bool); is_val[val_idx] = True
        is_train = np.zeros(n, dtype=bool); is_train[train_idx] = True

        for ep in range(epochs):
            net.train()
            perm = rng.permutation(train_idx)
            for s in range(0, len(perm), bs):
                idx = perm[s:s + bs]
                logits = net(input_ids=ids[idx], attention_mask=attn[idx]).logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(
                    logits, yt[idx], pos_weight=pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()

            # прогноз по всьому набору: траєкторія для третього блоку ознак (п. 2.3.2)
            net.eval()
            with torch.no_grad():
                probs = np.empty(n, dtype=np.float32)
                for s in range(0, n, ebs):
                    sl = slice(s, min(s + ebs, n))
                    lg = net(input_ids=ids[sl], attention_mask=attn[sl]).logits.squeeze(-1)
                    probs[sl] = torch.sigmoid(lg).numpy()
                traj[ep] = probs
            p = np.clip(traj[ep], 1e-6, 1 - 1e-6)
            bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            val_curve[ep] = float(bce[is_val].mean())
            train_curve[ep] = float(bce[is_train].mean())

        return FoldResult(val_idx=val_idx, val_prob=traj[-1, val_idx], train_idx=train_idx,
                          train_prob=traj[-1, train_idx], traj=traj,
                          val_loss_curve=val_curve, train_loss_curve=train_curve)
