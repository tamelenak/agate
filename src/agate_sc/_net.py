"""The multilayer perceptron trained in each round of Stage C.

Two hidden layers (512, 256), each Linear -> BatchNorm -> ReLU -> Dropout(0.3); inputs standardized
inside the model; 30 epochs of AdamW (lr 1e-3, OneCycleLR, weight decay 1e-4, batch size 1,024);
generalized cross-entropy loss with q = 0.7 (Zhang & Sabuncu 2018).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

EPOCHS, BATCH, LR = 30, 1024, 1e-3


class Net:
    """Fit on (cells x features, labels); ``predict_proba`` returns cells x ``classes_``."""

    def __init__(self, seed=0, device="cpu"):
        self.seed, self.device = seed, device

    def fit(self, X, y):
        """Train from scratch; the seed fixes the initial weights and the batch order."""
        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        pos = {v: i for i, v in enumerate(self.classes_)}
        self.mu = X.mean(0)
        self.sd = np.clip(X.std(0), 1e-6, None)
        Xt = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        yt = torch.as_tensor(np.array([pos[v] for v in y]), dtype=torch.long, device=self.device)

        layers, d = [], X.shape[1]
        for h in (512, 256):
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3)]
            d = h
        self.head = nn.Sequential(*layers, nn.Linear(d, len(self.classes_))).to(self.device)
        opt = torch.optim.AdamW(self.head.parameters(), lr=LR, weight_decay=1e-4)
        steps = EPOCHS * max(1, len(Xt) // BATCH + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
        for _ in range(EPOCHS):
            perm = torch.randperm(len(Xt), device=self.device)
            for s in range(0, len(Xt), BATCH):
                i = perm[s : s + BATCH]
                if len(i) < 2:  # BatchNorm cannot train on a single cell
                    continue
                opt.zero_grad()
                p = torch.softmax(self.head(Xt[i]), 1).gather(1, yt[i][:, None]).squeeze(1)
                loss = ((1.0 - p.clamp_min(1e-6) ** 0.7) / 0.7).mean()
                loss.backward()
                opt.step()
                if sched.last_epoch < steps - 1:
                    sched.step()
        return self

    def predict_proba(self, X):
        """Class probabilities for every row of ``X``."""
        self.head.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), 32768):
                xb = torch.as_tensor((X[s : s + 32768] - self.mu) / self.sd, dtype=torch.float32, device=self.device)
                out.append(torch.softmax(self.head(xb), 1).cpu().numpy())
        return np.concatenate(out)
