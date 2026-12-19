"""The two model classes being compared, and one shared training loop.

Deliberately small. The objects being classified are 3-4 pixels across (PSF
sigma 99-165 nm at 178 nm per pixel) and there are ~4500 of them, so depth and
width buy nothing but a better fit to the training split. Anything here that
looks under-engineered is under-engineered on purpose; see README.md.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import safi_console                                          # noqa: E402

safi_console.setup()


def normalise(P):
    """Per-patch median/MAD. Not optional -- see README 'the normalisation'.

    The absolute grey level is dominated by the background offset, which drifts
    within and between movies. Without this the network can score by reading the
    baseline instead of the shape, which is the batch effect the whole
    background control exists to rule out.
    """
    P = np.asarray(P, np.float32)
    med = np.median(P, axis=(1, 2, 3), keepdims=True)
    mad = np.median(np.abs(P - med), axis=(1, 2, 3), keepdims=True) * 1.4826
    return (P - med) / np.maximum(mad, 1e-3)


class Net:
    """3-conv CNN on a (frames, 13, 13) patch. ~30k parameters.

    Wrapped in a plain class rather than exposed as nn.Module so the rest of the
    package does not need torch imported at module level -- the gradient
    boosting baseline runs without it.
    """

    def __init__(self, n_ch, epochs=40, lr=3e-3, wd=1e-3, batch=128, seed=0):
        self.n_ch, self.epochs, self.lr, self.wd = n_ch, epochs, lr, wd
        self.batch, self.seed = batch, seed

    def _build(self):
        import torch.nn as nn
        return nn.Sequential(
            nn.Conv2d(self.n_ch, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
            # one pool only: 13 -> 6. A second would take it to 3, at which
            # point the object and the patch are the same size
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(48, 1))

    def fit_predict(self, Pn, y, tr, te):
        """Train on ``tr``, return decision scores on ``te``."""
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(min(8, os.cpu_count() or 4))
        xt = torch.tensor(Pn[tr])
        yt = torch.tensor(y[tr], dtype=torch.float32)
        xe = torch.tensor(Pn[te])
        m = self._build()
        opt = torch.optim.AdamW(m.parameters(), lr=self.lr,
                                weight_decay=self.wd)
        pos = float(yt.mean())
        pos = min(max(pos, 1e-3), 1 - 1e-3)
        lossf = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor((1 - pos) / pos))
        n = len(xt)
        for _ in range(self.epochs):
            m.train()
            perm = torch.randperm(n)
            for a in range(0, n, self.batch):
                i = perm[a:a + self.batch]
                opt.zero_grad()
                lossf(m(xt[i]).squeeze(1), yt[i]).backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            return m(xe).squeeze(1).numpy()


def gbdt_fit_predict(X, y, tr, te, seed=0):
    """Gradient boosting on the hand-crafted features -- the baseline to beat."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    g = HistGradientBoostingClassifier(max_iter=300, random_state=seed)
    g.fit(X[tr], y[tr])
    return g.predict_proba(X[te])[:, 1]


def time_blocks(frames, block=400):
    """Grouping for cross-validation.

    Events minutes apart in the same movie share drift, focus and bleaching
    state. Splitting at random would put near-duplicates on both sides and
    inflate every number here; blocks of 400 frames (12 s) are the unit that
    gets held out.
    """
    return (np.asarray(frames) // block).astype(int)
