"""1D CNN + bidirectional GRU over fixed-length windows (needs the `train` extra: torch).

Architecture (`model.type: seq_cnn_gru`):
  IMU channels      -> residual SE-CNN blocks --+
  thermopile / ToF  -> residual SE-CNN blocks --+-> BiGRU -> masked attention pooling -> heads
The extra-sensor branch exists only in the all-sensor view.

Heads: the gesture (main loss), plus auxiliary losses on train-only labels: the per-sample
phase (gesture vs. transition) and the orientation. Auxiliary labels are targets, not inputs, so
the model needs nothing at prediction time that test data lacks.

Cross-validation trains one model per fold and keeps them all: the final predictor averages
the fold models' probabilities, and each fold model predicts only its own validation fold for
the out-of-fold score. No epoch is selected on validation data (the last epoch, or its EMA, is
used), so the CV score is not tuned on the folds it reports.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import pandas as pd

from cmi_wrist_sensor.sequences import Windows

EXTRA_PREFIXES = ("thm_", "tof_")

DEFAULTS = {
    "hidden": 128,
    "cnn_channels": 64,
    "dropout": 0.2,
    "epochs": 40,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "warmup_epochs": 1,
    "aux_phase_weight": 0.3,
    "aux_orientation_weight": 0.1,
    "ema": 0.0,  # 0 disables the weight EMA
}


def split_channels(names: list[str]) -> tuple[list[int], list[int]]:
    imu = [i for i, n in enumerate(names) if not n.startswith(EXTRA_PREFIXES)]
    extra = [i for i, n in enumerate(names) if n.startswith(EXTRA_PREFIXES)]
    return imu, extra


def fit_normalizer(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over real, non-missing samples."""
    v = x[mask]  # (samples, channels)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean = np.nanmean(v, axis=0)
            std = np.nanstd(v, axis=0)
    mean = np.nan_to_num(mean, nan=0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def normalize(x: np.ndarray, mask: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize; missing values and padding become 0."""
    out = (x - mean) / std
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out[~mask] = 0.0
    return out.astype(np.float32)


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("sequence models need torch: `uv sync --extra train`") from e
    return torch


def build_network(n_imu: int, n_extra: int, n_classes: int, n_orient: int, params: dict):
    torch = _torch()
    nn = torch.nn

    class SE(nn.Module):
        def __init__(self, c: int, r: int = 8):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(c, max(c // r, 4)), nn.ReLU(), nn.Linear(max(c // r, 4), c), nn.Sigmoid()
            )

        def forward(self, x):  # (B, C, T)
            return x * self.fc(x.mean(dim=2)).unsqueeze(2)

    class ResBlock(nn.Module):
        def __init__(self, cin: int, cout: int, k: int, dropout: float):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv1d(cin, cout, k, padding=k // 2),
                nn.BatchNorm1d(cout),
                nn.ReLU(),
                nn.Conv1d(cout, cout, k, padding=k // 2),
                nn.BatchNorm1d(cout),
                SE(cout),
            )
            self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
            self.out = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))

        def forward(self, x):
            return self.out(self.body(x) + self.skip(x))

    def branch(cin: int, c: int, dropout: float):
        return nn.Sequential(ResBlock(cin, c, 5, dropout), ResBlock(c, 2 * c, 3, dropout))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            c, h, d = int(params["cnn_channels"]), int(params["hidden"]), float(params["dropout"])
            self.imu = branch(n_imu, c, d)
            self.extra = branch(n_extra, c, d) if n_extra else None
            width = 2 * c * (2 if n_extra else 1)
            self.gru = nn.GRU(width, h, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(d)
            self.attn = nn.Linear(2 * h, 1)
            self.gesture = nn.Linear(2 * h, n_classes)
            self.phase = nn.Linear(2 * h, 1)
            self.orientation = nn.Linear(2 * h, max(n_orient, 1))

        def forward(self, x_imu, x_extra, mask):  # x: (B, T, C), mask: (B, T)
            z = self.imu(x_imu.transpose(1, 2))
            if self.extra is not None:
                z = torch.cat([z, self.extra(x_extra.transpose(1, 2))], dim=1)
            seq, _ = self.gru(z.transpose(1, 2))  # (B, T, 2h)
            seq = self.drop(seq)
            score = self.attn(seq).squeeze(2).masked_fill(~mask, -1e4)
            pooled = (torch.softmax(score, dim=1).unsqueeze(2) * seq).sum(dim=1)
            return self.gesture(pooled), self.phase(seq).squeeze(2), self.orientation(pooled)

    return Net()


class _Data:
    """Tensors for one view, already normalized."""

    def __init__(self, w: Windows, mean, std, imu_idx, extra_idx):
        torch = _torch()
        x = normalize(w.x, w.mask, mean, std)
        self.imu = torch.from_numpy(np.ascontiguousarray(x[:, :, imu_idx]))
        self.extra = torch.from_numpy(np.ascontiguousarray(x[:, :, extra_idx]))
        self.mask = torch.from_numpy(w.mask)
        self.n = len(w.ids)


def _device():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one(
    train: Windows,
    y: np.ndarray,
    orient: np.ndarray | None,
    n_classes: int,
    n_orient: int,
    params: dict,
    seed: int,
) -> dict:
    """Train on one split; returns a state with weights and normalization."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _device()
    imu_idx, extra_idx = split_channels(train.names)
    mean, std = fit_normalizer(train.x, train.mask)
    data = _Data(train, mean, std, imu_idx, extra_idx)
    net = build_network(len(imu_idx), len(extra_idx), n_classes, n_orient, params).to(dev)
    ema = copy.deepcopy(net) if params["ema"] else None
    opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    bs, epochs = int(params["batch_size"]), int(params["epochs"])
    steps_per_epoch = max(1, math.ceil(data.n / bs))
    total, warm = epochs * steps_per_epoch, int(params["warmup_epochs"]) * steps_per_epoch

    def lr_at(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    y_t = torch.from_numpy(y.astype(np.int64))
    ph_t = None if train.phase is None else torch.from_numpy(train.phase.astype(np.int64))
    or_t = None if orient is None else torch.from_numpy(orient.astype(np.int64))
    ce, bce = torch.nn.CrossEntropyLoss(), torch.nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        net.train()
        order = rng.permutation(data.n)
        for b in range(steps_per_epoch):
            idx = torch.from_numpy(order[b * bs : (b + 1) * bs])
            if len(idx) < 2:
                continue
            m = data.mask[idx].to(dev)
            g, ph, ori = net(data.imu[idx].to(dev), data.extra[idx].to(dev), m)
            loss = ce(g, y_t[idx].to(dev))
            if ph_t is not None and params["aux_phase_weight"]:
                target = ph_t[idx].to(dev)
                known = target >= 0
                if known.any():
                    lp = bce(ph, target.clamp(min=0).float())[known].mean()
                    loss = loss + params["aux_phase_weight"] * lp
            if or_t is not None and params["aux_orientation_weight"]:
                loss = loss + params["aux_orientation_weight"] * ce(ori, or_t[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pn in zip(ema.parameters(), net.parameters(), strict=True):
                        pe.mul_(params["ema"]).add_(pn.detach(), alpha=1 - params["ema"])
                    for be, bn in zip(ema.buffers(), net.buffers(), strict=True):
                        be.copy_(bn)
    final = ema if ema is not None else net
    return {
        "state": {k: v.detach().cpu() for k, v in final.state_dict().items()},
        "mean": mean,
        "std": std,
        "imu_idx": imu_idx,
        "extra_idx": extra_idx,
        "n_classes": n_classes,
        "n_orient": n_orient,
        "params": params,
    }


def predict_proba(state: dict, w: Windows, batch_size: int = 256) -> np.ndarray:
    torch = _torch()
    dev = _device()
    p = state["params"]
    net = build_network(
        len(state["imu_idx"]), len(state["extra_idx"]), state["n_classes"], state["n_orient"], p
    )
    net.load_state_dict(state["state"])
    net.to(dev).eval()
    data = _Data(w, state["mean"], state["std"], state["imu_idx"], state["extra_idx"])
    out = []
    with torch.no_grad():
        for b in range(0, data.n, batch_size):
            sl = slice(b, b + batch_size)
            g, _, _ = net(data.imu[sl].to(dev), data.extra[sl].to(dev), data.mask[sl].to(dev))
            out.append(torch.softmax(g, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, state["n_classes"]))


def cross_validate(
    w: Windows, y: pd.Series, fold: pd.Series, model_cfg: dict, seed: int
) -> tuple[pd.Series, dict]:
    """Out-of-fold gesture predictions and the fold-model ensemble for one view."""
    params = {**DEFAULTS, **(model_cfg.get("params") or {})}
    classes = np.array(sorted(y.unique()))
    code = {c: i for i, c in enumerate(classes)}
    y_codes = y.map(code).to_numpy()
    orient_classes = (
        np.array(sorted(set(w.orientation.tolist()))) if w.orientation is not None else np.array([])
    )
    o_code = {c: i for i, c in enumerate(orient_classes)}
    o_codes = None if w.orientation is None else np.array([o_code[o] for o in w.orientation])
    oof = pd.Series(index=y.index, dtype=object)
    states = []
    for k in sorted(fold.unique()):
        t0 = time.time()
        tr = np.flatnonzero((fold != k).to_numpy())
        va = np.flatnonzero((fold == k).to_numpy())
        state = train_one(
            w.take(tr),
            y_codes[tr],
            None if o_codes is None else o_codes[tr],
            len(classes),
            len(orient_classes),
            params,
            seed + int(k),
        )
        proba = predict_proba(state, w.take(va))
        oof.iloc[va] = classes[proba.argmax(axis=1)]
        states.append(state)
        print(f"[train]   fold {k}: {time.time() - t0:.0f}s on {_device()}")
    return oof, {"kind": "sequence", "classes": classes, "folds": states, "names": w.names}


def ensemble_predict(bundle: dict, w: Windows) -> np.ndarray:
    """Mean fold-model probabilities -> gesture labels."""
    proba = np.mean([predict_proba(s, w) for s in bundle["folds"]], axis=0)
    return bundle["classes"][proba.argmax(axis=1)]
