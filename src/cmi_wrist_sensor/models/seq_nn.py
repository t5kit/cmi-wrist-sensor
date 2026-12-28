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

Augmentation (`aug_*` params, off by default) is applied to training batches only.
`aug_rotate_*` turns every device-frame vector of a sample (acc, tilt, linear acceleration,
angular velocity, jerk) by one small random rotation: the device sitting a little differently
on the wrist.
"""

from __future__ import annotations

import copy
import math
import re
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
    # Read each ToF sensor's 8x8 frame with a small 2D CNN (needs `features.tof_pixels`).
    "tof_frames": False,
    "tof_frame_channels": 16,
    # Training-time augmentation, per sample in each batch; a probability of 0 turns it off.
    # Random crop of the real samples: keep a contiguous part of length L (a fraction in
    # [aug_crop_min, 1] of the real length), ending up to aug_crop_end_shift of the real length
    # before the true end; the kept part is re-aligned to the window end.
    "aug_crop_prob": 0.0,
    "aug_crop_min": 0.5,
    "aug_crop_end_shift": 0.1,
    "aug_stretch_prob": 0.0,  # time stretch around the window end (the gesture stays last)
    "aug_stretch": 0.2,  # factor drawn from [1 - a, 1 + a]
    "aug_scale_prob": 0.0,  # per-channel amplitude scaling
    "aug_scale": 0.1,  # factor drawn from N(1, a)
    "aug_noise_prob": 0.0,  # Gaussian noise on real samples (normalized units)
    "aug_noise": 0.05,
    "aug_mixup_prob": 0.0,  # mix with another training sample of the same gesture
    "aug_mixup_alpha": 0.4,  # Beta(a, a); the label is unchanged
    # All-sensor view only: blank the whole thermopile/ToF input of a sample (as if those
    # sensors were missing), so the model cannot lean on them alone.
    "aug_sensor_drop_prob": 0.0,
    "aug_rotate_prob": 0.0,
    "aug_rotate_deg": 15.0,
}


def split_channels(names: list[str]) -> tuple[list[int], list[int]]:
    imu = [i for i, n in enumerate(names) if not n.startswith(EXTRA_PREFIXES)]
    extra = [i for i, n in enumerate(names) if n.startswith(EXTRA_PREFIXES)]
    return imu, extra


TOF_PIXEL = re.compile(r"^(tof_\d+)_v(\d+)$")
TOF_SIDE = 8  # each ToF sensor is an 8x8 grid; pixel k sits at row k // 8, column k % 8


def tof_pixel_layout(extra_names: list[str]) -> list[list[int]]:
    """Positions (within the extra channels) of each ToF sensor's pixels, in pixel order.

    Empty when the pixels are not individual channels. A sensor is used as an image only when
    all of its 64 pixels are present.
    """
    by_sensor: dict[str, dict[int, int]] = {}
    for pos, name in enumerate(extra_names):
        m = TOF_PIXEL.match(name)
        if m:
            by_sensor.setdefault(m.group(1), {})[int(m.group(2))] = pos
    n = TOF_SIDE * TOF_SIDE
    return [
        [pix[k] for k in range(n)]
        for _, pix in sorted(by_sensor.items())
        if sorted(pix) == list(range(n))
    ]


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


def build_network(
    n_imu: int,
    n_extra: int,
    n_classes: int,
    n_orient: int,
    params: dict,
    tof_layout: list[list[int]] | None = None,
):
    """`tof_layout` (from `tof_pixel_layout`) turns on the per-frame ToF image encoder."""
    torch = _torch()
    nn = torch.nn
    tof_layout = tof_layout or []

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

    class TofFrames(nn.Module):
        """Shared 2D CNN over each sensor's 8x8 frame at each time step -> (B, T, S * k)."""

        def __init__(self, k: int):
            super().__init__()
            self.k = k
            self.body = nn.Sequential(
                nn.Conv2d(1, k // 2, 3, padding=1),
                nn.BatchNorm2d(k // 2),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 8x8 -> 4x4
                nn.Conv2d(k // 2, k, 3, padding=1),
                nn.BatchNorm2d(k),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )

        def forward(self, pix):  # (B, T, S, 64)
            b, t, n_s, _ = pix.shape
            z = self.body(pix.reshape(b * t * n_s, 1, TOF_SIDE, TOF_SIDE))
            return z.reshape(b, t, n_s * self.k)

    pix_pos = [p for sensor in tof_layout for p in sensor]
    pix_set = set(pix_pos)
    other_pos = [i for i in range(n_extra) if i not in pix_set]
    tof_k = int(params.get("tof_frame_channels", 16))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            c, h, d = int(params["cnn_channels"]), int(params["hidden"]), float(params["dropout"])
            self.imu = branch(n_imu, c, d)
            self.frames = TofFrames(tof_k) if tof_layout else None
            n_in = len(other_pos) + len(tof_layout) * tof_k if tof_layout else n_extra
            if tof_layout:
                self.register_buffer("pix_pos", torch.tensor(pix_pos, dtype=torch.long))
                self.register_buffer("other_pos", torch.tensor(other_pos, dtype=torch.long))
            self.extra = branch(n_in, c, d) if n_extra else None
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
                if self.frames is not None:
                    b, t, _ = x_extra.shape
                    pix = x_extra.index_select(2, self.pix_pos).reshape(b, t, len(tof_layout), -1)
                    x_extra = torch.cat(
                        [x_extra.index_select(2, self.other_pos), self.frames(pix)], dim=2
                    )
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


def augment(x, mask, phase, y, params: dict):
    """Augment one normalized batch on its device.

    x: (B, T, C) float, mask: (B, T) bool, phase: (B, T) long (-1 unknown) or None, y: (B,).
    Returns new (x, mask, phase). Padding stays 0 and outside the mask, so prediction-time
    inputs (never augmented) look the same as before.
    """
    torch = _torch()
    f = torch.nn.functional
    b, t, c = x.shape
    dev = x.device

    def pick(key):
        return torch.rand(b, device=dev) < float(params[key])

    if params["aug_crop_prob"]:
        sel = pick("aug_crop_prob")
        n = mask.sum(dim=1).float()  # real samples (they sit at the window end)
        keep = n * (
            float(params["aug_crop_min"])
            + torch.rand(b, device=dev) * (1 - float(params["aug_crop_min"]))
        )
        keep = torch.clamp(keep.round(), min=1.0)
        room = torch.minimum(n - keep, (n * float(params["aug_crop_end_shift"])).floor())
        shift = (torch.rand(b, device=dev) * (room + 1)).floor().clamp(min=0)
        keep = torch.where(sel, keep, n)
        shift = torch.where(sel, shift, torch.zeros_like(shift))
        steps = torch.arange(t, device=dev)
        src = (steps[None, :] - shift[:, None].long()).clamp(0, t - 1)  # (B, T)
        x = torch.gather(x, 1, src[:, :, None].expand(b, t, c))
        mask = steps[None, :] >= (t - keep[:, None].long())
        if phase is not None:
            phase = torch.gather(phase, 1, src)
    if params["aug_stretch_prob"]:
        sel = pick("aug_stretch_prob")
        a = float(params["aug_stretch"])
        factor = torch.where(
            sel, 1 + (torch.rand(b, device=dev) * 2 - 1) * a, torch.ones(b, device=dev)
        )
        # Output step i reads source step (T-1) - (T-1-i) * factor: the last sample stays last.
        steps = torch.arange(t, device=dev, dtype=x.dtype)
        src = (t - 1) - (t - 1 - steps)[None, :] * factor[:, None]  # (B, T)
        gx = (src / max(t - 1, 1)) * 2 - 1
        grid = torch.stack([gx, torch.zeros_like(gx)], dim=2).unsqueeze(1)  # (B, 1, T, 2)
        x = (
            f.grid_sample(x.transpose(1, 2).unsqueeze(2), grid, mode="bilinear", align_corners=True)
            .squeeze(2)
            .transpose(1, 2)
        )
        m = f.grid_sample(
            mask.float()[:, None, None, :], grid, mode="nearest", align_corners=True
        ).reshape(b, t)
        mask = m > 0.5
        if phase is not None:
            p = f.grid_sample(
                (phase.float() + 1)[:, None, None, :], grid, mode="nearest", align_corners=True
            ).reshape(b, t)
            phase = p.long() - 1
    if params["aug_scale_prob"]:
        sel = pick("aug_scale_prob")
        scale = 1 + torch.randn(b, 1, c, device=dev) * float(params["aug_scale"])
        x = torch.where(sel[:, None, None], x * scale, x)
    if params["aug_noise_prob"]:
        sel = pick("aug_noise_prob")
        noise = torch.randn_like(x) * float(params["aug_noise"])
        x = torch.where(sel[:, None, None], x + noise, x)
    if params["aug_mixup_prob"]:
        # Partner: a random other sample of the same gesture in this batch (itself if none).
        same = (y[:, None] == y[None, :]) & ~torch.eye(b, dtype=torch.bool, device=dev)
        score = torch.rand(b, b, device=dev).masked_fill(~same, -1.0)
        partner = torch.where(same.any(dim=1), score.argmax(dim=1), torch.arange(b, device=dev))
        sel = pick("aug_mixup_prob") & (partner != torch.arange(b, device=dev))
        alpha = float(params["aug_mixup_alpha"])
        lam = torch.distributions.Beta(alpha, alpha).sample((b,)).to(dev)
        lam = torch.maximum(lam, 1 - lam)  # the sample itself dominates (its aux targets stay)
        lam = torch.where(sel, lam, torch.ones_like(lam))
        x = lam[:, None, None] * x + (1 - lam[:, None, None]) * x[partner]
        mask = mask | (sel[:, None] & mask[partner])
        if phase is not None:
            phase = torch.where(sel[:, None] & (phase < 0), phase[partner], phase)
    x = x.masked_fill(~mask[:, :, None], 0.0)
    if phase is not None:
        phase = phase.masked_fill(~mask, -1)
    return x, mask, phase


def drop_sensors(x_extra, prob: float):
    """Zero the thermopile/ToF input of each sample with probability `prob`.

    Zero is what a missing value becomes after normalization, so a dropped sample looks like
    a recording without those sensors.
    """
    torch = _torch()
    keep = torch.rand(x_extra.shape[0], device=x_extra.device) >= prob
    return x_extra * keep[:, None, None].to(x_extra.dtype)


def vector_groups(names: list[str]) -> list[list[int]]:
    """Positions of the device-frame 3-vectors: every `<base>_x/_y/_z` triple.

    A quaternion (`<base>_w` present too) is not a vector and is left out.
    """
    pos = {n: i for i, n in enumerate(names)}
    groups = []
    for n in names:
        if not n.endswith("_x"):
            continue
        base = n[:-2]
        axes = [f"{base}_{a}" for a in "xyz"]
        if all(a in pos for a in axes) and f"{base}_w" not in pos:
            groups.append([pos[a] for a in axes])
    return groups


def random_rotations(b: int, max_deg: float, device=None):
    """(b, 3, 3) rotations about uniform random axes by angles uniform in [-max_deg, max_deg]."""
    torch = _torch()
    axis = torch.randn(b, 3, device=device)
    axis = axis / axis.norm(dim=1, keepdim=True).clamp(min=1e-8)
    angle = (torch.rand(b, device=device) * 2 - 1) * math.radians(max_deg)
    k = torch.zeros(b, 3, 3, device=device)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(1, 2)  # skew-symmetric cross-product matrix of the axis
    s, c = angle.sin()[:, None, None], angle.cos()[:, None, None]
    return torch.eye(3, device=device) + s * k + (1 - c) * (k @ k)  # Rodrigues


def rotate_vectors(x, mask, groups, mean, std, prob: float, max_deg: float):
    """Rotate the device-frame vectors of each sample (probability `prob`) by one rotation.

    x is normalized, so each vector is un-normalized, rotated and normalized again. Norms are
    unchanged; padding stays 0.
    """
    torch = _torch()
    if not groups or prob <= 0:
        return x
    b = x.shape[0]
    rot = random_rotations(b, max_deg, x.device)
    keep = torch.rand(b, device=x.device) >= prob
    rot = torch.where(keep[:, None, None], torch.eye(3, device=x.device).expand(b, 3, 3), rot)
    out = x.clone()
    for idx in groups:
        m = torch.as_tensor(mean[idx], device=x.device, dtype=x.dtype)
        sd = torch.as_tensor(std[idx], device=x.device, dtype=x.dtype)
        raw = x[:, :, idx] * sd + m
        out[:, :, idx] = (raw @ rot.transpose(1, 2) - m) / sd
    return out.masked_fill(~mask[:, :, None], 0.0)


def _uses_augmentation(params: dict) -> bool:
    return any(float(params.get(k, 0.0)) > 0 for k in DEFAULTS if k.endswith("_prob"))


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
    tof_layout = (
        tof_pixel_layout([train.names[i] for i in extra_idx]) if params["tof_frames"] else []
    )
    mean, std = fit_normalizer(train.x, train.mask)
    data = _Data(train, mean, std, imu_idx, extra_idx)
    net = build_network(len(imu_idx), len(extra_idx), n_classes, n_orient, params, tof_layout).to(
        dev
    )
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
    augmenting = _uses_augmentation(params)
    rot_groups = vector_groups([train.names[i] for i in imu_idx])
    imu_mean, imu_std = mean[imu_idx], std[imu_idx]
    for _ in range(epochs):
        net.train()
        order = rng.permutation(data.n)
        for b in range(steps_per_epoch):
            idx = torch.from_numpy(order[b * bs : (b + 1) * bs])
            if len(idx) < 2:
                continue
            m = data.mask[idx].to(dev)
            xi, xe = data.imu[idx].to(dev), data.extra[idx].to(dev)
            yb = y_t[idx].to(dev)
            pb = None if ph_t is None else ph_t[idx].to(dev)
            if params["aug_rotate_prob"]:
                xi = rotate_vectors(
                    xi,
                    m,
                    rot_groups,
                    imu_mean,
                    imu_std,
                    float(params["aug_rotate_prob"]),
                    float(params["aug_rotate_deg"]),
                )
            if augmenting:
                xb, m, pb = augment(torch.cat([xi, xe], dim=2), m, pb, yb, params)
                xi, xe = xb[:, :, : xi.shape[2]], xb[:, :, xi.shape[2] :]
            if params["aug_sensor_drop_prob"] and xe.shape[2]:
                xe = drop_sensors(xe, float(params["aug_sensor_drop_prob"]))
            g, ph, ori = net(xi, xe, m)
            loss = ce(g, yb)
            if pb is not None and params["aux_phase_weight"]:
                target = pb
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
        "tof_layout": tof_layout,
        "n_classes": n_classes,
        "n_orient": n_orient,
        "params": params,
    }


def predict_proba(state: dict, w: Windows, batch_size: int = 256) -> np.ndarray:
    torch = _torch()
    dev = _device()
    p = state["params"]
    net = build_network(
        len(state["imu_idx"]),
        len(state["extra_idx"]),
        state["n_classes"],
        state["n_orient"],
        p,
        state.get("tof_layout"),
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
