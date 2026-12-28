"""Draw the README figures as SVG files under docs/images/.

    uv run python docs/make_figures.py

Every figure is a diagram or a chart of aggregate CV / leaderboard scores (the numbers in
README.md). Nothing here reads the competition data, and no figure may show recordings: the
data come from research participants and must not leave Kaggle or this machine.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

OUT = Path(__file__).parent / "images"

FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
INK, INK2, HAIR, AXIS, PLANE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f9f9f9"
IMU, EXTRA, OUTC, NEUTRAL = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TINT = {IMU: "#eaf3fd", EXTRA: "#fef0e8", OUTC: "#e5f7f2", NEUTRAL: "#f2f2f2"}


# --- tiny SVG helpers -------------------------------------------------------------------------


def svg(w: int, h: int, body: list[str], title: str, bg: str = "#ffffff") -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}" '
            f"font-family='{FONT}'>",
            f"<title>{escape(title)}</title>",
            "<defs>"
            '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{INK2}"/></marker></defs>',
            f'<rect width="{w}" height="{h}" rx="16" fill="{bg}"/>',
            *body,
            "</svg>",
        ]
    )


def text(x, y, s, size=15, color=INK, weight=400, anchor="start", family=None) -> str:
    fam = f" font-family='{family}'" if family else ""
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
        f'text-anchor="{anchor}"{fam}>{escape(s)}</text>'
    )


def lines(x, y, rows, size=15, color=INK, gap=None, **kw) -> list[str]:
    gap = gap or size * 1.35
    return [text(x, y + i * gap, r, size=size, color=color, **kw) for i, r in enumerate(rows)]


def box(x, y, w, h, accent=NEUTRAL, title="", rows=(), title_size=16, size=13.5) -> list[str]:
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{TINT[accent]}" '
        f'stroke="{accent}" stroke-width="1.5"/>',
        f'<rect x="{x}" y="{y + 10}" width="4" height="{h - 20}" rx="2" fill="{accent}"/>',
    ]
    if title:
        out.append(text(x + 18, y + 28, title, size=title_size, weight=600))
    out += lines(x + 18, y + 28 + title_size * 1.4, list(rows), size=size, color=INK2)
    return out


def arrow(x1, y1, x2, y2, label="", dashed=False, label_dy=-8) -> list[str]:
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    out = [
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="1.6"'
        f'{dash} marker-end="url(#arrow)"/>'
    ]
    if label:
        out.append(
            text((x1 + x2) / 2, (y1 + y2) / 2 + label_dy, label, 12.5, INK2, anchor="middle")
        )
    return out


def path_arrow(d: str) -> str:
    return (
        f'<path d="{d}" fill="none" stroke="{INK2}" stroke-width="1.6" marker-end="url(#arrow)"/>'
    )


def chip(x, y, label, accent) -> list[str]:
    w = 16 + 8.2 * len(label)
    return [
        f'<rect x="{x}" y="{y}" width="{w:.0f}" height="30" rx="15" fill="{TINT[accent]}" '
        f'stroke="{accent}" stroke-width="1.5"/>',
        text(x + w / 2, y + 20, label, 14, INK, 600, "middle"),
    ]


def tof_grid(x, y, cell, accent=EXTRA) -> list[str]:
    """An 8x8 frame drawn from a formula (a schematic, not a measurement)."""
    out = []
    for r in range(8):
        for c in range(8):
            d = math.hypot(r - 3.2, c - 4.1)
            op = 0.15 + 0.75 * math.exp(-(d**2) / 9)
            out.append(
                f'<rect x="{x + c * cell}" y="{y + r * cell}" width="{cell - 1.5}" '
                f'height="{cell - 1.5}" rx="1.5" fill="{accent}" fill-opacity="{op:.2f}"/>'
            )
    return out


# --- figures ----------------------------------------------------------------------------------


def banner() -> str:
    w, h = 1280, 300
    b = [
        text(56, 112, "cmi-wrist-sensor", 52, INK, 700),
        *lines(
            58,
            156,
            [
                "Gesture classification from a wrist-worn multi-sensor device:",
                "robust to missing sensors, reproducible, one YAML file per experiment.",
            ],
            size=20,
            color=INK2,
        ),
        *chip(58, 214, "IMU", IMU),
        *chip(124, 214, "5 thermopiles", EXTRA),
        *chip(266, 214, "5 ToF sensors, 8x8 each", EXTRA),
        *chip(486, 214, "18 gestures", OUTC),
    ]
    # schematic motif: smooth curves (formulas) and one ToF-like frame
    for k, (color, amp, ph) in enumerate([(IMU, 26, 0.0), (IMU, 18, 1.3), (EXTRA, 14, 2.4)]):
        pts = []
        for i in range(0, 361, 6):
            x = 770 + i * 0.95
            y = 120 + k * 46 + amp * math.sin(i / 34 + ph) * math.exp(-((i - 180) ** 2) / 26000)
            pts.append(f"{x:.1f},{y:.1f}")
        b.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" '
            f'stroke-width="2.5" stroke-linecap="round" stroke-opacity="0.85"/>'
        )
    b += tof_grid(1130, 78, 15)
    b.append(text(1190, 222, "schematic", 12, INK2, anchor="middle"))
    return svg(w, h, b, "cmi-wrist-sensor: gesture classification from a wrist-worn device", PLANE)


def pipeline() -> str:
    w, h = 1200, 640
    b = [
        text(40, 52, "How the pipeline fits together", 24, INK, 700),
        text(
            40,
            80,
            "Every step is one cmi command; it runs locally or as a private Kaggle job.",
            15,
            INK2,
        ),
        text(40, 124, "TRAINING", 13, INK2, 700),
    ]
    y = 140
    b += box(
        40,
        y,
        220,
        120,
        NEUTRAL,
        "train.csv",
        ["+ demographics", "(stays on Kaggle /", "this machine)"],
    )
    b += box(
        300,
        y,
        260,
        120,
        NEUTRAL,
        "cmi preprocess",
        [
            "mirror left-handed recordings",
            "last 128 samples per sequence",
            "two views: IMU only / all",
        ],
    )
    b += box(
        600,
        y,
        270,
        120,
        NEUTRAL,
        "cmi train",
        [
            "5-fold CV, grouped by subject",
            "one model per fold and view",
            "-> cv_imu, cv_full, cv_mixed",
        ],
    )
    b += box(
        910,
        y,
        250,
        120,
        OUTC,
        "model.joblib",
        ["IMU-only model", "all-sensor model", "(5 fold models each)"],
    )
    b += arrow(260, y + 60, 298, y + 60)
    b += arrow(560, y + 60, 598, y + 60)
    b += arrow(870, y + 60, 908, y + 60)

    y2 = 360
    b.append(
        text(
            40,
            y2 - 16,
            "PREDICTION (the evaluation API sends one sequence at a time)",
            13,
            INK2,
            700,
        )
    )
    b += box(40, y2, 220, 110, NEUTRAL, "one sequence", ["+ the subject's", "demographics"])
    b += box(300, y2, 220, 110, NEUTRAL, "mirror", ["left-handed -> right-", "handed frame"])
    # decision diamond
    cx, cy = 640, y2 + 55
    b.append(
        f'<polygon points="{cx},{cy - 62} {cx + 92},{cy} {cx},{cy + 62} {cx - 92},{cy}" '
        f'fill="#ffffff" stroke="{INK2}" stroke-width="1.5"/>'
    )
    b += lines(cx, cy - 6, ["thermopile / ToF", "values present?"], 13.5, INK, anchor="middle")
    b += box(790, y2 - 70, 190, 96, EXTRA, "all-sensor model", ["IMU + thermopile + ToF"])
    b += box(790, y2 + 84, 190, 96, IMU, "IMU-only model", ["half of the hidden", "test set"])
    b += box(1020, y2, 150, 110, OUTC, "gesture", ["mean of the fold", "probabilities"])
    b += arrow(260, cy, 298, cy)
    b += arrow(520, cy, 546, cy)
    b.append(path_arrow(f"M{cx},{cy - 62} L{cx},{y2 - 22} L788,{y2 - 22}"))
    b.append(text(cx + 10, y2 - 32, "yes", 13, INK2))
    b.append(path_arrow(f"M{cx},{cy + 62} L{cx},{y2 + 132} L788,{y2 + 132}"))
    b.append(text(cx + 10, y2 + 150, "no / missing", 13, INK2))
    b.append(path_arrow(f"M980,{y2 - 22} L1000,{y2 - 22} L1000,{cy - 14} L1018,{cy - 14}"))
    b.append(path_arrow(f"M980,{y2 + 132} L1000,{y2 + 132} L1000,{cy + 14} L1018,{cy + 14}"))
    b += arrow(1095, y + 120, 1095, y2 - 4, dashed=True)
    b += lines(1105, y + 168, ["loaded by", "Predictor"], 12.5, INK2, gap=16)
    b += lines(
        40,
        600,
        [
            "Kaggle jobs: cmi kaggle push / status / fetch (training),  "
            "sub-push / submit (the submission notebook)"
        ],
        13.5,
        INK2,
        family=MONO,
    )
    return svg(w, h, b, "Pipeline: preprocess, train with CV, predict with sensor routing")


def model() -> str:
    w, h = 1200, 560
    b = [
        text(40, 52, "The sequence model (seq_cnn_gru)", 24, INK, 700),
        text(
            40,
            80,
            "One network per view and fold. The extra branch exists only in the all-sensor view.",
            15,
            INK2,
        ),
    ]
    # inputs
    b += box(
        40,
        120,
        250,
        150,
        IMU,
        "IMU channels",
        [
            "acc, tilt (world up in device",
            "frame), gravity-free acc,",
            "angular velocity, jerk",
            "128 steps x C, with a mask",
        ],
    )
    b += box(40, 300, 250, 210, EXTRA, "thermopile + ToF", ["5 temperatures", "5 ToF frames (8x8)"])
    b += tof_grid(62, 384, 8)
    b += tof_grid(140, 384, 8)
    b.append(text(220, 420, "x5", 15, INK2, 600))
    b.append(text(58, 482, "a shared 2D CNN per frame", 13.5, INK2))
    # branches
    b += box(
        340, 150, 210, 90, IMU, "SE-ResCNN", ["residual 1D conv blocks", "with squeeze-excite"]
    )
    b += box(340, 360, 210, 90, EXTRA, "SE-ResCNN", ["same block design,", "own weights"])
    b += arrow(290, 195, 338, 195)
    b += arrow(290, 405, 338, 405)
    # merge
    b.append(path_arrow("M550,195 L585,195 L585,290 L618,290"))
    b.append(path_arrow("M550,405 L585,405 L585,310 L618,310"))
    b.append(text(578, 304, "concat", 12.5, INK2, anchor="end"))
    b += box(620, 245, 170, 110, NEUTRAL, "BiGRU", ["both directions", "over time"])
    b += box(830, 245, 160, 110, NEUTRAL, "attention", ["pooling over", "real samples", "(mask)"])
    b += arrow(790, 300, 828, 300)
    # heads
    heads = [
        (120, OUTC, "gesture", ["18 classes", "(main loss)"]),
        (250, NEUTRAL, "orientation", ["auxiliary,", "train-only label"]),
        (380, NEUTRAL, "phase", ["per sample; auxiliary,", "train-only label"]),
    ]
    for y, acc, title, rows in heads:
        b += box(1020, y, 160, 100, acc, title, rows, title_size=15, size=12.5)
    b.append(path_arrow("M990,300 L1004,300 L1004,170 L1018,170"))
    b.append(path_arrow("M1004,300 L1018,300"))
    b.append(path_arrow("M705,355 L705,455 L1018,455"))
    b.append(text(720, 474, "per-sample GRU output", 12.5, INK2))
    b += lines(
        340,
        530,
        [
            "Training only: random crops, time stretch, scale, noise, same-gesture "
            "mixup, sensor dropout. Auxiliary labels are targets, never inputs."
        ],
        13.5,
        INK2,
    )
    return svg(w, h, b, "Sequence model: two CNN branches, BiGRU, attention pooling, three heads")


def augmentation() -> str:
    w, h = 1200, 560
    x0, cells, cw = 220, 32, 19  # 32 cells stand for the 128-step window
    b = [
        text(40, 52, "Training-time augmentation (one window, schematic)", 24, INK, 700),
        text(
            40,
            80,
            "Each cell stands for 4 of the 128 steps; padding is at the start. "
            "Predictions always see the plain window.",
            15,
            INK2,
        ),
    ]

    def row(y, label, note, spec):
        out = [text(40, y + 20, label, 15, INK, 600)]
        out += lines(x0 + cells * cw + 24, y + 12, note, 13, INK2, gap=17)
        for i in range(cells):
            kind = spec(i)
            fill = {
                "pad": "#ffffff",
                "real": IMU,
                "mix": "#7fb2ec",
                "drop": "#ffffff",
                "cut": "#f2f2f2",
            }[kind]
            stroke = HAIR if kind in ("pad", "cut") else ("#c2c2c2" if kind == "drop" else "none")
            dash = ' stroke-dasharray="3 2"' if kind == "drop" else ""
            out.append(
                f'<rect x="{x0 + i * cw}" y="{y}" width="{cw - 3}" height="30" rx="4" '
                f'fill="{fill}" stroke="{stroke}"{dash}/>'
            )
        return out

    rows = [
        (
            "plain window",
            ["the last 128 samples", "of a sequence"],
            lambda i: "pad" if i < 8 else "real",
        ),
        (
            "random crop",
            ["keep 30-100% of the real part, end", "up to 10% early, moved to the end"],
            lambda i: "pad" if i < 17 else "real",
        ),
        (
            "time stretch",
            ["resampled by up to +/-20%,", "anchored at the end"],
            lambda i: "pad" if i < 4 else "real",
        ),
        (
            "scale / noise",
            ["per-channel scale,", "small Gaussian noise"],
            lambda i: "pad" if i < 8 else "real",
        ),
        (
            "mixup",
            ["blended with another sample", "of the same gesture"],
            lambda i: "pad" if i < 5 else ("mix" if i < 8 else "real"),
        ),
    ]
    y = 120
    for label, note, spec in rows:
        b += row(y, label, note, spec)
        y += 62
    # sensor dropout: two lanes
    b.append(text(40, y + 20, "sensor dropout", 15, INK, 600))
    b.append(text(40, y + 40, "(all-sensor view)", 13, INK2))
    for i in range(cells):
        k = "pad" if i < 8 else "real"
        fill = "#ffffff" if k == "pad" else IMU
        b.append(
            f'<rect x="{x0 + i * cw}" y="{y}" width="{cw - 3}" height="22" rx="4" '
            f'fill="{fill}" stroke="{HAIR if k == "pad" else "none"}"/>'
        )
        b.append(
            f'<rect x="{x0 + i * cw}" y="{y + 28}" width="{cw - 3}" height="22" rx="4" '
            f'fill="#ffffff" stroke="#c2c2c2" stroke-dasharray="3 2"/>'
        )
    b.append(text(x0 + cells * cw + 24, y + 16, "IMU kept", 13, INK2))
    b += lines(
        x0 + cells * cw + 24,
        y + 40,
        ["thermopile / ToF zeroed", "(as if missing)"],
        13,
        INK2,
        gap=17,
    )
    # legend
    ly = h - 34
    items = [
        ("#ffffff", HAIR, "padding"),
        (IMU, "none", "real samples"),
        ("#7fb2ec", "none", "blended in"),
        ("#ffffff", "#c2c2c2", "dropped sensor"),
    ]
    lx = x0
    for fill, stroke, label in items:
        b.append(
            f'<rect x="{lx}" y="{ly - 14}" width="18" height="18" rx="4" fill="{fill}" '
            f'stroke="{stroke}"/>'
        )
        b.append(text(lx + 26, ly, label, 13.5, INK2))
        lx += 60 + 8 * len(label)
    return svg(w, h, b, "Schematic of the training-time augmentations")


SCORES = [  # milestones from README.md (aggregate scores only)
    ("exp000", 0.6696, 0.7556, 0.7126, None),
    ("exp002", 0.7033, 0.7700, 0.7367, None),
    ("exp010", 0.7701, 0.8238, 0.7970, None),
    ("exp013", 0.7813, 0.8437, 0.8125, 0.8249),
    ("exp016", 0.7820, 0.8566, 0.8193, 0.8250),
    ("exp017", 0.7849, 0.8574, 0.8212, None),
    ("exp018", 0.7950, 0.8579, 0.8265, 0.8393),
    ("exp019", 0.7969, 0.8577, 0.8273, None),
    ("exp021", None, None, None, 0.8425),
]
NOTES = {
    "exp000": "baseline, statistics + GBDT",
    "exp002": "IMU physics, mirror",
    "exp010": "sequence model",
    "exp013": "augmentation, dropout",
    "exp016": "ToF frames",
    "exp017": "tilt",
    "exp018": "random crops",
    "exp019": "shorter crops",
    "exp021": "2-seed ensemble",
}


def progress() -> str:
    w, h = 1200, 600
    left, right, top, bottom = 90, 1010, 120, 470
    lo, hi = 0.65, 0.87
    n = len(SCORES)

    def X(i):
        return left + i * (right - left) / (n - 1)

    def Y(v):
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    b = [
        text(40, 52, "Scores by milestone", 24, INK, 700),
        text(
            40,
            80,
            "Competition metric (mean of binary and macro F1). CV: 5 folds grouped by "
            "subject. LB: late submissions.",
            15,
            INK2,
        ),
    ]
    for t in [0.65, 0.70, 0.75, 0.80, 0.85]:
        b.append(
            f'<line x1="{left}" y1="{Y(t):.1f}" x2="{right}" y2="{Y(t):.1f}" stroke="{HAIR}"/>'
        )
        b.append(text(left - 12, Y(t) + 5, f"{t:.2f}", 13, INK2, anchor="end"))
    b.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{AXIS}"/>')
    for i, (exp, *_rest) in enumerate(SCORES):
        b.append(text(X(i), bottom + 24, exp, 13, INK, 600, "middle"))
        words = NOTES[exp].split(", ")
        b += lines(X(i), bottom + 44, words, 12, INK2, gap=15, anchor="middle")

    series = [  # (column, label, color) in categorical slot order
        (3, "cv_mixed", "#257de0"),
        (1, "cv_imu", "#f47230"),
        (2, "cv_full", "#00b894"),
        (4, "private LB", "#f2a600"),
    ]
    end_labels = []
    for col, label, color in series:
        pts = [(X(i), Y(r[col])) for i, r in enumerate(SCORES) if r[col] is not None]
        if col == 4:  # sparse: dashed connector between submitted milestones
            b.append(
                f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                f'stroke="{color}" stroke-width="2" stroke-dasharray="6 5"/>'
            )
        else:
            b.append(
                f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                f'stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>'
            )
        for x, y in pts:
            b.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#ffffff" '
                f'stroke-width="2"/>'
            )
        end_labels.append((pts[-1], label, color, col))
    # direct labels at the line ends (text in ink; the colored dot carries identity)
    offsets = {"cv_full": -14, "cv_mixed": 6, "cv_imu": 6, "private LB": -14}
    for (x, y), label, color, col in end_labels:
        last = next(r[col] for r in reversed(SCORES) if r[col] is not None)
        digits = 4 if col == 4 else 3
        b.append(
            f'<circle cx="{x + 20:.1f}" cy="{y + offsets[label] - 5:.1f}" r="4" fill="{color}"/>'
        )
        b.append(text(x + 30, y + offsets[label], f"{label} {last:.{digits}f}", 13.5, INK, 600))
    # legend row (>= 2 series)
    lx = left
    for _col, label, color in series:
        dash = ' stroke-dasharray="6 5"' if label == "private LB" else ""
        b.append(
            f'<line x1="{lx}" y1="104" x2="{lx + 26}" y2="104" stroke="{color}" '
            f'stroke-width="2.5"{dash}/>'
        )
        b.append(text(lx + 34, 109, label, 13.5, INK2))
        lx += 60 + 8 * len(label)
    b.append(
        text(
            40,
            h - 22,
            "Seed-only retraining of exp019 moves cv_mixed by about 0.003. "
            "Ensembles have no CV score (out-of-fold probabilities are not saved).",
            13,
            INK2,
        )
    )
    return svg(w, h, b, "Line chart of CV and private leaderboard scores by milestone")


def social() -> str:
    w, h = 1280, 640
    b = [
        text(80, 170, "cmi-wrist-sensor", 76, INK, 700),
        *lines(
            84,
            238,
            ["Gesture classification from a wrist-worn", "IMU + thermopile + ToF device"],
            size=34,
            color=INK2,
            gap=46,
        ),
        *chip(84, 350, "IMU-only fallback", IMU),
        *chip(250, 350, "CNN + BiGRU + attention", EXTRA),
        *chip(466, 350, "reproducible CLI", OUTC),
        text(84, 470, "Kaggle: CMI - Detect Behavior with Sensor Data (late submission)", 22, INK2),
        text(84, 506, "private LB 0.8425  ·  public LB 0.8519", 22, INK, 600),
    ]
    for k, (color, amp, ph) in enumerate([(IMU, 30, 0.0), (IMU, 20, 1.3), (EXTRA, 16, 2.4)]):
        pts = []
        for i in range(0, 301, 6):
            x = 860 + i * 1.0
            y = 200 + k * 60 + amp * math.sin(i / 30 + ph) * math.exp(-((i - 150) ** 2) / 18000)
            pts.append(f"{x:.1f},{y:.1f}")
        b.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" '
            f'stroke-width="3" stroke-linecap="round" stroke-opacity="0.85"/>'
        )
    b += tof_grid(1000, 380, 18)
    return svg(w, h, b, "cmi-wrist-sensor social preview", PLANE)


FIGURES = {
    "banner.svg": banner,
    "pipeline.svg": pipeline,
    "model.svg": model,
    "augmentation.svg": augmentation,
    "scores.svg": progress,
    "social-preview.svg": social,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in FIGURES.items():
        (OUT / name).write_text(make() + "\n", encoding="utf-8")
        print(f"[figures] {OUT / name}")


if __name__ == "__main__":
    main()
