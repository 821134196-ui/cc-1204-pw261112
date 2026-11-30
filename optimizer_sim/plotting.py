"""matplotlib plotting: dataviz-validated 3-slot categorical palette.

Chart labels are English because the runtime image has no CJK font installed;
the console report, CSV headers and README stay in Chinese.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import PHASES, LEARNED
from .scenario import (
    N_ROUNDS, ONLINE_ROUND, HOTSPOT_1_ROUND, HOTSPOT_2_ROUND, DRIFT_START,
)

# First three slots of the dataviz reference palette (passes validate_palette.js).
COLORS = {
    "GLOBAL_REGRESSION": "#2a78d6",   # blue
    "PARTITION_FEEDBACK": "#eb6834",  # orange
    "ORACLE": "#1baf7a",              # aqua
}
LABELS = {
    "GLOBAL_REGRESSION": "Global regression",
    "PARTITION_FEEDBACK": "Partition feedback",
    "ORACLE": "Oracle (upper bound)",
}
SURFACE = "#fcfcfb"
GRID = "#e1e0d9"
INK = "#0b0b0b"
MUTED = "#898781"
EVENT = "#d03b3b"

PHASE_EN = [
    "Steady", "Shock#1\nresponse", "Gradual\ndrift",
    "Cold start\n(P7 online)", "Shock#2\nresponse", "Recovery",
]

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "system-ui"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def _event_lines(ax) -> None:
    for rd, name in [(HOTSPOT_1_ROUND, "shock#1"), (ONLINE_ROUND, "cold start"),
                     (HOTSPOT_2_ROUND, "shock#2")]:
        ax.axvline(rd, color=EVENT, linestyle="--", linewidth=1.1, alpha=0.75)
        ax.text(rd + 0.4, ax.get_ylim()[1] * 0.96, name, color=EVENT,
                fontsize=8.5, va="top", rotation=90)
    ax.axvspan(DRIFT_START, 60, color="#eda100", alpha=0.08)


def _per_round(rows, policy, metric):
    acc: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        if r.policy != policy:
            continue
        val = float(r.mispick) if metric == "mispick" else r.regret_ratio
        acc[r.round].append(val)
    xs = sorted(acc)
    ys = [sum(acc[x]) / len(acc[x]) for x in xs]
    return xs, ys


def _smooth(ys):
    return [sum(ys[max(0, i - 1):i + 2]) / min(3, i + 1) for i in range(len(ys))]


def plot_mispick_timeline(rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=140)
    for pol in (*LEARNED, "ORACLE"):
        xs, ys = _per_round(rows, pol, "mispick")
        ax.plot(xs, _smooth(ys), color=COLORS[pol], linewidth=2,
                label=LABELS[pol], marker="o", markersize=3)
    _event_lines(ax)
    ax.set_xlim(1, N_ROUNDS)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Round")
    ax.set_ylabel("Mispick rate (3-round rolling)")
    ax.set_title("Plan mispick over time: global regression adapts slower after drift")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_regret_timeline(rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=140)
    for pol in LEARNED:
        xs, ys = _per_round(rows, pol, "regret")
        ax.plot(xs, _smooth(ys), color=COLORS[pol], linewidth=2,
                label=LABELS[pol], marker="o", markersize=3)
    _event_lines(ax)
    ax.set_xlim(1, N_ROUNDS)
    ax.set_xlabel("Round")
    ax.set_ylabel("Relative regret (actual / best - 1)")
    ax.set_title("Extra cost relative to the optimal plan")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_phase_bars(agg, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=140)
    x = range(len(PHASES))
    w = 0.38
    for i, pol in enumerate(LEARNED):
        vals = [agg[pol][f"phase:{k}"].mispick_rate for k in range(len(PHASES))]
        offs = [v + (w / 2 if i == 0 else -w / 2) for v in x]
        bars = ax.bar(offs, vals, width=w, color=COLORS[pol], label=LABELS[pol])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(PHASE_EN, fontsize=8.5)
    ax.set_ylabel("Mispick rate")
    ax.set_title("Mispick by phase: partition feedback wins most in drift / cold-start")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_plan_mix(agg, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 3.6), dpi=140)
    plans = ("PROBE", "PRUNE", "FULL")
    plan_en = {"PROBE": "Index probe", "PRUNE": "Partition prune", "FULL": "Full scan"}
    plan_colors = {"PROBE": "#2a78d6", "PRUNE": "#1baf7a", "FULL": "#eda100"}
    pols = (*LEARNED, "ORACLE")
    bottoms = [0.0] * len(pols)
    for pl in plans:
        vals = [agg[p]["overall"].plan_counts.get(pl, 0) / agg[p]["overall"].n
                for p in pols]
        bars = ax.barh([LABELS[p] for p in pols], vals, left=bottoms,
                       color=plan_colors[pl], label=plan_en[pl],
                       edgecolor=SURFACE, linewidth=2)
        for b, v, bot in zip(bars, vals, bottoms):
            if v > 0.06:
                ax.text(bot + v / 2, b.get_y() + b.get_height() / 2,
                        f"{v:.0%}", ha="center", va="center", fontsize=9,
                        color="white")
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of plans chosen")
    ax.set_title("Plan mix (probe is the costliest plan; over-probing is overhead)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.45))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_coldstart(rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=140)
    cold = [r for r in rows if r.touches_new_part]
    for pol in LEARNED:
        acc = defaultdict(list)
        for r in cold:
            if r.policy == pol:
                acc[r.round].append(float(r.mispick))
        xs = sorted(acc)
        ys = [sum(acc[x]) / len(acc[x]) for x in xs]
        ax.plot(xs, ys, color=COLORS[pol], linewidth=2, marker="o",
                markersize=5, label=LABELS[pol])
    ax.axvline(ONLINE_ROUND, color=EVENT, linestyle="--", linewidth=1.1)
    ax.text(ONLINE_ROUND + 0.3, 0.9, "P7 online", color=EVENT, fontsize=9)
    ax.set_xlabel("Round")
    ax.set_ylabel("Mispick on queries touching P7")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Cold-start learning: pessimistic prior starts safe, local data converges fast")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_all(rows, agg, outdir: Path) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    targets = [
        (plot_mispick_timeline, "01_mispick_timeline.png", rows),
        (plot_regret_timeline, "02_regret_timeline.png", rows),
        (plot_phase_bars, "03_phase_mispick.png", agg),
        (plot_plan_mix, "04_plan_mix.png", agg),
        (plot_coldstart, "05_coldstart.png", rows),
    ]
    written = []
    for fn, name, payload in targets:
        p = outdir / name
        fn(payload, p)
        written.append(p)
    return written
