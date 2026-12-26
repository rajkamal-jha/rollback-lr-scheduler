"""Draws the three figures of the report from the saved v2 runs (run it from this folder)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = "../v2/results"
T_95 = 2.262
SEEDS = range(10)
BLUE, ORANGE, INK, MUTED = "#0072B2", "#D55E00", "#222222", "#666666"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.7, "pdf.fonttype": 42,
})
ANN, CNN = "overfitting_test", "overfitting_test_cnn"


RUNS = {folder: pd.read_csv(f"{R}/{folder}/all_runs.csv") for folder in (ANN, CNN)}


def load(folder, name, scheduler):
    runs = RUNS[folder]
    runs = runs[(runs.network == name) & (runs.scheduler == scheduler)]
    return [runs[runs.seed == s].reset_index(drop=True) for s in SEEDS]


def paired(folder, name, f):
    p = np.array([f(h) for h in load(folder, name, "plateau")])
    r = np.array([f(h) for h in load(folder, name, "rollback")])
    d = r - p
    return p.mean(), d.mean(), T_95 * d.std(ddof=1) / np.sqrt(len(d))


# Figure 1: overfitting against the gain in loss
fig, ax = plt.subplots(figsize=(3.45, 2.75))
points = [(ANN, "small", "Small ANN", (7, -11), "left"), (CNN, "small", "Small CNN", (-7, 9), "right"),
          (ANN, "more_dropout", "Big ANN,\nmore dropout", (6, -24), "left"),
          (ANN, "big", "Big ANN", (-8, 6), "right"), (CNN, "medium", "Medium CNN", (-8, 6), "right")]
ax.axhline(0, color=MUTED, lw=0.8)
for folder, name, label, offset, ha in points:
    rise = np.mean([100 * (h.val_loss.tail(5).mean() / h.val_loss.min() - 1) for h in load(folder, name, "plateau")])
    p, d, half = paired(folder, name, lambda h: h.val_loss.min())
    y, e = -100 * d / p, 100 * half / p
    ax.errorbar(rise, y, yerr=e, fmt="o" if folder == ANN else "s", color=BLUE, ms=6.5, lw=1.4, mec="white", mew=0.8)
    ax.annotate(label, (rise, y), xytext=offset, textcoords="offset points", ha=ha, fontsize=8, color=INK)
ax.set_xscale("log")
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
ax.minorticks_off()
ax.set_xlim(0.33, 75)
ax.set_ylim(-2.5, 13)
ax.set_xlabel("Overfitting: rise in the baseline's validation loss (%)")
ax.set_ylabel("Loss reduction from rollback (%)")
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.3)
fig.savefig("figures/overfitting_vs_gain.pdf")
fig.savefig("figures/overfitting_vs_gain.png", dpi=250, facecolor="white")

# Figure 2: validation loss curves
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharex=True)
panels = [(ANN, "small", "Small ANN"), (ANN, "big", "Big ANN"), (CNN, "small", "Small CNN"), (CNN, "medium", "Medium CNN")]
for ax, (folder, name, title) in zip(axes, panels):
    seen = []
    for scheduler, color in (("plateau", ORANGE), ("rollback", BLUE)):
        c = np.array([h.val_loss for h in load(folder, name, scheduler)])
        x = np.arange(1, c.shape[1] + 1)
        ax.fill_between(x, c.min(0), c.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(x, c.mean(0), color=color, lw=1.7, label="ReduceLROnPlateau" if scheduler == "plateau" else "Rollback")
        seen.append(c[:, 7:])
    seen = np.concatenate(seen)
    ax.set_ylim(seen.min() * 0.97, np.quantile(seen, 0.995) * 1.02)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Epoch")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
axes[0].set_ylabel("Validation loss")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.87))
fig.savefig("figures/curves.pdf")

# Figure 3: accuracy differences
fig, ax = plt.subplots(figsize=(3.45, 2.3))
rows = [(ANN, "small", "Small ANN"), (CNN, "small", "Small CNN"), (ANN, "more_dropout", "Big ANN, more dropout"),
        (ANN, "big", "Big ANN"), (ANN, "watch_accuracy", "Big ANN, watching accuracy"), (CNN, "medium", "Medium CNN")]
ax.axvline(0, color=MUTED, lw=0.8)
for y, (folder, name, label) in enumerate(rows[::-1]):
    _, d, half = paired(folder, name, lambda h: 100 * h.loc[h.val_acc.idxmax(), "test_acc"])
    ax.errorbar(d, y, xerr=half, fmt="o" if folder == ANN else "s", color=BLUE, ms=6.5, lw=1.4, mec="white", mew=0.8)
ax.set_yticks(range(len(rows)), [r[2] for r in rows[::-1]], color=INK)
ax.tick_params(axis="y", length=0)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlim(-0.55, 0.35)
ax.set_xlabel("Difference in accuracy (points)")
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.3)
fig.savefig("figures/accuracy.pdf")
