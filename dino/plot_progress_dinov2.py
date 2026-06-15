"""Generate accuracy progression chart for the DINOv2-lite MNIST autoresearch run (jun14)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# (run_x, accuracy%, label_text, delta_text, category, text_x, text_y)
# text_x in run-number (log) coords, text_y in accuracy-% coords.
milestones = [
    (1,  71.3, "Baseline\nDINOv2-lite ViT",          "",       "arch",     1.0,  52),
    (2,  80.7, "base_lr\n5e-4 → 1e-3",                "+9.4%",  "training", 2.7, 104),
    (20, 88.8, "Conv patch-embed\nstem (early-conv)", "+8.1%",  "arch",     6.2,  66),
    (21, 90.9, "Stem unlocks\nLR 1.5e-3",             "+2.2%",  "training", 9.6, 113),
    (24, 91.5, "ViT depth 6 → 8",                     "+0.5%",  "arch",    15.5,  49),
    (26, 92.8, "LR peak 1.7e-3",                      "+1.3%",  "training", 42,   80),
    (31, 97.2, "Teacher momentum\n0.99 → 0.96",       "+4.4%",  "training", 23,  111),
    (35, 98.6, "Momentum 0.86\n(peak; cliff at 0.84)","+1.4%",  "training", 49,   97),
    (37, 99.0, "Weight decay\n0.4 → 0.2",             "+0.4%",  "training", 49,  116),
]

COLORS = {
    "arch":     "#5dade2",
    "training": "#2ecc71",
}
LEGEND_LABELS = {
    "arch":     "Architecture",
    "training": "Training / optimization",
}

fig, ax = plt.subplots(figsize=(22, 10))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")
ax.set_xscale("log")

# ── Grid ─────────────────────────────────────────────────────────────────────
for yg in [70, 80, 90, 95, 99]:
    ax.axhline(yg, color="#161625", linewidth=0.8, zorder=0)

# ── Step fill + line ─────────────────────────────────────────────────────────
step_xs, step_ys = [], []
for i, (x, y, *_) in enumerate(milestones):
    if i > 0:
        step_xs.append(x)
        step_ys.append(milestones[i - 1][1])
    step_xs.append(x)
    step_ys.append(y)
ax.fill_between(step_xs, step_ys, 68, alpha=0.07, color="#5dade2", zorder=0)
ax.plot(step_xs, step_ys, color="#ffffff", linewidth=2.0, alpha=0.18, zorder=1)

# ── Dots + accuracy labels ────────────────────────────────────────────────────
for x, y, label, delta, cat, tx, ty in milestones:
    c = COLORS[cat]
    ax.scatter(x, y, s=170, color=c, zorder=5, edgecolors="white", linewidths=0.9)
    ax.text(x, y + 0.5, f"{y:.1f}%", ha="center", va="bottom",
            fontsize=7.5, color="white", fontweight="bold", zorder=6)

# ── Annotation boxes ──────────────────────────────────────────────────────────
for x, y, label, delta, cat, tx, ty in milestones:
    c = COLORS[cat]
    full = f"{label}\n{delta}" if delta else label
    ax.annotate(
        full,
        xy=(x, y),
        xytext=(tx, ty),
        ha="center", va="center",
        fontsize=8.5, color=c,
        arrowprops=dict(arrowstyle="-", color=c, alpha=0.45, lw=0.9,
                        shrinkA=6, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0a0e1a",
                  edgecolor=c, alpha=0.93, linewidth=0.9),
        zorder=8,
    )

# ── Final dashed baseline ─────────────────────────────────────────────────────
ax.axhline(99.0, color=COLORS["training"], linestyle="--", linewidth=1.0, alpha=0.3)

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_xlim(0.85, 55)
ax.set_ylim(44, 124)
ax.set_xlabel("Experiment number  (log scale)", color="#888888", fontsize=12, labelpad=8)
ax.set_ylabel("kNN accuracy  (%)", color="#888888", fontsize=12, labelpad=8)
ax.tick_params(colors="#555555", labelsize=9.5)
for spine in ax.spines.values():
    spine.set_edgecolor("#1e1e2e")

ax.set_xticks([1, 2, 3, 5, 10, 20, 30, 40, 50])
ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "30", "40", "50"], color="#666666")
ax.set_yticks([50, 60, 70, 80, 90, 95, 100])
ax.set_yticklabels(["50%", "60%", "70%", "80%", "90%", "95%", "100%"], color="#666666")
for xv in [1, 2, 3, 5, 10, 20, 30, 40, 50]:
    ax.axvline(xv, color="#1a1a2a", linewidth=0.5, zorder=0)

# ── Legend ────────────────────────────────────────────────────────────────────
handles = [mpatches.Patch(color=COLORS[k], label=LEGEND_LABELS[k])
           for k in ["arch", "training"]]
leg = ax.legend(handles=handles, loc="lower right", framealpha=0.4,
                facecolor="#0a0e1a", edgecolor="#2a2a3a",
                labelcolor="white", fontsize=10,
                title="Change type", title_fontsize=9,
                labelspacing=0.6, borderpad=0.9)
leg.get_title().set_color("#aaaaaa")

# ── Title ─────────────────────────────────────────────────────────────────────
ax.set_title(
    "DINOv2-lite on MNIST  ·  39 experiments  ·  71.3% → 99.0% kNN accuracy  ·  10 epochs, no labels",
    color="white", fontsize=13.5, pad=14, fontweight="bold",
)

plt.tight_layout(pad=1.5)
out = "dino/mnist_assets_dinov2/accuracy_progress.png"
plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved → {out}")
