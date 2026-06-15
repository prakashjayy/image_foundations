"""
Dashboard: DINOv2-lite on MNIST — best run (98.97% kNN, 10 epochs, commit 0f55c81).
Reads TensorBoard events from the latest mnist_dino version dir and produces one figure.
Axes are data-driven so it adapts to the run's actual LR / momentum / WD / temp schedules.
"""

import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ── Load data (latest version dir) ─────────────────────────────────────────────
versions = glob.glob("dino/logs/mnist_dino/version_*")
LOG_DIR = max(versions, key=lambda p: int(re.search(r"version_(\d+)", p).group(1)))
print(f"Reading {LOG_DIR}")
ea = EventAccumulator(LOG_DIR)
ea.Reload()
TAGS = set(ea.Tags().get("scalars", []))

def scalars(tag):
    events = ea.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])

STEPS_PER_EPOCH = 234   # 60 000 / 256 (drop_last=True)
to_epoch = lambda steps: steps / STEPS_PER_EPOCH

ep_steps, knn_acc = scalars("val/knn_accuracy")
_,        val_loss = scalars("val/loss")
_,        tr_loss  = scalars("train/loss_epoch")
_,        wd       = scalars("train/weight_decay")
_,        t_temp   = scalars("train/teacher_temp")
knn_epochs = to_epoch(ep_steps)
loss_epochs = knn_epochs

step_steps, tr_loss_step  = scalars("train/loss_step")
_,          momentum_step = scalars("train/teacher_momentum")
step_epochs = to_epoch(step_steps)

lr_tag = next((t for t in TAGS if t.startswith("lr-")), None)
lr_steps, lr_vals = scalars(lr_tag)
lr_epochs = to_epoch(lr_steps)

WARMUP = 2   # warmup_epochs in the best config

# ── Style ──────────────────────────────────────────────────────────────────────
BG, PANEL_BG, GRID = "#0d1117", "#111827", "#1e2a3a"
WHITE, DIM = "#e8eaf0", "#5a6a7a"
ACCENT1, ACCENT2, ACCENT3 = "#5dade2", "#2ecc71", "#e74c3c"
ACCENT4, ACCENT5, ACCENT6 = "#f39c12", "#a569bd", "#48c9b0"

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL_BG)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.tick_params(colors=DIM, labelsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.7, linestyle="--")
    ax.grid(axis="x", color=GRID, linewidth=0.5, linestyle=":", alpha=0.5)
    if title:  ax.set_title(title, color=WHITE, fontsize=10, pad=7, fontweight="bold")
    if xlabel: ax.set_xlabel(xlabel, color=DIM, fontsize=8.5)
    if ylabel: ax.set_ylabel(ylabel, color=DIM, fontsize=8.5)
    ax.set_xlim(0, 10.4)
    ax.set_xticks(range(0, 11, 2))

# ── Figure layout ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 11), facecolor=BG)
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38,
                        top=0.91, bottom=0.07, left=0.06, right=0.97,
                        height_ratios=[2.6, 1.4, 1.0])
ax_knn  = fig.add_subplot(gs[0, :2]); ax_loss = fig.add_subplot(gs[0, 2:])
ax_lr   = fig.add_subplot(gs[1, :2]); ax_temp = fig.add_subplot(gs[1, 2:])
ax_mom  = fig.add_subplot(gs[2, :2]); ax_wd   = fig.add_subplot(gs[2, 2:])

# 1. kNN accuracy ───────────────────────────────────────────────────────────────
best_idx = int(np.argmax(knn_acc)); best_epoch = knn_epochs[best_idx]; best_val = knn_acc[best_idx]
ax_knn.fill_between(knn_epochs, knn_acc * 100, alpha=0.12, color=ACCENT1)
ax_knn.plot(knn_epochs, knn_acc * 100, color=ACCENT1, linewidth=2.5, zorder=4)
ax_knn.scatter(knn_epochs, knn_acc * 100, color=ACCENT1, s=60, zorder=5, edgecolors=WHITE, linewidths=0.7)
for ep, acc in zip(knn_epochs, knn_acc):
    ax_knn.text(ep, acc * 100 + 0.6, f"{acc*100:.1f}%", ha="center", va="bottom",
                fontsize=8, color=WHITE, zorder=6)
ax_knn.axvline(best_epoch, color=ACCENT1, linestyle="--", linewidth=1.0, alpha=0.4)
ax_knn.annotate(f"  Best: {best_val*100:.2f}%\n  (epoch {int(best_epoch)})",
                xy=(best_epoch, best_val * 100), xytext=(best_epoch - 3.2, best_val * 100 - 6),
                fontsize=9, color=ACCENT1, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ACCENT1, lw=1.2))
lo = max(0, knn_acc.min() * 100 - 4)
ax_knn.axvspan(0, WARMUP, color=ACCENT4, alpha=0.04)
ax_knn.text(WARMUP / 2, lo + 1, "LR warmup", ha="center", va="bottom", fontsize=8, color=ACCENT4, alpha=0.7)
style_ax(ax_knn, title="kNN Accuracy  (60k train bank → 10k val queries)", ylabel="kNN Accuracy (%)")
ax_knn.set_ylim(lo, 101.5)

# 2. Loss ────────────────────────────────────────────────────────────────────────
ax_loss.plot(step_epochs, tr_loss_step, color=ACCENT2, linewidth=0.9, alpha=0.25, zorder=2)
ax_loss.plot(loss_epochs, tr_loss, color=ACCENT2, linewidth=2.2, zorder=4, label="Train loss")
ax_loss.scatter(loss_epochs, tr_loss, color=ACCENT2, s=45, zorder=5, edgecolors=WHITE, linewidths=0.6)
ax_loss.plot(loss_epochs, val_loss, color=ACCENT3, linewidth=2.2, zorder=4, label="Val loss", linestyle="--")
ax_loss.scatter(loss_epochs, val_loss, color=ACCENT3, s=45, zorder=5, edgecolors=WHITE, linewidths=0.6)
ax_loss.legend(fontsize=8.5, facecolor=PANEL_BG, edgecolor=GRID, labelcolor=WHITE, loc="upper right", framealpha=0.9)
style_ax(ax_loss, title="DINO + iBOT Loss (total)", ylabel="Loss", xlabel="Epoch")
ax_loss.set_ylim(min(tr_loss.min(), val_loss.min()) - 0.5, max(tr_loss.max(), val_loss.max()) + 0.5)

# 3. Learning rate ───────────────────────────────────────────────────────────────
ax_lr.fill_between(lr_epochs, lr_vals * 1000, alpha=0.10, color=ACCENT4)
ax_lr.plot(lr_epochs, lr_vals * 1000, color=ACCENT4, linewidth=2.2)
ax_lr.scatter(lr_epochs, lr_vals * 1000, color=ACCENT4, s=40, zorder=5, edgecolors=WHITE, linewidths=0.6)
ax_lr.axvspan(0, WARMUP, color=ACCENT4, alpha=0.06)
peak_lr = lr_vals.max() * 1000
ax_lr.text(WARMUP / 2, peak_lr * 0.5, "warmup", ha="center", fontsize=8, color=ACCENT4, alpha=0.8)
ax_lr.axvline(WARMUP, color=ACCENT4, linewidth=0.8, linestyle="--", alpha=0.4)
ax_lr.text(WARMUP + 0.1, peak_lr * 0.5, "cosine decay →", ha="left", fontsize=8, color=DIM)
style_ax(ax_lr, title="Learning Rate (×10⁻³)", ylabel="LR (×10⁻³)", xlabel="Epoch")
ax_lr.set_ylim(-peak_lr * 0.04, peak_lr * 1.1)

# 4. Teacher temperature ─────────────────────────────────────────────────────────
ax_temp.fill_between(knn_epochs, t_temp, alpha=0.10, color=ACCENT3)
ax_temp.plot(knn_epochs, t_temp, color=ACCENT3, linewidth=2.2)
ax_temp.scatter(knn_epochs, t_temp, color=ACCENT3, s=40, zorder=5, edgecolors=WHITE, linewidths=0.6)
style_ax(ax_temp, title="Teacher Temperature  (linear warmup 0.04→0.07)", ylabel="τ_teacher", xlabel="Epoch")
ax_temp.set_ylim(t_temp.min() - 0.003, t_temp.max() + 0.003)

# 5. Teacher EMA momentum ────────────────────────────────────────────────────────
ax_mom.plot(step_epochs, momentum_step, color=ACCENT5, linewidth=2.2)
ax_mom.fill_between(step_epochs, momentum_step, momentum_step.min(), alpha=0.10, color=ACCENT5)
ax_mom.axhline(1.0, color=ACCENT5, linewidth=0.7, linestyle="--", alpha=0.3)
style_ax(ax_mom, title="Teacher EMA Momentum  (cosine 0.86 → 1.0)", ylabel="λ (momentum)", xlabel="Epoch")
ax_mom.set_ylim(momentum_step.min() - 0.01, 1.005)

# 6. Weight decay ────────────────────────────────────────────────────────────────
ax_wd.fill_between(knn_epochs, wd, alpha=0.10, color=ACCENT6)
ax_wd.plot(knn_epochs, wd, color=ACCENT6, linewidth=2.2)
ax_wd.scatter(knn_epochs, wd, color=ACCENT6, s=40, zorder=5, edgecolors=WHITE, linewidths=0.6)
ax_wd.axhline(wd.max(), color=ACCENT6, linewidth=0.6, linestyle="--", alpha=0.3)
ax_wd.text(10.3, wd.max(), f"max: {wd.max():.2g}", ha="left", va="center", fontsize=7.5, color=ACCENT6, alpha=0.6)
style_ax(ax_wd, title="Weight Decay  (cosine schedule)", ylabel="Weight decay", xlabel="Epoch")
ax_wd.set_ylim(-0.01, wd.max() * 1.15)

# Shared x labels on bottom row only
for ax in [ax_knn, ax_loss, ax_lr, ax_temp]: ax.tick_params(labelbottom=False)
for ax in [ax_mom, ax_wd]: ax.tick_params(labelbottom=True)

# Main title ─────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.965,
         f"DINOv2-lite on MNIST — Best Run Dashboard  ·  {best_val*100:.2f}% kNN accuracy  ·  10 epochs, no labels",
         ha="center", va="top", fontsize=14, color=WHITE, fontweight="bold")
fig.text(0.5, 0.945,
         "Conv-stem ViT (patch-4, depth-8, SwiGLU)  ·  iBOT + KoLeo + Sinkhorn  ·  LR 1.7e-3  ·  EMA momentum 0.86→1.0",
         ha="center", va="top", fontsize=9, color=DIM)

out = "dino/mnist_assets_dinov2/training_dashboard.png"
plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=BG)
print(f"Saved → {out}")
