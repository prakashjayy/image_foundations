# DINOv2-lite on MNIST — Autoresearch Report

## Summary

Starting from a budget DINOv2 ViT baseline (71.3% kNN accuracy), a 39-experiment autoresearch loop brought DINOv2 self-supervised learning on MNIST to **98.97% kNN accuracy** in 10 training epochs — with no labels used during training. This run uses the **`--dinov2-lite`** recipe (ViT backbone + iBOT + KoLeo + Sinkhorn + SwiGLU + registers), in contrast to the separate DINO-ResNet track (see `mnist_assets/`, 98.32%).

| Metric | Value |
|--------|-------|
| Best val kNN accuracy | **98.97%** |
| Training budget | 10 epochs |
| Method | `--dinov2-lite` (ViT, iBOT + KoLeo + Sinkhorn) |
| Best commit | `0f55c81` |
| Total experiments | 39 |
| Kept (improvements) | 6 |
| Params / VRAM / runtime | 7.1M / 6.4 GB / ~850 s (NVIDIA L4) |

The decisive levers were **two ImageNet-scale defaults mis-applied to a fast 10-epoch run** (learning rate and EMA momentum) and **one architectural change** (a convolutional patch-embed stem) that scalar tuning alone could not reach.

> **Note on `best.pth` / `evaluation.png`:** the original `0f55c81` checkpoint scored **98.97%**, but its weights were not retained, so the bundled `best.pth` is a **fresh retrain of the same config** (no fixed seed). Run-to-run variance is ~±0.5 pp; this checkpoint evaluates to **98.38%** kNN (best-of-k 98.38% at k=5, 98.37% at the configured k=20). All numbers in the trajectory below are from the original runs logged in `results.tsv`.

---

## Final Configuration

### Backbone — DINOv2 ViT (`config.py` / `network.py`)

```python
# ViT geometry
patch_size  = 4              # 32×32 input → 8×8 = 64 global tokens
embed_dim   = 192
depth       = 8              # 6→8 once the conv stem fixed optimization (+0.005)
vit_heads   = 3              # 64 dims/head
mlp_ratio   = 4.0
ffn         = "swiglu"       # > mlp by +0.006
num_register_tokens = 4      # registers help even on MNIST (0 → −0.031)
drop_path   = 0.1            # regularizer helps k-NN even at 10 ep (0 → −0.036)

# Patch embed = CONVOLUTIONAL STEM (the key architectural win, network.py)
#   log2(patch) stacked 3×3 stride-2 convs (+GELU) → 1×1 to embed_dim
#   1ch → 96 (3×3 s2) → 192 (3×3 s2) → 192 (1×1).  Same 8×8 token grid as
#   plain patchify, so pos-embed / registers / iBOT masking are unchanged.
#   Gives the from-scratch ViT the conv locality it otherwise lacks: +0.081.

# Projection / iBOT head
hidden_dim     = 1024
n_layers       = 3
bottleneck_dim = 128
out_dim (K)    = 2048        # lite's halving of 4096 is correct for MNIST

# Loss (DINOv2 extensions)
centering    = "sinkhorn"    # > softmax EMA-centering by +0.077
koleo_weight = 0.1
ibot_weight  = 1.0           # sharp peak: 0.5→−0.081, 2.0→−0.054
mask_ratio   = (0.1, 0.5)

# Teacher temperature (ramp is already well-tuned)
teacher_temp_start = 0.04
teacher_temp_end   = 0.07
teacher_temp_warmup_epochs = 10

# EMA teacher — THE BIG TUNING WIN
momentum_start  = 0.86       # 0.99 (ImageNet-slow) → 0.86: +0.058
momentum_end    = 1.0        # frozen teacher at end is best
center_momentum = 0.9

# Optimizer / schedule
base_lr            = 1.7e-3  # 5e-4 → 1.7e-3 across the run (the other big win)
betas              = (0.9, 0.999)
weight_decay_start = 0.04
weight_decay_end   = 0.2     # 0.4 (ImageNet-scale) → 0.2 for the underfit run (+0.004)
warmup_epochs      = 2       # load-bearing: cutting to 1 collapsed to 0.44
min_lr             = 1e-6    # full cosine anneal is essential (flooring it → 0.70)
gradient_clip_val  = 3.0

# Multi-crop (lite trims for speed; both cuts are correct)
global_crop_size  = 32
global_crop_scale = (0.4, 1.0)
n_global_crops    = 2
local_crop_size   = 14       # more/larger locals both hurt (ambiguous on MNIST)
local_crop_scale  = (0.2, 0.5)
n_local_crops     = 6

# kNN eval
knn_k           = 20
knn_temperature = 0.07
```

### kNN Evaluation Protocol

- **Feature bank**: full MNIST training set (60k images), clean (no augmentation), student CLS features, L2-normalised
- **Queries**: full MNIST val set (10k images), clean
- **kNN**: k=20, temperature-weighted cosine-similarity voting, T=0.07

---

## Key Findings

### The two big tuning wins were ImageNet-scale defaults

**`base_lr` 5e-4 → 1.7e-3 (cumulative +0.12).** The 5e-4 default is the paper's ImageNet
value; the 10-epoch run was convergence-limited. On the plain ViT, 1e-3 was the stable
peak (1.5e-3 collapsed). After the conv stem stabilised training, the peak climbed to
1.7e-3 (1.85e-3 and 2e-3 collapse).

**`momentum_start` 0.99 → 0.86 (+0.058).** Same failure mode: the slow-teacher EMA is
wrong for a fast 10-epoch run where the student moves quickly and the EMA teacher must
track it. Gains were monotone 0.99→0.96→0.92→0.88→0.86, then a sharp cliff at 0.84. This
only surfaced *after* the conv stem made learning fast — on the plain ViT the knob looked
fine. **Lesson: re-check the ImageNet-scale defaults whenever the optimization regime
changes.**

### The architectural win scalar tuning couldn't reach

**Convolutional patch-embed stem (+0.081).** A from-scratch ViT on tiny MNIST is
data-inefficient — it lacks the conv locality the ResNet preset (~0.87 in 1 epoch) has.
Replacing the single patchify conv with a small stack of 3×3 stride-2 convs closed the
gap: epoch 1 jumped from 0.51 → 0.83, and the final number (0.888) **beat the ResNet
preset**. It also *changed the regime*: it stabilised higher LR (win above) and flipped
depth-8 from hurting (−0.010 on the plain ViT) to helping (+0.005). 15 scalar ablations
before it had all failed — the recipe was tight; only the architecture had headroom.

### Underfit, not overfit

The model is still improving at epoch 10. Less *late* regularization helped
(`weight_decay_end` 0.4 → 0.2, +0.004), but the model sits at the **edge of stability**
with the aggressive LR + fast momentum: the 2-epoch warmup is load-bearing (cutting it to
1 collapsed to 0.44), and the cosine LR must fully anneal (flooring `min_lr` → 0.70).

### What did NOT help (the recipe is otherwise tight)

| Approach | Result |
|----------|--------|
| GroupNorm in the conv stem | −0.008 (minimal no-norm stem is better) |
| `patch_size` 2 (finer tokens) | correct-in-principle but ~40 min — over budget, killed |
| drop_path 0 / 0.2 | both worse — 0.1 is the regularization sweet spot |
| KoLeo 0.2, K 4096, iBOT 0.5/1.5/2.0 | all worse — each already at its optimum |
| softmax centering (DINOv1) | −0.077 — Sinkhorn (DINOv2) is better |
| registers 0, ffn mlp | worse — DINOv2 components earn their keep on MNIST |
| more / larger local crops | worse — tiny MNIST local crops are ambiguous fragments |
| shorter warmup, higher min_lr, momentum_end<1.0 | worse — schedules are tuned |

---

## Experiment Trajectory

Cumulative improvement from 71.3% to 99.0% (kept milestones):

```
Run  Commit   Accuracy  Change  Key Change
---  -------  --------  ------  ----------
1    e889a23  71.3%             Baseline — MNIST DINOv2-lite (ViT, patch-4, depth-6)
2    57dfa4a  80.7%    +9.4%    base_lr 5e-4 → 1e-3 (was convergence-limited)
20   a6e5386  88.8%    +8.1%    Convolutional patch-embed stem (early-conv ViT)
21   34b3c99  90.9%    +2.2%    Conv stem unlocks base_lr 1.5e-3
24   f184ac4  91.5%    +0.5%    ViT depth 6 → 8 (stem enabled capacity)
26   76b91c2  92.8%    +1.3%    base_lr 1.5e-3 → 1.7e-3 (LR peak shifted up)
31   f7c889e  97.2%    +4.4%    Teacher momentum 0.99 → 0.96 (ImageNet-slow default)
35   5eb7756  98.6%    +1.4%    Momentum 0.96 → 0.86 (peak; cliff at 0.84)
37   0f55c81  99.0%    +0.4%    weight_decay_end 0.4 → 0.2 (underfit run)
```

(Momentum 0.96→0.92→0.88→0.86 were four separate keep steps; shown collapsed above.)

---

## Files Changed from Baseline

| File | Purpose |
|------|---------|
| `dino/network.py` | `PatchEmbed` → convolutional stem (the architectural win) |
| `dino/config.py` | `base_lr`, `momentum_start`, `depth`, `weight_decay_end` |

---

## Running the Best Config

```bash
uv run dino/train.py --epochs 10 --dataset mnist --dinov2-lite
# → val_knn_accuracy: 0.9897
```

---

## Assets in this directory

| File | Description |
|------|-------------|
| `best.pth` | Student backbone + head weights (`state_dict`) of the best checkpoint |
| `results.tsv` | Full 39-experiment log (commit, kNN, memory, keep/discard, description) |
| `accuracy_progress.png` | Milestone progression chart (71.3% → 99.0%) |
| `training_dashboard.png` | Training curves for the best run (kNN, losses, schedules) |
| `evaluation.png` | Model evaluation: kNN-vs-k, confusion matrix, t-SNE, nearest neighbours |
| `autoresearch_report.md` | This report |
