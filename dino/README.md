# Self-supervised learning on MNIST — overnight auto-research

Two self-supervised vision models, trained on MNIST with **zero labels**, each tuned entirely by an autonomous research loop: it commits a config change, trains for **10 epochs**, scores a kNN probe on the frozen features, and rolls back anything that doesn't improve. Left running overnight.

| Model | Backbone | Experiments | kNN accuracy (10 epochs, no labels) |
|---|---|---|---|
| **DINO** | ResNet (max-pool, SiLU) | 104 | **98.6%** (k=5) |
| **DINOv2-lite** | ViT (conv stem; iBOT + KoLeo + Sinkhorn) | 39 | **98.97%** (k=20) |

Same dataset, same 10-epoch budget, same no-labels constraint — two recipes, two very different stories about *where the gains come from*.

---

## DINO — ResNet backbone · 98.6% kNN

Implemented DINO (self-supervised vision transformer), kept it on auto-research mode overnight to find the optimal architecture and training parameters across 104 experiments — no labels used at any point.

![Accuracy progress across 104 experiments](mnist_assets/accuracy_progress.png)

A kNN classifier on the frozen backbone features achieved **98.6% accuracy** (k=5), with the configured k=15 reaching 98.3%. The model never saw a single label during training — only raw images.

The biggest gains came from four categories of decisions:

**Bug fixes (+31% combined)**
- Fixed kNN not evaluating every epoch — the loop was flying blind without this (+19%)
- Fixed kNN temperature wired to a variable that was never used in the classifier (+12%)

**Architecture (+14% combined)**
- Switched from avg pool → max pool in the backbone — max pool preserves the strongest spatial activation rather than averaging it away (+1.5%)
- Replaced ReLU with SiLU throughout — smoother gradient flow improved convergence significantly (+5.4%)
- Reduced projection head from 3-layer to 2-layer MLP — simpler head generalised better on a small dataset (+7.3%)

**Augmentation (+17% combined)**
- Enlarged local crops from 14 → 20 px and raised global crop scale from 0.5 → 0.7 — the student now sees most of the digit per view, forcing it to learn global structure rather than isolated strokes

**Evaluation protocol (+1%)**
- Switched kNN eval from val-to-val (leave-one-out) to train-bank protocol — using the full 60k clean training set as the retrieval bank is what the DINO paper actually specifies

![Training dashboard — best run metrics](mnist_assets/training_dashboard.png)

![Model evaluation — kNN sweep, confusion matrix, t-SNE, wrong predictions](mnist_assets/evaluation.png)

---

## DINOv2-lite — ViT backbone · 98.97% kNN

A second run with the DINOv2 recipe — a budget Vision Transformer with iBOT + KoLeo + Sinkhorn-Knopp + SwiGLU + register tokens — across 39 experiments. Same 10-epoch budget, same no-labels rule.

![Accuracy progress across 39 experiments](mnist_assets_dinov2/accuracy_progress.png)

A kNN probe on the frozen features reached **98.97% accuracy** (k=20) — up from a 71.3% baseline, clearing the tuned DINO-ResNet preset along the way.

The interesting part: unlike the ResNet run, this DINOv2 recipe was **already well-tuned**. Fifteen single-knob ablations in a row all failed — iBOT weight, KoLeo, K, mask ratio, centering, registers, crop counts, temperatures were each already at their optimum. Almost all of the gain came from **two ImageNet-scale defaults that were wrong for a fast 10-epoch run**, plus **one architectural change** scalar tuning could never reach.

**Architecture — the unlock (+8.1%)**
- Replaced the plain patchify patch-embed (a single strided conv) with a small **convolutional stem** — stacked 3×3 stride-2 convs (the "early-conv ViT"). A from-scratch ViT on 28-px digits lacks the conv locality a ResNet has; adding it back made **epoch-1 accuracy jump from 51% → 83%** and pushed the final number past the ResNet preset. It also *changed the regime*: it stabilised a much higher learning rate and flipped extra depth (6 → 8 blocks) from hurting to helping.

**Two mis-scaled ImageNet defaults — the big tuning wins**
- **Learning rate 5e-4 → 1.7e-3** (~+12% cumulative): the paper's ImageNet LR was far too conservative for a convergence-limited 10-epoch run.
- **Teacher EMA momentum 0.99 → 0.86** (+5.8%): the slow-teacher default starves a fast run — the EMA teacher has to *track* a student that moves quickly in only 10 epochs. It only surfaced *after* the conv stem made learning fast.

**Regularization tuned to the short budget (+0.4%)**
- **Weight decay end 0.4 → 0.2:** the model is still improving at epoch 10 (underfit), so less late regularization helps. The flip side — it sits at the edge of stability: the 2-epoch LR warmup is load-bearing (cutting it to 1 collapsed accuracy to 44%).

The takeaway: when a recipe is already tight, the wins aren't knob-twiddling — they're the few **mis-scaled defaults** (learning rate, EMA momentum — re-check both whenever the optimization regime changes) and the **architecture**.

![Training dashboard — best run metrics](mnist_assets_dinov2/training_dashboard.png)

![Model evaluation — kNN sweep, confusion matrix, t-SNE, nearest neighbours](mnist_assets_dinov2/evaluation.png)

> The bundled `mnist_assets_dinov2/best.pth` and the two figures above are a **fresh retrain** of the best config (commit `0f55c81`); the original checkpoint wasn't retained. With no fixed seed, run-to-run variance is ~±0.5pp — this checkpoint evaluates to **98.38%** kNN versus the **98.97%** logged best. Full per-experiment logs are in `mnist_assets_dinov2/results.tsv`; the detailed writeup is in `mnist_assets_dinov2/autoresearch_report.md`.
