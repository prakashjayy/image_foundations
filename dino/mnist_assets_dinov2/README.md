Implemented DINOv2-lite (a budget Vision Transformer with iBOT + KoLeo + Sinkhorn-Knopp + SwiGLU + register tokens), and ran it in auto-research mode across 39 experiments to find the optimal architecture and training parameters — no labels used at any point.

![Accuracy progress across 39 experiments](accuracy_progress.png)

A kNN classifier on the frozen backbone features reached **98.97% accuracy** (configured k=20) — up from a 71.3% baseline, and clearing the tuned DINO-ResNet preset along the way. The model never saw a single label during training, only raw images. The training budget is just **10 epochs**; the auto-research loop committed each config change, trained, and rolled back anything that didn't improve validation accuracy.

---

The interesting part: unlike the DINO-ResNet run, this DINOv2 recipe was **already well-tuned**. Fifteen single-knob ablations in a row all failed — iBOT weight, KoLeo, K, mask ratio, centering, registers, crop counts, temperatures were each already at their optimum. Almost all of the gain came from **two ImageNet-scale defaults that were wrong for a fast 10-epoch run**, plus **one architectural change** that scalar tuning could never reach.

**Architecture — the unlock (+8.1%)**
- Replaced the plain patchify patch-embed (a single strided conv) with a small **convolutional stem** — stacked 3×3 stride-2 convs (the "early-conv ViT", Xiao et al. 2021). A from-scratch ViT on 28-px digits lacks the conv locality a ResNet has; adding it back made **epoch-1 accuracy jump from 51% → 83%** and pushed the final number past the ResNet preset. It also *changed the regime*: it stabilised a much higher learning rate, and flipped extra depth (6 → 8 blocks) from hurting to helping.

**Two mis-scaled ImageNet defaults — the big tuning wins**
- **Learning rate 5e-4 → 1.7e-3** (~+12% cumulative). The paper's ImageNet LR was far too conservative for a convergence-limited 10-epoch run. On the plain ViT the stable ceiling was 1e-3; once the conv stem stabilised training, the peak climbed to 1.7e-3.
- **Teacher EMA momentum 0.99 → 0.86** (+5.8%). The slow-teacher default starves a fast run — the EMA teacher has to *track* a student that moves quickly in only 10 epochs. This one only surfaced *after* the conv stem made learning fast; on the slow plain ViT the knob looked fine.

**Regularization tuned to the short budget (+0.4%)**
- **Weight decay end 0.4 → 0.2.** The model is still improving at epoch 10 (underfit), so less late regularization helps. The flip side: it sits at the edge of stability — the 2-epoch LR warmup is load-bearing (cutting it to 1 collapsed accuracy to 44%).

The takeaway: when a recipe is already tight, the wins aren't knob-twiddling — they're the few **mis-scaled defaults** (LR, EMA momentum — both "re-check these whenever the optimization regime changes") and the **architecture**.

---

![Training dashboard — best run metrics](training_dashboard.png)

![Model evaluation — kNN sweep, confusion matrix, t-SNE, nearest neighbours](evaluation.png)

> The bundled `best.pth` and the two figures above are a **fresh retrain** of the best config (commit `0f55c81`); the original checkpoint's weights weren't retained. With no fixed seed, run-to-run variance is ~±0.5pp — this checkpoint evaluates to **98.38%** kNN versus the **98.97%** logged best. Full per-experiment numbers are in `results.tsv`; the writeup is in `autoresearch_report.md`.
