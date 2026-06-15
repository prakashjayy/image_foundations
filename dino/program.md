# autoresearch — DINOv2 on MNIST

Autonomous experiment loop for self-supervised representation learning.
Each run trains DINOv2 on MNIST and measures k-NN classification accuracy.

## Setup

Work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `jun10`).
   The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files** for full context:
   - `dino/config.py` — all hyperparameters with paper references, plus
     `apply_dinov2_lite()` / `apply_dinov2()` which set the budget-ViT defaults. **Modifiable.**
   - `dino/network.py` — ResNet **and** ViT backbones + projection / iBOT heads. **Modifiable.**
   - `dino/train.py` — Lightning training loop, schedules, k-NN eval, CLI flags. **Modifiable.**
   - `dino/loss.py` — DINO + iBOT cross-entropy, Sinkhorn-Knopp, KoLeo. **Do not modify.**
   - `dino/ds.py` — MNIST multi-crop dataset + collation. **Do not modify.**
   - `dino/transforms.py` — grayscale augmentation pipeline. **Do not modify.**
4. **Verify data exists**: MNIST auto-downloads to `./data/` on the first run.
   No manual prep needed.
5. **Initialize results.tsv**: Create with just the header row.
   The baseline is recorded after the first run.
6. **Confirm and go**.

---

## Experimentation

**Goal: maximise `val_knn_accuracy`** (higher is better — opposite of val_bpb).

**This run is fixed to three constraints:**
- **Epoch budget: 10.** Every experiment runs `--epochs 10` — do not increase it.
- **Dataset: MNIST.** Every run trains on MNIST via `--dataset mnist`.
- **Method: DINOv2 (budget ViT).** Every run passes `--dinov2-lite`: the full DINOv2
  ViT recipe (iBOT + KoLeo + Sinkhorn + SwiGLU + registers) but trimmed to 2 global +
  6 local crops and K=2048 for speed — calibrated at ~10 min / 10-epoch run, 4.3 GB
  VRAM. This is the **base** to scale up from; individual settings stay tunable (see
  "What you CAN modify"). The heavier `--dinov2` (8+8 crops, K=4096; ~32 min) and the
  `--dinov2-resnet` (ResNet + Sinkhorn + KoLeo; ~19 min, ~87% k-NN in 1 epoch) presets
  exist for comparison but are not the fixed method here.

Launch with:

```
uv run dino/train.py --epochs 10 --dataset mnist --dinov2-lite > run.log 2>&1
```

Use `--precision 32` on MPS/CPU machines where fp16 is unsupported:

```
uv run dino/train.py --epochs 10 --dataset mnist --dinov2-lite --precision 32 > run.log 2>&1
```

**What you CAN modify:**
- `dino/network.py` — ViT geometry (embed_dim, depth, heads, patch_size, mlp_ratio),
  backbone / head design
- `dino/config.py` — any hyperparameter (LR, batch size, temperatures, momentum, K),
  and the budget-ViT defaults inside `apply_dinov2_lite()` (which calls `apply_dinov2()`)
- `dino/train.py` — optimizer, schedules, EMA update rule, k-NN eval logic

> **Tuning DINOv2 knobs:** `--dinov2-lite` calls `apply_dinov2_lite()` → `apply_dinov2()`
> *after* the config defaults, so editing `LossConfig`/`BackboneConfig`/`HeadConfig`
> defaults for KoLeo weight, iBOT weight, registers, centering, FFN, crop count or K has
> **no effect**. To vary those, either edit the values inside `apply_dinov2_lite()` /
> `apply_dinov2()` (in `config.py`), or pass a granular override flag —
> `--koleo-weight`, `--ibot-weight`, `--num-registers`,
> `--teacher-centering {softmax,sinkhorn}`, `--ffn {mlp,swiglu}` — which take
> precedence over the preset. ViT geometry (embed_dim, depth, heads) lives in
> `BackboneConfig` and is *not* overridden, so edit it directly.

**What you CANNOT modify:**
- `dino/loss.py` — the DINO loss and center update are fixed
- `dino/ds.py` — data loading and multi-crop collation are fixed
- `dino/transforms.py` — augmentation pipeline is fixed
- Install new packages or add dependencies beyond `pyproject.toml`

---

## Output format

After the run finishes, the script prints:

```
---
val_knn_accuracy: 0.852300
total_seconds:    178.4
total_epochs:     10
peak_vram_mb:     0.0
num_params_M:     2.4
knn_samples:      1000
```

Extract the key metrics:

```
grep "^val_knn_accuracy:\|^peak_vram_mb:" run.log
```

If `grep` returns nothing the run crashed — read the traceback:

```
tail -n 50 run.log
```

---

## Logging results

Log every run to `results.tsv` (tab-separated — commas break in descriptions).
Do **not** commit `results.tsv`; leave it untracked by git.

```
commit	val_knn_accuracy	memory_gb	status	description
```

| Column | Notes |
|---|---|
| `commit` | short 7-char git hash |
| `val_knn_accuracy` | best accuracy achieved (e.g. `0.852300`); use `0.000000` for crashes |
| `memory_gb` | `peak_vram_mb / 1024`, rounded to `.1f`; use `0.0` for crashes or MPS |
| `status` | `keep`, `discard`, or `crash` |
| `description` | short summary of the change |

Example:

```
commit	val_knn_accuracy	memory_gb	status	description
a1b2c3d	0.521000	0.0	keep	baseline: 10 epochs, dinov2 default config
b2c3d4e	0.538000	0.0	keep	increase projection head K from 4096 to 8192
c3d4e5f	0.510000	0.0	discard	disable KoLeo (koleo_weight=0)
d4e5f6g	0.000000	0.0	crash	double ViT embed_dim to 384 (OOM)
```

---

## Simplicity criterion

All else being equal, simpler is better.
- A small gain (+0.002) that adds 20 lines of complex code — probably not worth it.
- A +0.002 gain from deleting code — definitely keep.
- Zero gain but much cleaner code — keep.
- When evaluating a change, weigh the complexity cost against the improvement.

---

## The experiment loop

LOOP FOREVER:

1. Check git state: current branch and commit.
2. Pick one idea. Edit `dino/network.py`, `dino/config.py`, or `dino/train.py`.
3. `git commit`
4. Run: `uv run dino/train.py --epochs 10 --dataset mnist --dinov2-lite [--precision 32] > run.log 2>&1`
5. Read results: `grep "^val_knn_accuracy:\|^peak_vram_mb:" run.log`
6. If empty → crashed. `tail -n 50 run.log`, fix if trivial, else log `crash` and move on.
7. Record in `results.tsv`.
8. If `val_knn_accuracy` improved → **keep** the commit, advance the branch.
9. If equal or worse → **discard**: `git reset --hard HEAD~1`

**Timeout**: the `--dinov2-lite` baseline is calibrated at ~61 s/epoch → **~10 min**
for a 10-epoch run (4.3 GB VRAM, NVIDIA L4). Allow up to **15 minutes** of headroom;
if a run exceeds that, kill it (`Ctrl-C`), treat as failure, discard and revert.
Heavier edits (more crops, larger ViT, patch_size 2 → 256 tokens) will push past this —
keep an eye on cost vs. the k-NN gain.

**NEVER STOP**: once the loop has begun, do NOT pause to ask the human whether
to continue. Run indefinitely until manually stopped. If you run out of obvious
ideas, try: changing ViT depth/width or patch size, KoLeo/iBOT weights, register
count, Sinkhorn vs softmax centering, temperature schedule, different EMA momentum
range, larger/smaller K, adding more local crops, adjusting crop scales in config.

---

## Ideas to try (ordered by likely impact)

These are starting points — feel free to deviate based on what you observe.

**DINOv2 components** (edit `apply_dinov2_lite()` / `apply_dinov2()` or pass override flags):

1. **KoLeo weight**: 0.0 / 0.05 / 0.1 / 0.2 — spreads features, helps k-NN/retrieval
2. **iBOT weight + mask ratio**: weight 0.5/1.0/2.0; `cfg.loss.mask_ratio` window
3. **Register tokens**: 0 vs 4 vs 8
4. **Centering**: `sinkhorn` vs `softmax` (DINO v1 EMA centering)
5. **FFN**: `swiglu` vs `mlp`

**ViT backbone** (`BackboneConfig` in `config.py`):

6. **Patch size**: 4 (8×8 = 64 tokens) vs 2 (16×16 = 256 tokens — finer, heavier)
7. **Depth / width**: `depth` 6→8/12, `embed_dim` 192→256/384 (keep dim/head = 64)
8. **Stochastic depth**: `drop_path` 0.0 / 0.1 / 0.2

**General** (any DINO):

9. **K (prototype dimension)**: 2048 / 4096 / 8192
10. **Teacher temperature schedule**: flatter warmup or higher final τ_t
11. **EMA momentum range**: tighter (0.998→1.0) vs wider (0.99→1.0)
12. **Local crop count / scales**: more local crops, adjust crop scales
13. **Batch size**: 128 vs 512 (with matching LR scaling)
