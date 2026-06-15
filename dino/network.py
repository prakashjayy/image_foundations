"""
DINO network for MNIST.

Architecture: g = h ∘ f  (paper Sec 3)
  f : ResNetBackbone  — lightweight ResNet with a self-attention block
  h : DINOHead        — MLP projection head with L2 bottleneck + weight-norm FC
  g : DINONet         — combines f and h; used identically for student and teacher
"""

import os
import sys

# Allow `uv run dino/network.py` — adds project root to sys.path before dino imports.
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from dino.config import BackboneConfig, DINOConfig, HeadConfig


# ---------------------------------------------------------------------------
# Backbone building blocks
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    """Standard pre-activation residual block (He et al. 2016).

    Paper uses ResNet-50 as the convnet backbone (Sec 3).  We use BasicBlock
    (two 3×3 convs) instead of Bottleneck — appropriate for a small network.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        # Projection shortcut when spatial size or channel count changes.
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.silu(out + self.shortcut(x))


class SpatialAttention(nn.Module):
    """Multi-head self-attention over flattened spatial tokens.

    Paper uses ViT which is entirely attention-based (Table 1, 12 blocks).
    Here we add one MHSA block after the last ResNet stage — the spatial
    feature map (4×4 = 16 tokens for global crops, 2×2 = 4 for local crops)
    is treated as a token sequence, mirroring how ViT patch tokens attend
    to each other before the [CLS] readout.

    LayerNorm + residual connection follows standard Transformer convention
    (paper Sec 3.2, "pre-norm" variant from ViT).
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Flatten spatial dims into a token sequence: (B, H*W, C)
        tokens = x.flatten(2).transpose(1, 2)
        normed = self.norm(tokens)
        attended, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attended          # residual connection
        return tokens.transpose(1, 2).reshape(B, C, H, W)


# ---------------------------------------------------------------------------
# Backbone  f
# ---------------------------------------------------------------------------

class ResNetBackbone(nn.Module):
    """Lightweight ResNet followed by a single self-attention block.

    Spatial trace for a 32×32 input (global crop):
        stem           →  32×32
        layer1 stride1 →  32×32
        layer2 stride2 →  16×16
        layer3 stride2 →   8×8
        layer4 stride2 →   4×4   ← attention applied here (16 tokens)
        AdaptiveAvgPool→   1×1   → feat_dim-d vector

    For 14×14 local crops the same path gives a 2×2 attention grid (4 tokens),
    which still works because AdaptiveAvgPool handles arbitrary spatial size.
    """

    def __init__(self, cfg: BackboneConfig, in_channels: int = 1):
        super().__init__()
        ch = cfg.channels   # (32, 64, 128, 256)
        bl = cfg.blocks     # (1,  1,  2,   1)

        # Stem: single 3×3 conv with no striding — MNIST is already 32×32, a
        # large-kernel / strided stem like ImageNet ResNet would over-shrink it.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, ch[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.SiLU(),
        )

        self.layer1 = self._make_layer(ch[0], ch[0], bl[0], stride=1)
        self.layer2 = self._make_layer(ch[0], ch[1], bl[1], stride=2)
        self.layer3 = self._make_layer(ch[1], ch[2], bl[2], stride=2)
        self.layer4 = self._make_layer(ch[2], ch[3], bl[3], stride=2)

        self.pool = nn.AdaptiveMaxPool2d(1)
        self.out_dim = ch[-1]   # feature width seen by the projection head

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, n: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, n):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask=None):
        "Returns (cls_feat, patch_feat); `mask` is ignored (ResNet has no patch tokens for iBOT)."
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)     # (B, feat_dim)
        return x, None


# ---------------------------------------------------------------------------
# ViT backbone  f  (DINOv2 — exposes patch tokens for the iBOT loss)
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    "Convolutional stem (early-conv ViT, Xiao et al. 2021): log2(patch) stacked 3x3 stride-2 convs give the ViT conv locality the plain patchify lacks, downsampling by `patch` to the same token grid."

    def __init__(self, in_ch: int, embed_dim: int, patch: int):
        super().__init__()
        assert patch & (patch - 1) == 0, "conv stem needs a power-of-2 patch size"
        n = patch.bit_length() - 1                       # number of stride-2 convs = log2(patch)
        chs = [in_ch] + [max(embed_dim // (2 ** (n - i - 1)), 24) for i in range(n)]
        layers: list[nn.Module] = []
        for i in range(n):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 3, stride=2, padding=1), nn.GELU()]
        layers.append(nn.Conv2d(chs[-1], embed_dim, 1))  # 1x1 project to D
        self.proj = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        x = self.proj(x)                       # (B, D, H', W')
        H, W = x.shape[-2:]
        return x.flatten(2).transpose(1, 2), (H, W)   # (B, N, D), grid


class Attention(nn.Module):
    "Standard multi-head self-attention (DINOv2 attention.py) via scaled_dot_product_attention."

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class SwiGLUFFN(nn.Module):
    "Gated SwiGLU feed-forward (DINOv2 swiglu_ffn.py): W3·(SiLU(W1 x) ⊙ W2 x)."

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3  = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class MLPFFN(nn.Module):
    "Plain GELU MLP feed-forward (DINOv2 mlp.py), used by distilled models."

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    "Per-channel learnable residual gain γ (DINOv2 Sec 4); init ~1e-5 stabilises deep training."

    def __init__(self, dim: int, init: float):
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


def drop_path(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    "Stochastic depth: drop the whole residual branch for a random `p` fraction of the batch."
    if p == 0.0 or not training:
        return x
    keep = 1.0 - p
    mask = torch.empty(x.shape[0], 1, 1, device=x.device, dtype=x.dtype).bernoulli_(keep)
    return x * mask / keep


class Block(nn.Module):
    "Pre-norm transformer block (DINOv2 block.py): LN→attn→LayerScale→＋, LN→FFN→LayerScale→＋."

    def __init__(self, dim, heads, mlp_ratio, ffn, ls_init, drop_path_rate):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1, self.attn, self.ls1 = nn.LayerNorm(dim), Attention(dim, heads), LayerScale(dim, ls_init)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLUFFN(dim, hidden) if ffn == "swiglu" else MLPFFN(dim, hidden)
        self.ls2 = LayerScale(dim, ls_init)
        self.drop_path_rate = drop_path_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + drop_path(self.ls1(self.attn(self.norm1(x))), self.drop_path_rate, self.training)
        x = x + drop_path(self.ls2(self.ffn(self.norm2(x))), self.drop_path_rate, self.training)
        return x


class ViTBackbone(nn.Module):
    """DINOv2 Vision Transformer: patch-embed → [CLS] + registers + patches → N blocks → norm.

    Returns (cls_feat, patch_feat). The student can mask patches (iBOT): masked patch
    embeddings are replaced by a learnable mask token before the blocks (DINOv2 Sec 4).
    Absolute learnable position embeddings are bicubically interpolated for local crops
    whose grid differs from the global one — there is no RoPE (that is DINOv3).
    """

    def __init__(self, cfg: BackboneConfig, in_channels: int, img_size: int):
        super().__init__()
        d, p = cfg.embed_dim, cfg.patch_size
        self.patch_size, self.embed_dim, self.out_dim = p, d, d
        self.grid = img_size // p                       # base (global) token grid, e.g. 8

        self.patch_embed = PatchEmbed(in_channels, d, p)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, d))
        self.mask_token  = nn.Parameter(torch.zeros(1, d))
        self.pos_embed   = nn.Parameter(torch.zeros(1, 1 + self.grid * self.grid, d))
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, cfg.num_register_tokens, d))
            if cfg.num_register_tokens else None
        )
        self.blocks = nn.ModuleList([
            Block(d, cfg.vit_heads, cfg.mlp_ratio, cfg.ffn, cfg.layerscale_init, cfg.drop_path)
            for _ in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(d)
        self.n_reg = 0 if self.register_tokens is None else cfg.num_register_tokens

        for t in (self.pos_embed, self.cls_token, self.mask_token):
            nn.init.trunc_normal_(t, std=0.02)
        if self.register_tokens is not None:
            nn.init.trunc_normal_(self.register_tokens, std=0.02)

    def _interp_pos(self, H: int, W: int) -> torch.Tensor:
        "Position embedding for an H×W patch grid, bicubically interpolated from the base grid."
        if H == self.grid and W == self.grid:
            return self.pos_embed
        cls_pos, patch_pos = self.pos_embed[:, :1], self.pos_embed[:, 1:]
        patch_pos = patch_pos.reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos.float(), size=(H, W), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, H * W, -1).to(cls_pos.dtype)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x: torch.Tensor, mask=None):
        "Returns (cls_feat (B,D), patch_feat (B,N,D)); `mask` (B,N) bool swaps masked patches for the mask token."
        B = x.shape[0]
        tokens, (H, W) = self.patch_embed(x)            # (B, N, D)
        if mask is not None:
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)
        x = torch.cat([self.cls_token.expand(B, -1, -1), tokens], dim=1)
        x = x + self._interp_pos(H, W)
        if self.register_tokens is not None:
            reg = self.register_tokens.expand(B, -1, -1)
            x = torch.cat([x[:, :1], reg, x[:, 1:]], dim=1)   # [CLS, registers, patches]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0], x[:, 1 + self.n_reg:]           # cls_feat, patch_feat


# ---------------------------------------------------------------------------
# Projection head  h
# ---------------------------------------------------------------------------

class DINOHead(nn.Module):
    """DINO projection head: n-layer MLP → L2 norm → weight-norm FC.

    Paper (Sec 3 / Appendix C):
    - 3-layer MLP, hidden=2048, GELU activations, no BN.
    - "Last layer of the MLP is without GELU."
    - ℓ2 normalisation between MLP and final FC (the "L2 bottleneck").
      Ablation (Appendix C): training collapses without it at depth ≥ 3.
    - Final layer uses weight normalisation [Salimans & Kingma 2016];
      weight_g is frozen so only the direction is learnt.
    - No bias on the final layer.
    """

    def __init__(self, cfg: HeadConfig, in_dim: int):
        super().__init__()
        act = nn.GELU() if cfg.activation == "gelu" else nn.ReLU(inplace=True)

        # Build the MLP: (n_layers - 1) hidden layers + one bottleneck layer.
        layers: list[nn.Module] = []
        cur = in_dim
        for i in range(cfg.n_layers):
            is_last = i == cfg.n_layers - 1
            out = cfg.bottleneck_dim if is_last else cfg.hidden_dim
            layers.append(nn.Linear(cur, out))
            if not is_last:
                layers.append(act)
            cur = out
        self.mlp = nn.Sequential(*layers)

        # Weight-normalised output layer (no bias).
        # Paper: "weight normalised fully connected layer with K dimensions."
        last = nn.Linear(cfg.bottleneck_dim, cfg.out_dim, bias=False)
        self.last_layer = nn.utils.weight_norm(last)
        # Freeze weight_g (magnitude) — only train direction.
        # Matches norm_last_layer=True in the official DINO code.
        self.last_layer.weight_g.data.fill_(1.0)
        self.last_layer.weight_g.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, p=2)    # L2 bottleneck (paper Appendix C)
        x = self.last_layer(x)
        return x


# ---------------------------------------------------------------------------
# Full network  g = h ∘ f
# ---------------------------------------------------------------------------

class DINONet(nn.Module):
    """Student / teacher network: backbone + projection head.

    Both student and teacher share this exact class with the same architecture.
    They differ only in how their parameters are updated:
      - Student : standard gradient updates.
      - Teacher : EMA of the student (no gradients, updated in train.py).

    Paper (Sec 3): "we do not have a predictor, resulting in the exact same
    architecture in both student and teacher networks."
    """

    def __init__(self, cfg: DINOConfig):
        super().__init__()
        if cfg.backbone.name == "vit":
            self.backbone = ViTBackbone(cfg.backbone, cfg.data.in_channels, cfg.data.global_crop_size)
        else:
            self.backbone = ResNetBackbone(cfg.backbone, in_channels=cfg.data.in_channels)
        self.head = DINOHead(cfg.head, in_dim=self.backbone.out_dim)
        # Untied second head for the iBOT patch loss (DINOv2 Sec 4: separate heads
        # beat sharing at scale). Built only when iBOT is enabled.
        self.ibot_head = (
            DINOHead(cfg.head, in_dim=self.backbone.out_dim)
            if cfg.loss.ibot_weight > 0 else None
        )

    def forward(self, x: torch.Tensor, mask=None) -> dict:
        "Dict: 'dino' (B,K) cls logits, 'feat' (B,D) cls feature, 'patch_feat' (B,N,D) raw patch tokens or None."
        cls_feat, patch_feat = self.backbone(x, mask)
        return {"dino": self.head(cls_feat), "feat": cls_feat, "patch_feat": patch_feat}

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone-only features used for k-NN evaluation (paper Appendix F.1)."""
        return self.backbone(x)[0]


# ---------------------------------------------------------------------------
# Helper: build student + teacher pair
# ---------------------------------------------------------------------------

def build_student_teacher(cfg: DINOConfig) -> tuple[DINONet, DINONet]:
    """Create student and teacher with identical initialisation.

    Paper (Algorithm 1): "gt.params = gs.params" at the start of training.
    Teacher parameters are frozen; EMA update happens in the training loop.

    We build the teacher as a separate DINONet and copy weights via state_dict
    rather than deepcopy — deepcopy fails after weight_norm hooks are installed
    (PyTorch known issue; deepcopy of non-leaf tensors is not supported).
    """
    student = DINONet(cfg)
    teacher = DINONet(cfg)
    teacher.load_state_dict(student.state_dict())

    # Teacher receives no gradients — updated only via EMA.
    for p in teacher.parameters():
        p.requires_grad = False

    return student, teacher


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from dino.config import cfg
    from dino.loss import DINOLoss

    torch.manual_seed(0)
    student, teacher = build_student_teacher(cfg)
    student.eval()
    teacher.eval()

    B = 4
    # Paper: 2 global crops (resized to global_crop_size) + n_local local crops.
    global_crops = [torch.randn(B, cfg.data.in_channels, cfg.data.global_crop_size,
                                cfg.data.global_crop_size) for _ in range(cfg.data.n_global_crops)]
    local_crops  = [torch.randn(B, cfg.data.in_channels, cfg.data.local_crop_size,
                                cfg.data.local_crop_size) for _ in range(cfg.data.n_local_crops)]

    with torch.no_grad():
        student_out = [student(v)["dino"] for v in global_crops + local_crops]
        teacher_out = [teacher(v)["dino"] for v in global_crops]

    print("=" * 55)
    print("Network output shapes")
    print("=" * 55)
    print(f"  Student  ({cfg.data.n_global_crops} global + {cfg.data.n_local_crops} local crops)")
    for i, s in enumerate(student_out):
        tag = "global" if i < cfg.data.n_global_crops else "local"
        print(f"    [{tag} {i}]  {tuple(s.shape)}  "
              f"min={s.min():.3f}  max={s.max():.3f}")
    print(f"  Teacher  ({cfg.data.n_global_crops} global crops only)")
    for i, t in enumerate(teacher_out):
        print(f"    [global {i}]  {tuple(t.shape)}  "
              f"min={t.min():.3f}  max={t.max():.3f}")

    print()
    print("Backbone features (used for k-NN eval)")
    feats = student.get_features(global_crops[0])
    print(f"    {tuple(feats.shape)}  — backbone feat_dim={cfg.backbone.feat_dim}")

    print()
    print("Parameter counts")
    def n_params(m): return sum(p.numel() for p in m.parameters())
    print(f"    backbone : {n_params(student.backbone):>9,}")
    print(f"    head     : {n_params(student.head):>9,}")
    print(f"    total    : {n_params(student):>9,}")
    print(f"    teacher frozen: "
          f"{all(not p.requires_grad for p in teacher.parameters())}")

    print()
    print("DINO loss (one batch, teacher_temp=0.04)")
    # Re-run with grad for loss
    student.train()
    student_out_g = [student(v)["dino"] for v in global_crops + local_crops]
    teacher_out_g = [teacher(v)["dino"] for v in global_crops]
    loss_fn = DINOLoss(cfg)
    loss = loss_fn(student_out_g, teacher_out_g, teacher_temp=0.04)
    print(f"    loss = {loss.item():.4f}  (≈ ln({cfg.head.out_dim}) = {torch.log(torch.tensor(float(cfg.head.out_dim))):.4f} at init)")
    print("=" * 55)
