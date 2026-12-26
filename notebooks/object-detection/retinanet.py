"""RetinaNet in PyTorch, as built in Parts 2 to 7 of the Object Detection course."""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.ops import batched_nms, box_iou, masks_to_boxes

STRIDES = (8, 16, 32, 64, 128)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def show_boxes(img, boxes, color="lime", scores=None, ax=None, lw=2):
    "Draw boxes on a normalised image tensor"
    if ax is None: ax = plt.subplots(figsize=(5, 5))[1]
    img = img.cpu() * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]
    ax.imshow(img.permute(1, 2, 0).clamp(0, 1))
    for i, (x1, y1, x2, y2) in enumerate(boxes.tolist()):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, lw=lw))
        if scores is not None:
            ax.text(x1, y1, f"{scores[i]:.2f}", fontsize=8, va="bottom", backgroundcolor=color)
    ax.axis("off")
    return ax


# Part 2: anchors
def base_anchors(size, ratios=(0.5, 1, 2), scales=(1, 2 ** (1 / 3), 2 ** (2 / 3))):
    "Anchors of every ratio (height/width) and scale, centred on (0, 0)"
    boxes = []
    for ratio in ratios:
        for scale in scales:
            area = (size * scale) ** 2
            w = math.sqrt(area / ratio)
            h = w * ratio
            boxes.append([-w / 2, -h / 2, w / 2, h / 2])
    return torch.tensor(boxes)


def make_centers(image_size, stride):
    "The (x, y) centre of every feature map cell, in image pixels"
    n = math.ceil(image_size / stride)
    c = (torch.arange(n) + 0.5) * stride
    y, x = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([x, y], dim=-1).reshape(-1, 2)


def make_anchors(image_size, strides=STRIDES, size_per_stride=4, **kwargs):
    "All anchors for a square image, as (x1, y1, x2, y2)"
    levels = []
    for stride in strides:
        centers = make_centers(image_size, stride)
        base = base_anchors(size_per_stride * stride, **kwargs)
        levels.append((centers.repeat(1, 2)[:, None] + base[None]).reshape(-1, 4))
    return torch.cat(levels)


# Part 3: network
class Backbone(nn.Module):
    "ResNet-50 that returns the feature maps at strides 8, 16 and 32"
    def __init__(self):
        super().__init__()
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4

    def forward(self, x):
        c3 = self.layer2(self.stem(x))
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c3, c4, c5


class FPN(nn.Module):
    "Turn C3, C4 and C5 into P3 to P7, all with the same number of channels"
    def __init__(self, in_channels=(512, 1024, 2048), channels=256):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, channels, 1) for c in in_channels)
        self.smooth = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=1) for _ in in_channels)
        self.p6 = nn.Conv2d(in_channels[-1], channels, 3, stride=2, padding=1)
        self.p7 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, features):
        c3, c4, c5 = features
        p5 = self.lateral[2](c5)
        p4 = self.lateral[1](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral[0](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p3, p4, p5 = (s(p) for s, p in zip(self.smooth, (p3, p4, p5)))
        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))
        return p3, p4, p5, p6, p7


class Head(nn.Module):
    "Four conv layers, then `outputs` values for each anchor"
    def __init__(self, num_anchors, outputs, channels=256, bias=0.0):
        super().__init__()
        layers = []
        for _ in range(4):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()]
        self.convs = nn.Sequential(*layers)
        self.out = nn.Conv2d(channels, num_anchors * outputs, 3, padding=1)
        self.outputs = outputs
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        nn.init.constant_(self.out.bias, bias)

    def forward(self, x):
        x = self.out(self.convs(x))                                   # B, A*outputs, H, W
        return x.permute(0, 2, 3, 1).reshape(len(x), -1, self.outputs)  # B, H*W*A, outputs


class RetinaNet(nn.Module):
    def __init__(self, num_classes=1, num_anchors=9, box_outputs=4, prior=0.01):
        super().__init__()
        self.backbone, self.fpn = Backbone(), FPN()
        self.cls_head = Head(num_anchors, num_classes, bias=-math.log((1 - prior) / prior))
        self.box_head = Head(num_anchors, box_outputs)

    def forward(self, x):
        features = self.fpn(self.backbone(x))
        cls = torch.cat([self.cls_head(f) for f in features], dim=1)
        box = torch.cat([self.box_head(f) for f in features], dim=1)
        return cls, box

    def train(self, mode=True):
        "Keep the pretrained batch norm statistics fixed, as our batches are small"
        super().train(mode)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d): m.eval()
        return self


# Part 4: matching anchors to objects
def match_anchors(anchors, gt_boxes, pos_iou=0.5, neg_iou=0.4):
    "For each anchor: the index of its object, -1 for background, -2 to ignore it"
    if len(gt_boxes) == 0:
        return torch.full((len(anchors),), -1, device=anchors.device)
    iou = box_iou(anchors, gt_boxes)
    best_iou, matched = iou.max(dim=1)
    matched[best_iou < pos_iou] = -2
    matched[best_iou < neg_iou] = -1
    matched[iou.argmax(dim=0)] = torch.arange(len(gt_boxes), device=anchors.device)
    return matched


def to_cxcywh(boxes):
    x1, y1, x2, y2 = boxes.unbind(-1)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def encode(boxes, anchors):
    "Describe each box as an offset from its anchor"
    x, y, w, h = to_cxcywh(boxes)
    ax, ay, aw, ah = to_cxcywh(anchors)
    return torch.stack([(x - ax) / aw, (y - ay) / ah, torch.log(w / aw), torch.log(h / ah)], dim=-1)


def decode(offsets, anchors):
    "Undo `encode`: apply the predicted offsets to the anchors"
    dx, dy, dw, dh = offsets.unbind(-1)
    ax, ay, aw, ah = to_cxcywh(anchors)
    x, y = ax + dx * aw, ay + dy * ah
    w, h = aw * torch.exp(dw.clamp(max=4)), ah * torch.exp(dh.clamp(max=4))
    return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=-1)


# Part 5: losses
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * (1 - p_t) ** gamma * ce


def l1_box_loss(pred, anchors, gt_boxes):
    return F.smooth_l1_loss(pred, encode(gt_boxes, anchors), beta=0.1, reduction="sum")


def retinanet_loss(cls, box, anchors, targets, matcher=match_anchors, box_loss=l1_box_loss):
    "Classification and box loss for a batch, each divided by the number of positive anchors"
    cls_total, box_total, num_pos = 0, 0, 0
    for c, b, target in zip(cls, box, targets):
        matched = matcher(anchors, target["boxes"])
        pos, used = matched >= 0, matched != -2
        labels = torch.zeros_like(c)
        labels[pos, target["labels"][matched[pos]]] = 1
        cls_total = cls_total + focal_loss(c[used], labels[used]).sum()
        box_total = box_total + box_loss(b[pos], anchors[pos], target["boxes"][matched[pos]])
        num_pos += pos.sum().item()
    return cls_total / max(num_pos, 1), box_total / max(num_pos, 1)


# Part 6: data, training and inference
class PennFudan(Dataset):
    def __init__(self, root, files, image_size=512, train=False):
        self.root, self.files, self.image_size, self.train = Path(root), files, image_size, train

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        name = self.files[i]
        img = Image.open(self.root / "PNGImages" / f"{name}.png").convert("RGB")
        mask = torch.from_numpy(np.array(Image.open(self.root / "PedMasks" / f"{name}_mask.png")))
        ids = mask.unique()[1:]                                   # 0 is the background
        boxes = masks_to_boxes(mask == ids[:, None, None])

        scale = self.image_size / max(img.size)
        w, h = round(img.width * scale), round(img.height * scale)
        img = TF.to_tensor(img.resize((w, h)))
        boxes = boxes * scale
        if self.train and torch.rand(1) < 0.5:
            img = img.flip(-1)
            boxes = torch.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], dim=1)
        img = F.pad(TF.normalize(img, MEAN, STD), (0, self.image_size - w, 0, self.image_size - h))
        return img, {"boxes": boxes, "labels": torch.zeros(len(boxes), dtype=torch.long)}


def collate(batch):
    imgs, targets = zip(*batch)
    return torch.stack(imgs), list(targets)


def get_loaders(root, image_size=512, batch_size=4, num_valid=40, seed=0):
    files = sorted(p.stem for p in (Path(root) / "PNGImages").glob("*.png"))
    order = torch.randperm(len(files), generator=torch.Generator().manual_seed(seed)).tolist()
    files = [files[i] for i in order]
    train = PennFudan(root, files[num_valid:], image_size, train=True)
    valid = PennFudan(root, files[:num_valid], image_size)
    return (DataLoader(train, batch_size, shuffle=True, collate_fn=collate, drop_last=True),
            DataLoader(valid, batch_size, collate_fn=collate))


def get_device():
    if torch.cuda.is_available(): return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(model, loader, anchors, epochs=8, lr=1e-4, loss_fn=retinanet_loss):
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(loader))
    history = []
    model.train()
    for epoch in range(epochs):
        losses = []
        for imgs, targets in loader:
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            parts = loss_fn(*model(imgs.to(device)), anchors, targets)
            loss = sum(parts)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append([p.item() for p in parts])
        history.append(np.mean(losses, axis=0))
        print(f"epoch {epoch + 1}: " + ", ".join(f"{v:.3f}" for v in history[-1]))
    return np.array(history)


def postprocess(scores, boxes, image_size, score_thr=0.05, nms_iou=0.5, max_boxes=100):
    "Drop low scores, clip to the image and remove duplicates with NMS"
    score, label = scores.max(dim=1)
    keep = score > score_thr
    score, label, boxes = score[keep], label[keep], boxes[keep].clamp(0, image_size)
    keep = batched_nms(boxes, score, label, nms_iou)[:max_boxes]
    return {"boxes": boxes[keep], "scores": score[keep], "labels": label[keep]}


@torch.no_grad()
def predict(model, imgs, anchors):
    model.eval()
    cls, box = model(imgs.to(anchors.device))
    return [postprocess(c.sigmoid(), decode(b, anchors), imgs.shape[-1]) for c, b in zip(cls, box)]


# Part 7: evaluation
def label_predictions(pred_boxes, gt_boxes, iou_thr=0.5):
    "True for each prediction (sorted by score) that finds an object no earlier one has found"
    found, correct = set(), []
    iou = box_iou(pred_boxes, gt_boxes) if len(gt_boxes) else torch.zeros(len(pred_boxes), 1)
    for row in iou:
        free = [j for j in range(len(gt_boxes)) if j not in found]
        best = max(free, key=lambda j: row[j], default=None)
        hit = best is not None and row[best].item() >= iou_thr
        if hit: found.add(best)
        correct.append(hit)
    return correct


def precision_recall(preds, targets, iou_thr=0.5):
    "Precision and recall after each prediction, going from the highest score to the lowest"
    scores, correct, num_gt = [], [], 0
    for pred, target in zip(preds, targets):
        scores += pred["scores"].tolist()
        correct += label_predictions(pred["boxes"].cpu(), target["boxes"].cpu(), iou_thr)
        num_gt += len(target["boxes"])
    tp = np.array(correct, dtype=float)[np.argsort(-np.array(scores), kind="stable")].cumsum()
    return tp / np.arange(1, len(tp) + 1), tp / num_gt


def average_precision(precision, recall):
    "Area under the precision-recall curve, sampled at 101 recall values as COCO does"
    if len(precision) == 0: return 0.0
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.append(precision, 0)[idx].mean())


def evaluate(model, loader, anchors, predict_fn=predict):
    "AP50, AP75 and AP averaged over IoU thresholds from 0.5 to 0.95, for a single class"
    preds, targets = [], []
    for imgs, target in loader:
        preds += predict_fn(model, imgs, anchors)
        targets += target
    aps = {t: average_precision(*precision_recall(preds, targets, t)) for t in np.arange(50, 100, 5) / 100}
    return {"AP": np.mean(list(aps.values())), "AP50": aps[0.5], "AP75": aps[0.75]}
