"Networks from the Looped Networks course, and helpers to train and test them"
__all__ = ['conv_bn', 'BasicBlock', 'Bottleneck', 'res_stage', 'ResNet', 'cifar_resnet', 'ConvNeXtBlock', 'GRN', 'ConvNeXtV2Block', 'LayerNorm2d',
           'ConvNeXt', 'get_device', 'get_cifar', 'augment', 'accuracy', 'fit', 'count_params', 'count_macs', 'sample_image', 'top5']

from io import BytesIO

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode
from torchvision.datasets import CIFAR10


def conv_bn(in_chs, out_chs, stride=1):
    "1x1 convolution followed by batch normalisation"
    return nn.Sequential(nn.Conv2d(in_chs, out_chs, 1, stride, bias=False), nn.BatchNorm2d(out_chs))


class BasicBlock(nn.Module):
    "Two 3x3 convolutions and a shortcut, used in ResNet-18 and ResNet-34"
    expansion = 1

    def __init__(self, in_chs, planes, stride=1, shortcut=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chs, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = shortcut
        self.downsample = conv_bn(in_chs, planes, stride) if shortcut and (stride != 1 or in_chs != planes) else None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut: out = out + (x if self.downsample is None else self.downsample(x))
        return F.relu(out)


class Bottleneck(nn.Module):
    "1x1 to reduce, 3x3, then 1x1 to expand, used in ResNet-50 and deeper"
    expansion = 4

    def __init__(self, in_chs, planes, stride=1):
        super().__init__()
        out_chs = planes * self.expansion
        self.conv1 = nn.Conv2d(in_chs, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_chs, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_chs)
        self.downsample = conv_bn(in_chs, out_chs, stride) if stride != 1 or in_chs != out_chs else None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)))


def res_stage(block, in_chs, planes, depth, stride, **kwargs):
    "`depth` blocks, where the first one changes the size and the number of channels"
    out_chs = planes * block.expansion
    return nn.Sequential(block(in_chs, planes, stride, **kwargs), *[block(out_chs, planes, **kwargs) for _ in range(depth - 1)])


class ResNet(nn.Module):
    "A stem, a stage for each entry of `depths`, and a classifier"
    def __init__(self, block, depths, planes=(64, 128, 256, 512), num_classes=1000, small=False, **kwargs):
        super().__init__()
        chs = planes[0]
        self.conv1 = nn.Conv2d(3, chs, 3, 1, 1, bias=False) if small else nn.Conv2d(3, chs, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(chs)
        self.pool = nn.Identity() if small else nn.MaxPool2d(3, 2, 1)
        self.stages = [f"layer{i + 1}" for i in range(len(depths))]
        for i, (name, depth, p) in enumerate(zip(self.stages, depths, planes)):
            setattr(self, name, res_stage(block, chs, p, depth, stride=1 if i == 0 else 2, **kwargs))
            chs = p * block.expansion
        self.fc = nn.Linear(chs, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        for name in self.stages: x = getattr(self, name)(x)
        return self.fc(x.mean(dim=(2, 3)))


def cifar_resnet(depth, **kwargs):
    "The small ResNet from the paper's CIFAR-10 experiments, with `depth` layers"
    return ResNet(BasicBlock, [(depth - 2) // 6] * 3, (16, 32, 64), num_classes=10, small=True, **kwargs)


class ConvNeXtBlock(nn.Module):
    "7x7 depthwise convolution, then widen and narrow the channels"
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, x):
        out = self.dwconv(x).permute(0, 2, 3, 1)      # channels last
        out = F.gelu(self.pwconv1(self.norm(out)))    # 4 times wider
        out = self.gamma * self.pwconv2(out)          # back to `dim`
        return out.permute(0, 3, 1, 2) + x            # F(x) + x


class GRN(nn.Module):
    "Global response normalisation: strong channels get stronger"
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        size = x.norm(dim=(1, 2), keepdim=True)    # one number per channel
        score = size / (size.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * score) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    "`ConvNeXtBlock` with `GRN` in the wide part"
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        out = self.dwconv(x).permute(0, 2, 3, 1)
        out = F.gelu(self.pwconv1(self.norm(out)))
        out = self.pwconv2(self.grn(out))             # the new step
        return out.permute(0, 3, 1, 2) + x            # F(x) + x


class LayerNorm2d(nn.LayerNorm):
    "`LayerNorm` over the channels of an image"
    def forward(self, x): return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXt(nn.Module):
    "Four stages of `block`, each at half the resolution of the one before"
    def __init__(self, block, depths=(3, 3, 9, 3), dims=(96, 192, 384, 768), num_classes=1000):
        super().__init__()
        stem = nn.Sequential(nn.Conv2d(3, dims[0], 4, 4), LayerNorm2d(dims[0], eps=1e-6))
        downs = [nn.Sequential(LayerNorm2d(a, eps=1e-6), nn.Conv2d(a, b, 2, 2)) for a, b in zip(dims, dims[1:])]
        self.downsample_layers = nn.ModuleList([stem, *downs])
        self.stages = nn.ModuleList(nn.Sequential(*[block(dim) for _ in range(depth)]) for depth, dim in zip(depths, dims))
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        for down, stage in zip(self.downsample_layers, self.stages): x = stage(down(x))
        return self.head(self.norm(x.mean(dim=(2, 3))))


def get_device(): return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def get_cifar(root="../../data", device="cpu"):
    "CIFAR-10 as normalised tensors on `device`: ((train_x, train_y), (test_x, test_y))"
    def load(train):
        ds = CIFAR10(root, train=train, download=True)
        x = torch.tensor(ds.data).permute(0, 3, 1, 2).float().div(255)
        mean, std = torch.tensor([0.491, 0.482, 0.447]), torch.tensor([0.247, 0.243, 0.262])
        return ((x - mean[:, None, None]) / std[:, None, None]).to(device), torch.tensor(ds.targets).to(device)
    return load(True), load(False)


def augment(x):
    "Flip half of the images, and shift the whole batch by up to 4 pixels"
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    dy, dx = torch.randint(0, 9, (2,)).tolist()
    return F.pad(x, (4, 4, 4, 4))[:, :, dy:dy + 32, dx:dx + 32]


@torch.no_grad()
def accuracy(model, x, y, bs=500):
    "Share of images in `x` that `model` classifies correctly"
    model.eval()
    return sum((model(a).argmax(1) == b).sum().item() for a, b in zip(x.split(bs), y.split(bs))) / len(x)


def fit(model, train_set, test_set, epochs=5, lr=0.1, bs=128, seed=0):
    "Train with SGD and a one-cycle learning rate, and return (training loss, test accuracy) for each epoch"
    x, y = train_set
    torch.manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(x) // bs))
    history = []
    for _ in range(epochs):
        model.train()
        order, total = torch.randperm(len(x)).to(x.device), 0
        for idx in order[:len(x) // bs * bs].split(bs):
            loss = F.cross_entropy(model(augment(x[idx])), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()
        history.append((total.item() / (len(x) // bs), accuracy(model, *test_set)))
    return history


def count_params(model): return sum(p.numel() for p in model.parameters())


def count_macs(model, size=224):
    "Multiply-adds for one image"
    model.eval()
    with FlopCounterMode(display=False) as f, torch.no_grad(): model(torch.zeros(1, 3, size, size))
    return f.get_total_flops() // 2


def sample_image(url="http://images.cocodataset.org/val2017/000000039769.jpg"):
    return Image.open(BytesIO(requests.get(url).content)).convert("RGB")


@torch.no_grad()
def top5(model, img, weights):
    "Print the five most likely ImageNet classes"
    probs = model.eval()(weights.transforms()(img)[None]).softmax(-1)[0]
    for p, i in zip(*probs.topk(5)): print(f"{p:6.1%}  {weights.meta['categories'][i]}")
