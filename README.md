# image_foundations

Hands-on courses on computer vision and image models. Each course is a series of notebooks, meant to be read in order, that builds the key ideas step by step in PyTorch.

## Courses

### [Looped Networks](notebooks/looped-networks/)

The networks that vision models are built on, built from scratch in PyTorch.

1. [ResNet: The Mathematics of Residual Networks](notebooks/looped-networks/00_resnet.ipynb)
2. [ConvNeXt and ConvNeXt V2: A Modern Residual Block](notebooks/looped-networks/01_convnext.ipynb)
3. [Looped Networks: Using the Same Weight Twice](notebooks/looped-networks/02_looped_networks.ipynb)

### [Object Detection](notebooks/object-detection/)

Build RetinaNet from an empty file, train it to find people, measure its mistakes, and then improve it with ideas from later papers.

1. [Introduction to Object Detection](notebooks/object-detection/00_introduction.ipynb)
2. [Anchor Boxes](notebooks/object-detection/01_anchors.ipynb)
3. [The Network: Backbone, FPN and Heads](notebooks/object-detection/02_network.ipynb)
4. [Matching Anchors to Objects](notebooks/object-detection/03_matching.ipynb)
5. [Focal Loss](notebooks/object-detection/04_focal_loss.ipynb)
6. [Training RetinaNet](notebooks/object-detection/05_training.ipynb)
7. [Object Detection Metrics and Errors](notebooks/object-detection/06_metrics_and_errors.ipynb)
8. [Finding Optimal Anchors](notebooks/object-detection/07_optimal_anchors.ipynb)
9. [Bounding Box Losses: IoU, GIoU, DIoU and CIoU](notebooks/object-detection/08_box_losses.ipynb)
10. [FCOS: Object Detection Without Anchor Boxes](notebooks/object-detection/09_fcos.ipynb)
11. [ATSS: Adaptive Training Sample Selection](notebooks/object-detection/10_atss.ipynb)

### [Score-Based Models](notebooks/score-based-models/)

The score function: what it is, how to learn it from data, and how denoising makes that practical.

1. [Vector Fields](notebooks/score-based-models/00_vector_field.ipynb)
2. [Kernel Density Estimation](notebooks/score-based-models/01_kde.ipynb)
3. [Gaussians and Their Score](notebooks/score-based-models/02_guassian_vector_fields.ipynb)
4. [Score Matching](notebooks/score-based-models/03_score_matching_base.ipynb)
5. [Denoising Autoencoders and Tweedie's Formula](notebooks/score-based-models/04_connecting_denoising_autoencoders_with_sm.ipynb)

### [Self-Supervised Techniques](notebooks/self-supervised-techniques/)

How vision transformers learn from images without labels, one paper at a time.

1. [AIM](notebooks/self-supervised-techniques/00_aim.ipynb) ([paper](https://arxiv.org/pdf/2401.08541.pdf))
2. [SimMIM](notebooks/self-supervised-techniques/01_simmim.ipynb) ([paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Xie_SimMIM_A_Simple_Framework_for_Masked_Image_Modeling_CVPR_2022_paper.pdf))
3. [ViTDet](notebooks/self-supervised-techniques/02_vitdet.ipynb) ([paper](https://arxiv.org/pdf/2203.16527.pdf))
4. [Masked AutoEncoders](notebooks/self-supervised-techniques/03_Masked_AutoEncoders_introduction.ipynb) ([paper](https://arxiv.org/pdf/2111.06377.pdf))
5. [Patch n' Pack](notebooks/self-supervised-techniques/04_Patchnpack.ipynb) ([paper](https://arxiv.org/pdf/2307.06304.pdf))
6. [I-JEPA](notebooks/self-supervised-techniques/05_ijepa.ipynb) ([paper](https://arxiv.org/abs/2301.08243))

## Setup Guide - Local and Cloud

### Using uv (recommended)
- Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed
- Create venv and install deps. Pick a PyTorch variant:
  - **Mac / Linux CPU**: `uv sync --extra cpu`
  - **Linux GPU (CUDA 11.8)**: `uv sync --extra cu118`
  - **Linux GPU (CUDA 12.1)**: `uv sync --extra cu121`
  - **Linux GPU (CUDA 12.4)**: `uv sync --extra cu124`
- Activate: `source .venv/bin/activate` (or `.venv\Scripts\activate` on Windows)
- Register Jupyter kernel: `python -m ipykernel install --user --name if --display-name "Python (if)"`

### Website
The courses are also a [Quarto](https://quarto.org) website.
- Install Quarto: `uv tool install quarto-cli`
- Preview it locally: `quarto preview`
- To add a part to a course, put a notebook in the course folder, numbered in reading order. Copy the first cell (title, description, date) from another part. For object detection, also add it to `_quarto.yml` and the course's `index.qmd`.

### Notebooks
- Save notebooks with their outputs. The website shows the saved outputs and does not run the code.
