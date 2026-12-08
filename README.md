<a id="readme-top"></a>

<br />
<div align="center">
  <h1 align="center">Nail Feature Classifier</h1>
  <p align="center">
    PyTorch project for nail feature & disease classification with multiple model architectures, training strategies, and CAM visualizations.
  </p>
</div>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about-the-project">About The Project</a></li>
    <li><a href="#results">Results</a></li>
    <li><a href="#built-with">Built With</a></li>
    <li><a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#scripts">Scripts</a></li>
    <li><a href="#configuration">Configuration</a></li>
    <li><a href="#license">License</a></li>
  </ol>
</details>

## About The Project

Nail Feature Classifier trains and evaluates image classification models on nail images (diseases / conditions). It includes model factories, training strategies (scratch / baseline / full fine-tune / gradual unfreeze), evaluation, Grad-CAM interpretability, utilities for reproducibility, and comparison tooling.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Results

Trained and tested for the thesis *Probabilistic Detection of Systemic Diseases Using Deep Learning on Fingernail Biomarkers*, which won Best in Thesis. The dataset holds 7,258 dermatologist-verified nail images in 10 classes. Every score below is on the **held-out test set of 307 images**. Weights, metrics and plots for every run are on Hugging Face: [shibarashii/nail-disease-detection](https://huggingface.co/shibarashii/nail-disease-detection).

### Best model per architecture

Each architecture's best run was chosen by **lowest validation loss**, then scored once on the test set.

| Model | Strategy | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| **ConvNeXt-Tiny** | Gradual unfreeze | **88.93%** | 88.88% | 88.47% | **88.52%** |
| SwinV2-T (vision transformer) | Gradual unfreeze | 88.27% | 88.21% | 88.15% | 88.02% |
| EfficientNetV2-S | Gradual unfreeze | 87.95% | 88.87% | 86.48% | 87.03% |
| ResNet-50 | Full fine-tune | 79.48% | 82.88% | 78.43% | 78.23% |
| VGG-16 | Full fine-tune | 74.92% | 77.78% | 72.66% | 72.77% |

![Test accuracy and F1 of every model and strategy](https://huggingface.co/shibarashii/nail-disease-detection/resolve/main/output/comparison_all_experiments_plot.png)

### Training strategy comparison

Test accuracy of every model under every strategy. Gradual unfreezing was run twice per model; both runs are shown.

| Model | From scratch | Baseline (frozen backbone) | Full fine-tune | Gradual unfreeze |
|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 46.58% | 71.66% | 84.36% | **88.93%** / 85.99% |
| SwinV2-T | 11.40% | 72.96% | 89.25% | 88.27% / 88.60% |
| EfficientNetV2-S | 51.14% | 62.21% | 84.04% | 87.95% / 83.71% |
| ResNet-50 | 50.81% | 63.84% | **79.48%** | 76.87% / 78.18% |
| VGG-16 | 13.68% | 63.84% | **74.92%** | 60.59% / 61.56% |

What the comparison shows:

- **Transfer learning matters most.** Trained from scratch on 7,258 images, the transformer barely learns (SwinV2-T, 11.40%). ImageNet weights lift every model.
- **Modern architectures do best with gradual unfreezing**, which trains the classifier head first and then unfreezes earlier layer groups on a schedule. The older VGG-16 and ResNet-50 do best with full fine-tuning.
- **Selection used validation loss, not test accuracy,** so the test set stays a fair estimate. That is why SwinV2-T's full fine-tune run (89.25% on test) is not the one listed above: its validation loss was higher than its gradual-unfreeze run's.

### Per-class results (ConvNeXt-Tiny)

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Onychogryphosis | 91.9% | 100.0% | 95.8% |
| Pitting | 93.9% | 96.9% | 95.4% |
| Melanonychia | 92.1% | 97.2% | 94.6% |
| Healthy Nail | 89.7% | 86.7% | 88.1% |
| Beau's Lines | 94.7% | 81.8% | 87.8% |
| Blue Nail | 92.3% | 82.8% | 87.3% |
| Terry's Nails | 84.1% | 88.1% | 86.0% |
| Koilonychia | 88.5% | 82.1% | 85.2% |
| Clubbing | 83.8% | 81.6% | 82.7% |
| Muehrcke's Lines | 77.8% | 87.5% | 82.4% |

![Normalized confusion matrix for ConvNeXt-Tiny on the test set](https://huggingface.co/shibarashii/nail-disease-detection/resolve/main/best_models/convnexttiny/evaluation/confusion_matrix_normalized.png)

### Training setup

- **Input:** 224×224 images normalized with ImageNet statistics. The Roboflow dataset came pre-augmented (flips, 90° and small rotations, shear, brightness and exposure).
- **Loss:** weighted cross-entropy, to handle class imbalance.
- **Optimizer:** AdamW (learning rate 1e-4, weight decay 0.01), with a ReduceLROnPlateau scheduler.
- **Stopping:** early stopping on validation loss (patience 15), up to 50 epochs, batch size 32 (gradual-unfreeze config).
- **Interpretability:** Grad-CAM, Grad-CAM++, ScoreCAM and AblationCAM heatmaps through `src/predict.py`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

Major components and libraries used:

- `Python`
- `torch`
- `torchvision`
- `torchmetrics`
- `pyyaml`
- other common ML utilities (see `requirements.txt`)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting Started

Follow these steps to run experiments locally.

### Prerequisites

- Python 3.8+
- CUDA-enabled GPU recommended for training
- git

### Installation

1. Clone the repo

```bash
git clone https://github.com/Shibarashii/nail-feature-classifier.git
cd nail-feature-classifier
```

2. Create and activate a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Prepare data (ImageFolder-style):

```
data/Nail Classification/
  train/<class>/*.jpg
  valid/<class>/*.jpg
  test/<class>/*.jpg
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

Most scripts live under `src/`. Recommended execution from project root using the package invocation (this ensures imports resolve):

- Download reference / pretrained best models (utility script in utils):

```bash
python -m src.utils.download_models
```

- Train:

```bash
python -m src.train --model <model_name> --strategy <strategy> --config <config.yaml>
# e.g.
python -m src.train --model convnexttiny --strategy gradual_unfreeze --config baseline.yaml
```

- Evaluate a checkpoint:

```bash
python -m src.eval --model <model_name> --checkpoint <path/to/best_model.pth> --config <config.yaml>
# e.g.
python -m src.eval --model convnexttiny --checkpoint src/best_models/convnexttiny/best_model.pth --config eval.yaml
```

- Predict / visualize CAMs for an image:

```bash
python -m src.predict /path/to/image.jpg --model <model_name> [--all-cams] [--all-models]
# e.g.
python -m src.predict tests/images/sample.jpg --model efficientnetv2s --all-cams
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Scripts

All main scripts are located in `src/`. Each script contains CLI help and docstrings — use `-h` to inspect available flags.

- src/train.py  
  Orchestrates dataset creation, model selection, optimizer, scheduler, metrics, and training strategies. Common flags:
  --model (e.g., resnet50, efficientnetv2s, convnexttiny)  
  --strategy (scratch, baseline, full_finetune, gradual_unfreeze)  
  --config (YAML under src/configs/, e.g., baseline.yaml, test.yaml)

- src/eval.py  
  Runs evaluation using a model checkpoint, computes metrics, and writes outputs under `src/output/` (or `src/best_models/.../evaluation/`).

- src/predict.py  
  Single-image or batch inference with options to generate CAM visualizations and per-model predictions.

- src/engine.py  
  Core train loop and utilities (train_model). Typically used by train.py; not invoked directly by most users.

- src/compare_results.py  
  Aggregates experiment outputs to produce comparison CSV/JSON summaries under `src/output/`.

- src/utils/download_models.py  
  Utility to fetch pretrained / baseline artifacts into `src/best_models/`. Run from project root:
  `python -m src.utils.download_models` (use `-h` to list options).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Configuration

Configs are YAML files under `src/configs/`. They define defaults (batch size, lr, epochs), scheduler params, and other experiment settings. Pass `--config <name>.yaml` to scripts to select behavior.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under MIT License. See `LICENSE.txt` for more info.

<p align="right">(<a href="#readme-top">back to top</a>)</p>
