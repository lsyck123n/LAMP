<h1 align="center">LAMP: Language-Modulated Geometric Preservation for Multi-Modal Object Re-Identification</h1>

<p align="center">
  <strong>Shuying Li · Chao Su · Yongxiang Li · Peng Hu · Dezhong Peng · Yuan Sun*</strong>
</p>

<p align="center">Sichuan University · Southwest Jiaotong University</p>

<p align="center">
  <a href="https://openreview.net/pdf?id=XYqPOytEb5">Paper</a> ·
  <a href="assets/lamp_poster.pdf">Poster</a> ·
  <a href="https://github.com/lsyck123n/LAMP">Code</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white" alt="Python 3.8">
  <img src="https://img.shields.io/badge/PyTorch-1.12-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 1.12">
  <img src="https://img.shields.io/badge/CUDA-11.3-76B900?logo=nvidia&logoColor=white" alt="CUDA 11.3">
</p>

<p align="center"><sub>* Corresponding author</sub></p>

## News 📢

- 🎉 **LAMP has been accepted to NeurIPS 2026!**

## Overview

**LAMP** is a multi-modal object re-identification framework for RGB, near-infrared, and thermal-infrared imagery. It treats language as an explicit control signal that provides stable semantic priors for sample-adaptive modality fusion. To preserve identity-level relations across heterogeneous modalities, LAMP further formulates prototype alignment as a Fused Gromov-Wasserstein problem that jointly considers feature correspondence and relational geometry.

<p align="center">
  <img src="assets/motivation.png" alt="Motivation of LAMP, showing sample-dependent modality quality, rigid point-wise alignment, and language-controlled fusion with geometric preservation" width="100%">
</p>

<p align="center"><em>Motivation of LAMP.</em></p>

## Contents

- [Method](#method)
- [Main Results](#main-results)
- [Poster](#poster)
- [Installation](#installation)
- [Repository Structure](#repository-structure)
- [Data Preparation](#data-preparation)
- [Pretrained CLIP Model](#pretrained-clip-model)
- [Path Configuration](#path-configuration)
- [Training](#training)
- [Citation](#citation)
- [Acknowledgements](#license-and-acknowledgements)

## Method

<p align="center">
  <img src="assets/framework.png" alt="Overview of LAMP with SAFE, LMDR, and FGPA" width="100%">
</p>

<p align="center"><em>Overview of the LAMP framework.</em></p>

LAMP consists of three components:

- **Semantic-Assisted Feature Encoder (SAFE)** integrates textual semantics into local visual features to obtain discriminative modality-specific representations.
- **Language-Modulated Dynamic Routing (LMDR)** uses language to guide sample-adaptive routing and balance the contributions of RGB, NIR, and TIR features.
- **Fused Geometric Prototype Alignment (FGPA)** aligns identity prototypes through joint feature and relational matching, preserving cross-modal identity geometry.

## Main Results

The following results are reported in the paper. LAMP uses the modality-specific captions released by [IDEA](https://github.com/924973292/IDEA).

| Dataset | Task | mAP | Rank-1 |
| --- | --- | ---: | ---: |
| RGBNT201 | Person ReID | **84.2** | **87.6** |
| RGBNT100 | Vehicle ReID | **89.4** | **98.7** |
| MSVR310 | Vehicle ReID | **59.5** | **74.6** |

<p align="center">
  <a href="assets/main_results.png">
    <img src="assets/main_results.png" alt="Main comparison with state-of-the-art methods on RGBNT201, RGBNT100, and MSVR310" width="100%">
  </a>
</p>

<p align="center"><em>Main comparison table from the paper.</em></p>

## Poster

<p align="center">
  <a href="assets/lamp_poster.pdf">
    <img src="assets/lamp_poster_preview.png" alt="LAMP NeurIPS 2026 poster" width="100%">
  </a>
</p>

<p align="center"><em>Click the poster to open the print-quality PDF.</em></p>

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/lsyck123n/LAMP.git
cd LAMP
```

### 2. Create the environment

The reference environment uses Python 3.8.18, PyTorch 1.12.0+cu113, torchvision 0.13.0+cu113, torchaudio 0.12.0+cu113, and CUDA 11.3.

```bash
conda create -n lamp python=3.8.18 -y
conda activate lamp
python -m pip install --upgrade pip
```

Install the CUDA-matched PyTorch packages first:

```bash
python -m pip install \
  torch==1.12.0+cu113 \
  torchvision==0.13.0+cu113 \
  torchaudio==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
```

Then install the remaining environment snapshot:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` is a complete environment snapshot rather than a minimal direct-dependency list. Installing the CUDA build of PyTorch first prevents pip from selecting an unintended CPU or CUDA variant.

Verify the environment:

```bash
python -m pip check
python -c "import torch, torchvision, torchaudio; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('torchaudio:', torchaudio.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
python train_net.py --help
```

## Repository Structure

```text
LAMP/
├── config/                 # Default configuration registry
├── configs/                # Dataset-specific YAML configurations
├── data/                   # Dataset definitions, transforms, and samplers
├── engine/                 # Training and inference loops
├── layers/                 # ReID losses
├── modeling/               # LAMP model and backbone implementations
│   ├── safe.py             # Semantic-Assisted Feature Encoder
│   ├── lmdr.py             # Language-Modulated Dynamic Routing
│   └── fgpa.py             # Fused Geometric Prototype Alignment
├── QwenVL_Anno/            # Bundled IDEA text annotations
├── solver/                 # Optimizer and scheduler construction
├── utils/                  # Logging and retrieval metrics
├── visualize/              # General visualization utilities
├── train_net.py            # Formal single-run training entry
├── test_net.py             # Evaluation entry
└── requirements.txt        # Reproducible environment snapshot
```

## Data Preparation

### Dataset sources

| Dataset | Official source | Image download |
| --- | --- | --- |
| RGBNT201 | [Dataset author's page](https://ziwang1121.github.io/publication.html) · [PFNet paper](https://ojs.aaai.org/index.php/AAAI/article/view/16467) | [Google Drive](https://drive.google.com/drive/folders/1EscBadX-wMAT56_It5lXY-S3-b5nK1wH) |
| RGBNT100 | [HAMNet repository](https://github.com/ttaalle/multi-modal-vehicle-Re-ID) | [Baidu Netdisk](https://pan.baidu.com/s/1xqqh7N4Lctm3RcUdskG0Ug), code `rjin` |
| MSVR310 | [CCNet repository](https://github.com/superlollipop123/Cross-directional-Center-Network-and-MSVR310) | [Google Drive mirror provided by IDEA](https://drive.google.com/file/d/1IxI-fGiluPO_Ies6YjDHeTEuVYhFdYwD/view) |

Please follow the access conditions and licenses specified by the dataset authors.

### Directory layout

By default, all released configurations use `./datasets` as the dataset root:

```text
datasets/
├── RGBNT201/
│   ├── train_171/
│   │   ├── RGB/
│   │   ├── NI/
│   │   └── TI/
│   ├── test/
│   │   ├── RGB/
│   │   ├── NI/
│   │   └── TI/
│   └── text/
├── RGBNT100/
│   └── rgbir/
│       ├── bounding_box_train/
│       ├── query/
│       ├── bounding_box_test/
│       └── text/
└── MSVR310/
    ├── bounding_box_train/
    │   └── <identity>/
    │       ├── vis/
    │       ├── ni/
    │       └── th/
    ├── query3/
    │   └── <identity>/
    │       ├── vis/
    │       ├── ni/
    │       └── th/
    ├── bounding_box_test/
    │   └── <identity>/
    │       ├── vis/
    │       ├── ni/
    │       └── th/
    └── text/
```

- **RGBNT201** uses `train_171` for training and `test` for both query and gallery. Corresponding RGB, NI, and TI images share the same filename.
- **RGBNT100** stores each triplet in one horizontally concatenated JPEG. The loader crops RGB, NI, and TI from left to right, each at 256 × 128 pixels.
- **MSVR310** uses `query3` for queries. The `vis`, `ni`, and `th` folders contain corresponding images with matching filenames.

### Text annotations

The modality-specific captions released by [IDEA](https://github.com/924973292/IDEA/tree/main/QwenVL_Anno) are included in this repository under `QwenVL_Anno/`; no separate annotation download is required. LAMP resolves annotations in the following order:

1. A dataset-local `text/` directory, for compatibility with existing setups.
2. The bundled `QwenVL_Anno/<dataset>/text/` directory.

The resolved paths are:

| Dataset | Optional dataset-local path | Bundled fallback |
| --- | --- | --- |
| RGBNT201 | `datasets/RGBNT201/text/` | `QwenVL_Anno/RGBNT201/text/` |
| RGBNT100 | `datasets/RGBNT100/rgbir/text/` | `QwenVL_Anno/RGBNT100/text/` |
| MSVR310 | `datasets/MSVR310/text/` | `QwenVL_Anno/MSVR310/text/` |

Each directory contains six JSON files:

```text
text/
├── train_RGB.json
├── train_NI.json
├── train_TI.json
├── test_RGB.json
├── test_NI.json
└── test_TI.json
```

Each JSON file is a list of records:

```json
[
  {
    "item": "<image_filename>.jpg",
    "description": "<modality-specific description>"
  }
]
```

The `item` field must match the corresponding image filename, including its extension. Redistribution details and the retained IDEA license are in [`QwenVL_Anno/README.md`](QwenVL_Anno/README.md) and [`QwenVL_Anno/LICENSE_IDEA`](QwenVL_Anno/LICENSE_IDEA).

| Dataset | Image triplets | Text descriptions |
| --- | ---: | ---: |
| RGBNT201 | 4,787 | 14,361 |
| RGBNT100 | 17,250 | 51,750 |
| MSVR310 | 2,087 | 6,261 |

## Pretrained CLIP Model

LAMP uses the official CLIP ViT-B/16 checkpoint. Download and verify it through the bundled CLIP utility:

```bash
python -c "from modeling.clip import clip; print(clip._download(clip._MODELS['ViT-B-16'], root='./pretrained'))"
```

The expected default path is `pretrained/ViT-B-16.pt`.

The [Baidu Netdisk link provided by IDEA](https://pan.baidu.com/s/1YPhaL0YgpI-TQ_pSzXHRKw) (code `52fu`) is an alternative mirror for `ViT-B-16.pt`. Regardless of the download source, verify that the file's SHA-256 is:

```text
5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f
```

The bundled download command performs this checksum verification automatically; matching this checksum is what establishes byte-for-byte equivalence with the official OpenAI CLIP checkpoint.

If the checkpoint is stored elsewhere, set `MODEL.PRETRAIN_PATH_T` in the dataset's `configs/<dataset>/LAMP.yml` file before training.

## Path Configuration

No user-specific or server-specific absolute path is hard-coded in the formal LAMP workflow. The released defaults are relative paths, resolved from the current working directory. The three dataset shell scripts automatically change to the repository root before starting Python; when invoking `train_net.py` directly, run the command from the repository root.

Before training, open the selected `configs/<dataset>/LAMP.yml` and set these fields:

| Resource | YAML field | Released default | Requirement |
| --- | --- | --- | --- |
| Dataset parent directory | `DATASETS.ROOT_DIR` | `./datasets` | Must contain `RGBNT201/`, `RGBNT100/`, and/or `MSVR310/` |
| CLIP ViT-B/16 checkpoint | `MODEL.PRETRAIN_PATH_T` | `./pretrained/ViT-B-16.pt` | Required for model construction |
| Training output directory | `OUTPUT_DIR` | `./RGBNT201`, `./RGBNT100`, or `./MSVR310` | Must be writable; it is created when missing |

For example:

```yaml
MODEL:
  PRETRAIN_PATH_T: '/path/to/ViT-B-16.pt'

DATASETS:
  ROOT_DIR: '/path/to/datasets'

OUTPUT_DIR: '/path/to/output'
```

`DATASETS.ROOT_DIR` must point to the **parent directory containing the dataset folders**, not to an individual dataset folder. For example, if RGBNT201 is stored at `/data/reid/RGBNT201`, set `DATASETS.ROOT_DIR: '/data/reid'`, not `'/data/reid/RGBNT201'`.

For a default RGBNT201 layout, verify the required paths before launching a long run:

```bash
python - <<'PY'
from pathlib import Path

required = [
    Path("datasets/RGBNT201"),
    Path("pretrained/ViT-B-16.pt"),
]
for path in required:
    print(f"{'OK' if path.exists() else 'MISSING'}: {path.resolve()}")
if not all(path.exists() for path in required):
    raise SystemExit("Set DATASETS.ROOT_DIR and MODEL.PRETRAIN_PATH_T in the selected LAMP.yml before running LAMP.")
PY
```

Paths containing spaces must be quoted. On Windows, forward slashes such as `D:/datasets/reid` are recommended in YAML files.

Common path-related errors:

- `CLIP checkpoint not found`: correct `MODEL.PRETRAIN_PATH_T` or run the download command above.
- `... is not available`: check `DATASETS.ROOT_DIR` and the dataset directory layout.
- `config file not found`: change to the repository root before using a direct Python command.

## Training

Use the dataset scripts:

```bash
bash RGBNT201.sh
bash RGBNT100.sh
bash MSVR310.sh
```

or invoke the formal single-run entry directly:

```bash
python train_net.py --config_file configs/RGBNT201/LAMP.yml
python train_net.py --config_file configs/RGBNT100/LAMP.yml
python train_net.py --config_file configs/MSVR310/LAMP.yml
```

| Dataset | Image size | Batch size | Instances/ID | Epochs | Base LR |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGBNT201 | 256 × 128 | 64 | 8 | 50 | 0.00035 |
| RGBNT100 | 128 × 256 | 64 | 16 | 50 | 0.00035 |
| MSVR310 | 128 × 256 | 64 | 4 | 50 | 0.00035 |

The released FGPA settings are explicit in each dataset configuration:

| Dataset | Sinkhorn ε | Maximum FGW iterations | FGPA loss weight | Prototype loss weight |
| --- | ---: | ---: | ---: | ---: |
| RGBNT201 | 0.1 | 50 | 0.05 | 0.10 |
| RGBNT100 | 0.1 | 50 | 0.05 | 0.10 |
| MSVR310 | 0.3 | 50 | 0.10 | 0.10 |

The iteration value is an upper bound; the solver stops early when its transport update reaches the configured tolerance.

The training entry logs the merged configuration, model structure, number of trainable parameters, and FLOPs. The best checkpoint is saved as `LAMP_best.pth` under the configured `OUTPUT_DIR`.

YACS overrides can be appended to a command. For example:

```bash
bash RGBNT201.sh MODEL.DEVICE_ID 0 OUTPUT_DIR ./outputs/RGBNT201
```

## Citation

If you find this work useful, please consider citing it:

```bibtex
@inproceedings{li2026lamp,
  title  = {LAMP: Language-Modulated Geometric Preservation for Multi-Modal Object Re-Identification},
  author = {Li, Shuying and Su, Chao and Li, Yongxiang and Hu, Peng and Peng, Dezhong and Sun, Yuan},
  booktitle = {Advances in Neural Information Processing Systems},
  year   = {2026}
}
```

## License and Acknowledgements

Please see `LICENSE` and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and retain all applicable upstream notices. This project is developed from [DeMo](https://github.com/924973292/DeMo) and uses resources or code derived from [IDEA](https://github.com/924973292/IDEA) and [CLIP](https://github.com/openai/CLIP). We also thank the RGBNT201, RGBNT100, and MSVR310 dataset authors for sharing their work.

For questions about the code, please open an issue in the [LAMP repository](https://github.com/lsyck123n/LAMP/issues).
