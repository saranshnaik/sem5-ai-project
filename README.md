# Tiny-NeRF: Neural Radiance Field for Novel View Synthesis

A small-scale NeRF in TensorFlow that learns a 3D scene from 60 low-resolution photos and renders it from camera angles it has never seen, run as a notebook in a ready-made Jupyter container.

[![docker](https://github.com/saranshnaik/sem5-ai-project/actions/workflows/docker.yml/badge.svg)](https://github.com/saranshnaik/sem5-ai-project/actions/workflows/docker.yml)
![Jupyter](https://img.shields.io/badge/notebook-Jupyter-F37626)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CPU-FF6F00)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)

## Demo

The notebook renders a held-out test view and a 360° fly-around (120 frames assembled into a 30 FPS MP4) and has an interactive viewer with `theta`, `phi` and `radius` sliders. No images are committed here: N/A. The learning curve is in the Results section.

## Problem

A NeRF stores a scene as a neural network: give it a 3D position and it returns a colour and a density, and rendering a view means integrating along camera rays. This project (CS367, Artificial Intelligence) implements the core of Mildenhall et al.'s NeRF in a form that trains on an ordinary computer: 100 × 100 images, a view-independent MLP and 2000 iterations.

## Features

- Positional encoding of 3D coordinates (63-dimensional input)
- MLP with 8 hidden layers of 256 units, ReLU and a skip connection after the 4th layer, outputting RGB + density
- Differentiable volume rendering along camera rays (64 samples per ray, near 0.5, far 3.5)
- Evaluation with PSNR, SSIM and LPIPS on a held-out view
- Novel-view rendering, an interactive spherical-camera viewer and a 120-frame 360° video

## Architecture

```mermaid
flowchart LR
    D["Dataset<br/>60 images + transforms.json"] --> R["Ray generation<br/>(poses, focal length)"]
    R --> S["Sample 64 points per ray"] --> PE["Positional encoding<br/>3 + 3·2·10 = 63"] --> M["MLP 8×256, skip at layer 4<br/>→ (R, G, B, σ)"]
    M --> V["Volume rendering"] --> L["Loss vs. image (MSE), Adam 5e-4"]
    V --> E["PSNR / SSIM / LPIPS"] --> N["Novel views + 360° video"]
```

The model is deliberately simplified: it uses position only (no viewing direction), so it represents a mostly diffuse scene and does not model reflections. Training picks one image per iteration and uses all 10,000 of its rays.

## Tech stack

| Part | Choice |
|---|---|
| Model | TensorFlow (CPU) |
| Metrics | scikit-image (SSIM), `lpips` + PyTorch CPU (LPIPS) |
| Notebook | JupyterLab, ipywidgets, matplotlib, imageio, pandas, tqdm |
| Docker | `python:3.11-slim`, CPU-only, non-root user (uid 10001); notebook and dataset are mounted, never baked in |
| CI | GitHub Actions: build the image, validate the notebook and start JupyterLab on push, pull request and monthly |

## Quickstart (Docker)

The notebook was written for Google Colab and expects the dataset at `/content/my_dataset/28ecfec9d0854d27a02866f870b8a7ba` (a folder with the images and `transforms.json`). The dataset is **not** in this repository. Mount yours at exactly that path and the notebook runs unchanged:

```bash
git clone https://github.com/saranshnaik/sem5-ai-project.git && cd sem5-ai-project
docker build -t nerf-notebook:local .
docker run --rm -p 8888:8888 -e JUPYTER_TOKEN=choose-a-token -v "$PWD:/home/app/work" -v "/path/to/dataset:/content/my_dataset/28ecfec9d0854d27a02866f870b8a7ba:ro" nerf-notebook:local
```

Open http://localhost:8888/lab?token=choose-a-token and run `AIProjNew.ipynb`. Without a dataset the container still starts, but the notebook cells that load the data will fail. Skip the first cells (they unpack a `.rar` on Colab and install `lpips`, which the image already has).

Smoke test (validates the notebook, compiles every code cell, imports the libraries, starts JupyterLab; it does not train anything):

```bash
sh scripts/smoke-test.sh
```

## Local development (without Docker)

Python 3.11 with Jupyter. Or use Google Colab, as the original work did.

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-docker.txt
jupyter lab AIProjNew.ipynb
```

## Project structure

```text
AIProjNew.ipynb       the whole implementation (13 cells): data loading, NeRF, training, evaluation, rendering
AI NeRF Report.pdf    project report (method, experiments, analysis)
AI NeRF PPT.pdf       presentation slides
requirements-docker.txt, Dockerfile, scripts/smoke-test.sh, .github/workflows/docker.yml
```

## Results / metrics

Reported in the project report, on the held-out test view (59 training images, 1 test image):

| Iteration | PSNR (dB) | SSIM | LPIPS |
|---:|---:|---:|---:|
| 0 | 7.367 | 0.029 | 1.0115 |
| 500 | 19.055 | 0.680 | 0.3322 |
| 1000 | 22.310 | 0.774 | 0.2275 |
| 1500 | 22.259 | 0.823 | 0.1715 |
| 2000 | **24.573** | **0.863** | **0.1644** |

Fast improvement in the first ~500 iterations, then noisier convergence. These numbers come from the report; they were not re-run for this repository because the dataset is not included.

## Limitations & roadmap

- The dataset (60 images, 100 × 100, focal length about 86.6) is not in the repository, so the results cannot be reproduced from it alone.
- View-independent, small-scale NeRF: no view-dependent effects, one test view, 2000 iterations, image-level batching instead of ray batching.
- The notebook is a Colab export: it contains `!unzip` / `!unrar` / `!pip` commands and hard-coded `/content/...` paths.
- Not executed in CI (needs the dataset); CI checks that the notebook is valid and compiles.
- Roadmap: publish the dataset or a small sample, move paths to a config cell, add view-dependent colour, more iterations and a held-out test set of several views.

## References

- B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, R. Ng, "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis," *Communications of the ACM*, 65(1), 99–106, 2022.
- Course CS367 (Artificial Intelligence) project report in this repository.
- Authors: Arpit Jain and Saransh Naik.

## License

No license granted; all rights reserved.
