# Neural Radiance Field for Novel View Synthesis

A small-scale implementation of a **Neural Radiance Field (NeRF)** for **novel view synthesis**, developed as an Artificial Intelligence (CS367) project. The project reconstructs a continuous volumetric representation of a 3D scene from a sparse collection of 2D images and camera poses, and uses the learned representation to render previously unseen viewpoints.

The implementation is based on the foundational NeRF work by Mildenhall et al. and was developed in **TensorFlow** using a custom dataset of 60 images at 100 × 100 resolution. The project was designed as a practical, resource-conscious implementation of the core NeRF pipeline.

## Overview

NeRF represents a scene as a continuous function approximated by a neural network. Given a 3D position, the network predicts the scene's volumetric density and color. Camera rays are sampled through the scene, and the resulting samples are composited using differentiable volume rendering to reconstruct an image.

This project implements a simplified NeRF architecture and demonstrates:

- 3D scene representation using an MLP
- Positional encoding of spatial coordinates
- Camera-ray generation
- Volumetric rendering
- Neural scene optimization using image reconstruction loss
- Novel-view rendering
- Quantitative evaluation using PSNR, SSIM, and LPIPS
- 360-degree novel-view video generation

## Key Results

The model was trained for **2000 iterations** on a held-out test view.

| Metric | Final Result |
|---|---:|
| **PSNR** | **24.573 dB** |
| **SSIM** | **0.863** |
| **LPIPS** | **0.1644** |

The rendered test view successfully reconstructs the overall geometry, color, and structure of the scene. The trained model was also used to generate a smooth **360° video containing 120 novel views** from interpolated spherical camera poses.

These results are reported in the accompanying project report.

## Model Architecture

The implemented model is a simplified, **view-independent NeRF**.

Unlike the original NeRF formulation, which takes both 3D position and viewing direction as inputs, this implementation uses only the 3D spatial position and its positional encoding:

```text
x → Positional Encoding → MLP → (R, G, B, σ)
```

The model therefore represents a predominantly **Lambertian** scene and does not explicitly model view-dependent effects such as specular reflections.

### MLP

- **8 fully-connected hidden layers**
- **256 neurons per hidden layer**
- **ReLU activation**
- **Skip connection after the 4th hidden layer**
- **4-dimensional output:** RGB color + volume density
- **Input dimension:** 63

The 63-dimensional input consists of the original 3D coordinate plus its positional encoding:

```text
3 + (3 × 2 × 10) = 63
```

The architecture and skip connection are documented in the project report.

## Positional Encoding

Standard MLPs tend to learn low-frequency functions more easily. NeRF addresses this limitation by mapping spatial coordinates into a higher-dimensional representation using sinusoidal positional encoding.

This project uses:

```text
L = 10
```

For each spatial coordinate, sine and cosine functions at progressively increasing frequencies are applied. The original coordinate is also retained, resulting in the 63-dimensional network input.

```text
γ(p) = [p,
        sin(2⁰p), cos(2⁰p),
        sin(2¹p), cos(2¹p),
        ...
        sin(2⁹p), cos(2⁹p)]
```

The implementation and resulting input dimensionality are described in the report.

## Volume Rendering

For each pixel, a camera ray is generated and sampled at multiple points between a near and far plane.

The implementation uses:

```text
N_samples = 64
NEAR_PLANE = 0.5
FAR_PLANE  = 3.5
```

The RGB values and densities predicted at sampled points are combined using the standard NeRF volume-rendering formulation.

In simplified form:

```text
C(r) = Σ Ti (1 - exp(-σi δi)) ci
```

where:

- `σi` is the predicted volume density
- `ci` is the predicted RGB color
- `δi` is the distance between adjacent samples
- `Ti` is the accumulated transmittance

The report describes the continuous volume-rendering equation and its discretized implementation.

## Dataset

The project uses a custom dataset containing:

- **60 RGB images**
- Resolution: **100 × 100**
- Associated camera poses
- Camera focal length: approximately **86.60**
- Camera metadata stored in `transforms.json`

The final image was held out as the test view:

```text
59 images → Training
1 image   → Testing
```

The dataset was loaded and processed in Google Colab. The report documents the dataset and train/test split.

## Training

The model is trained using the **Adam optimizer** with:

```text
Learning rate = 5 × 10⁻⁴
Iterations    = 2000
Samples/ray   = 64
Near plane    = 0.5
Far plane     = 3.5
```

The reconstruction objective is based on the squared error between the rendered RGB values and the ground-truth image:

```text
Loss = Σ ||Ĉ(r) - C(r)||²
```

The report describes an **image-batching** training strategy in which a training image is randomly selected at each iteration and all 10,000 rays from that 100 × 100 image are used for the update.

## Evaluation

Three metrics are used to evaluate the reconstructed test view.

### PSNR

**Peak Signal-to-Noise Ratio** measures reconstruction fidelity.

**Higher is better.**

### SSIM

**Structural Similarity Index** measures structural similarity between the rendered and ground-truth images.

**Higher is better.**

### LPIPS

**Learned Perceptual Image Patch Similarity** measures perceptual similarity using a deep neural network.

**Lower is better.**

The progression reported in the project report is:

| Iteration | PSNR (dB) | SSIM | LPIPS |
|---:|---:|---:|---:|
| 0 | 7.367 | 0.029 | 1.0115 |
| 500 | 19.055 | 0.680 | 0.3322 |
| 1000 | 22.310 | 0.774 | 0.2275 |
| 1500 | 22.259 | 0.823 | 0.1715 |
| 2000 | **24.573** | **0.863** | **0.1644** |

The report notes rapid improvement during the first approximately 500 iterations, followed by noisier convergence.

## Novel View Synthesis

After training, the model can render the learned scene from camera poses that were not present in the training set.

The notebook includes an interactive spherical-camera renderer with controls for:

- `theta`
- `phi`
- `radius`

It also generates a 360° camera path consisting of **120 rendered frames**, which are assembled into an MP4 video at 30 FPS.

The resulting video demonstrates that the model learned a continuous scene representation capable of producing smooth novel viewpoints. fileciteturn0file0L241-L257

## Project Structure

The repository primarily consists of the Colab notebook and supporting project assets:

```text
NeRF/
├── AIProjNew.ipynb
├── dataset/
│   ├── transforms.json
│   └── images/
├── metric_log.csv
├── video.mp4
├── images/
│   └── qualitative results
└── README.md
```

> The exact dataset/output filenames may vary depending on how the Google Colab notebook is exported and how the repository is organized.

## Notebook

The main implementation is contained in:

```text
AIProjNew.ipynb
```

The notebook covers:

1. Dataset extraction and loading
2. Camera-pose processing
3. Positional encoding
4. NeRF MLP construction
5. Ray generation
6. Volume rendering
7. Model training
8. PSNR/SSIM/LPIPS evaluation
9. Interactive novel-view rendering
10. 360° video generation

## Requirements

The notebook was developed in **Google Colab** using:

- **Python**
- **TensorFlow 2.19.0**
- **NumPy**
- **Matplotlib**
- **Pandas**
- **ImageIO**
- **scikit-image**
- **LPIPS**
- **PyTorch** (used by LPIPS)
- **tqdm**
- **ipywidgets**

The report specifically identifies TensorFlow 2.19.0, LPIPS with the AlexNet backbone, and `skimage.metrics.structural_similarity` as part of the evaluation environment.

## How to Run

The project was implemented as a Google Colab notebook.

### 1. Open the notebook

Open:

```text
AIProjNew.ipynb
```

in Google Colab or another compatible Jupyter environment.

### 2. Install dependencies

The notebook installs the LPIPS dependency:

```bash
pip install lpips
```

The environment should also provide TensorFlow, NumPy, Matplotlib, ImageIO, scikit-image, Pandas, tqdm, and the other packages imported by the notebook.

### 3. Provide the dataset

The dataset should contain the scene images and:

```text
transforms.json
```

Update the dataset path in the notebook if necessary:

```python
dataset_path = "/content/my_dataset/..."
```

### 4. Run the notebook

Execute the cells in order to:

- Load the images and camera poses
- Build the NeRF model
- Train the model
- Evaluate the reconstruction
- Render novel viewpoints
- Generate the 360° video

## Implementation Notes

This is intentionally a **small-scale and simplified NeRF implementation** rather than a full reproduction of every component of the original NeRF system.

The main deviations described in the report are:

- View-independent RGB prediction rather than view-dependent color
- Simplified MLP architecture
- Limited 100 × 100 image resolution
- Small 60-image dataset
- 2000 training iterations
- Image-level batching rather than the original ray-batching strategy

These choices make the implementation practical under limited computational resources while retaining the core principles of NeRF. fileciteturn0file0L66-L71

## Reference

The implementation is based on:

> B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, and R. Ng, “NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis,” *Communications of the ACM*, vol. 65, no. 1, pp. 99–106, Jan. 2022.

The report cites the original NeRF work as the foundational reference for the implementation.

## Project Report

The repository is accompanied by a detailed report:

```text
AI NeRF Report.pdf
```

The report contains the methodology, architecture, mathematical formulation, experimental setup, quantitative results, qualitative analysis, and conclusions.

## Conclusion

This project demonstrates that a compact NeRF implementation can learn a coherent continuous 3D scene representation from a relatively small collection of 2D images.

Despite the simplified architecture and constrained training setup, the model achieved:

```text
PSNR  = 24.573 dB
SSIM  = 0.863
LPIPS = 0.1644
```

and successfully generated novel views and a smooth 360° camera-path video. The results validate the core NeRF approach while illustrating the practical trade-offs involved in implementing it with limited computational resources.

## Authors

**Arpit Jain**  
**Saransh Naik**  
**Param Sonawane**

Under the guidance of **Dr. Pratik Shah**

**Department of Computer Science and Engineering**  
**Indian Institute of Information Technology Vadodara, India**
