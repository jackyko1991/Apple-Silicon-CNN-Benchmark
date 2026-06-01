# Apple Silicon CNN Benchmark

Compare training and inference speed of **MLX**, **PyTorch (MPS)**, and **TensorFlow** on three deep learning tasks using MNIST (28×28 greyscale).

**Hardware:** MacBook Pro · Apple M5 Pro · 64 GB unified memory  
**Platform:** osx-arm64 · Python 3.11  
**Frameworks:** MLX 0.x · PyTorch 2.10 (MPS) · TensorFlow 2.21 (CPU, Metal plugin disabled)

---

## Tasks

| Task | Architecture | Loss |
|---|---|---|
| CNN Classifier | Conv → Pool × 2 → FC | Cross-entropy |
| VAE Reconstruction | Encoder → 16-dim latent → Decoder | MSE + KL divergence |
| UNet Denoising | Encoder-decoder with skip connections | MSE (noisy→clean) |

All tasks train for **3 epochs** at batch sizes **32 / 128 / 512**.

---

## Results

### CNN Classifier
![CNN Classifier Benchmark](comparison/mnist_classification.png)

### VAE Reconstruction
![VAE Benchmark](comparison/vae_mnist.png)

### UNet Denoising
![UNet Benchmark](comparison/unet_mnist_denoise.png)

Full numerical results and analysis: [SUMMARY.md](SUMMARY.md)

---

## Setup

Install dependencies via pixi:

```bash
pixi install
```

## Usage

```bash
pixi run python benchmark.py
```

---

## Quick findings

| Task | Fastest training | Fastest inference |
|---|---|---|
| CNN classifier | **MLX** (2.4–2.8× vs PyTorch) | PyTorch (~30 ms) |
| VAE | **PyTorch** (large bs) / MLX (small bs) | PyTorch (~30 ms) |
| UNet denoising | **MLX** (1.2–1.5× vs PyTorch) | PyTorch (~312 ms) |

- **MLX** is the best choice for training-heavy iteration on CNN and UNet architectures.
- **PyTorch (MPS)** is the best all-rounder — fastest inference across all tasks.
- **TensorFlow** is competitive only at large batch sizes; without Metal, inference is 7× slower than PyTorch on UNet.
