# MLX vision experiments

2 small speed tests of Apple MLX against PyTorch (MPS), on a Mac Studio with an M1 Max. **MLX was faster in both. Only 1 of the 2 comparisons is fair.**

| Seconds for each epoch | Apple MLX | PyTorch (MPS) | MLX is faster by | Fair? |
|---|---|---|---|---|
| MLP, 3 layers | **0.0509** | 0.0611 | 1.2 times | Yes |
| VAE on MNIST | **0.902** | 3.460 | 3.84 times | No. The 2 scripts load the data in different ways |

For a larger model, the answer depends on the chip. See [A diffusion model, from scratch](https://github.com/ai-Priest/DDPM-Apple-MLX-vs-PyTorch-MPS).

## Why the VAE test is not fair

- **PyTorch** converts each picture on the CPU and copies each batch to the GPU.
- **MLX** converts the whole dataset once, before training. Nothing is copied after that.

So a part of the 3.84 comes from the data, not from the framework. A fair test would load MNIST onto the GPU first in both scripts.

Each figure comes from 1 run on 1 machine.

## Test 1: a small network (MLP)

`src/test_speed.py` trains the same 3-layer network in both frameworks. The data stays on the GPU, and both wait for the GPU before the clock stops.

| | Apple MLX | PyTorch (MPS) |
|---|---|---|
| Seconds for each epoch | **0.0509** | 0.0611 |
| Memory at the end of the run | 27.92 MB | 26.25 MB |

I left out `@mx.compile`. In MLX 0.31.0 it needs extra care with a model that keeps state, and this model is small.

## Test 2: a model that draws digits (VAE)

`src/vae_mlx.py` and `src/vae_pytorch_mps.py` use the same model, batch size, optimizer and 10 epochs.

```
Encoder: 784 → 512 → 256 → (mu, logvar)  latent_dim=20
Decoder:  20 → 256 → 512 → 784 (sigmoid output)
Loss:     BCE reconstruction + KL divergence, averaged over the batch
```

| | Apple MLX | PyTorch (MPS) |
|---|---|---|
| Seconds for each epoch, after the first | **0.902** | 3.460 |
| Seconds for the first epoch | **1.565** | 4.849 |
| Loss at epoch 10 | 119.09 | **103.68** |
| Memory reading | 25.29 MB, live arrays | 64.66 MB, whole Metal pool |

Do not compare the 2 memory readings. They measure different things.

These digits are new. Each model drew them from random numbers.

| Apple MLX | PyTorch (MPS) |
|---|---|
| ![A grid of handwritten digits drawn by the MLX model.](assets/generated_samples/vae_mlx_generated.png) | ![A grid of handwritten digits drawn by the PyTorch model.](assets/generated_samples/vae_pytorch_mps_generated.png) |

## What I do not know yet

Why the 2 VAEs end with different losses, 119.09 and 103.68. The formula is the same. The small difference in how each script limits its numbers should not explain it.

## Run it

```bash
git clone https://github.com/ai-Priest/mlx-vision-experiments
cd mlx-vision-experiments
conda create -n apple_ai python=3.11
conda activate apple_ai
pip install mlx torch torchvision pillow

python src/test_speed.py         # test 1
python src/vae_mlx.py            # test 2, MLX
python src/vae_pytorch_mps.py    # test 2, PyTorch
```

The times appear in the terminal. The digits go to `assets/generated_samples/`. MNIST is already in `data/`, so nothing downloads.

My machine: Mac Studio, M1 Max, 32 GB, MLX 0.31.0, Python 3.11, March 2026. The full figures are in [benchmark_results/m1max_benchmark.md](benchmark_results/m1max_benchmark.md). MIT licence.
