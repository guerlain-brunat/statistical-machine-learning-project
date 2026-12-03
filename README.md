# A variational autoencoder on MNIST

A small PyTorch VAE with a 2-D latent space, trained on MNIST. A single notebook, `vae_mnist.ipynb`, walks through:

1. a plain autoencoder and the gaps in its latent map,
2. the VAE's two changes: clouds instead of points, and the KL penalty,
3. why the VAE's map has no gaps (tiny but overlapping clouds packed into the bell curve),
4. the same VAE trained without the KL penalty,
5. extras: training curves, a β sweep, an animation of the latent map during training, and an interactive explorer.

The model follows the standard VAE recipe: MLP encoder and decoder, Gaussian posterior with a unit-Gaussian prior,
reparameterization trick, closed-form KL, Bernoulli likelihood (binary cross-entropy) and one Monte Carlo sample per
digit per step.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, in this folder:

```bash
uv sync               # creates .venv (Python 3.12) and installs everything, with CPU-only PyTorch
uv run jupyter lab    # then open vae_mnist.ipynb and choose Run → Run All Cells
```

`uv sync` also writes `uv.lock`, which pins the exact versions; keep it with the project.

**VS Code:** open the folder, run `uv sync` once, open `vae_mnist.ipynb` and pick the `.venv` interpreter as the kernel.

PyTorch comes from PyTorch's CPU-only package index on Linux and Windows (see `[tool.uv.sources]` in
`pyproject.toml`), which avoids a ~2 GB CUDA download. On macOS the normal PyPI wheels are used.

## Running it

The first run downloads MNIST (about 12 MB) into `data/` and trains 9 small models, 40 epochs each: two plain
autoencoders, the VAE, the VAE without its KL penalty, and five more VAEs for the β sweep. On a 2-core cloud machine
that took about 30 minutes; a typical laptop is faster. Trained models are saved in `checkpoints/`, so later runs
take about a minute. Every figure is saved in `figures/` (PNG, plus a GIF of the training animation).

Settings at the top of the notebook:

| Setting | Default | What it does |
|---|---|---|
| `QUICK` | `False` | `True` trains 3 epochs per model (into `checkpoints/quick/`), only to check that everything runs |
| `RETRAIN` | `False` | `True` ignores saved checkpoints and trains again |
| `EPOCHS` | `40` | epochs per model |
| `CLOUD_RADIUS` | `2.0` | a point counts as "inside" a digit's cloud within this many standard deviations of its center |
| `BETAS` | `[0, 1e-6, 1e-3, 0.1, 1, 4, 16]` | KL weights for the β sweep (in section 9b) |

The interactive explorer (section 9d) uses the `ipympl` widget backend, which is installed with the project and works
in JupyterLab and VS Code. If its figures don't respond to clicks, restart the kernel, run the setup cells, and then
run section 9d.

## Files

| File | |
|---|---|
| `vae_mnist.ipynb` | the notebook, saved with the outputs of a full run |
| `pyproject.toml` | dependencies and the CPU-only PyTorch index, for uv |
| `.python-version` | the Python version uv installs (3.12) |
| `data/`, `checkpoints/`, `figures/` | created on the first run |
