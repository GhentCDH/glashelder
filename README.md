# Glashelder AI Experiments

<img src="./notebooks/trailer.gif" width="100%" alt="project trailer gif" style="image-rendering: pixelated; max-width: 1200px;">

<p align="center">
  <a href="https://github.com/GhentCDH/glashelder/actions/workflows/ci.yml"><img src="https://github.com/GhentCDH/glashelder/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <img src="https://img.shields.io/badge/python-3.13-blue" alt="Python 3.13">
</p>

This repository contains many different experiments for _intelligently automating_ a metadata extraction pipeline
for scanned historical glass plate photographs.

It contains the following functionality:

- [preprocessing](preprocessing/) images
  - cropping using trained YOLO model

- [generating embedding vectors](embed/) of images (and image descriptions)
  - CLIP
  - DINOv2 (no text support)

- [clustering](cluster/) the embeddings
  - [rerun](https://rerun.io) 3d visualization of clustered point cloud
  - hierarchical re-clustering of large clusters

- [risk assessment](glaswacht/)
  - running multiple VLM Guard models with majority voting to assess the 'safety' of images

- [artwork matching](artmatcher/)
  - given a dataset of 'known' artworks, find glass plates that contain any of them

Shared utilities live in [common](common/).

## Prerequisites

### Hardware

The risk assessment functionality requires running large transformer models, which is only feasible
on a powerful GPU. However, all other experiments also benefit from having a good GPU.

Please refer to the workspace's own README files to see their recommended hardware.

Recently, many core Python AI packages have dropped support for MacOS computers with Intel CPUs.
Therefore, this project also doesn't have support for these machines.
Most other Linux, Windows or MacOS (with apple silicon) systems should be supported.

**NVIDIA GPU (CUDA)**

No flags or per-machine edits needed. On Linux torch comes from PyPI, and on Windows
from PyTorch's own `cu130` index (PyPI only has CPU builds for Windows); both are
CUDA 13 builds. With a recent enough NVIDIA driver they use the GPU, and with no GPU
(or an old driver) they fall back to the CPU, just slower. `uv run glashelder setup`
checks your driver and tells you which case you are in.

If your driver is too old to update, you can pin an older CUDA build by hand: add
a `[tool.uv.sources]` entry for `torch`/`torchvision` pointing at one of
[PyTorch's wheel indexes](https://download.pytorch.org/whl/) (e.g. `cu118`), then
`uv lock`.

**Apple Silicon (MPS)**

Any Apple Silicon computer chip has support for MPS, which pytorch has support for.
Your system should be plug-and-play with GPU support for these experiments.

**No GPU (CPU)**

Many of the experiments will run, but very slowly.

### Software

This project uses the [`uv`](https://docs.astral.sh/uv/) python package manager in order to
make sure that everyone uses the same compatible packages when running this code.

See [their install guide](https://docs.astral.sh/uv/getting-started/installation/).

## Running the code

Before running any code, you need to install the required packages onto your machine, in a virtual
environment for this project. \
This can be done with `uv`:

```sh
# make .venv, install required packages
uv sync
```

### Setup

```sh
uv run glashelder setup
```

Answers a few plain-language questions and writes `glashelder.toml`, which every
command reads for its artifact locations (see `glashelder.example.toml` for every
setting and its default). Run it again any time to change an answer; it shows
your previous answers as defaults.

If you use the Docker Compose setup below, the container reads the `glashelder.toml`
and `.env` on your host, since `compose.yml` mounts the whole repository.

### Jupyter Notebooks

This repository has some insightful notebooks in `notebooks/`.
Open [start.ipynb](./notebooks/start.ipynb) for an overview.

There are multiple ways of running these:

#### In the Jupyter Lab web UI:

Run `uv run jupyter lab`. \
This should open a new tab in your browser with the Jupyter Lab web page.

#### In Visual Studio Code:

Make sure you have run `uv sync` as explained above at least once.
To make use of the virtual environment that `uv` has created, you need to select the right
Python interpreter when starting up the Visual Studio Code notebook editor.

The interpreter should be `.venv/bin/python` on Linux/MacOS and `.venv\Scripts\python` on Windows.

When you open a notebook in Visual Studio Code, the editor should ask you which interpreter
to use.
If not, you can manually change the interpreter with the 'Notebook: Select Notebook Kernel' command.\
(press `ctrl (or cmd) + shift + p` and start typing "Notebook kernel" to see that command)

### CLI

Use the CLI to run experiments:

```sh
uv run glashelder <workspace> <command> [arguments]
```

get an overview of available experiments / commands using `--help`:

```sh
# lists which workspaces are available in the CLI
uv run glashelder --help

# lists which commands are available in that workspaces
uv run glashelder embed --help

# shows which CLI options are available for the `artworks` command
uv run glashelder embed artworks --help
```

### From a scrape to matches

Every path below comes from `glashelder.toml`, so the commands need no arguments:

```sh
# 1. scrape every backend into one file (paths.artworks, a .json.zst)
uv run glashelder artscraper scrape

# 2. embed the scraped artworks into the reference store (paths.embeddings.reference).
#    Only images that are not in the store yet are fetched, so this is cheap to run
#    again after the next scrape. Run it on a machine with a GPU.
uv run glashelder embed artworks

# 3. find the top-k references for every glashelder image, and save them in the
#    reference store. Later runs only search what is new. Also best on the GPU.
uv run glashelder embed neighbours

# 4. label matches against the stored embeddings; starts at once thanks to step 3
uv run glashelder artmatcher serve
```

Embeddings live in a _store_: a directory with a memory-mapped matrix, so a set larger
than RAM still works. `uv run glashelder embed info <store>` shows what one holds and
whether it fits in RAM or VRAM on this machine. Old `.pkl` embeddings still load, and
`uv run glashelder embed convert old.pkl new.store` turns one into a store.

## Adding a new experiment

Make sure you have the command runner `just` installed, and run `just new <experiment_name>`.
This will add a new directory and workspace member named `experiment_name`.

## Commit hooks

Before your first commit, install the git hooks once:

```sh
uv run prek install
```

[`prek`](https://github.com/j178/prek) comes with the dev dependencies of `uv sync`
and runs the hooks in `.pre-commit-config.yaml` on each commit:

- `ruff check --fix` and `ruff format`
- `glashelder config example --fix`, which writes `glashelder.example.toml` again when
  its values do not match the defaults in `common/src/common/config.py`

A hook that changes a file stops the commit: look at the change, stage it, and commit
again. CI runs the same checks, without the fixes. To run the hooks on every file
without a commit, use `uv run prek run --all-files`.
