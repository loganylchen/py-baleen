# Installation

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10 – 3.12, Linux x86_64 | The platforms krill provides wheels for. |
| pip ≥ 23 | Baleen is a `pyproject.toml`-only package; older pips (e.g. Ubuntu 22.04's 22.0) install it as `UNKNOWN-0.0.0`. |
| [krill](https://github.com/loganylchen/krill-dist) ≥ 0.1.10, < 0.2 | **Required.** Aligns the signal (default backend) and computes every DTW distance. Installed from its own index (see below). |
| An NVIDIA GPU with driver ≥ 535 and the CUDA 12 runtime | **Optional.** With krill's CUDA wheel the DTW runs on the GPU, several hundred times faster than on the CPU. |
| [f5c](https://github.com/hasindu2008/f5c) ≥ 1.4 | Only for `--signal-backend f5c`: must then be on `PATH`. |

Baleen itself is pure Python: nothing is compiled when it is installed.

## Install from source

```bash
git clone https://github.com/loganylchen/py-baleen.git
cd py-baleen
pip install .
```

Then install krill — **one** of:

```bash
# CPU only
pip install krill --no-deps --index-url https://loganylchen.github.io/krill-dist/simple/

# GPU (CUDA 12.2 build)
pip install 'krill==0.1.10+cu122' --no-deps --index-url https://loganylchen.github.io/krill-dist/cu122/simple/
```

!!! warning "krill is not on PyPI under that name"
    The PyPI package called `krill` is an unrelated project, which is why Baleen
    cannot declare it as a dependency. Always install it with `--no-deps` and
    `--index-url` as above (never `--extra-index-url`, and never plain
    `pip install krill`). Without it `baleen run` stops at start-up with this
    instruction. The Docker images already contain it.

!!! note "GPU wheel"
    The CUDA wheel needs `libcudart.so.12` on the loader path — a CUDA 12
    toolkit, or `pip install "nvidia-cuda-runtime-cu12==12.2.*"` with its `lib`
    directory added to `LD_LIBRARY_PATH`; see the
    [krill README](https://github.com/loganylchen/krill-dist#install). If the
    wheel is the CPU build or no device is visible, DTW runs on the CPU; a run
    started with `--cuda` then stops with an error instead.

!!! note "f5c is an external tool"
    With `--signal-backend f5c` Baleen shells out to the `f5c` binary; it is not
    installed by `pip`. Install it separately and make sure `f5c --version`
    works from your shell.

## Install with extras

```bash
# Test dependencies (pytest)
pip install ".[test]"

# Documentation toolchain (MkDocs Material + mkdocstrings)
pip install ".[docs]"
```

## Docker

Pre-built images bundle **krill** (its CUDA build in the GPU image) and the
**CPU build of f5c** (signal alignment always runs on the CPU, so the whole GPU
is left for the DTW) and ship `baleen` as the entrypoint. Both variants live in a
single repository `py-baleen`, distinguished by a tag **suffix** (`-cpu` /
`-gpu`), and are published to Docker Hub and GitHub Container Registry (GHCR).

```bash
# --- Docker Hub ---
docker pull btrspg/py-baleen:latest-cpu
docker pull btrspg/py-baleen:latest-gpu          # requires the NVIDIA Container Toolkit

# --- GitHub Container Registry (public) ---
docker pull ghcr.io/loganylchen/py-baleen:latest-gpu
```

Tag scheme: `<ref>-<variant>` — `<ref>` is `latest` (on `main`), the branch
name, a commit SHA, or a semantic version (`X.Y.Z`, published when a `vX.Y.Z`
release tag is pushed); `<variant>` is `cpu` or `gpu`.

See the [Docker guide](guide/docker.md) for mounting data and running the
pipeline inside a container.

## Verify the installation

```bash
baleen --help
baleen run --help
python -c "import baleen; print('baleen', baleen.__name__, 'import OK')"
```

To confirm which DTW backend was selected:

```python
from baleen._dtw import backend, is_available
print("DTW backend:", backend())        # "cuda" or "cpu"
print("GPU DTW available:", is_available())
```
