# Installation

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python ≥ 3.9 | 3.9 – 3.11 are tested. |
| [krill](https://github.com/loganylchen/krill-dist) ≥ 0.1.8, < 0.2 | Default signal-alignment backend. Wheels for Python 3.10 – 3.12 on Linux x86_64; installed from its own index (see below). |
| [f5c](https://github.com/hasindu2008/f5c) ≥ 1.4 | Only for `--signal-backend f5c`: must then be on `PATH`. |
| CUDA toolkit | **Optional.** Enables GPU-accelerated DTW. Without it, Baleen falls back to a CPU (`tslearn`) backend automatically. |

!!! warning "krill is not on PyPI under that name"
    The PyPI package called `krill` is an unrelated project. Install the nanopore
    aligner from its own index, after Baleen:

    ```bash
    pip install krill --no-deps --index-url https://loganylchen.github.io/krill-dist/simple/
    ```

    Without it `baleen run` stops at start-up with this instruction; the
    Docker images already contain it. On platforms without a krill wheel use
    `--signal-backend f5c`.

!!! note "f5c is an external tool"
    With `--signal-backend f5c` Baleen shells out to the `f5c` binary; it is not
    installed by `pip`. Install it separately and make sure `f5c --version`
    works from your shell.

## Install from source

```bash
git clone https://github.com/loganylchen/py-baleen.git
cd py-baleen

# With CUDA (auto-detected if `nvcc` is available)
pip install .
```

### CPU-only build

Skip CUDA compilation entirely:

```bash
BALEEN_NO_CUDA=1 pip install .
```

### Targeting specific GPU architectures

By default the build compiles for a broad set of compute capabilities. To
restrict (faster builds) or target a specific GPU, set `BALEEN_CUDA_ARCHS` to a
comma-separated list of compute capabilities **without dots**:

```bash
# Ampere (8.6) + Hopper (9.0)
BALEEN_CUDA_ARCHS=86,90 pip install .

# Auto-detect the GPU currently installed
BALEEN_CUDA_ARCHS=native pip install .
```

| Environment variable | Effect |
|----------------------|--------|
| `BALEEN_NO_CUDA=1` | Skip CUDA compilation; CPU backend only. |
| `BALEEN_CUDA_ARCHS=86,90` | Compile only for the listed compute capabilities. |
| `BALEEN_CUDA_ARCHS=native` | Auto-detect and target the installed GPU. |

## Install with extras

```bash
# Test dependencies (pytest)
pip install ".[test]"

# Documentation toolchain (MkDocs Material + mkdocstrings)
pip install ".[docs]"
```

## Docker

Pre-built images bundle **krill** and the **CPU build of f5c** (in both the CPU and GPU
images; the GPU image keeps eventalign on the CPU so the whole GPU is left for
the CUDA DTW) and ship `baleen` as the entrypoint. Both variants live in a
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
from baleen._cuda_dtw import backend, is_available
print("DTW backend:", backend())        # "cuda" or "cpu"
print("CUDA available:", is_available())
```
