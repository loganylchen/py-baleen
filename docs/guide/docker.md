# Docker

Baleen ships two Dockerfiles and a CI workflow that builds and pushes both
images on every push to `main`/`dev`. Both variants live in a **single
repository** `py-baleen`; the variant is a tag **suffix** (`-cpu` / `-gpu`):

| Dockerfile | Tag suffix | Base / f5c build |
|------------|-----------|------------------|
| `Dockerfile.cpu` | `-cpu` | `python:3.11-slim`, krill CPU wheel (DTW on the CPU), **CPU** f5c. |
| `Dockerfile.gpu` | `-gpu` | `nvidia/cuda:12.2.2-runtime-ubuntu22.04`, krill CUDA wheel (DTW on the GPU), **CPU** f5c. |

Tags follow `<ref>-<variant>`: `latest-*` is published only from `main`;
branch and long-SHA tags are published for every build; and semantic-version
tags (`X.Y.Z-*`, e.g. `1.1.0-gpu`) are published when a `vX.Y.Z` release tag is
pushed. Both images bundle **krill** (signal alignment and DTW) and **f5c v1.6** and set
`ENTRYPOINT ["baleen"]` with a `/data` working directory.
Signal alignment runs on the CPU in both images, on purpose: the GPU is used
for the DTW, and a GPU aligner (krill's reserves most of the free device
memory; f5c's concurrent jobs from parallel contig workers could OOM the card)
would contend with it. Alignment is not the pipeline bottleneck.

Published to two registries:

- **Docker Hub** — `btrspg/py-baleen`
- **GHCR (public)** — `ghcr.io/loganylchen/py-baleen`

## Pull a published image

```bash
# Docker Hub
docker pull btrspg/py-baleen:latest-cpu
docker pull btrspg/py-baleen:latest-gpu      # requires the NVIDIA Container Toolkit

# GHCR (public)
docker pull ghcr.io/loganylchen/py-baleen:latest-gpu
```

## Build locally

If you prefer to build from source — or are running a fork — build the
Dockerfile directly:

```bash
# CPU
docker build -f Dockerfile.cpu -t py-baleen:cpu .

# GPU (nothing is compiled; krill's CUDA wheel is downloaded)
docker build -f Dockerfile.gpu -t py-baleen:gpu .
```

The GPU build **fails loudly** if the krill wheel it installed is not the CUDA
build, so a successful image is guaranteed to have the GPU DTW rather than a
silent CPU fallback.

## Run the pipeline in a container

The entrypoint is `baleen`, so pass sub-command arguments directly. Mount your
data into the container's `/data` working directory:

```bash
# CPU
docker run --rm \
    -v "$PWD":/data \
    py-baleen:cpu run \
        --native-bam native.bam --native-blow5 native.blow5 \
        --ivt-bam ivt.bam --ivt-blow5 ivt.blow5 \
        --ref ref.fa -o results/
```

```bash
# GPU — add --gpus all
docker run --rm --gpus all \
    -v "$PWD":/data \
    py-baleen:gpu run \
        --native-bam native.bam --native-blow5 native.blow5 \
        --ivt-bam ivt.bam --ivt-blow5 ivt.blow5 \
        --ref ref.fa -o results/
```

!!! tip "File ownership"
    Add `-u $(id -u):$(id -g)` so output files under `results/` are owned by your
    host user rather than root.

## Verify the GPU image sees the device

```bash
docker run --rm --gpus all py-baleen:gpu \
    python3 -c "from baleen._dtw import backend, is_available; \
print('backend:', backend(), 'cuda:', is_available())"
# Expected: backend: cuda cuda: True
```

If it prints `backend: cpu`, the container cannot see the GPU — check the
NVIDIA Container Toolkit installation and that you passed `--gpus all`.
