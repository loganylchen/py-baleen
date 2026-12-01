# Performance & Scaling

With the DTW/HMM model, DTW dominates the wall-clock time of a Baleen run;
everything after it (HMM, aggregation) is comparatively cheap. The integrated
model (default for RNA002) does not compute the raw-sample pairwise DTW: its
single DTW pass runs on 5-sample block means and the per-site model on the CPU
becomes the larger share, so it scales with `--threads` (one core per worker). This page covers the DTW backend, memory
behaviour, and the knobs that control throughput.

## DTW backend

Every DTW distance is computed by [krill](https://github.com/loganylchen/krill-dist)
(`baleen._dtw` is a thin layer over `krill.dtw_*`):

- **GPU** — the cuDTW++ warp-shuffle kernels, with krill's CUDA wheel
  (`krill==<version>+cu122`) and a visible device.
- **CPU** — krill's multithreaded implementation, always available. It is
  several hundred times slower on realistic position groups, so it is only
  practical for small targets.

Check which one will be used:

```python
from baleen._dtw import backend, is_available
print("DTW backend:", backend())     # "cuda" or "cpu"
print("GPU DTW available:", is_available())
```

The run log states it too (`krill version … OK (DTW backend: cuda, …)`).

The two backends return the same distances except for signals longer than 2047
samples (2046 when the lengths within a position differ): a GPU kernel cannot
hold more, so such signals are resampled down on the GPU and used at full length
on the CPU.

Force a backend per run:

| Flag | Effect |
|------|--------|
| `--cuda 0` / `--cuda 0,1` / `--cuda all` | Use the listed GPU device(s). |
| `--no-cuda` | Force the CPU backend. |
| `--gpu-memory-limit BYTES` | Cap the GPU memory budget for concurrent DTW workers. |

### When a GPU call fails

A GPU DTW call that fails is retried, then split into smaller groups of
positions (which resolves a call that did not fit the device memory). Baleen
does not move the work to the CPU on its own: that would be hundreds of times
slower and would hide the problem. If the device has become unusable for a
worker process, that worker is replaced by a fresh one. What could not be
computed is reported, see [CLI › Errors and exit status](cli.md#errors-and-exit-status).

## CUDA kernel characteristics

- **FP32 only.** The kernel is templated on `float`; FP16 is deliberately not
  used because it cripples Pascal consumer GPUs (1/64 FP32 throughput).
- **Wavefront parallelism** — one thread per row of the cost matrix sweeping the
  anti-diagonal, `blockDim.x = 1024`, three rolling diagonals in shared memory.
- **One block per pair** in pairwise mode; the grid spans all comparisons.
- **No Sakoe-Chiba band.** A soft-band variant was tried and reverted: marking
  out-of-band cells as infinite without shrinking the thread count or diagonal
  count is pure overhead on a latency-bound kernel.

## Streaming architecture & memory

DTW → HMM → aggregation are **fused per contig**: each worker computes a
contig, writes its `site_results` rows and mod-BAM slice to `per_contig/`, then
frees the in-memory result before returning a lightweight summary. The main
process merges the slices at the end.

The practical consequence: **peak memory stays bounded regardless of
transcriptome size** — you do not accumulate every contig's per-position
read-name lists in RAM. This is what lets Baleen process thousands of contigs
without OOM.

## Throughput knobs

| Flag | Effect on performance |
|------|-----------------------|
| `--threads N` | Parallel contig workers (`ProcessPoolExecutor`). More workers = more concurrency, but each f5c call then gets fewer CPU threads. |
| `--f5c-threads N` | CPU threads per `f5c eventalign` call. Default auto = `total_cores / threads`. |
| `--subsample-n N` | Caps reads per condition per contig (default 300). Fewer reads → fewer DTW pairs → faster, at some statistical cost. |
| `--no-subsample` | Disables the cap — slower, more memory, on deep data. |
| `--min-depth` / `--depth-mode` | Skip shallow contigs entirely. |
| `--target` | Restrict to specific contigs. |

!!! tip "Balancing `--threads` and `--f5c-threads`"
    `f5c` is itself multithreaded. If you set `--threads 16` on a 16-core
    machine, the auto rule gives each f5c call only 1 thread. For
    f5c-bound workloads, fewer pipeline workers with more f5c threads each can
    be faster — profile both.

## Resuming long runs

`--resume` reuses per-contig slices already under `<output_dir>/per_contig/`,
skipping their workers entirely. A `.run_params.json` fingerprint of the inputs
and run-affecting parameters guards correctness: if anything drifted, the resume
aborts and lists the mismatches rather than silently mixing incompatible
results. See the [CLI Reference](cli.md#baleen-run).
