# Baleen

**Hierarchical Bayesian framework for RNA modification detection from nanopore direct RNA sequencing**

Baleen detects RNA modifications by comparing ionic current signals between native and IVT (in vitro transcribed) nanopore reads. It uses CUDA-accelerated Dynamic Time Warping (DTW) to compute signal distances and a three-stage hierarchical pipeline (Empirical-Bayes null estimation, anchored mixture EM, gap-aware HMM smoothing) to call per-read and per-site modification probabilities.

For RNA002 data the default is the **integrated single-molecule model**: every read is scored at every position from its signal level, a denoised DTW distance to the control reads and its base-calling errors, and the sites are tested with a calibrated combination of these. Signal is aligned in memory by [krill](https://github.com/loganylchen/krill-dist), so no FASTQ is needed. RNA004 data and `--read-model dtw-hmm` use the DTW/HMM pipeline described below.

📖 **Full documentation: <https://loganylchen.github.io/py-baleen/>**

## Key Features

- **Integrated single-molecule model (default for RNA002)** — a two-component mixture per site on signal level, denoised DTW and base-calling evidence gives each read a modification probability and each site a stoichiometry; four site tests are combined and calibrated against the run's own null. On rRNA mixtures and HEK293T m6A it ranks sites better than the DTW/HMM model, most clearly at low stoichiometry.
- **In-memory signal alignment (krill, default)** — each read's signal is aligned to its own basecalls and projected to the reference through the BAM: no FASTQ, no temporary files. `--signal-backend f5c` keeps the f5c eventalign path.
- **GPU DTW** — cuDTW++ kernels (through krill's CUDA wheel) process all positions of a contig in batched multi-position calls with concurrent CUDA streams; a multithreaded CPU backend is always available.
- **Three-stage hierarchical modification calling**
  - **V1**: Robust IVT null estimation with coverage-adaptive three-level shrinkage (position → local window → global)
  - **V2**: Anchored two-component mixture EM with continuous soft gating (replaces hard binary thresholds)
  - **V3**: Gap-aware Hidden Markov Model with forward-backward spatial smoothing along read trajectories
- **Standard mod-BAM output** — Per-read modification probabilities in `MM:Z` / `ML:B:C` tags, compatible with [modkit](https://github.com/nanoporetech/modkit), [modbamtools](https://github.com/rrwick/modbamtools), and IGV
- **Streaming architecture** — Fuses DTW → HMM → aggregation per contig, discarding distance matrices after inference to minimize memory usage
- **Flexible HMM training** — Unsupervised (default), semi-supervised (Platt-scaling calibrator), or fully supervised (MLE transitions + KDE emissions) modes

## Installation

### From source

Baleen is pure Python; signal alignment and DTW come from [krill](https://github.com/loganylchen/krill-dist), which is installed from its own index (the PyPI package named `krill` is an unrelated project):

```bash
pip install .

# then ONE of:
pip install krill --no-deps --index-url https://loganylchen.github.io/krill-dist/simple/        # CPU
pip install 'krill==0.1.10+cu122' --no-deps --index-url https://loganylchen.github.io/krill-dist/cu122/simple/   # GPU, CUDA 12.2
```

### Docker

Pre-built images bundle the **CPU build of f5c** (in both the CPU and GPU
images; the GPU image keeps eventalign on the CPU so the whole GPU is left for
Baleen's CUDA DTW). One repository `py-baleen` with a tag suffix (`-cpu` /
`-gpu`), published to Docker Hub and GHCR (public):

```bash
# Docker Hub
docker pull btrspg/py-baleen:latest-cpu
docker pull btrspg/py-baleen:latest-gpu      # requires NVIDIA Container Toolkit

# GitHub Container Registry (public)
docker pull ghcr.io/loganylchen/py-baleen:latest-gpu
```

### Prerequisites

- Python 3.10 – 3.12 on Linux x86_64, pip >= 23
- [krill](https://github.com/loganylchen/krill-dist) ≥ 0.1.10, < 0.2 — required: signal alignment and DTW. It is **not** the PyPI package of that name — install it from its own index:
  `pip install krill --no-deps --index-url https://loganylchen.github.io/krill-dist/simple/`
- [f5c](https://github.com/hasindu2008/f5c) (>= v1.4) on `PATH` — only for `--signal-backend f5c`
- An NVIDIA GPU with the CUDA 12 runtime (optional; with krill's `+cu122` wheel the DTW runs on the GPU, several hundred times faster)

## Quick Start

### Full pipeline

```bash
baleen run \
    --native-bam native.bam \
    --native-blow5 native.blow5 \
    --ivt-bam ivt.bam \
    --ivt-blow5 ivt.blow5 \
    --ref ref.fa \
    -o results/
```

The chemistry (RNA002 / RNA004) is read from the BLOW5 files. To run the f5c + DTW/HMM pipeline instead, add
`--signal-backend f5c --read-model dtw-hmm --native-fastq native.fq.gz --ivt-fastq ivt.fq.gz`.

This produces:

| Output | Description |
|--------|-------------|
| `results/site_results.tsv` | Per-site modification calls with BH-adjusted p-values, mod ratios, and 95% credible intervals |
| `results/read_results.bam` | Per-read modification probabilities in standard mod-BAM format (MM/ML tags) |

### Re-aggregate with different parameters

```bash
baleen aggregate \
    -i results/pipeline_results.pkl \
    -o results/sites_rerun.tsv \
    --hmm-params trained_hmm.json
```

### Docker usage

```bash
docker run --rm -v $(pwd):/data btrspg/py-baleen:latest-cpu run \
    --native-bam /data/native.bam \
    --native-blow5 /data/native.blow5 \
    --ivt-bam /data/ivt.bam \
    --ivt-blow5 /data/ivt.blow5 \
    --ref /data/ref.fa \
    -o /data/results/
```

## Pipeline Overview

**Integrated model (default, RNA002)**: krill signal alignment → per-read features (signal level, denoised DTW distance to the control reads, base-calling observations) → single-molecule mixture per site → four site tests combined and calibrated over the whole run → `site_results.tsv` and `read_results.bam`. See the [pipeline overview](https://loganylchen.github.io/py-baleen/guide/overview/).

**DTW/HMM model (RNA004, or `--read-model dtw-hmm`)**:

```
Native reads ──┐                                              ┌── site_results.tsv
               ├── f5c eventalign ── Signal grouping ──┐      │   (per-site mod calls)
IVT reads ─────┘                                       │      │
                                                        ▼      │
Reference ──────────────────────────── Pairwise DTW ──────┐    │
                                       (CUDA / CPU)       │    │
                                                          ▼    │
                                                     ┌─────────┤
                                                     │ V1: Empirical-Bayes null
                                                     │     + hierarchical shrinkage
                                                     │         │
                                                     │ V2: Anchored mixture EM
                                                     │     + soft gating
                                                     │         │
                                                     │ V3: Gap-aware HMM
                                                     │     forward-backward
                                                     └─────────┤
                                                               │
                                              Beta-Binomial ◄──┘
                                              aggregation
                                              + BH FDR ──────────┬── site_results.tsv
                                                                 └── read_results.bam
                                                                     (mod-BAM, MM/ML tags)
```

## Input Requirements

| Input | Format | Description |
|-------|--------|-------------|
| `--native-bam` | BAM (indexed) | Native direct RNA sequencing alignments |
| `--native-fastq` | FASTQ (.gz) | Native basecalled reads — only with `--signal-backend f5c` |
| `--native-blow5` | BLOW5 | Native raw signal file |
| `--ivt-bam` | BAM (indexed) | IVT control alignments |
| `--ivt-fastq` | FASTQ (.gz) | IVT basecalled reads — only with `--signal-backend f5c` |
| `--ivt-blow5` | BLOW5 | IVT raw signal file |
| `--ref` | FASTA (indexed) | Reference transcriptome |

All BAM files must be sorted and indexed (`.bai`). The reference FASTA must be indexed (`.fai`).

## Output Format

### Site-level TSV (`site_results.tsv`)

| Column | Description |
|--------|-------------|
| `contig` | Reference contig name |
| `position` | 1-based position on the contig (centre of the k-mer) |
| `kmer` | Reference k-mer at this position |
| `mod_ratio` | Estimated modification fraction (Beta-Binomial MAP) |
| `ci_low`, `ci_high` | 95% credible interval |
| `pvalue` | One-sided Fisher's exact test p-value (native vs IVT) |
| `padj` | Benjamini-Hochberg adjusted p-value |
| `effect_size` | Median `p_mod_hmm` difference (native − IVT) |
| `n_native`, `n_ivt` | Read coverage |
| `mean_p_mod` | Mean of native `p_mod_hmm` |
| `stoichiometry` | Fraction of native reads with `p_mod_hmm > 0.5` |

With the integrated model the same columns are computed from that model (`pvalue`/`padj`: calibrated combined test; `stoichiometry`: expected fraction of modified reads) and ten more are added — see [Outputs](https://loganylchen.github.io/py-baleen/guide/outputs/).

### Read-level mod-BAM (`read_results.bam`)

Standard [SAM specification](https://samtools.github.io/hts-specs/SAMtags.pdf) modification tags:

- **`MM:Z`** — Delta-encoded modified base positions (`N+?` format)
- **`ML:B:C`** — Per-position uint8 modification probabilities (0–255)
- **`RG:Z`** — Read group: `native` or `ivt`

Compatible with:
- `modkit summary read_results.bam`
- `modbamtools plot -b read_results.bam`
- IGV (View → Color By → Base Modification)

## CLI Reference

### `baleen run`

Common flags (see the [full CLI reference](https://loganylchen.github.io/py-baleen/guide/cli/) for every option):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--signal-backend` | krill | Signal alignment: `krill` (in memory, no FASTQ) or `f5c` |
| `--read-model` | auto | `auto` (integrated for RNA002, dtw-hmm for RNA004), `integrated`, or `dtw-hmm` |
| `--chemistry` | auto | `rna002` / `rna004`; detected from the BLOW5 sampling rate |
| `--threads` | 8 | Parallel workers for contig processing |
| `--padding` | 1 | Flanking positions for signal concatenation |
| `--min-depth` | 15 | Minimum depth per contig (see `--depth-mode`) |
| `--depth-mode` | read_count | How `--min-depth` is interpreted (`read_count` or `mean_coverage`) |
| `--min-mapq` | 0 | Minimum mapping quality filter |
| `--subsample-n` | 300 | Max reads per condition per contig |
| `--cuda` / `--no-cuda` | auto | Force CUDA or CPU for DTW |
| `--hmm-params` | unsupervised | Path to trained HMM parameters JSON (DTW/HMM model only) |
| `--no-hmm` | off | Skip HMM smoothing (DTW/HMM model only) |
| `--target` | all | Contig name, comma-separated list, or file |
| `--resume` | off | Reuse per-contig slices from a prior run |
| `--no-read-intersection` | off | Skip the BAM ∩ BLOW5 (∩ FASTQ with f5c) read-id gating |
| `--no-read-bam` | off | Skip mod-BAM output |
| `--keep-intermediate` | off | Keep per-contig intermediate directory |

### `baleen aggregate`

Re-run HMM and/or aggregation on previously saved pipeline results without recomputing DTW distances.

```bash
baleen aggregate -i results/pipeline_results.pkl -o sites.tsv \
    --hmm-params trained_hmm.json \
    --native-bam native.bam --ivt-bam ivt.bam --ref ref.fa
```

## Python API

```python
from baleen import run_pipeline_streaming, load_read_results

# Run pipeline — returns (output_paths, metadata)
output_paths, metadata = run_pipeline_streaming(
    native_bam="native.bam",
    native_fastq=None,          # FASTQs are only needed with signal_backend="f5c"
    native_blow5="native.blow5",
    ivt_bam="ivt.bam",
    ivt_fastq=None,
    ivt_blow5="ivt.blow5",
    ref_fasta="ref.fa",
    output_dir="results/",
    threads=8,
)

print(output_paths["site_tsv"])      # results/site_results.tsv
print(output_paths["read_bam"])      # results/read_results.bam
print(output_paths["n_significant"]) # number of padj < 0.05 sites

# Load read-level results from mod-BAM
df = load_read_results("results/read_results.bam", contig="chr1")
```

## Testing

```bash
pip install ".[test]"
pytest
```

## Citation

*Manuscript in preparation.*

## License

MIT
