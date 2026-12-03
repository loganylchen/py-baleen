# Changelog

This page summarises notable changes by theme; see the
[full commit history](https://github.com/loganylchen/py-baleen/commits/main) for
detail.

## v1.1.0 — integrated single-molecule model and krill by default

**Defaults changed: results for RNA002 data differ from v1.0.x.** The previous
behaviour is available with `--signal-backend f5c --read-model dtw-hmm`.

### Changes

- **krill is the default signal backend** (`--signal-backend krill`). Each read's
  signal is aligned in memory to its own basecalls and projected to the reference
  through the BAM: no FASTQ inputs, no temporary eventalign files. `--native-fastq`
  / `--ivt-fastq` are now only needed with `--signal-backend f5c`. krill must be
  installed from its own index (see [Installation](installation.md)); the Docker
  images include it. With the DTW/HMM model, krill was within 0.01 AUROC of f5c
  or better in 14 of 15 comparisons (rRNA mixtures, HEK293T m6A, RNA004
  mitochondrial rRNA; mean +0.017 on rRNA) and gave a median 12% more reads at
  known rRNA sites.
- **New `--read-model`, default `auto`**: the *integrated* single-molecule model
  for RNA002, the DTW/HMM model for RNA004. The integrated model scores each read
  from its signal level, a denoised DTW distance to the control reads and its
  base-calling errors, and tests sites with a calibrated combination of four
  statistics. On 48 rRNA mixture comparisons site AUROC rose from 0.90 to 0.95
  (*E. coli*) and 0.84 to 0.93 (yeast), most at low stoichiometry; in the four
  runs without any modification it called 0, 0, 0 and 6 of 4,400–5,200 sites
  (padj < 0.05). On HEK293T m6A (WT vs METTL3-KO) it reaches 0.723–0.725 AUROC
  on two replicate pairs (36,496 and 37,941 labelled sites), 0.05 above the
  best of five other tools (DiffErr, ELIGOS2, xPore, Nanocompore, DRUMMER) on
  the same sites; on the 1,513 sites where the DTW/HMM model had been run, 0.74
  against 0.63.
- **The integrated model does not run the DTW/HMM stages**, so the raw-sample
  pairwise DTW — 71% of the run time of a 550-read contig when profiled — is
  gone; `--hmm-params`, `--no-hmm` and `--legacy-scoring` have no effect there.
- **Output with the integrated model**: the 13 site columns keep their names
  but come from the new model (`pvalue`/`padj`: combined test; `stoichiometry`:
  expected fraction of modified reads; `effect_size`: mean rather than median
  difference), and ten columns are added (`pi_sm`, `llr_sm`, `p_site_sm`, the four
  component z-scores, `z_combined`, `n_sm_native`, `n_sm_ivt`). Read calls in the
  mod-BAM are P(site modified) × P(read modified | site modified). A
  `calibration.json` records the run-level calibration. See
  [Outputs](guide/outputs.md#site_results-integrated).
- With the integrated model, `--resume` redoes the run-level calibration from the
  per-contig files every time; the resume fingerprint records the version of the
  per-contig scoring instead of the model version, so a run whose contigs were
  scored by an earlier version with the same scoring is finished, or re-finalised,
  with the current calibration.
- On RNA004 the integrated model can be selected with `--read-model integrated`;
  it is experimental there (a warning is logged) and `auto` keeps the DTW/HMM
  model.
- `--chemistry` (default `auto`, from the BLOW5 sampling rate) and
  `--align-threads`. With `--signal-backend f5c` on RNA004 data, `--pore rna004`
  is now passed to f5c.

- **Failures are no longer silent.** Previously a contig whose worker raised
  (for example a CUDA error in DTW) was dropped with an `ERROR` log line and
  the run still exited 0 with incomplete tables; a worker process that died
  failed every unfinished contig the same way; and one sticky CUDA error made
  the affected worker fail all its later contigs. Now a failed GPU DTW call is
  retried (and then tried on smaller groups of positions), a broken
  worker pool is rebuilt and its in-progress contigs are isolated, recovered
  errors are summarised at the end of the log, and if contigs still fail the
  run exits with status 1, writes `failed_contigs.txt` and keeps `per_contig/`
  so that `--resume` recomputes only those. `run_pipeline_streaming` and
  `run_pipeline` raise `ContigFailuresError`.

- **DTW is computed by krill; Baleen no longer has compiled code.** The bundled
  cuDTW++ extension and the `tslearn` CPU fallback are gone: krill ships the same
  kernels (GPU distances are bit-identical: 0 differences over 4.3 M real pairs)
  in a pre-built CUDA wheel, and a multithreaded CPU implementation about 4×
  faster than the old fallback. Consequences: krill ≥ 0.1.10 is **required** for
  every run (also with `--signal-backend f5c`); install its `+cu122` wheel for GPU
  DTW; Python ≥ 3.10; no `nvcc`, `BALEEN_NO_CUDA` or `BALEEN_CUDA_ARCHS`; `tslearn`
  is no longer a dependency and `numba` is now declared explicitly;
  `baleen._cuda_dtw` is replaced by `baleen._dtw`. A failed GPU call is retried
  and split, never silently moved to the CPU; a worker whose GPU has become
  unusable is replaced.

### Fixes

- The documentation gave `position` as 0-based; it is 1-based (the centre of the
  k-mer), as it always was.
- `--resume` now also compares the schema version of a prior run's parameters
  and counts the sites of resumed contigs from header-less per-contig slices.

## v1.0.2 — CPU f5c in the GPU image; versioned image tags

Packaging/infrastructure release. Detection results are unchanged.

### Changes

- **The GPU image now bundles the CPU build of f5c.** Baleen runs its DTW on
  the GPU (the cuDTW extension); running f5c eventalign on the GPU as well made
  the two contend for device memory, and the concurrent f5c CUDA jobs from
  parallel contig workers could OOM the card. Event alignment now runs on CPU
  (its shared-library dependencies are a strict subset of the CUDA binary's and
  are already present in the runtime stage), leaving the whole GPU for cuDTW.
  Running with `--threads > 1` is again safe on a shared GPU.
- **Release tags now publish versioned images.** Pushing a `vX.Y.Z` tag builds
  `:X.Y.Z-gpu` / `:X.Y.Z-cpu` on GHCR and Docker Hub; previously only
  branch/SHA/`latest` tags were published.

### Notes

- **RNA004 works with the stock pipeline — no code change required.** f5c 1.6
  auto-detects the sequencing chemistry from the BLOW5 header (and falls back to
  the `--rna` R9 model otherwise), so native-vs-IVT detection on RNA004 data
  uses the correct k-mer model without any extra flag.

## v1.0.1 — read-ID intersection fix

Patch release fixing a silent-empty-output bug in the default pipeline.

### Fixes

- **Read-ID intersection no longer trusts f5c's `.index.readdb`.** The FASTQ
  side of `reads(BAM) ∩ reads(FASTQ) ∩ reads(BLOW5)` now comes solely from the
  FASTQ headers. Previously a leftover f5c single-BLOW5 readdb (`*<TAB>blow5`,
  whose first column is a wildcard, not a read id) collapsed the FASTQ side to
  `{"*"}` (count = 1), silently emptying the intersection and producing **no
  output** under the documented default flags. The empty-intersection warning
  now prints each source's count and an example id so an id-format mismatch is
  diagnosable from the log alone.
- **GPU image now fails the build if `pyslow5` is missing.** The builder's
  `pip install … | tee` masked dependency-install failures, so the published
  v1.0.0 GPU image shipped without `pyslow5` and crashed the read-ID
  intersection at runtime. An explicit import check now fails the build loudly,
  matching the existing CUDA-extension check.

## v1.0.0 — first stable release

First public release. Baleen detects RNA modifications by comparing native vs
IVT nanopore signals with CUDA-accelerated DTW and a three-stage hierarchical
Bayesian / HMM pipeline. Event alignment is performed by **f5c** (the GPU
Docker image uses f5c's CUDA build so eventalign also runs on the GPU).

### Features

- **Read-ID intersection** — every stage is gated on
  `reads(BAM) ∩ reads(FASTQ) ∩ reads(BLOW5)` per condition, so `f5c` silently
  dropping reads absent from the signal file no longer biases depth statistics,
  the `--min-depth` filter, or subsampling. Disable with
  `--no-read-intersection`.
- **`--resume`** — interrupted runs reuse per-contig slices already on disk,
  guarded by a `.run_params.json` input/parameter fingerprint.
- **`--depth-mode`** — choose how `--min-depth` is interpreted; the default is
  now `read_count` (total mapped reads on the contig) rather than
  `mean_coverage` (**breaking** default change).

### Performance

- **Streaming per-contig flush** — DTW → HMM → aggregation are fused per contig
  and written to disk immediately, bounding peak memory regardless of
  transcriptome size.
- **cuDTW++ warp-shuffle kernel** replaces the previous wavefront DTW kernel.
- **Numba-JIT EM loops** in the HMM calibration path (`_calibrate_beta`,
  `_anchored_mixture_em`), roughly a 19× per-call speedup on calibration.
- **`emission_source` gating** — the default `p_mod_knn` path skips the V1/V2
  computation entirely.

### Fixes

- Chunked `merge_contig_bams` to survive thousands of per-contig slices.
- Closed path-traversal gaps in per-contig filename handling.
- Per-position buffer stride fix in the multi-position CUDA DTW kernel.

### Build

- GPU Docker build now **fails loudly** if the `_cuda_dtw` extension silently
  falls back to CPU.

### Reverted

- The Sakoe-Chiba band DTW constraint was reverted — the soft-band
  implementation added overhead without reducing thread/diagonal count and was
  measured slower.

## API note

`run_pipeline_streaming(...)` returns a **2-tuple** `(output_paths, metadata)`,
where `output_paths` is a dict with keys `site_tsv`, `read_bam`,
`per_contig_dir`, `n_total_sites`, and `n_significant`. (Earlier internal
revisions returned a 3-tuple; that shape is no longer used.)
