# CLI Reference

Baleen exposes two sub-commands:

| Command | Purpose |
|---------|---------|
| [`baleen run`](#baleen-run) | Full pipeline: read-ID intersection → signal alignment → read model → site calls. |
| [`baleen aggregate`](#baleen-aggregate) | Re-run HMM and/or site aggregation from a saved `.pkl`, skipping DTW. |

```bash
baleen --help
baleen run --help
baleen aggregate --help
```

## `baleen run`

### Required inputs

| Flag | Description |
|------|-------------|
| `--native-bam` | Native BAM (sorted + indexed). |
| `--native-fastq` | Native FASTQ (`.fq.gz`). Only with `--signal-backend f5c`. |
| `--native-blow5` | Native BLOW5 signal. |
| `--ivt-bam` | IVT control BAM. |
| `--ivt-fastq` | IVT control FASTQ. Only with `--signal-backend f5c`. |
| `--ivt-blow5` | IVT control BLOW5 signal. |
| `--ref` | Reference FASTA (indexed with `.fai`). |

### Output

| Flag | Default | Description |
|------|---------|-------------|
| `-o`, `--output-dir` | `baleen_output` | Output directory. |

### Pipeline parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--padding` | `1` | Flanking positions concatenated into each DTW window. |
| `--min-depth` | `15` | Minimum depth per contig; interpretation set by `--depth-mode`. |
| `--depth-mode` | `read_count` | `read_count`: total mapped reads on the contig ≥ `--min-depth`. `mean_coverage`: per-base coverage averaged over all positions ≥ `--min-depth`. |
| `--min-mapq` | `0` | Minimum mapping quality. |
| `--threads` | `8` | Parallel workers for contig processing. |
| `--target` | — | Contig name, comma-separated list, or path to a file with one contig per line. |
| `--keep-intermediate` | off | Keep the per-contig intermediate directory after merge. |
| `--resume` | off | Reuse per-contig slices under `<output_dir>/per_contig/`. Aborts if the saved parameter fingerprint disagrees; starts fresh if missing. With the integrated model the run-level calibration is always redone from the per-contig files, so a run started by an earlier Baleen version is finished with the current calibration. |
| `--no-subsample` | off | Disable per-condition, per-contig read subsampling. |
| `--subsample-n` | `300` | Max reads per condition per contig. |
| `--legacy-scoring` | off | Per-position EM calibration (less sensitive at low stoichiometry). |
| `--mod-threshold` | `0.9` | Per-read `P(mod)` above which a read is counted modified. |

### DTW options

| Flag | Default | Description |
|------|---------|-------------|
| `--cuda [DEVICES]` | auto-detect | CUDA device(s): `0`, `0,1`, `0-3`, or `all`. |
| `--no-cuda` | off | Force the CPU DTW backend. |
| `--gpu-memory-limit BYTES` | auto-detect | GPU memory budget for concurrent DTW workers. |

### Signal alignment and read model

| Flag | Default | Description |
|------|---------|-------------|
| `--signal-backend` | `krill` | `krill`: in-memory alignment of each read's signal to its own basecalls, projected through the BAM (direct RNA only; no FASTQ). `f5c`: `f5c eventalign` against the reference. |
| `--read-model` | `auto` | `auto`: `integrated` for RNA002, `dtw-hmm` for RNA004. `integrated` (validated for RNA002, experimental on RNA004 — a warning is logged): single-molecule model and combined site test. `dtw-hmm`: DTW → HMM → Fisher test. See [Pipeline Overview](overview.md). |
| `--chemistry` | `auto` | `rna002` or `rna004`; `auto` reads the sampling rate of the BLOW5 files. |
| `--align-threads` | CPUs / `--threads` | krill aligner threads per worker. |

### HMM options

These apply to the DTW/HMM model only; with the integrated model they have no
effect (a warning is logged).

| Flag | Default | Description |
|------|---------|-------------|
| `--hmm-params` | 3-state unsupervised | Path to a trained HMM parameters JSON. See [HMM Training Modes](hmm-training.md). |
| `--no-hmm` | off | Skip HMM smoothing; output V2 scores only. |

### f5c options

Only with `--signal-backend f5c`.

| Flag | Default | Description |
|------|---------|-------------|
| `--f5c-threads` | auto (`cores / threads`) | CPU threads per `f5c eventalign` call. |
| `--no-rna` | off | Disable RNA mode for f5c. |
| `--kmer-model` | — | Custom k-mer model for f5c. |

### Miscellaneous

| Flag | Default | Description |
|------|---------|-------------|
| `--no-primary-only` | off | Include secondary/supplementary alignments. |
| `--keep-temp` | off | Do not clean up temporary files. |
| `--no-read-bam` | off | Skip writing `read_results.bam`. |
| `--no-read-intersection` | off | Skip the BAM ∩ BLOW5 (∩ FASTQ with f5c) read-ID intersection. See [Inputs › Read-ID intersection](inputs.md#read-id-intersection). |

### Example

```bash
baleen run \
    --native-bam native.bam --native-blow5 native.blow5 \
    --ivt-bam ivt.bam --ivt-blow5 ivt.blow5 \
    --ref ref.fa -o results/ \
    --threads 16 --subsample-n 100
```

The f5c + DTW/HMM pipeline of earlier versions:

```bash
baleen run \
    --signal-backend f5c --read-model dtw-hmm \
    --native-bam native.bam --native-fastq native.fq.gz --native-blow5 native.blow5 \
    --ivt-bam ivt.bam --ivt-fastq ivt.fq.gz --ivt-blow5 ivt.blow5 \
    --ref ref.fa -o results/
```

### Errors and exit status

`baleen run` exits with status **0** only when every contig was processed.

- A GPU DTW call that fails is retried, then on smaller groups of positions. A worker process that dies (segmentation fault,
  out-of-memory kill) makes Baleen rebuild its worker pool; the contigs that were
  in progress are then run one at a time, so a contig that kills its worker
  again is identified and given up while the others complete. Recovered errors
  are summarised in a `WARNING` at the end of the log; the results are complete.
- If contigs still fail, the run finishes the others, writes its outputs
  (**partial**), lists the failed contigs in `failed_contigs.txt` in the output
  directory, keeps `per_contig/`, logs `RUN INCOMPLETE` and exits with status
  **1**. Running the same command with `--resume` then computes only the failed
  contigs.

From Python, `run_pipeline_streaming` raises `baleen.ContigFailuresError` in that
case (`.failed`, `.output_paths`, `.metadata`).

## `baleen aggregate`

Re-runs the HMM and/or site aggregation from a saved pipeline pickle without
recomputing DTW — useful for sweeping `--mod-threshold` or applying trained HMM
parameters.

| Flag | Default | Description |
|------|---------|-------------|
| `-i`, `--input` | required | Saved pipeline results (`.pkl`). |
| `-o`, `--output` | required | Output TSV path. |
| `--score-field` | `p_mod_hmm` | Per-read score to aggregate: `p_mod_hmm`, `p_mod_knn`, or `p_mod_raw`. |
| `--hmm-params` | — | Trained HMM JSON; re-runs the HMM before aggregation. |
| `--no-read-bam` | off | Skip writing mod-BAM output. |
| `--ref` | — | Reference FASTA (required for mod-BAM output). |
| `--native-bam` | — | Native BAM (required for mod-BAM output). |
| `--ivt-bam` | — | IVT BAM (required for mod-BAM output). |
| `--legacy-scoring` | off | Per-position EM calibration (legacy). |
| `--mod-threshold` | `0.9` | Per-read `P(mod)` modified-call threshold. |

### Example

```bash
baleen aggregate \
    -i results/pipeline_results.pkl \
    -o results/sites.tsv \
    --mod-threshold 0.8
```
