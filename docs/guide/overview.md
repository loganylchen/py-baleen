# Pipeline Overview

Baleen turns raw nanopore signal into per-site RNA modification calls by
contrasting a **native** sample against an **IVT** (in vitro transcribed,
unmodified) control. The core assumption: at an unmodified position the native
and IVT current signals are interchangeable; at a modified position the native
signal diverges from the IVT distribution.

There are two ways of turning the signal into calls, chosen with `--read-model`
(default `auto`: by chemistry):

| | Integrated model | DTW/HMM model |
|---|---|---|
| Used for | RNA002 (default) | RNA004 (default), or `--read-model dtw-hmm` |
| Evidence per read | signal level, denoised DTW distance to the control reads, base-calling errors and quality | shape of the raw signal (pairwise DTW) |
| Site test | four tests combined, calibrated on the run's empirical null | Fisher's exact test on thresholded read calls |
| Cost | one cheap DTW pass on block means | pairwise DTW on raw samples (dominates the run time) |

Signal alignment is a separate choice (`--signal-backend`): **krill** (default)
aligns each read's signal to its own basecalls in memory and projects it to the
reference through the BAM, without FASTQ or temporary files; **f5c** runs
`f5c eventalign` against the reference.

## Integrated model { #integrated-model }

1. **Features.** For every read and position: the mean current of the read's
   samples (after removing the read's own offset), its median DTW distance to the
   control reads on 5-sample block means, and from the BAM alignment whether the
   base is a match, mismatch or deletion, whether an insertion follows, and the
   base quality.
2. **Single-molecule mixture.** At each site the unmodified distribution `f0` is
   learned from the IVT reads over the window p−2…p+2 (signal) and p−1…p+1 (base
   calling); modified reads follow a shifted, wider `f1`. The native reads are
   fitted as `(1 − π)·f0 + π·f1` by EM, giving each read a posterior
   P(read modified | site modified) and the site its mixture proportion π.
3. **Site tests.** Four statistics compare native with IVT reads: the difference
   in mean posterior, a signal-level distance test, a DTW distance test and a
   base-calling error test. They are combined into one z-score.
4. **Calibration.** Most sites of a run are unmodified, so the null of the
   combined score is estimated from the run itself — on the sites with enough
   reads for the mixture fit; shallower sites are scored against it but do not
   shape it. The posterior difference is first corrected for read depth, so
   that an unmodified site scores alike with 10 or 300 reads. This gives
   `pvalue` / `padj` and, through the local false-discovery rate,
   P(site modified).
5. **Read calls.** P(read modified) = P(site modified) × P(read modified | site
   modified), written to the mod-BAM; the site table reports the same model
   (see [Outputs](outputs.md#site_results-integrated)).

The rest of this page describes the DTW/HMM model.

## DTW/HMM model

```mermaid
flowchart TD
    subgraph Input
        N[Native BAM / FASTQ / BLOW5]
        I[IVT BAM / FASTQ / BLOW5]
        R[Reference FASTA]
    end
    N --> X[Read-ID intersection<br/>BAM ∩ FASTQ ∩ BLOW5]
    I --> X
    X --> EA[f5c eventalign]
    R --> EA
    EA --> SG[Signal grouping by<br/>genomic position]
    SG --> DTW[Pairwise DTW distance<br/>matrices per position]
    DTW --> V1[V1 — Empirical-Bayes null<br/>+ hierarchical shrinkage]
    V1 --> V2[V2 — anchored two-component<br/>mixture EM + soft gating]
    V2 --> V3[V3 — gap-aware HMM<br/>forward–backward smoothing]
    V3 --> AGG[Beta-Binomial site aggregation<br/>+ Benjamini-Hochberg FDR]
    AGG --> TSV[site_results.tsv]
    AGG --> BAM[read_results.bam<br/>mod-BAM MM/ML tags]
```

## Stages

### 0. Read-ID intersection

Before any signal work, Baleen computes
`reads(BAM) ∩ reads(FASTQ) ∩ reads(BLOW5)` independently for each condition.
`f5c` silently drops BAM reads whose UUIDs are absent from the BLOW5 signal
file; without the intersection, depth statistics, subsampling, and the
`--min-depth` filter would all be computed against a read set larger than the
one that actually yields signals. Every downstream stage is gated on this
intersection. Disable with `--no-read-intersection`. See
[Inputs › Read-ID intersection](inputs.md#read-id-intersection).

### 1. Event alignment (`f5c eventalign`)

Each read's raw signal is aligned to its reference sequence, producing a table
that maps reference positions to segments of the current signal. Baleen invokes
the external `f5c` binary (RNA mode by default).

### 2. Signal grouping

Per-position signal segments are collected across reads and grouped by genomic
position. Only positions covered in **both** native and IVT are retained. The
`--padding` option concatenates flanking positions into each window to give DTW
more context.

### 3. Pairwise DTW

For every retained position, Baleen computes a **pairwise DTW distance matrix**
between native and IVT signal segments. DTW (Dynamic Time Warping) is robust to
the local time-warping inherent in nanopore translocation. The distances are
computed by krill, on the [GPU](performance.md#dtw-backend) when its CUDA wheel
and a device are available, otherwise on the CPU.

### 4. Three-stage hierarchical modification calling

The per-position distance structure is converted into per-read modification
probabilities through three nested models:

| Stage | Name | What it does |
|-------|------|--------------|
| **V1** | Empirical-Bayes null | Estimates the IVT-vs-IVT null distance distribution per position, with coverage-adaptive three-level shrinkage (position → local window → global) so low-coverage positions borrow strength from their neighbours. |
| **V2** | Anchored mixture EM | Fits a two-component (modified / unmodified) mixture to the native distances, anchored on the V1 null, using continuous **soft gating** rather than a hard binary threshold. |
| **V3** | Gap-aware HMM | A Hidden Markov Model runs forward–backward smoothing along each read's trajectory, sharing information between neighbouring positions and tolerating coverage gaps. Produces the final per-read `p_mod_hmm`. |

HMM parameters can be the built-in unsupervised defaults, or learned in
semi-supervised / supervised modes — see [HMM Training Modes](hmm-training.md).

### 5. Site aggregation

Per-read probabilities are aggregated to per-site calls:

- **mod_ratio** — MAP estimate of modification stoichiometry from a
  Beta-Binomial model, with a 95% credible interval (`ci_low`, `ci_high`).
- **p-value** — one-sided **Fisher's exact test** on the binary
  modified/unmodified calls (native vs IVT), thresholded at `--mod-threshold`.
- **padj** — Benjamini-Hochberg FDR correction across all tested sites.
- **effect_size**, **stoichiometry**, coverage counts.

See [Outputs](outputs.md) for the complete schema.

## Outputs

| File | Level | Description |
|------|-------|-------------|
| `site_results.tsv` | per-site | Modification calls with statistics. |
| `read_results.bam` | per-read | Standard mod-BAM with `MM`/`ML` tags. |

## Two ways to run

- **`baleen run`** — the full pipeline end to end.
- **`baleen aggregate`** — re-run HMM and/or site aggregation on previously
  saved results without recomputing DTW (the expensive step). Useful for
  sweeping `--mod-threshold` or applying trained HMM parameters.

Both are documented in the [CLI Reference](cli.md).
