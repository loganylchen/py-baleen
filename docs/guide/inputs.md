# Inputs

Baleen compares two conditions — a **native** sample and an **IVT** (in vitro
transcribed, unmodified) control. For **each** condition you supply a BAM and a
BLOW5 file (and a FASTQ if you use the f5c backend), plus a single shared
reference FASTA.

## Required files per condition

| File | Flag (native / IVT) | Requirements |
|------|---------------------|--------------|
| BAM | `--native-bam` / `--ivt-bam` | Aligned to the reference, **coordinate-sorted and indexed** (`.bai`). |
| FASTQ | `--native-fastq` / `--ivt-fastq` | Only with `--signal-backend f5c`: basecalled reads, bgzip-compressed (`.fq.gz`). The default krill backend takes the sequences from the BAM, which must therefore contain them (no hard clipping). |
| BLOW5 | `--native-blow5` / `--ivt-blow5` | Raw signal in BLOW5/SLOW5 format, indexed (`.blow5.idx`). |

## Shared reference

| File | Flag | Requirements |
|------|------|--------------|
| Reference FASTA | `--ref` | The transcriptome the BAM was aligned to, indexed with `samtools faidx` (`.fai`). |

## Indexing commands

```bash
# BAM: sort then index
samtools sort -o native.bam native.unsorted.bam
samtools index native.bam

# Reference FASTA
samtools faidx ref.fa

# BLOW5 signal index (slow5tools)
slow5tools index native.blow5

# Only for --signal-backend f5c: FASTQ read index (produces .fq.gz.index, .index.fai, .index.gzi, .index.readdb)
f5c index --slow5 native.blow5 native.fq.gz
```

!!! note "f5c read database"
    `f5c index` writes a `.readdb` alongside the FASTQ. Baleen's read-ID
    intersection **ignores** it and always parses read IDs from the FASTQ
    headers: f5c's single-BLOW5 readdb form is `*<TAB>blow5_path`, whose first
    column is a wildcard rather than a read id (trusting it silently emptied the
    intersection prior to v1.0.1 — see the changelog).

## Read-ID intersection

`f5c eventalign` **silently drops** any BAM read whose UUID is absent from the
BLOW5 signal file. If your BAM contains reads that have no corresponding raw
signal (a common result of separate basecalling/alignment and signal-export
steps), those reads survive BAM parsing but vanish during event alignment.

Without correction this biases everything computed before `f5c` runs:

- **depth statistics** count reads that will never produce signal,
- **`--min-depth` filtering** keeps or drops contigs against the wrong count,
- **subsampling** (`--subsample-n`) selects from a read set larger than the one
  that actually yields events.

To prevent this, Baleen computes, **independently for each condition**, the
intersection:

```
reads(BAM) ∩ reads(FASTQ) ∩ reads(BLOW5)
```

Every downstream stage — contig statistics, the `--min-depth` filter,
subsampling, and the per-contig BAM split — is gated on this intersection, so
the read set Baleen reasons about is exactly the one `f5c` will align.

### How read IDs are enumerated

| Source | Method |
|--------|--------|
| BAM | Iterate alignments, collect `query_name`. |
| FASTQ | Parse FASTQ headers (first token of each `@` line). Any adjacent f5c `.index.readdb` is deliberately ignored — see the v1.0.1 changelog. |
| BLOW5 | `pyslow5.Open(path).get_read_ids()`. |

The intersection runs by default. Disable it with `--no-read-intersection` if
you have already guaranteed that all three files share an identical read set
(for example, on simulated data).

!!! warning "Empty intersection"
    If the three-way intersection for a condition is empty, Baleen emits a
    warning — this almost always means a mismatched file set (wrong BLOW5, or a
    BAM aligned from a different basecall) rather than a real absence of shared
    reads.

## Next steps

Run the pipeline with these inputs — see the [Quick Start](../quickstart.md) and
the [CLI Reference](cli.md). For what comes out the other end, see
[Outputs](outputs.md).
