# Contributing

Contributions are welcome. This page covers the development setup, tests, and
commit conventions.

## Development setup

```bash
git clone https://github.com/loganylchen/py-baleen.git
cd py-baleen

# Editable install with test deps, then krill from its own index (CPU wheel)
pip install -e ".[test]"
pip install krill --no-deps --index-url https://loganylchen.github.io/krill-dist/simple/
```

For docs work, add the docs extra:

```bash
pip install -e ".[docs]"
mkdocs serve   # live preview at http://127.0.0.1:8000
```

## Running tests

```bash
# Full suite
pytest

# A single file or test
pytest tests/test_dtw.py
pytest tests/test_dtw.py::test_dtw_distance_basic -v
```

CI runs the suite on Python 3.10, 3.11 and 3.12 with krill's CPU wheel; the GPU
tests are skipped there and run in `.docker/Dockerfile.gpu-dev` with `--gpus all`. Make sure `pytest` passes locally before opening a PR.

## Benchmarks

The benchmark harness requires `testdata/` with mixing stoichiometries:

```bash
python benchmarks/bench.py run --threads 2 --repeat 5
python benchmarks/bench.py compare   # tabulate recent runs
```

!!! note "Per-contig timers"
    `bench.py` per-contig timing breakdowns are only populated with
    `--threads 1`; with more workers the child-process logs are not forwarded to
    the parent. Use `--threads 1` when you need a per-stage breakdown.

## Commit style

Baleen uses [Conventional Commits](https://www.conventionalcommits.org/):

| Prefix | For |
|--------|-----|
| `feat:` | New features. |
| `fix:` | Bug fixes. |
| `perf:` | Performance improvements. |
| `build:` | Build system / packaging. |
| `bench:` | Benchmark changes. |
| `ci:` | CI configuration. |
| `refactor:` | Code restructuring without behaviour change. |
| `test:` | Test-only changes. |
| `docs:` | Documentation. |

A `!` after the type (e.g. `feat(filter)!:`) marks a breaking change.

## DTW

Baleen has no DTW code of its own: `baleen/_dtw.py` calls krill, on the GPU or
the CPU. Changes to the kernels belong in krill; `tests/test_dtw_accuracy.py`
checks every backend against an independent reference implementation.

## Project layout

```
baleen/
├── _dtw.py           # DTW distances (computed by krill)
├── _krill.py         # locating / checking krill
└── eventalign/       # pipeline, BAM/signal/f5c IO, hierarchical model, HMM training
tests/                # pytest suite
benchmarks/           # bench.py harness
docs/                 # this site (MkDocs Material)
```

See the [API Reference](api/index.md) for the public Python surface.
