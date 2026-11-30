"""Direct-RNA chemistry detection.

RNA002 (R9.4.1, 5-mer pore model) is sampled at ~3 kHz and RNA004 (9-mer
pore model) at 4 kHz, so the sampling rate stored in the BLOW5 records
identifies the chemistry without relying on k-mer lengths (which, for the
krill backend, are themselves chosen from the chemistry).

Public API
----------
- ``KMER_LENGTH``: chemistry -> pore-model k-mer length
- ``chemistry_from_sampling_rate(rate)``
- ``detect_chemistry(blow5_paths)``
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Sequence, Union

PathLike = Union[str, Path]

CHEMISTRIES = ("rna002", "rna004")
KMER_LENGTH = {"rna002": 5, "rna004": 9}

# Sampling-rate bands (Hz).  RNA002 runs at 3012 Hz, RNA004 at 4000 Hz.
_RATE_BANDS = (("rna002", 2500.0, 3500.0), ("rna004", 3500.0, 5500.0))


def chemistry_from_sampling_rate(rate: float) -> str:
    """Map a sampling rate in Hz to ``"rna002"`` or ``"rna004"``.

    Raises
    ------
    ValueError
        If the rate is outside every known band.
    """
    for name, lo, hi in _RATE_BANDS:
        if lo <= rate < hi:
            return name
    raise ValueError(
        f"Cannot infer the direct-RNA chemistry from sampling rate {rate:g} Hz "
        "(expected ~3012 Hz for RNA002 or 4000 Hz for RNA004); pass --chemistry."
    )


def _first_sampling_rate(blow5: PathLike) -> float:
    pyslow5 = importlib.import_module("pyslow5")
    handle = pyslow5.Open(str(blow5), "r")
    try:
        for record in handle.seq_reads(pA=False):
            return float(record["sampling_rate"])
    finally:
        handle.close()
    raise ValueError(f"No reads in signal file: {blow5}")


def detect_chemistry(blow5_paths: Sequence[PathLike]) -> str:
    """Infer the chemistry from the first record of each BLOW5 file.

    Parameters
    ----------
    blow5_paths : sequence of path
        Signal files (typically the native and the control sample).

    Returns
    -------
    str
        ``"rna002"`` or ``"rna004"``.

    Raises
    ------
    ValueError
        If a file is empty, a rate is unrecognised, or the files disagree.
    """
    found = {str(p): chemistry_from_sampling_rate(_first_sampling_rate(p)) for p in blow5_paths}
    kinds = set(found.values())
    if len(kinds) != 1:
        detail = ", ".join(f"{p}: {c}" for p, c in found.items())
        raise ValueError(f"Signal files use different chemistries ({detail}).")
    return kinds.pop()
