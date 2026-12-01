"""Locating and checking the krill engine.

krill (https://github.com/loganylchen/krill-dist) does two things for
Baleen: the default in-memory signal alignment
(:mod:`baleen.eventalign._krill_backend`) and every DTW distance
(:mod:`baleen._dtw`).  It is not on PyPI under that name (the PyPI ``krill``
is an unrelated package) and therefore cannot be a declared dependency; it
is installed from its own index, see :data:`KRILL_INSTALL_HINT`.

Public API
----------
- ``KRILL_MIN_VERSION``, ``KRILL_MAX_VERSION``, ``KRILL_INSTALL_HINT``
- ``check_krill()``
"""

from __future__ import annotations

import importlib

# 0.1.9 fixed the DTW padding (earlier versions return wrong distances);
# 0.1.10 reports a failed GPU DTW call instead of leaving it undefined.
KRILL_MIN_VERSION = (0, 1, 10)
KRILL_MAX_VERSION = (0, 2)  # exclusive
KRILL_INSTALL_HINT = (
    "Install krill from its own package index (not PyPI, whose 'krill' is an "
    "unrelated project), after Baleen's other dependencies:\n"
    "  CPU:  pip install krill --no-deps --index-url https://loganylchen.github.io/krill-dist/simple/\n"
    "  GPU:  pip install 'krill==0.1.10+cu122' --no-deps "
    "--index-url https://loganylchen.github.io/krill-dist/cu122/simple/\n"
    "krill provides wheels for Python 3.10-3.12 on Linux x86_64; the GPU wheel "
    "needs CUDA 12 (libcudart.so.12) and an NVIDIA driver >= 535."
)


def _parse_version(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("+")[0].split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_krill() -> str:
    """Verify that a compatible krill is importable; return its version.

    Raises
    ------
    RuntimeError
        If krill is missing, is the unrelated PyPI package, or has an
        unsupported version.
    """
    from importlib import metadata

    try:
        version = metadata.version("krill")
        krill = importlib.import_module("krill")
    except (metadata.PackageNotFoundError, ImportError) as exc:
        raise RuntimeError(f"krill is not installed or cannot be imported ({exc}).\n{KRILL_INSTALL_HINT}") from exc
    if not hasattr(krill, "Aligner"):
        raise RuntimeError(
            f"The installed 'krill' ({version}) is not the nanopore aligner "
            f"(no krill.Aligner).\n{KRILL_INSTALL_HINT}"
        )
    parsed = _parse_version(version)
    if not (KRILL_MIN_VERSION <= parsed < KRILL_MAX_VERSION):
        raise RuntimeError(
            f"krill {version} is not supported; need >= "
            f"{'.'.join(map(str, KRILL_MIN_VERSION))} and < "
            f"{'.'.join(map(str, KRILL_MAX_VERSION))}.\n{KRILL_INSTALL_HINT}"
        )
    return version
