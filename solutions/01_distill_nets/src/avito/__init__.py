"""Avito ML Cup 2026 feed ranking."""

import os


def threads() -> int:
    """Worker threads for LightGBM & co: AVITO_THREADS, else all visible CPUs.
    Containers often see every host CPU but get a smaller quota, so set it there."""
    return int(os.environ.get("AVITO_THREADS", os.cpu_count() or 1))
