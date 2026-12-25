"""Pytest configuration ensuring bounded OpenMP/MKL commit arenas and post-test GC."""

import gc
import os

_DEFAULT_THREADS = "2" if os.name == "nt" else "4"
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("MKL_NUM_THREADS", _DEFAULT_THREADS)

import pytest


@pytest.fixture(autouse=True)
def _collect_garbage_after_test():
    yield
    gc.collect()
