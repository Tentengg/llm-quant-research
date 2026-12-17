"""Tests that read the local market-data cache are skipped when it is not present.

The data cache (prices, news, macro series) is not distributed with this repository;
rebuild it with `python -m quant.data.pipeline` and your own API keys.
"""
import pytest

from quant.data import storage

_original_load = storage.load


def _load_or_skip(*args, **kwargs):
    try:
        return _original_load(*args, **kwargs)
    except FileNotFoundError as exc:
        pytest.skip(f"requires local data cache: {exc}")


storage.load = _load_or_skip
