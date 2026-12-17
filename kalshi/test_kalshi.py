"""最小自检：uv run python -m pytest kalshi/test_kalshi.py -q"""
import numpy as np
import pandas as pd

from kalshi.fees import order_fee, per_contract_fee
from kalshi.flb import cluster_mean, split_cutoff


def test_fee_formula():
    assert order_fee(0.5, 100) == 1.75          # 0.07*100*0.25 = 1.75
    assert order_fee(0.5, 1) == 0.02            # 0.0175 向上取整到 2 美分
    assert order_fee(0.10, 10) == 0.07          # 0.063 → 0.07
    assert order_fee(0.5, 10, multiplier=0.0) == 0.0
    assert np.isclose(per_contract_fee(0.5, 10), 0.018)


def test_cluster_mean_matches_iid_when_singletons():
    rng = np.random.default_rng(0)
    x = rng.normal(0.1, 1, 500)
    mu, t, n = cluster_mean(x, np.arange(500))
    t_iid = x.mean() / (x.std(ddof=0) / np.sqrt(500)) * np.sqrt(500 / 499) ** 0
    assert n == 500 and abs(mu - x.mean()) < 1e-12
    assert abs(t - t_iid) / abs(t_iid) < 0.01


def test_split_cutoff_is_quarter_start():
    m = pd.DataFrame({"close_dt": pd.date_range("2022-01-01", "2026-11-01", periods=1000, tz="UTC")})
    cut = split_cutoff(m)
    assert cut.day == 1 and cut.month in (1, 4, 7, 10)
