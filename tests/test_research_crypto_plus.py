"""crypto_plus 测试：截断测试（无未来函数）+ 与 crypto_trend FINAL 完全一致 + 一致性指标手算。

只用 ≤ 2019-12-31 的数据（开发期），不触碰留出期。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.data import storage
from quant.research import crypto_plus as CP
from quant.research import crypto_trend as CT

END = "2019-12-31"
DATES = ["2017-06-15", "2018-01-20", "2019-06-30"]


def _have_data() -> bool:
    return all(storage.exists(n) for n in ["prices_crypto_trend", "prices_crypto_xs", "crypto_xs_rank",
                                           "signals_crypto_plus"])


pytestmark = pytest.mark.skipif(not _have_data(), reason="需要先构建 crypto_trend / crypto_xs / crypto_plus 数据")


@pytest.fixture(scope="module")
def inputs():
    from quant.research.crypto_plus_run import load_inputs
    return load_inputs(END)


def _cut(d: dict, t: str) -> dict:
    t = pd.Timestamp(t)
    return {**d, "close": d["close"].loc[:t], "xs": d["xs"].loc[:t], "rank": d["rank"].loc[:t],
            "ext": d["ext"].loc[:t], "rf_pct": d["rf_pct"].loc[:t]}


def _weights(d: dict, cfg: CP.Config) -> pd.DataFrame:
    close = d["xs"] if cfg.top_n else d["close"]
    return CP.simulate(close, cfg, 30.0, d["rf_pct"], ext=d["ext"], rank=d["rank"])["weights"]


@pytest.mark.parametrize("cfg", CP.grid() + [CP.FINAL], ids=lambda c: c.key)
def test_truncation(inputs, cfg):
    full = _weights(inputs, cfg)
    for t in DATES:
        part = _weights(_cut(inputs, t), cfg)
        a = full.loc[t]
        b = part.loc[t].reindex(a.index).fillna(0.0)
        assert np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-12), (cfg.key, t)
        # 目标权重（缓冲前）同样不受未来数据影响
        close = inputs["xs"] if cfg.top_n else inputs["close"]
        cut = _cut(inputs, t)
        close_c = cut["xs"] if cfg.top_n else cut["close"]
        ta = CP.raw_targets(close, cfg, inputs["ext"], inputs["rank"]).loc[t]
        tb = CP.raw_targets(close_c, cfg, cut["ext"], cut["rank"]).loc[t].reindex(ta.index).fillna(0.0)
        assert np.allclose(ta.to_numpy(), tb.to_numpy(), atol=1e-12), (cfg.key, t, "targets")


def test_final_identical_to_crypto_trend(inputs):
    ct = CT.simulate(inputs["close"], CT.Config(signal="tsmom", sizing="vt", coins=("BTC", "ETH")), 30.0,
                     inputs["rf_pct"])
    cp = CP.simulate(inputs["close"], CP.FINAL, 30.0, inputs["rf_pct"])
    assert np.allclose(ct["weights"].to_numpy(), cp["weights"].to_numpy(), atol=1e-14)
    assert np.allclose(ct["returns"].to_numpy(), cp["returns"].to_numpy(), atol=1e-14)


def test_long_only_no_leverage(inputs):
    for cfg in CP.grid():
        w = _weights(inputs, cfg)
        assert (w.to_numpy() >= -1e-12).all(), cfg.key
        assert (w.sum(axis=1) <= 1 + 1e-9).all(), cfg.key


def test_pooled_reallocates_idle_budget():
    idx = pd.date_range("2018-01-01", periods=120, freq="D")
    up = pd.Series(np.linspace(100, 200, 120), index=idx)
    down = pd.Series(np.linspace(200, 100, 120), index=idx)
    close = pd.DataFrame({"BTC": up, "ETH": down})
    eq = CP.raw_targets(close, CP.Config("x", sizing="full", alloc="equal"))
    pool = CP.raw_targets(close, CP.Config("x", sizing="full", alloc="pooled"))
    t = idx[-1]
    assert eq.loc[t, "BTC"] == pytest.approx(0.5) and eq.loc[t, "ETH"] == 0
    assert pool.loc[t, "BTC"] == pytest.approx(1.0) and pool.loc[t, "ETH"] == 0


def test_overlay_uses_lagged_external_data():
    idx = pd.date_range("2018-01-01", periods=30, freq="D")
    ext = pd.DataFrame({"bfx_fusd_close": 0.0001, "usdt_SplyCur": 1e9, "usdc_SplyCur": 0.0,
                        "btc_CapMVRVCur": 1.0}, index=idx)
    ext.loc[idx[20]:, "btc_CapMVRVCur"] = 4.0
    m = CP.overlay_mult(CP.Config("x", overlay="mvrv"), ext, idx)
    assert m.loc[idx[20]] == 1.0 and m.loc[idx[21]] == 0.5   # t 日只用 t−1 的值
    ext.loc[idx[10]:, "bfx_fusd_close"] = 0.002                 # 年化 73%
    f = CP.overlay_mult(CP.Config("x", overlay="funding"), ext, idx)
    assert f.loc[idx[10]] == 1.0 and f.loc[idx[29]] == 0.5


def test_rolling_windows_hand_calc():
    idx = pd.date_range("2015-01-01", "2017-03-31", freq="D")
    r = pd.Series(0.0, index=idx)
    r.loc["2015-06-15"] = 0.10
    r.loc["2016-06-15"] = -0.20
    r.loc["2017-02-10"] = 0.05
    w = CP.rolling_windows(r, 24)
    # 锚点 2014-12-31 → 2016-12-31：1.1 × 0.8 − 1 = −0.12
    assert w.loc["2016-12-31"] == pytest.approx(1.1 * 0.8 - 1)
    # 锚点 2015-02-28 → 2017-02-28：1.1 × 0.8 × 1.05 − 1
    assert w.loc["2017-02-28"] == pytest.approx(1.1 * 0.8 * 1.05 - 1)
    # 锚点 2015-06-30 → 2017-06-30 超出数据，不计
    assert w.index.max() == pd.Timestamp("2017-03-31")
    # 锚点 2015-03-31 → 2017-03-31：三笔都在窗口内
    assert w.loc["2017-03-31"] == pytest.approx(1.1 * 0.8 * 1.05 - 1)
    assert len(w) == 4   # 终点 2016-12、2017-01、2017-02、2017-03
