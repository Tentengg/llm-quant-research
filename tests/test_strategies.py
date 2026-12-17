"""策略防未来函数测试：截断测试。

用截至第 t 天的数据算一遍、用全部数据算一遍，第 t 天的结果必须完全相同。
只要任何一步偷看了未来（比如用了全样本均值、居中滚动窗口、负向 shift），这里就会失败。
"""
import numpy as np
import pandas as pd
import pytest

from quant.strategies import regime, trend
from quant.strategies.common import daily_returns, ewma_vol

N = 900
DATES = pd.bdate_range("2010-01-01", periods=N)
FIT_END = DATES[500]
CHECK = [DATES[650], DATES[777], DATES[-1]]


def fake_close(cols, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.012, size=(N, len(cols)))
    r[:, 0] += np.sin(np.arange(N) / 60) * 0.002  # 给一点趋势，让信号非零
    px = 100 * np.exp(np.cumsum(r, axis=0))
    df = pd.DataFrame(px, index=DATES, columns=cols)
    df.iloc[:300, -1] = np.nan  # 最后一只晚上市
    return df


def test_trend_weights_have_no_lookahead():
    close = fake_close(["SPY", "TLT", "GLD", "XLK", "LQD", "UUP"])
    p = trend.TrendParams(fit_end=str(FIT_END.date()))
    full, _ = trend.target_weights(close, p)
    assert full.abs().sum().sum() > 0
    for t in CHECK:
        cut, _ = trend.target_weights(close.loc[:t], p)
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False, atol=1e-12)


def test_stress_and_breadth_have_no_lookahead():
    etf = fake_close(["SPY", "^VIX", "^VIX3M", "HYG", "IEF"], seed=1)
    stocks = fake_close([f"S{i}" for i in range(30)], seed=2)
    mask = pd.DataFrame(True, index=DATES, columns=stocks.columns)
    mask.iloc[400:, :5] = False  # 部分股票被移出指数
    br_full = regime.breadth_above_ma(stocks, mask)
    st_full = regime.stress_score(regime.stress_features(etf, br_full))
    assert st_full.notna().sum() > 300
    for t in CHECK:
        br_cut = regime.breadth_above_ma(stocks.loc[:t], mask.loc[:t])
        st_cut = regime.stress_score(regime.stress_features(etf.loc[:t], br_cut))
        assert br_cut.loc[t] == pytest.approx(br_full.loc[t])
        assert st_cut.loc[t] == pytest.approx(st_full.loc[t])


def test_vol_management_has_no_lookahead():
    close = fake_close(["SPY"], seed=3)
    full = ewma_vol(daily_returns(close))
    for t in CHECK:
        cut = ewma_vol(daily_returns(close.loc[:t]))
        assert cut.loc[t, "SPY"] == pytest.approx(full.loc[t, "SPY"])


def test_buffer_only_trades_outside_band():
    t = pd.DataFrame({"A": [1.0, 1.05, 1.3, 1.3, 0.0]}, index=DATES[:5])
    b = pd.DataFrame({"A": [0.1] * 5}, index=DATES[:5])
    out = trend.apply_buffer(t, b)["A"].tolist()
    # 从 0 起步只建到下沿 0.9；目标 1.05 时调到下沿 0.95；1.3 时调到下沿 1.2，之后不动；目标 0 直接平仓
    assert out == pytest.approx([0.9, 0.95, 1.2, 1.2, 0.0])


def test_trend_caps_hold_after_buffering():
    """高相关、强趋势、低波动的资产会让原始仓位远超上限；缓冲之后杠杆和预测波动仍须在上限内。"""
    rng = np.random.default_rng(7)
    common = rng.normal(0.0008, 0.002, N)  # 低波动 + 强趋势 + 高度相关
    cols = ["SPY", "QQQ", "IWM", "TLT", "IEF", "GLD"]
    r = common[:, None] + rng.normal(0, 0.0005, (N, len(cols)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=DATES, columns=cols)
    p = trend.TrendParams(fit_end=str(FIT_END.date()))
    w, _ = trend.target_weights(close, p)
    gross = w.abs().sum(axis=1)
    assert gross.max() <= p.max_gross + 1e-9
    vol = ewma_vol(daily_returns(close))
    corr = daily_returns(close).ewm(span=250, min_periods=60).corr()
    from quant.strategies.common import predicted_vol
    for d in w.index[200::50]:
        assert predicted_vol(w.loc[d], vol.loc[d], corr.loc[d]) <= p.vol_cap_mult * p.target_vol + 1e-9


# 说明：截断测试的检查日都在 FIT_END 之后。FIT_END 之前的日子会用到"整个训练期"估计的缩放系数，
# 这是已知的训练期内样本内效应（审查测得系数随截止年份变化 ≤10%），不影响验证期和测试期。
