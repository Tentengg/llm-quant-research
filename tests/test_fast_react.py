"""快速反应检验的计算逻辑测试（人造分钟线，答案可手算）。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import fast_react as F

NY = "America/New_York"
DAYS = pd.DatetimeIndex(pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]))


def minute_bars(day, sym, start="08:30", end="16:30", px=100.0, jump_at=None, jump_to=None, close_px=None):
    idx = pd.date_range(f"{day} {start}", f"{day} {end}", freq="1min", tz=NY, inclusive="left")
    close = pd.Series(px, index=idx)
    if jump_at:
        close[close.index >= pd.Timestamp(f"{day} {jump_at}", tz=NY)] = jump_to
    if close_px is not None:
        close[close.index >= pd.Timestamp(f"{day} 15:59", tz=NY)] = close_px
    return pd.DataFrame({"symbol": sym, "timestamp": idx.tz_convert("UTC"), "open": close.values,
                         "close": close.values, "volume": 100})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "bars_dir", lambda: tmp_path)
    monkeypatch.setattr(F, "trading_days", lambda: DAYS)
    return tmp_path


def ev(ticker, t, direction=1):
    t = pd.Timestamp(t, tz=NY).tz_convert("UTC")
    return pd.DataFrame({"id": [1], "ticker": [ticker], "t": [t],
                         "et_date": [pd.Timestamp(t.tz_convert(NY).date())], "direction": [direction],
                         "magnitude": [2], "surprise": [2], "event_type": ["earnings"]})


def test_intraday_long_enters_after_two_minutes_exits_at_close(env):
    # 11:00 新闻；11:02 那根分钟线收盘价 100；当天收盘 110；SPY 全天 100 不动
    day = "2026-06-01"
    b = pd.concat([minute_bars(day, "AAA", close_px=110.0), minute_bars(day, "SPY")])
    b.to_parquet(env / f"{day}.parquet", index=False)
    r = F.evaluate_events(ev("AAA", f"{day} 11:00"))
    assert len(r) == 1
    assert r.loc[0, "entry"] == pd.Timestamp(f"{day} 11:02", tz=NY)
    assert not r.loc[0, "ext_entry"]
    assert r.loc[0, "r_close"] == pytest.approx(0.10 - F.COST_RTH - F.COST_HEDGE)


def test_price_jump_before_entry_is_not_captured(env):
    # 新闻 11:00，价格在 11:01 就跳到 120（我们来不及）；收盘 120 → 收益只有成本的负值
    day = "2026-06-01"
    b = pd.concat([minute_bars(day, "AAA", jump_at="11:01", jump_to=120.0), minute_bars(day, "SPY")])
    b.to_parquet(env / f"{day}.parquet", index=False)
    r = F.evaluate_events(ev("AAA", f"{day} 11:00"))
    assert r.loc[0, "r_close"] == pytest.approx(-F.COST_RTH - F.COST_HEDGE)


def test_short_is_hedged_against_spy(env):
    # 做空：个股 100→90（-10%），SPY 100→95（-5%）；对冲后收益 = -1 × (-10% - (-5%)) = +5%
    day = "2026-06-01"
    b = pd.concat([minute_bars(day, "AAA", close_px=90.0), minute_bars(day, "SPY", close_px=95.0)])
    b.to_parquet(env / f"{day}.parquet", index=False)
    r = F.evaluate_events(ev("AAA", f"{day} 10:00", direction=-1))
    assert r.loc[0, "r_close"] == pytest.approx(0.05 - F.COST_RTH - F.COST_HEDGE)


def test_after_close_news_enters_next_morning_and_exits_next_close(env):
    # 6/1 18:00 发布（盘后没有 IEX 数据）→ 6/2 8:30 盘前第一根入场（盘前成本），6/2 收盘出场
    b = pd.concat([minute_bars("2026-06-01", "AAA", end="16:30"), minute_bars("2026-06-01", "SPY", end="16:30"),
                   minute_bars("2026-06-02", "AAA", close_px=105.0), minute_bars("2026-06-02", "SPY")])
    b.to_parquet(env / "2026-06-01.parquet", index=False)
    r = F.evaluate_events(ev("AAA", "2026-06-01 18:00"))
    assert r.loc[0, "entry"] == pd.Timestamp("2026-06-02 08:30", tz=NY)
    assert r.loc[0, "ext_entry"]
    assert r.loc[0, "r_close"] == pytest.approx(0.05 - F.COST_EXT - F.COST_HEDGE)


def test_entry_too_late_is_skipped(env):
    # 6/1 18:00 发布，但次日数据 10:30 才有 → 超过 10:00 截止 → 跳过
    b = pd.concat([minute_bars("2026-06-02", "AAA", start="10:31"), minute_bars("2026-06-02", "SPY")])
    b.to_parquet(env / "2026-06-01.parquet", index=False)
    r = F.evaluate_events(ev("AAA", "2026-06-01 18:00"))
    assert r.empty
