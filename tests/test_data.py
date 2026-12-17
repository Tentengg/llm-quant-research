import numpy as np
import pandas as pd

from quant.data import macro, prices, quality, universe


def test_snapshots_to_intervals_tracks_adds_and_removals():
    snaps = pd.DataFrame({
        "date": pd.to_datetime(["2010-01-04", "2012-06-01", "2015-03-02"]),
        "tickers": [["AAA", "BBB"], ["AAA", "CCC"], ["BBB", "CCC"]],
    })
    iv = universe.snapshots_to_intervals(snaps)
    assert universe.members_on(iv, "2011-01-03") == ["AAA", "BBB"]
    assert universe.members_on(iv, "2012-06-01") == ["AAA", "CCC"]   # 变动当天生效
    assert universe.members_on(iv, "2016-01-04") == ["BBB", "CCC"]   # BBB 重新加入
    assert universe.members_on(iv, "2009-01-02") == []
    assert len(iv[iv.ticker == "BBB"]) == 2                            # 两段成员期


def test_membership_mask_matches_members_on():
    snaps = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-06"]),
                          "tickers": [["A", "B"], ["B"]]})
    iv = universe.snapshots_to_intervals(snaps)
    dates = pd.bdate_range("2020-01-02", "2020-01-08")
    m = universe.membership_mask(iv, dates)
    for d in dates:
        assert sorted(m.columns[m.loc[d]]) == universe.members_on(iv, d)


def test_yf_symbol():
    assert universe.yf_symbol("BF.B") == "BF-B"
    assert universe.yf_symbol(" BRK.B ") == "BRK-B"


def test_point_in_time_respects_release_lag():
    s = pd.Series([3.5, 3.7], index=pd.to_datetime(["2024-01-01", "2024-02-01"]), name="UNRATE")
    cal = pd.bdate_range("2024-01-01", "2024-03-15")
    pit = macro.point_in_time({"UNRATE": s}, {"UNRATE": 35}, cal)
    # 1 月数据 35 天后（2/5）才可用；之前必须是 NaN
    assert pit.loc[:"2024-02-02", "UNRATE"].isna().all()
    assert pit.loc["2024-02-05", "UNRATE"] == 3.5
    assert pit.loc["2024-03-07", "UNRATE"] == 3.7


def _yahoo_frame(close, adj, splits, volume):
    idx = pd.bdate_range("2024-01-01", periods=len(close))
    d = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Adj Close": adj,
                      "Volume": volume, "Dividends": 0.0, "Stock Splits": splits}, index=idx)
    return pd.concat({"XYZ": d}, axis=1)


def test_raw_price_undoes_later_splits():
    # Yahoo 的 Close 已按拆股调整：真实价格 200→(1拆2)→100，Yahoo 显示 100,100,100
    raw = _yahoo_frame(close=[100.0, 100.0, 100.0], adj=[100.0, 100.0, 100.0],
                       splits=[0.0, 2.0, 0.0], volume=[10, 20, 20])
    out = prices._one(raw, "XYZ")
    assert np.allclose(out["close_raw"], [200.0, 100.0, 100.0])
    assert np.allclose(out["dollar_volume"], [1000.0, 2000.0, 2000.0])


def test_quality_flags_bad_rows():
    cal = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame({"date": cal, "ticker": "X", "open": [1, 1, 1, 1, 1.0], "high": [1, 1, 1, 1, 1.0],
                       "low": [1, 1, 1, 1, 1.0], "close": [1, 1, 3, 3, 3.0]})
    df = df.drop(index=1)  # 缺一天
    r = quality.check_prices(df, cal)
    assert r["extreme_moves"] == 1
    assert r["worst_gaps"][0]["missing_days"] == 1


# ---------------------------------------------------------------- 旧代码映射 / 代码复用规则
from quant.data import repair, sectors  # noqa: E402


def test_symbol_map_renames_and_chains():
    assert universe.map_symbol("BK") == "BNY"
    assert universe.map_symbol("SYMC") == "GEN" and universe.map_symbol("NLOK") == "GEN"
    assert universe.map_symbol("AAPL") == "AAPL"
    # 映射目标不能再是映射源（否则存储代码不唯一），也不能映射到自己
    for old, new in universe.SYMBOL_MAP.items():
        assert new not in universe.SYMBOL_MAP and old != new


def test_dated_symbol_map_splits_reused_ticker():
    # 2020-03-03 前的 IR 是 Ingersoll-Rand plc（现 TT）；同期的 TT 是 Trane Inc.（ASD）
    assert universe.map_symbol("IR", "2015-01-02") == "TT"
    assert universe.map_symbol("IR", "2020-03-03") == "IR"
    assert universe.map_symbol("TT", "2008-01-02") == "ASD"
    assert universe.map_symbol("TT", "2021-01-04") == "TT"   # 不会被 IR->TT 之后再串联改写


def test_apply_symbol_map_merges_split_membership():
    snaps = pd.DataFrame({
        "date": pd.to_datetime(["2010-01-04", "2024-01-02", "2025-01-02"]),
        "tickers": [["BK", "AAA"], ["BK", "AAA"], ["BNY", "AAA"]],
    })
    iv = universe.snapshots_to_intervals(universe.apply_symbol_map(snaps))
    bny = iv[iv.ticker == "BNY"]
    assert len(bny) == 1 and bny["start"].iloc[0] == pd.Timestamp("2010-01-04") and pd.isna(bny["end"].iloc[0])
    assert "BK" not in set(iv.ticker)


CAL = pd.bdate_range("2004-01-01", "2026-11-20")


def _iv(*spans):
    return pd.DataFrame([(pd.Timestamp(s), pd.Timestamp(e) if e else pd.NaT) for s, e in spans],
                        columns=["start", "end"])


def _dates(a, b):
    return pd.Series(CAL[(CAL >= a) & (CAL <= b)])


def test_reuse_rule_drops_new_company_on_old_ticker():
    # SPLS：Staples 2017 年退出，Yahoo 现在的 SPLS 是 2026 年才上市的别家公司
    keep, st = repair.reuse_mask(_dates("2026-01-16", "2026-11-20"), _iv(("1998-10-07", "2017-09-13")), CAL, "2008-01-01")
    assert st == "other_listing" and not keep.any()


def test_reuse_rule_drops_listing_that_only_overlaps_tail_of_membership():
    # SUN：Sunoco 2012-10 退出；Yahoo 的 SUN（Sunoco LP）2012-09-20 才上市，只重叠最后几天
    keep, st = repair.reuse_mask(_dates("2012-09-20", "2026-11-20"), _iv(("1996-01-02", "2012-10-05")), CAL, "2008-01-01")
    assert st == "other_listing" and not keep.any()


def test_reuse_rule_keeps_current_ceg():
    # CEG：1996-2012 是 Constellation Energy Group（Yahoo 已无数据），2022 年起是新的 CEG（2022-01-19 起有数据）
    iv = _iv(("1996-01-02", "2012-03-13"), ("2022-02-02", None))
    dates = _dates("2022-01-19", "2026-11-20")
    keep, st = repair.reuse_mask(dates, iv, CAL, "2008-01-01")
    assert st == "trimmed"          # 旧成员期是孤儿
    assert keep.all()               # 新 CEG 的数据全部保留


def test_reuse_rule_trims_rows_near_orphaned_membership():
    # 旧成员 2005-2011（Yahoo 无数据）；新公司 2011-05 上市，2025 年入指数
    iv = _iv(("2005-01-03", "2011-04-01"), ("2025-11-03", None))
    dates = _dates("2011-05-02", "2026-11-20")
    keep, st = repair.reuse_mask(dates, iv, CAL, "2008-01-01")
    assert st == "trimmed"
    kept = dates[keep.values]
    assert kept.min() >= pd.Timestamp("2024-01-01")    # 入指数前约 400 个交易日起才保留
    assert kept.max() == pd.Timestamp("2026-11-20")


def test_reuse_rule_keeps_company_still_trading_after_removal():
    # 正常情况：2010-2015 是成分，之后被剔除但继续交易 —— 同一家公司，全部保留
    keep, st = repair.reuse_mask(_dates("2008-01-02", "2026-11-20"), _iv(("2010-01-04", "2015-06-01")), CAL, "2008-01-01")
    assert st == "ok" and keep.all()


def test_reuse_rule_keeps_current_member_with_late_history():
    # FOXA 式：区间从 2004 起连续到现在，但 Yahoo 只有 2019 年的新 Fox —— 当前成员一律保留
    keep, st = repair.reuse_mask(_dates("2019-03-12", "2026-11-20"), _iv(("2004-12-20", None)), CAL, "2008-01-01")
    assert st == "ok" and keep.all()


def _px(ticker, dates):
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "ticker": ticker, "close": 1.0})


def test_clean_drops_stubs_and_short_detection():
    iv = pd.DataFrame({"ticker": ["EA", "OK1"], "start": pd.to_datetime(["2002-07-22", "2010-01-04"]),
                       "end": pd.to_datetime(["2026-08-05", None])})
    px = pd.concat([_px("EA", ["2026-08-04"]), _px("OK1", _dates("2008-01-02", "2026-11-20"))])
    assert repair.find_short(px, iv, ["EA", "OK1"], CAL, "2008-01-01") == ["EA"]
    out, st = repair.clean(px, iv, CAL, "2008-01-01")
    assert st == {"EA": "stub", "OK1": "ok"}
    assert set(out.ticker) == {"OK1"}


def test_yahoo_sector_names_map_to_gics():
    assert set(sectors.YAHOO_TO_GICS.values()) == set(sectors.GICS_SECTORS)
    assert set(sectors.SECTOR_ETFS.values()) == set(sectors.GICS_SECTORS)


def test_reuse_override_forces_orphan_for_backfilled_history():
    # GENZ 式：Yahoo 序列从 2008 年就有，但其实是另一家公司的回填历史
    iv = _iv(("2001-12-14", "2011-04-04"))
    dates = _dates("2008-01-24", "2026-11-20")
    assert repair.reuse_mask(dates, iv, CAL, "2008-01-01")[1] == "ok"
    keep, st = repair.reuse_mask(dates, iv, CAL, "2008-01-01", override="2011-04-04")
    assert st == "other_listing" and not keep.any()


def test_build_etfs_keeps_old_data_for_failed_downloads(monkeypatch):
    saved = {}
    old = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"] * 2), "ticker": ["SPY", "GLD"], "close": [1.0, 2.0]})
    new = pd.DataFrame({"date": pd.to_datetime(["2024-01-03"]), "ticker": ["SPY"], "close": [1.1]})
    monkeypatch.setattr(prices, "download", lambda t, s: (new, ["GLD"]))
    monkeypatch.setattr(prices.storage, "exists", lambda n: True)
    monkeypatch.setattr(prices.storage, "load", lambda n: old)
    monkeypatch.setattr(prices.storage, "save", lambda df, n: saved.setdefault(n, df))
    out = prices.build_etfs(["SPY", "GLD"], "2024-01-01")
    assert set(out["ticker"]) == {"SPY", "GLD"}           # GLD 下载失败 → 保留旧数据
    assert out[out.ticker == "SPY"]["close"].tolist() == [1.1]
