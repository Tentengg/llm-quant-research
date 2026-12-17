"""日历 / 预定事件效应（方向名 calendar）：信号构建。

所有信号只依赖"事先公开的日历"：
- NYSE 交易日历：按规则生成（固定节假日 + 观察日规则 + 耶稣受难日），不使用实际行情的日期索引，
  所以不知道临时休市（2007 福特葬礼、2012 飓风桑迪、2018 老布什葬礼等）——这正是事前能知道的信息。
- FOMC 预定议息会议的声明日：每年提前公布。只收录预定会议，不含临时会议/电话会议
  （如 2008-01-22、2008-10-08、2020-03-03、2020-03-15）；2020-03-18 的预定会议在 03-15 被取消，
  取消消息早于所有相关信号日，故剔除。已对照美联储官网 fomchistorical 页面抽查 2005/2008/2010/2012/2016/2018/2020 全年。

执行约定（execution="close"）：权重行 s = 第 s 天收盘建立、持有到第 s+1 天收盘的仓位。
日历信号事先已知，可用收盘竞价单（MOC）成交，不存在"用收盘价算信号再按收盘价成交"的乐观问题；
唯一依赖行情的部分（可选压力过滤）使用前一日（s-1）的压力分。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay, USThanksgivingDay,
                                    nearest_workday, sunday_to_monday)

# ---------------------------------------------------------------- FOMC 预定会议声明日（会议最后一天）
FOMC_SCHEDULED = pd.DatetimeIndex(pd.to_datetime([
    # 2005
    "2005-02-02", "2005-03-22", "2005-05-03", "2005-06-30", "2005-08-09", "2005-09-20", "2005-11-01", "2005-12-13",
    # 2006
    "2006-01-31", "2006-03-28", "2006-05-10", "2006-06-29", "2006-08-08", "2006-09-20", "2006-10-25", "2006-12-12",
    # 2007
    "2007-01-31", "2007-03-21", "2007-05-09", "2007-06-28", "2007-08-07", "2007-09-18", "2007-10-31", "2007-12-11",
    # 2008（不含 01-22、10-08 临时降息）
    "2008-01-30", "2008-03-18", "2008-04-30", "2008-06-25", "2008-08-05", "2008-09-16", "2008-10-29", "2008-12-16",
    # 2009
    "2009-01-28", "2009-03-18", "2009-04-29", "2009-06-24", "2009-08-12", "2009-09-23", "2009-11-04", "2009-12-16",
    # 2010
    "2010-01-27", "2010-03-16", "2010-04-28", "2010-06-23", "2010-08-10", "2010-09-21", "2010-11-03", "2010-12-14",
    # 2011
    "2011-01-26", "2011-03-15", "2011-04-27", "2011-06-22", "2011-08-09", "2011-09-21", "2011-11-02", "2011-12-13",
    # 2012
    "2012-01-25", "2012-03-13", "2012-04-25", "2012-06-20", "2012-08-01", "2012-09-13", "2012-10-24", "2012-12-12",
    # 2013
    "2013-01-30", "2013-03-20", "2013-05-01", "2013-06-19", "2013-07-31", "2013-09-18", "2013-10-30", "2013-12-18",
    # 2014
    "2014-01-29", "2014-03-19", "2014-04-30", "2014-06-18", "2014-07-30", "2014-09-17", "2014-10-29", "2014-12-17",
    # 2015
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17", "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    # 2016
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    # 2017
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    # 2020（03-03、03-15 为临时会议；03-18 预定会议已取消）
    "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
]))


# ---------------------------------------------------------------- 规则化 NYSE 日历
class NYSERules(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYear", month=1, day=1, observance=sunday_to_monday),  # 周六元旦 NYSE 不在周五补休
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("July4", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def nyse_holidays(start, end) -> pd.DatetimeIndex:
    return NYSERules().holidays(pd.Timestamp(start), pd.Timestamp(end))


def trading_calendar(start, end) -> pd.DatetimeIndex:
    """事前可知的交易日历（工作日 − 规则节假日）。"""
    bd = pd.bdate_range(start, end)
    return bd[~bd.isin(nyse_holidays(start, end))]


# ---------------------------------------------------------------- 效应日
def effect_flags(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """在事前日历 cal 上标记各效应的"效应日"（= 要持有其收盘到收盘收益的那一天）。"""
    s = pd.Series(cal, index=cal)
    ym = cal.year * 12 + cal.month
    ym_s = pd.Series(ym, index=cal)
    # 当月第几个交易日（从 1 起）和倒数第几个（从 1 起）
    k_fwd = ym_s.groupby(ym).cumcount() + 1
    k_bwd = ym_s[::-1].groupby(ym[::-1]).cumcount()[::-1] + 1
    nxt = s.shift(-1)          # 日历本身事前已知，向前看日历不是未来函数
    prv = s.shift(1)
    # 下一交易日之间夹着非周末的休市日 → 节前交易日
    gap_bd = np.array([len(pd.bdate_range(a, b)) - 1 if pd.notna(b) else 1 for a, b in zip(cal, nxt)])
    gap_prev = np.array([len(pd.bdate_range(b, a)) - 1 if pd.notna(b) else 1 for a, b in zip(cal, prv)])
    fomc = cal.isin(FOMC_SCHEDULED)
    fomc_next = pd.Series(fomc, index=cal).shift(-1, fill_value=False).to_numpy()
    third_fri = {}
    for y, m in sorted(set(zip(cal.year, cal.month))):
        d = pd.Timestamp(y, m, 1)
        fr = d + pd.offsets.Week(weekday=4) if d.weekday() != 4 else d
        third_fri[(y, m)] = fr + pd.Timedelta(days=14)
    tf = pd.DatetimeIndex([third_fri[(d.year, d.month)] for d in cal])
    opex_week = np.asarray((tf - cal).days)
    out = pd.DataFrame({
        "fomc": fomc,                                    # 声明日当天（收盘到收盘）
        "fomc_pre": fomc_next,                           # 声明日前一交易日
        "tom": (k_bwd.to_numpy() == 1) | (k_fwd.to_numpy() <= 3),   # 月末最后一天 + 月初前 3 天
        "tom_ext": (k_bwd.to_numpy() <= 2) | (k_fwd.to_numpy() <= 3),
        "preholiday": gap_bd > 1,
        "postholiday": gap_prev > 1,
        "opex_week": (opex_week >= 0) & (opex_week <= 4),
        "nov_apr": np.isin(cal.month, [11, 12, 1, 2, 3, 4]),
    }, index=cal)
    return out


# ---------------------------------------------------------------- 仓位
@dataclass
class CalendarConfig:
    effects: tuple = ("fomc", "tom", "preholiday")
    weights: dict = field(default_factory=lambda: {"SPY": 1.0})   # 效应日的持仓（占净值比例）
    stress_max: float | None = None                                 # 前一日压力分 > 该值时空仓；None 不过滤


def target_weights(close: pd.DataFrame, cfg: CalendarConfig, stress: pd.Series | None = None) -> pd.DataFrame:
    """execution="close" 下的目标权重：第 s 行 = 第 s 天收盘持有、承担第 s+1 天收益的仓位。

    close 只用到其日期索引的终点（决定输出范围）；信号本身来自事前日历。
    stress（可选）为当天及以前数据算出的压力分，这里再滞后一天使用。
    """
    idx = close.index
    cal = trading_calendar(idx.min() - pd.Timedelta(days=10), idx.max() + pd.Timedelta(days=40))
    fl = effect_flags(cal)
    on = fl[list(cfg.effects)].any(axis=1)
    # 实际行情日 d 收盘建仓 → 承担"d 之后第一个事前交易日"的收益；该日是效应日则持仓
    nxt_cal = cal[cal.searchsorted(idx, side="right")]
    flag = on.reindex(nxt_cal).fillna(False).to_numpy()
    w = pd.DataFrame({k: np.where(flag, v, 0.0) for k, v in cfg.weights.items()}, index=idx)
    if cfg.stress_max is not None and stress is not None:
        st_prev = stress.reindex(idx).shift(1)
        block = (st_prev > cfg.stress_max).to_numpy()
        w.loc[block] = 0.0
    return w


def change_rows(w: pd.DataFrame) -> pd.DataFrame:
    """只保留目标变化的行（避免持有期内因价格漂移而产生的再平衡交易）。"""
    ch = w.diff().abs().sum(axis=1) > 0
    ch.iloc[0] = True
    return w[ch]


# ---------------------------------------------------------------- 统计
def welch(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    a, b = a.dropna(), b.dropna()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(a.mean()), float(b.mean()), float((a.mean() - b.mean()) / se) if se > 0 else np.nan


def effect_stats(ret: pd.Series, flags: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """每个效应：效应日 vs 其他日的平均收益（bp）、Welch t、样本数，分子区间。"""
    rows = []
    f = flags.reindex(ret.index).fillna(False).astype(bool)
    for eff in f.columns:
        for pname, (s, e) in periods.items():
            r = ret.loc[s:e]
            m = f.loc[s:e, eff]
            mu1, mu0, t = welch(r[m], r[~m])
            rows.append({"效应": eff, "区间": pname, "效应日bp": mu1 * 1e4, "其他日bp": mu0 * 1e4, "t": t,
                         "效应日数": int(m.sum()), "胜率": float((r[m] > 0).mean())})
    return pd.DataFrame(rows)
