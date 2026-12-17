"""绩效指标。所有函数输入日收益序列（简单收益）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# 压力测试窗口：PLAN.md 第 0 节要求每个窗口都为正
CRISIS_WINDOWS = {
    "2008 金融危机": ("2008-09-01", "2009-03-09"),
    "2011 美债降级": ("2011-07-22", "2011-10-03"),
    "2015-16 人民币/油价": ("2015-08-10", "2016-02-11"),
    "2018 Q4 加息恐慌": ("2018-10-01", "2018-12-24"),
    "2020 新冠闪崩": ("2020-02-19", "2020-03-23"),
    "2022 熊市": ("2022-01-03", "2022-10-12"),
    "2025 关税暴跌": ("2025-02-19", "2025-04-08"),
}


def cagr(r: pd.Series) -> float:
    r = r.dropna()
    if r.empty:
        return np.nan
    years = len(r) / TRADING_DAYS
    return float((1 + r).prod() ** (1 / years) - 1)


def ann_vol(r: pd.Series) -> float:
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(r: pd.Series, rf_daily: pd.Series | None = None) -> float:
    ex = r - (rf_daily.reindex(r.index).fillna(0) if rf_daily is not None else 0)
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def sortino(r: pd.Series, rf_daily: pd.Series | None = None) -> float:
    ex = r - (rf_daily.reindex(r.index).fillna(0) if rf_daily is not None else 0)
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return float(ex.mean() / dd * np.sqrt(TRADING_DAYS)) if dd > 0 else np.nan


def drawdown(r: pd.Series) -> pd.Series:
    eq = (1 + r.fillna(0)).cumprod()
    return eq / eq.cummax().clip(lower=1.0) - 1  # 起点净值 1 也算峰值，首日亏损要计入回撤


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def max_dd_duration(r: pd.Series) -> int:
    """最长水下天数（交易日）。"""
    under = drawdown(r) < 0
    best = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return best


def calmar(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    return float(cagr(r) / -mdd) if mdd < 0 else np.nan


def beta_corr(r: pd.Series, bench: pd.Series) -> tuple[float, float]:
    df = pd.concat([r, bench], axis=1, join="inner").dropna()
    if len(df) < 20:
        return np.nan, np.nan
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1]), float(df.corr().iloc[0, 1])


def downside_beta(r: pd.Series, bench: pd.Series) -> float:
    """只看大盘下跌日的 Beta：衡量"大盘跌的时候我们跟不跟着跌"。"""
    df = pd.concat([r, bench], axis=1, join="inner").dropna()
    df = df[df.iloc[:, 1] < 0]
    if len(df) < 20:
        return np.nan
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1])


def period_return(r: pd.Series, start, end) -> float:
    s = r.loc[pd.Timestamp(start):pd.Timestamp(end)]
    return float((1 + s).prod() - 1) if len(s) else np.nan


def yearly(r: pd.Series) -> pd.Series:
    return r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)


def monthly(r: pd.Series) -> pd.Series:
    return r.groupby([r.index.year, r.index.month]).apply(lambda x: (1 + x).prod() - 1)


def crisis_table(r: pd.Series, bench: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    for name, (s, e) in CRISIS_WINDOWS.items():
        if r.index.min() > pd.Timestamp(s) or r.index.max() < pd.Timestamp(e):
            continue
        row = {"窗口": name, "起": s, "止": e, "策略": period_return(r, s, e)}
        if bench is not None:
            row["基准"] = period_return(bench, s, e)
        rows.append(row)
    return pd.DataFrame(rows)


def summary(r: pd.Series, bench: pd.Series | None = None, rf_daily: pd.Series | None = None,
            turnover: pd.Series | None = None, gross_r: pd.Series | None = None) -> dict:
    r = r.dropna()
    m = monthly(r)
    out = {
        "起始": r.index.min().date(), "结束": r.index.max().date(),
        "年化收益": cagr(r), "年化波动": ann_vol(r),
        "夏普": sharpe(r, rf_daily), "索提诺": sortino(r, rf_daily),
        "最大回撤": max_drawdown(r), "最长水下天数": max_dd_duration(r), "卡玛": calmar(r),
        "月度胜率": float((m > 0).mean()), "最差月份": float(m.min()), "最好月份": float(m.max()),
    }
    if bench is not None:
        b, c = beta_corr(r, bench)
        out.update({"Beta": b, "相关系数": c, "下跌Beta": downside_beta(r, bench)})
        cr = crisis_table(r, bench)
        out["危机窗口全部为正"] = bool((cr["策略"] > 0).all()) if len(cr) else None
    if turnover is not None:
        out["年化换手(单边)"] = float(turnover.reindex(r.index).fillna(0).mean() * TRADING_DAYS)
    if gross_r is not None:
        out["成本拖累(年化)"] = cagr(gross_r.reindex(r.index)) - out["年化收益"]
    return out
