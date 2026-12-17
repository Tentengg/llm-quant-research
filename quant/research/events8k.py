"""SEC 8-K 公司事件信号（方向名 events8k）：时点对齐、事件分类、事件研究、事件组合仓位。

数据：data/sec_filings.parquet（quant/research/events8k_data.py 生成，只含 filing_date ≤ 2022-12-31）。

时点规则（防未来函数）：
- 申报在美东时间 T 被 EDGAR 接收。第一个"收盘时刻晚于 T"的交易日就是信号日 t：
  交易日 16:00 之前接收 → 当天；16:00 及以后、周末、假日 → 下一个交易日。
  半天交易日（感恩节次日、7/3、12/24）按 13:00 收盘处理；规则化的半天日期可能多算几天，只会让信号更晚（保守）。
- 缺少接收时刻的申报按"申报日收盘之后"处理（信号日 = 申报日之后的第一个交易日）。
- 信号日 t 的目标仓位由引擎在 t+1 开盘成交；持有 H 天 = 目标行 t..t+H-1，t+H+1 开盘平仓，
  与 y_sec_H（t+1 开盘 → t+1+H 开盘，行业中性）完全对应。
- "异常"类标记（申报密集、提前发布业绩等）只用同一公司在 T 之前的申报计算。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ITEMS = ["1.01", "1.02", "1.03", "2.01", "2.02", "2.03", "2.04", "2.05", "2.06", "3.01", "3.02", "3.03",
         "4.01", "4.02", "5.01", "5.02", "5.03", "5.05", "5.07", "5.08", "7.01", "8.01"]
CLOSE = pd.Timedelta(hours=16)
EARLY_CLOSE = pd.Timedelta(hours=13)


# ------------------------------------------------------------------ 时点
def early_close_days(cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """规则化的半天交易日：感恩节次日、7 月 3 日、12 月 24 日（若为交易日）。宁多勿少（保守）。"""
    d = pd.DatetimeIndex(cal)
    thanks_fri = (d.month == 11) & (d.day_of_week == 4) & (d.day >= 23) & (d.day <= 29)
    jul3 = (d.month == 7) & (d.day == 3)
    dec24 = (d.month == 12) & (d.day == 24)
    return d[thanks_fri | jul3 | dec24]


def signal_dates(acceptance_ts: pd.Series, filing_date: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """每条申报的信号日（交易日历 cal 上第一个收盘晚于接收时刻的交易日）；超出日历末尾为 NaT。"""
    cal = pd.DatetimeIndex(cal).sort_values()
    close_ts = cal + CLOSE
    ec = early_close_days(cal)
    close_ts = pd.DatetimeIndex(np.where(cal.isin(ec), cal + EARLY_CLOSE, close_ts))
    ts = pd.to_datetime(acceptance_ts)
    # 没有接收时刻：当作申报日 23:59 接收
    fallback = pd.to_datetime(filing_date) + pd.Timedelta(hours=23, minutes=59)
    ts = ts.where(ts.notna(), fallback)
    pos = close_ts.searchsorted(ts.to_numpy(), side="right")   # 收盘时刻严格晚于 T（T 恰好 16:00 → 下一天）
    out = pd.Series(pd.NaT, index=acceptance_ts.index, dtype="datetime64[ns]")
    ok = pos < len(cal)
    out[ok] = cal[pos[ok]]
    return out


# ------------------------------------------------------------------ 事件分类
def _split_items(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def in_earnings_season(d: pd.Series) -> pd.Series:
    """事先固定的财报季窗口：每季度第 1 个月 10 日 – 第 2 个月 20 日（1/10–2/20、4/10–5/20 …）。"""
    d = pd.to_datetime(d)
    m = (d.dt.month - 1) % 3          # 0 = 季度第 1 个月
    day = d.dt.day
    return ((m == 0) & (day >= 10)) | ((m == 1) & (day <= 20))


def build_events(filings: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """申报 → 事件长表：每行一个 (申报, 类别)。列：ticker, accession, signal_date, acceptance_ts, category。"""
    f = filings.copy()
    f["signal_date"] = signal_dates(f["acceptance_ts"], f["filing_date"], cal)
    f = f[f["signal_date"].notna()].sort_values(["ticker", "acceptance_ts"]).reset_index(drop=True)
    f["item_list"] = f["items"].map(_split_items)
    is8k = f["form"] == "8-K"
    has202 = f["item_list"].map(lambda x: "2.02" in x)
    ts = f["acceptance_ts"].fillna(f["filing_date"] + pd.Timedelta(hours=23, minutes=59))

    rows: list[tuple[int, str]] = []
    add = lambda mask, cat: rows.extend((i, cat) for i in np.flatnonzero(mask.to_numpy()))
    for it in ITEMS:
        m = is8k & f["item_list"].map(lambda x, it=it: it in x)
        add(m, f"item_{it}")
        if it != "2.02":
            add(m & ~has202, f"item_{it}_ex202")      # 不与业绩发布同一份 8-K（排除财报混杂）
    add(is8k, "8k_any")
    add(f["form"] == "8-K/A", "8k_amend")
    add(f["form"].isin(["NT 10-K", "NT 10-K/A"]), "nt_10k")
    add(f["form"].isin(["NT 10-Q", "NT 10-Q/A"]), "nt_10q")
    add(f["form"].str.startswith("NT 10-"), "nt_any")
    # 财报季以外的非业绩 8-K
    add(is8k & ~has202 & ~in_earnings_season(f["filing_date"]), "offseason_8k")
    # 周五盘后 / 周末接收的非业绩 8-K（"周五晚上发坏消息"）
    dow, after = ts.dt.day_of_week, ts.dt.hour >= 16
    add(is8k & ~has202 & (((dow == 4) & after) | (dow >= 5)), "fri_ah_8k")

    # 只用此前申报的特征：同公司过去 10 个日历日内的 8-K 数；上一份 2.02 距今天数
    prior_8k = np.zeros(len(f), dtype=int)
    gap202 = np.full(len(f), np.nan)
    for _, idx in f.groupby("ticker").groups.items():
        idx = np.asarray(idx)
        t = ts.iloc[idx].to_numpy()
        k8 = is8k.iloc[idx].to_numpy()
        h2 = (is8k & has202).iloc[idx].to_numpy()
        t8 = t[k8]
        # 严格早于本申报、且在 10 天之内的 8-K 数
        lo = np.searchsorted(t8, t - np.timedelta64(10, "D"), side="left")
        hi = np.searchsorted(t8, t, side="left")
        prior_8k[idx] = hi - lo
        t2 = t[h2]
        j = np.searchsorted(t2, t, side="left") - 1
        ok = j >= 0
        g = np.full(len(idx), np.nan)
        g[ok] = (t[ok] - t2[j[ok]]) / np.timedelta64(1, "D")
        gap202[idx] = g
    add(is8k & (pd.Series(prior_8k) >= 2), "burst_8k")
    # 距上一份业绩 8-K 不足 60 天又发 2.02：业绩预告/预警（非例行季度发布）
    add(is8k & has202 & (pd.Series(gap202) < 60), "preannounce_202")

    ii, cc = zip(*rows) if rows else ((), ())
    ev = f.loc[list(ii), ["ticker", "accession", "form", "items", "acceptance_ts", "signal_date"]].copy()
    ev["category"] = list(cc)
    return ev.reset_index(drop=True)


# ------------------------------------------------------------------ 事件研究
def forward_abnormal(open_px: pd.DataFrame, close_px: pd.DataFrame, elig: pd.DataFrame, sectors: pd.Series,
                     horizons=(1, 5, 20, 60)) -> dict[str, pd.DataFrame]:
    """行业中性前瞻收益（仅用于事件研究的标签，不进入任何信号）。
    ar_h：t+1 开盘 → t+1+h 开盘；react：t-1 收盘 → t+1 开盘（信号到成交之前已经错过的反应）。"""
    from quant.features.stock_features import _sector_demean   # 只读复用，与 p4_dataset 的 y_sec 定义一致

    sec = sectors.reindex(open_px.columns).fillna("Unknown")
    out = {}
    for h in horizons:
        fwd = open_px.shift(-(h + 1)) / open_px.shift(-1) - 1
        out[f"ar_{h}"] = _sector_demean(fwd, sec, elig)
    react = open_px.shift(-1) / close_px.shift(1) - 1
    out["react"] = _sector_demean(react, sec, elig)
    return out


def attach_returns(ev: pd.DataFrame, ars: dict[str, pd.DataFrame], elig: pd.DataFrame) -> pd.DataFrame:
    """给事件加上 ar_*（只保留信号日在股票池内的事件）。"""
    e = ev[ev["ticker"].isin(elig.columns)].copy()
    r = elig.index.get_indexer(e["signal_date"])
    c = elig.columns.get_indexer(e["ticker"])
    ok = r >= 0
    e, r, c = e[ok], r[ok], c[ok]
    inu = elig.to_numpy()[r, c]
    e, r, c = e[inu], r[inu], c[inu]
    for k, df in ars.items():
        e[k] = df.to_numpy()[r, c]
    return e.reset_index(drop=True)


def nw_tstat(x: pd.Series, lags: int) -> float:
    """Newey-West t 统计量（x 为按月聚合的均值序列）。"""
    x = x.dropna().to_numpy(float)
    n = len(x)
    if n < 3:
        return np.nan
    u = x - x.mean()
    s = (u @ u) / n
    for L in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - L / (lags + 1)) * (u[L:] @ u[:-L]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def event_study(e: pd.DataFrame, start, end, cols=("react", "ar_1", "ar_5", "ar_20", "ar_60")) -> pd.DataFrame:
    """按类别：事件数、均值（bp）、按月聚类的 Newey-West t。同一股票同一信号日同一类别只算一次。"""
    e = e[(e["signal_date"] >= pd.Timestamp(start)) & (e["signal_date"] <= pd.Timestamp(end))]
    e = e.drop_duplicates(["ticker", "signal_date", "category"])
    rows = []
    for cat, g in e.groupby("category"):
        row = {"category": cat, "n": len(g)}
        for k in cols:
            v = g[k].dropna()
            h = int(k.split("_")[1]) if k.startswith("ar_") else 1
            monthly = v.groupby(g.loc[v.index, "signal_date"].dt.to_period("M")).mean()
            row[f"{k}_bp"] = v.mean() * 1e4 if len(v) else np.nan
            row[f"{k}_t"] = nw_tstat(monthly, int(np.ceil(h / 21)))
        rows.append(row)
    return pd.DataFrame(rows).set_index("category").sort_index()


# ------------------------------------------------------------------ 事件组合
@dataclass(frozen=True)
class SleeveSpec:
    name: str
    categories: tuple[str, ...]
    side: int                       # +1 做多事件股，-1 做空
    hold: int                       # 持有交易日数
    name_weight: float = 0.02       # 单只股票占净值比例
    max_gross_side: float = 1.0     # 事件股一侧总敞口上限（超过则等比缩小）
    hedge: str = "spy_beta"         # spy_beta：用 SPY 按 Beta 对冲；none：不对冲
    borrow_annual: float = 0.003    # 事件股空头的融券费（困境事件用更高值）


def sleeve_weights(ev: pd.DataFrame, spec: SleeveSpec, elig: pd.DataFrame, beta: pd.DataFrame | None,
                   start=None) -> pd.DataFrame:
    """事件 → 每日目标权重（行 = 交易日，含 SPY 对冲列）。
    第 t 行只用信号日 ≤ t 的事件、t 当天的股票池和 t 当天的 Beta（都是 t 收盘及以前的信息）。"""
    cal = elig.index
    e = ev[ev["category"].isin(spec.categories) & ev["ticker"].isin(elig.columns)]
    e = e.drop_duplicates(["ticker", "signal_date"])
    r = cal.get_indexer(e["signal_date"])
    c = elig.columns.get_indexer(e["ticker"])
    ok = r >= 0
    r, c = r[ok], c[ok]
    E = elig.to_numpy()
    inu = E[r, c]                        # 信号日必须在股票池内（流动性、价格、成分股）
    r, c = r[inu], c[inu]
    active = np.zeros(E.shape, dtype=bool)
    for ri, ci in zip(r, c):
        active[ri:ri + spec.hold, ci] = True
    W = active.astype(float) * spec.side * spec.name_weight
    gross = np.abs(W).sum(axis=1)
    scale = np.where(gross > spec.max_gross_side, spec.max_gross_side / np.maximum(gross, 1e-12), 1.0)
    W = W * scale[:, None]
    w = pd.DataFrame(W, index=cal, columns=elig.columns)
    w = w.loc[:, (w != 0).any(axis=0)]
    if spec.hedge == "spy_beta":
        b = (beta.reindex(index=cal, columns=w.columns) if beta is not None
             else pd.DataFrame(1.0, index=cal, columns=w.columns))
        b = b.fillna(1.0).clip(0.3, 2.5)
        w["SPY"] = -(w * b).sum(axis=1)
    if start is not None:
        w = w.loc[pd.Timestamp(start):]
    return w


def combine_sleeves(ws: list[pd.DataFrame], scales: list[float]) -> pd.DataFrame:
    idx = sorted(set().union(*[w.index for w in ws]))
    cols = sorted(set().union(*[w.columns for w in ws]))
    out = sum(w.reindex(index=idx, columns=cols).fillna(0.0) * k for w, k in zip(ws, scales))
    return out
