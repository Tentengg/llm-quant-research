"""空头仓位（short interest）与卖空成交量信号：信号构造 + 组合构建（纯函数，便于截断测试）。

时点纪律
- 空头仓位：结算日 s 的数据约 7 个交易日后才由 FINRA 公布（例：2026-11-13 结算 → 11-24 公布）。
  这里保守地假设第 s+LAG(=8) 个交易日收盘后才能用，信号日 = s+8，引擎 next_open 在 s+9 开盘成交。
  分母 ADV 用面板成交量（股数 = dollar_volume / close_raw）在 s 及以前 20 个交易日的均值。
- 卖空成交量（FINRA Reg SHO 场外 TRF 口径，每日晚间公布）：信号日 d 只用 d−1 及以前的数据，
  信号日 = 每月第一个交易日（前一个交易日属于上个月即可判定，不依赖未来日历）。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

LAG = 8


@dataclass(frozen=True)
class Config:
    signal: str = "dtc"          # dtc | sir | dsi | svr | asvr
    q: float = 0.20              # 每个行业内最高 / 最低 q 分位
    freq: str = "semi"           # semi（每个结算日）| monthly（只用月末结算日）；卖空成交量固定月频
    mode: str = "ls"             # ls 多空各 0.5 | exclude 只做多（剔除最高 q 后等权）| low 只做多（只买最低 q）| low_hedged 最低 q + 空 SPY | ew 全体等权（参考）
    min_price: float = 5.0


def with_cfg(c: Config, **kw) -> Config:
    return replace(c, **kw)


# ------------------------------------------------------------------ 公共
def share_volume(dollar_volume: pd.DataFrame, close_raw: pd.DataFrame) -> pd.DataFrame:
    return dollar_volume / close_raw.where(close_raw > 0)


def _pos_on_or_before(idx: pd.DatetimeIndex, d) -> int:
    return int(idx.searchsorted(pd.Timestamp(d), side="right")) - 1


def latest_shares(fund: pd.DataFrame, dates: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """每个日期能看到的最近一次申报的流通股数（filed ≤ 日期；优先封面 dei 口径）。"""
    s = fund[(fund["concept"] == "shares") & fund["ticker"].isin(set(tickers))].copy()
    s["filed"] = pd.to_datetime(s["filed"])
    s["pri"] = (s["tag"] == "EntityCommonStockSharesOutstanding").astype(int)
    s = s.sort_values(["filed", "pri", "end"]).drop_duplicates(["ticker", "filed"], keep="last")
    w = s.pivot(index="filed", columns="ticker", values="val")
    w = w[w.index <= dates[-1]] if len(dates) else w
    return w.reindex(w.index.union(dates)).ffill().reindex(dates)


# ------------------------------------------------------------------ 空头仓位打分
def si_scores(si: pd.DataFrame, close_raw: pd.DataFrame, vol: pd.DataFrame, cfg: Config,
              shares: pd.DataFrame | None = None) -> pd.DataFrame:
    """返回 信号日 × 代码 的分数（越高 = 空头越拥挤 = 预期越差）。si：长表 settle, ticker, si, adv。"""
    idx = close_raw.index
    adv20 = vol.rolling(20, min_periods=15).mean()
    settles = sorted(pd.to_datetime(si["settle"].unique()))
    if cfg.freq == "monthly":
        settles = [s for s in settles if s.day >= 25]
    rows, prev = {}, {}
    hist: list[pd.Series] = []
    for s in sorted(pd.to_datetime(si["settle"].unique())):
        p = _pos_on_or_before(idx, s)
        x = si[pd.to_datetime(si["settle"]) == s].set_index("ticker")
        cur = x["si"].astype(float)
        hist.append(cur)
        if p < 0 or p + LAG >= len(idx) or s not in settles:
            continue
        a = idx[p + LAG]
        a20 = adv20.iloc[p].reindex(cur.index)
        ok = (x["adv"] / a20).between(1 / 3, 3)                     # FINRA 的 ADV 与面板成交量差太多 → 代码映射可疑，丢弃
        if cfg.signal == "dtc":
            sc = cur / a20
        elif cfg.signal == "sir":
            if shares is None:
                raise ValueError("sir 需要 shares")
            sh = shares.loc[:a].iloc[-1].reindex(cur.index) if len(shares.loc[:a]) else pd.Series(np.nan, cur.index)
            sc = cur / sh
        elif cfg.signal == "dsi":
            if len(hist) < 3:
                continue
            old = hist[-3].reindex(cur.index)                          # 两个结算日前（约 1 个月）
            sc = np.log((cur + 1) / (old + 1))
        else:
            raise ValueError(cfg.signal)
        rows[a] = sc.where(ok)
    if not rows:
        return pd.DataFrame(columns=close_raw.columns, dtype=float)
    return pd.DataFrame(rows).T.reindex(columns=close_raw.columns).astype(float)


# ------------------------------------------------------------------ 卖空成交量打分
def month_starts(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    m = idx.to_period("M")
    return idx[1:][m[1:] != m[:-1]]


def svr_scores(sv: pd.DataFrame, idx: pd.DatetimeIndex, cols, cfg: Config) -> pd.DataFrame:
    """sv：长表 date, ticker, short_vol, total_vol。分数 = 过去 21 天卖空成交量占比（asvr 再减去自身 252 天基线）。"""
    sh = sv.pivot(index="date", columns="ticker", values="short_vol").reindex(index=idx, columns=cols)
    tot = sv.pivot(index="date", columns="ticker", values="total_vol").reindex(index=idx, columns=cols)
    s21 = sh.rolling(21, min_periods=15).sum()
    t21 = tot.rolling(21, min_periods=15).sum()
    r = s21 / t21.where(t21 > 0)
    if cfg.signal == "asvr":
        base = sh.rolling(252, min_periods=180).sum() / tot.rolling(252, min_periods=180).sum().replace(0, np.nan)
        r = r - base
    r = r.shift(1)                                                     # 信号日只用前一天及以前的数据
    ms = month_starts(idx)
    return r.loc[ms]


# ------------------------------------------------------------------ 组合
def build_weights(score: pd.DataFrame, close_raw: pd.DataFrame, member: pd.DataFrame, sector: pd.Series,
                  cfg: Config) -> pd.DataFrame:
    out = {}
    sec = sector.reindex(score.columns).fillna("Unknown")
    for d, sc in score.iterrows():
        if d not in close_raw.index:
            continue
        m = member.loc[d].reindex(sc.index).fillna(False).astype(bool) if d in member.index else pd.Series(False, sc.index)
        elig = m & (close_raw.loc[d].reindex(sc.index) >= cfg.min_price)
        s = sc[elig].dropna()
        if len(s) < 50:
            continue
        pct = s.groupby(sec.reindex(s.index)).rank(pct=True)
        w = pd.Series(0.0, index=close_raw.columns)
        hi, lo = pct.index[pct > 1 - cfg.q], pct.index[pct <= cfg.q]
        if cfg.mode == "ls":
            w[lo] = 0.5 / len(lo)
            w[hi] = -0.5 / len(hi)
        elif cfg.mode == "exclude":
            keep = pct.index[pct <= 1 - cfg.q]
            w[keep] = 1.0 / len(keep)
        elif cfg.mode == "low":
            w[lo] = 1.0 / len(lo)
        elif cfg.mode == "low_hedged":                               # 只买最低 q，等额做空 SPY 对冲市场
            w[lo] = 1.0 / len(lo)
            w["SPY"] = -1.0
        elif cfg.mode == "ew":
            w[s.index] = 1.0 / len(s)
        else:
            raise ValueError(cfg.mode)
        out[d] = w
    return pd.DataFrame(out).T if out else pd.DataFrame(columns=close_raw.columns, dtype=float)


def target_weights(close_raw, dollar_volume, member, sector, cfg: Config, si=None, sv=None, fund=None) -> pd.DataFrame:
    """统一入口。所有输入只需截断到同一天 t，即可得到 t 当天的仓位（截断测试用）。"""
    if cfg.signal in ("svr", "asvr"):
        score = svr_scores(sv, close_raw.index, close_raw.columns, cfg)
    else:
        vol = share_volume(dollar_volume, close_raw)
        shares = latest_shares(fund, close_raw.index, close_raw.columns) if cfg.signal == "sir" else None
        score = si_scores(si, close_raw, vol, cfg, shares)
    return build_weights(score, close_raw, member, sector, cfg)


# ------------------------------------------------------------------ 加总空头仓位择时（SPY）
def aggregate_dtc(si: pd.DataFrame, close_raw: pd.DataFrame, vol: pd.DataFrame, member: pd.DataFrame) -> pd.Series:
    """信号日 × 成分股等权平均 log(空头天数)。"""
    idx = close_raw.index
    adv20 = vol.rolling(20, min_periods=15).mean()
    out = {}
    for s in sorted(pd.to_datetime(si["settle"].unique())):
        p = _pos_on_or_before(idx, s)
        if p < 0 or p + LAG >= len(idx):
            continue
        a = idx[p + LAG]
        x = si[pd.to_datetime(si["settle"]) == s].set_index("ticker")
        a20 = adv20.iloc[p].reindex(x.index)
        ok = (x["adv"] / a20).between(1 / 3, 3)
        m = member.loc[a].reindex(x.index).fillna(False).astype(bool)
        v = np.log(x["si"] / a20)[ok & m].replace([np.inf, -np.inf], np.nan).dropna()
        out[a] = v.mean()
    return pd.Series(out, dtype=float)


def timing_weights(agg: pd.Series) -> pd.DataFrame:
    """加总空头天数比上一期（约半个月前）上升 → 空仓；否则满仓 SPY（只做多，Rapach 等 2016 的方向）。"""
    chg = agg.diff()
    w = (chg <= 0).astype(float).where(chg.notna())
    return w.dropna().to_frame("SPY")
