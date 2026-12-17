"""标普 500 个股"行业残差短期反转"（流动性提供）。

思路：个股相对本行业等权收益的短期（1–5 日）偏离，多数来自流动性冲击（大单/被迫买卖）而非信息，
之后几天会部分回吐。买入相对行业超跌的、卖空相对行业超涨的，赚的是给流动性需求方提供即时性的补偿
（Lehmann 1990；Nagel 2012；Da, Liu & Schaumburg 2014）。

时序约定（防未来函数）：
- 第 t 天信号只用第 t 天收盘及以前的价格、第 t 天时的指数成分、announce_date ≤ t−1 的财报（财报次日才可用）。
- 回测引擎 next_open：第 t 天的目标仓位在第 t+1 天开盘成交。

    uv run python -m quant.research.residual_reversal_run dev       # 开发期（≤2019）
    uv run python -m quant.research.residual_reversal_run holdout   # 留出期（只允许一次）
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

MIN_PRICE = 5.0
VOL_WIN, VOL_MIN = 60, 40
MIN_SECTOR_NAMES = 5


@dataclass(frozen=True)
class Config:
    lookback: int = 5           # 残差收益累计天数 L
    hold: int = 5               # 持有天数 H（重叠组合：目标 = 最近 H 个信号日组合的平均）
    q: float = 0.10             # 每个行业内做多/做空的比例（最极端的分位）
    rebalance: str = "daily"    # daily：每天调仓（重叠持有）；weekly：每 hold 天调一次（不重叠）
    vol_std: bool = True        # 残差累计收益按自身波动率标准化
    excl_earn: bool = True      # 回看窗口内有财报的股票不交易
    vix_mode: str = "none"      # none；scale：按 VIX / 过去一年 VIX 中位数 缩放总仓位（0.5–2 倍）；gate：该比值 < 1 时空仓
    buffer_exit: float = 0.0    # >0：缓冲带。进入 = 行业内前 q；已持有的直到跌出前 buffer_exit 才卖出（不再做 H 日平均）
    gross: float = 1.0          # 多空各 gross/2
    mode: str = "ls"            # ls：多空；long：只做多；long_hedged：只做多 + SPY 等额对冲


# ---------------------------------------------------------------------------
def universe(close: pd.DataFrame, close_raw: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """当天是成分股、有收盘价、价格 ≥ 5 美元、过去 VOL_MIN 天有足够数据。"""
    m = member.reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
    hist = close.notna().rolling(VOL_WIN, min_periods=1).sum() >= VOL_MIN
    return m & close.notna() & (close_raw.reindex_like(close) >= MIN_PRICE) & hist


def residual_returns(close: pd.DataFrame, U: pd.DataFrame, sector: pd.Series) -> pd.DataFrame:
    """个股日收益减去当天本行业（股票池内）等权收益；行业不足 5 只时减全池等权收益。"""
    r = close.pct_change(fill_method=None).where(U)
    r = r.clip(-0.5, 1.0)
    mkt = r.mean(axis=1)
    out = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
    sec = sector.reindex(r.columns)
    for s in sec.dropna().unique():
        cols = sec.index[sec == s]
        sub = r[cols]
        n = sub.notna().sum(axis=1)
        bench = sub.mean(axis=1).where(n >= MIN_SECTOR_NAMES, mkt)
        out[cols] = sub.sub(bench, axis=0)
    return out


def earnings_block(earn: pd.DataFrame, dates: pd.DatetimeIndex, cols, lookback: int) -> pd.DataFrame:
    """第 t 天为 True：该股在 announce_date ∈ [t 往前 lookback+1 个交易日, t−1] 有财报（信息 ≤ t 可用）。

    财报次日才可用：announce_date = t 的财报在第 t 天不使用（盘后发布的会在 t+1 被排除）。
    """
    e = earn[earn["ticker"].isin(cols)]
    ad = pd.to_datetime(e["announce_date"]).dt.normalize()
    # 把公告日映射到交易日序号（非交易日 -> 之后第一个交易日）
    pos = dates.searchsorted(ad.to_numpy(), side="left")
    ok = pos < len(dates)
    ev = pd.DataFrame({"pos": pos[ok], "ticker": e["ticker"].to_numpy()[ok]})
    hit = np.zeros((len(dates), len(cols)), dtype=bool)
    cidx = {c: i for i, c in enumerate(cols)}
    for p, t in ev.itertuples(index=False):
        # 第 p 个交易日公告 -> 在 p+1 … p+lookback+1 天内为 True
        hit[p + 1: p + lookback + 2, cidx[t]] = True
    return pd.DataFrame(hit, index=dates, columns=list(cols))


def signal(resid: pd.DataFrame, U: pd.DataFrame, cfg: Config, block: pd.DataFrame | None) -> pd.DataFrame:
    """反转信号（越大越该买）：−（L 日累计残差收益 / 残差波动）。"""
    cum = resid.rolling(cfg.lookback, min_periods=cfg.lookback).sum()
    if cfg.vol_std:
        vol = resid.rolling(VOL_WIN, min_periods=VOL_MIN).std()
        cum = cum / (vol * np.sqrt(cfg.lookback))
    s = -cum.where(U)
    if block is not None and cfg.excl_earn:
        s = s.where(~block.reindex_like(s).fillna(False).astype(bool))
    return s


def daily_book(s: pd.DataFrame, sector: pd.Series, cfg: Config) -> pd.DataFrame:
    """每个行业内按信号排序，前 q 做多、后 q 做空，每个行业多空只数相同（行业中性），全体等权。"""
    sec = sector.reindex(s.columns)
    longs = pd.DataFrame(0.0, index=s.index, columns=s.columns)
    shorts = longs.copy()
    for g in sec.dropna().unique():
        cols = sec.index[sec == g]
        sub = s[cols]
        n = sub.notna().sum(axis=1)
        k = np.floor(n * cfg.q).where(n >= MIN_SECTOR_NAMES, 0).clip(lower=0)
        k = k.where(~((n >= MIN_SECTOR_NAMES) & (k < 1)), 1)
        rk = sub.rank(axis=1, method="first", ascending=False)     # 1 = 最超跌（最该买）
        longs[cols] = (rk.le(k, axis=0)).astype(float)
        shorts[cols] = (rk.gt(n - k, axis=0) & rk.notna()).astype(float)
    nl, ns = longs.sum(axis=1), shorts.sum(axis=1)
    if cfg.mode == "ls":
        ok = (nl > 0) & (ns > 0)
        w = longs.div(nl.where(ok), axis=0) * cfg.gross / 2 - shorts.div(ns.where(ok), axis=0) * cfg.gross / 2
    else:
        w = longs.div(nl.where(nl > 0), axis=0)
        if cfg.mode == "long_hedged":
            w["SPY"] = -w.sum(axis=1)
    return w.fillna(0.0)


def buffered_book(s: pd.DataFrame, sector: pd.Series, cfg: Config) -> pd.DataFrame:
    """缓冲带组合：行业内排名进入前 q 才买入，跌出前 buffer_exit 才卖出（空头对称）。

    每个行业的多头（空头）总权重 = 该行业当天股票数 / 全池股票数 × gross/2，因此行业中性。路径依赖但只向前递推。
    """
    sec = sector.reindex(s.columns)
    S = s.to_numpy(float)
    n_d, n_c = S.shape
    groups = [np.flatnonzero((sec == g).to_numpy()) for g in sec.dropna().unique()]
    W = np.zeros((n_d, n_c + (1 if cfg.mode == "long_hedged" else 0)))
    hold_l = np.zeros(n_c, bool)
    hold_s = np.zeros(n_c, bool)
    for i in range(n_d):
        row = S[i]
        valid = np.isfinite(row)
        n_tot = valid.sum()
        if n_tot == 0:
            hold_l[:] = hold_s[:] = False
            continue
        new_l = np.zeros(n_c, bool)
        new_s = np.zeros(n_c, bool)
        wrow = np.zeros(n_c)
        for g in groups:
            v = g[valid[g]]
            n = len(v)
            if n < MIN_SECTOR_NAMES:
                continue
            r = (np.argsort(np.argsort(-row[v], kind="stable"), kind="stable") + 1) / n   # 越小越该买（1/n = 最超跌）
            k_in = max(np.floor(n * cfg.q), 1) / n
            k_out = cfg.buffer_exit
            gl = (r <= k_in) | (hold_l[v] & (r <= k_out))
            gs = (r > 1 - k_in) | (hold_s[v] & (r > 1 - k_out))
            new_l[v], new_s[v] = gl, gs
            share = n / n_tot
            if gl.any():
                wrow[v[gl]] += share / gl.sum()
            if gs.any() and cfg.mode == "ls":
                wrow[v[gs]] -= share / gs.sum()
        hold_l, hold_s = new_l, new_s
        if cfg.mode == "ls":
            W[i, :n_c] = wrow * cfg.gross / 2
        else:
            tot = wrow[wrow > 0].sum()
            W[i, :n_c] = np.where(wrow > 0, wrow, 0) / tot if tot > 0 else 0
            if cfg.mode == "long_hedged":
                W[i, n_c] = -W[i, :n_c].sum()
    cols = list(s.columns) + (["SPY"] if cfg.mode == "long_hedged" else [])
    return pd.DataFrame(W, index=s.index, columns=cols)


def vix_scaler(vix: pd.Series, dates: pd.DatetimeIndex, mode: str = "scale") -> pd.Series:
    v = vix.reindex(dates).ffill()
    ratio = v / v.rolling(252, min_periods=120).median()
    if mode == "gate":
        return (ratio >= 1.0).astype(float).where(ratio.notna(), 1.0)
    return ratio.clip(0.5, 2.0).fillna(1.0)


def target_weights(close: pd.DataFrame, close_raw: pd.DataFrame, member: pd.DataFrame, sector: pd.Series,
                   earn: pd.DataFrame | None, cfg: Config, vix: pd.Series | None = None) -> pd.DataFrame:
    """逐日目标权重（行 = 信号日）。第 t 行只依赖 ≤ t 的数据。"""
    U = universe(close, close_raw, member)
    resid = residual_returns(close, U, sector)
    block = earnings_block(earn, close.index, list(close.columns), cfg.lookback) if earn is not None else None
    s = signal(resid, U, cfg, block)
    first = s.notna().sum(axis=1).gt(0).idxmax()
    s = s.loc[first:]
    if cfg.buffer_exit > 0:
        w = buffered_book(s, sector, cfg)
    elif cfg.rebalance == "daily":
        book = daily_book(s, sector, cfg)
        w = book.rolling(cfg.hold, min_periods=1).mean()
    else:   # 每 hold 个交易日调仓一次（从第一个有效日起计数），中间不调
        w = daily_book(s, sector, cfg).iloc[::cfg.hold]
    if cfg.vix_mode != "none" and vix is not None:
        w = w.mul(vix_scaler(vix, close.index, cfg.vix_mode).reindex(w.index), axis=0)
    return w


def with_cfg(base: Config, **kw) -> Config:
    return replace(base, **kw)
