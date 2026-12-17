"""研究方向 crypto_trend：加密货币时间序列趋势 / 波动率管理（只做多，0–100% 仓位，不加杠杆）。

经济学依据：加密货币没有现金流锚，价格由注意力、资金流入与散户情绪驱动；信息扩散慢、投资者羊群效应强，
文献发现明显的时间序列动量（Liu & Tsyvinski 2021 RFS：过去 1–4 周收益预测未来 1–8 周；
Hurst/Ooi/Pedersen 趋势跟踪框架）。只做多的趋势过滤把"牛市持有、熊市持现金"——
在 2014、2018、2022 这类 −75%~−85% 的熊市里，亏钱给我们的是在下跌途中继续买入/持有的人。

开发期网格（在看任何回测结果之前写定，k = 14）：
- 信号 S（全部只用 t 日 UTC 收盘及以前的价格，日历日）：
  sma   ：收盘 > 200 日简单均线 → 1，否则 0
  tsmom ：Liu–Tsyvinski 式短周期动量，回看 7/14/28/56 日收益 > 0 的比例（0, .25, .5, .75, 1）
  cta   ：沿用策略 C 的 7 个分量（EWMAC 8/16/32/64，慢线 4×；动量 63/126/252），> 0 的比例
- 仓位 Z：full（信号 × 100%）/ vt（信号 × min(1, 50% 年化目标波动 / 币的预测波动)）
- 品种 U：BTC / BTC+ETH（可得币等权分配资金，每个币各自用信号与仓位）
- 另加"只做波动率目标、不做趋势"的 vt-only × 2 个品种
→ 3 × 2 × 2 + 2 = 14 个配置。缓冲带固定 0.10（与目标偏离不超过 10% 净值就不交易；目标为 0 直接清仓），不调参。
选择规则（事先定好）：30bp/边扣费后开发期（2015-01-01 – 2019-12-31）日收益 t 值最高者。

回测口径：
- 日线 = UTC 日，收盘 = 当日 24:00 UTC。第 t 日收盘后算目标仓位，在 t 日收盘 ≈ t+1 日开盘（7×24 连续交易，
  两者是同一时刻）成交，赚 t+1 日收益；稳健性另报"晚一天成交"（t+1 日收盘才成交）。
- 成本：每边 cost_bps × |Δw|（主口径 30bp，另报 15/50bp）。Alpaca Tier1 费率 maker 0.15% / taker 0.25%（2026-11 官方文档），另加点差。
- 现金 = 1 − Σw，按 SPY 面板的 rf_annual_pct（联邦基金利率，日历日前值填充）按 1/365 日复利计息。不加杠杆，Σw ≤ 1。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ANN_C = 365  # 加密货币日历日年化


@dataclass(frozen=True)
class Config:
    signal: str = "sma"          # sma / tsmom / cta / none
    sizing: str = "full"         # full / vt
    coins: tuple = ("BTC",)
    target_vol: float = 0.50
    sma_n: int = 200
    tsmom_lb: tuple = (7, 14, 28, 56)
    ewmac_fast: tuple = (8, 16, 32, 64)
    cta_mom: tuple = (63, 126, 252)
    buffer: float = 0.10

    @property
    def name(self) -> str:
        return f"{self.signal}|{self.sizing}|{'+'.join(self.coins)}"


def grid() -> list[Config]:
    out = []
    for coins in [("BTC",), ("BTC", "ETH")]:
        for s in ["sma", "tsmom", "cta"]:
            for z in ["full", "vt"]:
                out.append(Config(signal=s, sizing=z, coins=coins))
        out.append(Config(signal="none", sizing="vt", coins=coins))
    return out


def signal(close: pd.Series, cfg: Config) -> pd.Series:
    """0–1 的趋势信号；第 t 行只依赖 ≤t 的价格。数据不足时为 NaN（不持仓）。"""
    c = close
    if cfg.signal == "none":
        return pd.Series(np.where(c.notna(), 1.0, np.nan), index=c.index)
    if cfg.signal == "sma":
        ma = c.rolling(cfg.sma_n, min_periods=cfg.sma_n).mean()
        return (c > ma).astype(float).where(ma.notna())
    if cfg.signal == "tsmom":
        parts = [(c / c.shift(n) - 1) for n in cfg.tsmom_lb]
    elif cfg.signal == "cta":
        parts = [c.ewm(span=f, min_periods=f).mean() - c.ewm(span=4 * f, min_periods=4 * f).mean()
                 for f in cfg.ewmac_fast]
        parts += [np.log(c / c.shift(n)) for n in cfg.cta_mom]
    else:
        raise ValueError(cfg.signal)
    df = pd.concat(parts, axis=1)
    ok = df.notna().all(axis=1)
    return (df > 0).mean(axis=1).where(ok)


def ewma_vol_c(close: pd.Series, span: int = 30, floor: float = 0.20) -> pd.Series:
    """年化预测波动（日历日）：0.7 × 短期 EWMA + 0.3 × 约一年 EWMA，下限 20%。"""
    r = close.pct_change(fill_method=None)
    short = r.ewm(span=span, min_periods=20).std() * np.sqrt(ANN_C)
    long = r.ewm(span=365, min_periods=60).std() * np.sqrt(ANN_C)
    return (0.7 * short + 0.3 * long.fillna(short)).clip(lower=floor)


def raw_targets(close: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """缓冲前的目标权重（日历日 × 币），Σw ≤ 1。"""
    cols = list(cfg.coins)
    sig = pd.DataFrame({k: signal(close[k], cfg) for k in cols})
    if cfg.sizing == "vt":
        size = pd.DataFrame({k: (cfg.target_vol / ewma_vol_c(close[k])).clip(upper=1.0) for k in cols})
    else:
        size = pd.DataFrame(1.0, index=close.index, columns=cols)
    avail = sig.notna() & size.notna()
    n = avail.sum(axis=1).replace(0, np.nan)
    alloc = avail.astype(float).div(n, axis=0)
    return (sig * size * alloc).fillna(0.0)


def simulate(close: pd.DataFrame, cfg: Config, cost_bps: float = 30.0, rf_annual_pct: pd.Series | None = None,
             lag: int = 0, start=None, end=None) -> dict:
    """逐日推进：t 日收盘后看漂移后的持仓，与缓冲后的目标比较并成交；成交后的仓位赚 t+1+lag 日收益。

    返回 weights（每日成交后持仓，第 t 行只依赖 ≤t 的数据）、returns（净）、gross、turnover、cost。
    """
    cols = list(cfg.coins)
    px = close[cols]
    tgt = raw_targets(close, cfg).to_numpy()
    R = px.pct_change(fill_method=None).fillna(0.0).to_numpy()
    idx = px.index
    if rf_annual_pct is not None:
        rf = rf_annual_pct.reindex(idx.union(rf_annual_pct.index)).ffill().reindex(idx).fillna(0.0)
        rfd = ((1 + rf / 100.0) ** (1 / ANN_C) - 1).to_numpy()
    else:
        rfd = np.zeros(len(idx))
    T = len(idx)
    held = np.zeros(len(cols))
    W = np.zeros((T, len(cols)))
    turn = np.zeros(T)
    for i in range(T):
        if i > 0:  # 先让昨天的持仓随今天的价格漂移
            gross_w = held * (1 + R[i])
            nav = 1 + held @ R[i] + (1 - held.sum()) * rfd[i]
            held = gross_w / nav if nav > 0 else held
        lo, hi = tgt[i] - cfg.buffer, tgt[i] + cfg.buffer
        new = np.clip(held, lo, hi)
        new = np.where(tgt[i] == 0, 0.0, new)
        new = np.clip(new, 0.0, None)
        if new.sum() > 1:
            new = new / new.sum()
        turn[i] = np.abs(new - held).sum()
        held = new
        W[i] = held
    W = pd.DataFrame(W, index=idx, columns=cols)
    turn = pd.Series(turn, index=idx)
    # t 日成交后的持仓赚 t+1+lag 日收益；lag=1 时成交推迟一天（成本也推迟一天）
    Wh = W.shift(1 + lag).fillna(0.0)
    Rdf = pd.DataFrame(R, index=idx, columns=cols)
    gross = (Wh * Rdf).sum(axis=1) + (1 - Wh.sum(axis=1)) * rfd
    tc = turn.shift(lag).fillna(0.0) * cost_bps / 1e4
    net = gross - tc
    s = pd.Timestamp(start) if start is not None else idx[0]
    e = pd.Timestamp(end) if end is not None else idx[-1]
    sl = slice(s, e)
    return {"weights": W, "returns": net.loc[sl], "gross": gross.loc[sl], "turnover": turn.loc[sl],
            "cost": tc.loc[sl], "rf": pd.Series(rfd, index=idx).loc[sl]}


def buy_hold(close: pd.DataFrame, coins: list[str], rf_annual_pct=None, start=None, end=None,
             cost_bps: float = 30.0) -> dict:
    """买入持有（起点按等权买入后不再调仓；起点前不持仓）。买入那一笔计成本。"""
    px = close[coins].loc[start:end].dropna()
    R = px.pct_change(fill_method=None).fillna(0.0)
    eq = (1 + R).cumprod().mean(axis=1)
    r = eq.pct_change().fillna(0.0)
    r.iloc[0] -= cost_bps / 1e4
    return {"returns": r, "gross": r, "turnover": pd.Series(0.0, index=r.index), "cost": pd.Series(0.0, index=r.index),
            "rf": None}


# ---------------- 指标（日历日 365 年化） ----------------

def tstat(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))) if len(r) > 2 else np.nan


def max_dd(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax().clip(lower=1.0) - 1).min())


def stats(res: dict, rf_daily: pd.Series | None = None, bench: pd.Series | None = None, s=None, e=None,
          ann: int = ANN_C) -> dict:
    r = res["returns"].loc[s:e]
    g = res["gross"].loc[s:e]
    rf = (rf_daily.reindex(r.index).fillna(0.0) if rf_daily is not None else 0.0)
    ex = r - rf
    yrs = len(r) / ann
    out = {"区间": f"{r.index[0].date()}–{r.index[-1].date()}" if len(r) else "",
           "年化收益": float((1 + r).prod() ** (1 / yrs) - 1) if yrs > 0 else np.nan,
           "年化波动": float(r.std(ddof=1) * np.sqrt(ann)),
           "夏普": float(ex.mean() / ex.std(ddof=1) * np.sqrt(ann)) if ex.std(ddof=1) > 0 else np.nan,
           "t值(日均)": tstat(r), "t值(超额日均)": tstat(ex), "最大回撤": max_dd(r),
           "区间收益": float((1 + r).prod() - 1),
           "年化换手(单边)": float(res["turnover"].loc[s:e].sum() / yrs) if yrs > 0 else np.nan,
           "成本拖累(年化)": float((g - r).mean() * ann)}
    if "weights" in res:
        out["平均仓位"] = float(res["weights"].loc[r.index[0]:r.index[-1]].sum(axis=1).mean())
    if bench is not None:
        b = bench.reindex(r.index)
        ok = b.notna()
        cov = np.cov(r[ok], b[ok])
        out["Beta(对BTC)"] = float(cov[0, 1] / cov[1, 1])
        out["相关(对BTC)"] = float(np.corrcoef(r[ok], b[ok])[0, 1])
    return out


def to_trading_days(r_cal: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """把日历日收益映射到美股交易日：UTC 日 D 的收益（D 日 24:00 UTC 收盘，约美东 D 日 19/20 点）
    记到 ≥ D 的第一个交易日；周末/假日的加密收益复利累计到下一个交易日。"""
    td = pd.DatetimeIndex(trading_days)
    pos = td.searchsorted(r_cal.index, side="left")
    keep = pos < len(td)
    g = np.log1p(r_cal[keep].to_numpy())
    s = pd.Series(g, index=td[pos[keep]]).groupby(level=0).sum()
    return np.expm1(s).reindex(td).dropna()
