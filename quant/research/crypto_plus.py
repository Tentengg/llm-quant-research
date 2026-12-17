"""研究方向 crypto_plus：在 crypto_trend FINAL（tsmom|vt|BTC+ETH，50% 波动目标）基础上，能否提高收益而不爆仓。

（只做多现货、0–100% 仓位、不加杠杆；Alpaca 可交易币种。）

经济学依据
1. 仓位（增长最优）：FINAL 开发期夏普≈2、留出期≈1.2，但平均仓位只有 34–39%。按 Kelly，对数增长最大的波动率 ≈ 策略夏普，
   夏普 ≥ 1 时只做多 100% 的上限才是约束；FINAL 的 50% 波动目标 ≈ "夏普 1 的半 Kelly"。用户接受深回撤、只要求多年不亏，
   因此把波动目标提高到 75%/100%/不限，并允许"资金池"分配（某个币没有趋势时，资金给有趋势的币，而不是闲置一半）。
   这一族没有新的 alpha，只是把同一个趋势信号加大杠杆（≤100%）：收益 ↑、回撤 ↑。
2. 杠杆拥挤（谁在亏钱给我们）：Bitfinex 美元保证金借贷利率 = 杠杆多头借钱买币的价格。年化 > 30% 说明多头在为杠杆付高价、
   拥挤且脆弱（强平连锁），此时减半仓位、把"最后接盘、被强平"的风险留给杠杆多头。永续资金费率的长历史免费替代（2016-07 起）。
3. 稳定币流动性：USDT+USDC 链上供应 28 天收缩 = 美元净流出加密市场（赎回），边际买盘减少（Griffin & Shams 2020 的反面）→ 减半。
4. 链上估值：BTC MVRV（市值/已实现市值）> 3 = 持币者平均浮盈 200%，获利了结压力大 → 减半。**开发期只有 2017 一个周期，样本极小，存疑。**
5. 扩大币池（纠正幸存者偏差）：每周 CoinMarketCap 历史快照里**当时**市值前 N（剔除稳定币/包装币，含后来消失的币），
   研究版 = 全部（没有日线的币占着名额、留现金）；可交易版 = 研究版 ∩ Alpaca 今天可交易（同样固定 N 个名额，非 Alpaca 币的名额留现金）。
   两版都要过门槛，选择时用两者较低的 CAGR（防止幸存者偏差把选择带偏）。

开发期网格（2026-12-05T00:30Z 写定，此前只看过 crypto_trend 的 14 个开发期结果（含 A2 = tsmom|full|BTC+ETH）
和 FINAL 的留出期结果（任务说明里给出），没有看过本文件任何配置的回测；k = 12）：
- 共同：tsmom 信号（7/14/28/56 日收益 > 0 的比例），缓冲带 0.10，30bp/边，t 日 UTC 收盘后成交赚 t+1 日收益（与 FINAL 相同）。
- A 仓位族（BTC+ETH，价格与 FINAL 完全相同 prices_crypto_trend）：
  A1 vt100 等分（每币 1/n × 信号 × min(1, 100%/预测波动)）
  A2 full 等分（每币 1/n × 信号）
  A3 vt75 资金池（每币 信号 × min(1, 75%/预测波动)，合计 > 1 时按比例缩到 1）
  A4 vt100 资金池
  A5 full 资金池（每币 信号，合计 > 1 时缩到 1）
- B 非价格叠加（都叠在 A4 上；条件成立时全部目标仓位 × 0.5；外部数据一律滞后 1 天使用；数据缺失时不调整）
  B1 杠杆拥挤：Bitfinex fUSD 日收盘利率 7 日均值 × 365 > 30%（开发期 90 分位≈32%，事先按"年化 30%"取整，未看收益）
  B2 稳定币收缩：USDT+USDC 供应 28 日变化 < 0，且供应 ≥ 1 亿美元（2017 年以前 USDT 太小，不用）
  B3 MVRV：BTC CapMVRVCur > 3.0
- C 扩大币池（价格 prices_crypto_xs；当时前 N，快照滞后 1 天；固定 N 个名额，每币 1/N × 信号 × min(1, 100%/预测波动)）
  C1 前 5 可交易版、C1r 前 5 研究版、C2 前 10 可交易版、C2r 前 10 研究版
选择规则（事先写定，按新的采用标准 2026-12-04）：开发期 2015-01-01 – 2019-12-31、30bp 下，在满足
  ① 日收益 t > 2 + 0.1k = 3.2；② 每个 24 个月滚动窗口（月末步进，共 37 个）累计收益 > 0；③ 最大回撤好于 −70%
  的候选里（C 族要求研究版与可交易版都满足，CAGR 取两者较低者；研究版本身不作为候选），选**开发期年化收益最高**的一个。

第一轮结果（2026-12-05T00:33Z）：没有有效候选满足全部条件。A1/A2 的 2018-01→2019-12 窗口 −2.2%/−2.7%，资金池 A3–A5、
B1–B3 该窗口 −20% ~ −42%（A4/A5 回撤 −70.9%）；C1 −1.1%。C2/C2r 是**实现错误**：共用缓冲带 0.10 ≥ 每币目标上限 1/10，
从零仓位起永远不成交（零仓位、只赚现金利息），记为无效（仍计入 k）；C1 也受此扭曲（目标 ≤0.2，只调到缓冲带边缘）。

第二轮（2026-12-05T00:35Z 写定，看过第一轮开发期结果之后追加，全部计入 k → k = 19，门槛 2 + 0.1×19 = 3.9）：
  A6 vt75 等分（FINAL 与 A1 的中点，纯仓位）
  B4 A1 + 稳定币收缩叠加；B5 A6 + 稳定币收缩叠加（B2 在 A4 上提高了夏普/t/最差窗口，但主要来自 2019Q3 一个季度，证据弱）
  C1b/C1rb/C2b/C2rb：C 族修正缓冲带 = 0.2/N（与 FINAL 相同的相对缓冲：FINAL 每币上限 1/2、缓冲 0.10 = 上限的 20%）
选择规则不变（门槛改为 3.9），候选 = 两轮全部有效的可交易配置（C2 无效除外），研究版只作陪同检查。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.research import crypto_trend as CT

ANN_C = CT.ANN_C

# CMC slug -> Alpaca 代码（只列曾进入当时前 10、且 2026-12-04 Alpaca 仍可交易 X/USD 的币；逐个人工核对）
ALPACA_SLUGS = {
    "bitcoin": "BTC", "ethereum": "ETH", "xrp": "XRP", "litecoin": "LTC", "bitcoin-cash": "BCH", "dogecoin": "DOGE",
    "cardano": "ADA", "chainlink": "LINK", "polkadot-new": "DOT", "solana": "SOL", "avalanche": "AVAX",
    "shiba-inu": "SHIB", "uniswap": "UNI", "tezos": "XTZ", "polygon": "POL", "hyperliquid": "HYPE",
}


@dataclass(frozen=True)
class Config:
    key: str
    sizing: str = "vt"            # vt / full
    target_vol: float = 0.50
    alloc: str = "equal"          # equal（FINAL：1/可得币数）/ pooled（资金池）/ slots（固定 N 名额）
    coins: tuple = ("BTC", "ETH")
    top_n: int = 0                # >0 时为扩大币池
    tradable_only: bool = True    # 币池：True = ∩ Alpaca；False = 研究版（全部）
    overlay: str = ""             # "" / funding / stable / mvrv
    cut: float = 0.5
    buffer: float = 0.10
    tsmom_lb: tuple = (7, 14, 28, 56)
    funding_th: float = 0.30
    mvrv_th: float = 3.0

    @property
    def name(self) -> str:
        z = "full" if self.sizing == "full" else f"vt{int(round(self.target_vol * 100))}"
        u = (f"top{self.top_n}{'' if self.tradable_only else '-all'}" if self.top_n else "+".join(self.coins))
        b = f"|buf{self.buffer:g}" if self.buffer != 0.10 else ""
        return f"{self.key}:{z}|{self.alloc}|{u}" + (f"|{self.overlay}" if self.overlay else "") + b


FINAL = Config(key="FINAL", sizing="vt", target_vol=0.50, alloc="equal")


INVALID = {"C2", "C2r"}   # 第一轮实现错误（缓冲带 ≥ 每币目标上限，零仓位），计入 k，不作候选


def grid() -> list[Config]:
    """两轮全部配置（k = 19）。"""
    return grid1() + grid2()


def grid2() -> list[Config]:
    c = dict(sizing="vt", target_vol=1.0, alloc="slots")
    return [
        Config("A6", sizing="vt", target_vol=0.75, alloc="equal"),
        Config("B4", sizing="vt", target_vol=1.0, alloc="equal", overlay="stable"),
        Config("B5", sizing="vt", target_vol=0.75, alloc="equal", overlay="stable"),
        Config("C1b", **c, top_n=5, tradable_only=True, buffer=0.04),
        Config("C1rb", **c, top_n=5, tradable_only=False, buffer=0.04),
        Config("C2b", **c, top_n=10, tradable_only=True, buffer=0.02),
        Config("C2rb", **c, top_n=10, tradable_only=False, buffer=0.02),
    ]


def grid1() -> list[Config]:
    a4 = dict(sizing="vt", target_vol=1.0, alloc="pooled")
    c = dict(sizing="vt", target_vol=1.0, alloc="slots")
    return [
        Config("A1", sizing="vt", target_vol=1.0, alloc="equal"),
        Config("A2", sizing="full", alloc="equal"),
        Config("A3", sizing="vt", target_vol=0.75, alloc="pooled"),
        Config("A4", **a4),
        Config("A5", sizing="full", alloc="pooled"),
        Config("B1", **a4, overlay="funding"),
        Config("B2", **a4, overlay="stable"),
        Config("B3", **a4, overlay="mvrv"),
        Config("C1", **c, top_n=5, tradable_only=True),
        Config("C1r", **c, top_n=5, tradable_only=False),
        Config("C2", **c, top_n=10, tradable_only=True),
        Config("C2r", **c, top_n=10, tradable_only=False),
    ]


def research_twin(cfg: Config) -> Config | None:
    if not cfg.top_n or not cfg.tradable_only:
        return None
    return next(c for c in grid() if c.top_n == cfg.top_n and c.buffer == cfg.buffer and not c.tradable_only)


# ---------------------------------------------------------------- 信号与仓位

def _tsmom(close: pd.Series, lb: tuple) -> pd.Series:
    return CT.signal(close, CT.Config(signal="tsmom", tsmom_lb=lb))


def overlay_mult(cfg: Config, ext: pd.DataFrame | None, index: pd.DatetimeIndex) -> pd.Series:
    """非价格叠加的乘数（1 或 cut）；外部数据滞后 1 天；第 t 行只依赖 ≤ t−1 的外部数据。"""
    one = pd.Series(1.0, index=index)
    if not cfg.overlay:
        return one
    e = ext.reindex(index.union(ext.index)).sort_index()
    if cfg.overlay == "funding":
        f = e["bfx_fusd_close"]
        cond = f.rolling(7, min_periods=5).mean() * 365 > cfg.funding_th
    elif cfg.overlay == "stable":
        tot = e["usdt_SplyCur"].add(e["usdc_SplyCur"], fill_value=0.0)
        tot = tot.where(e["usdt_SplyCur"].notna())
        cond = (tot / tot.shift(28) - 1 < 0) & (tot >= 1e8)
    elif cfg.overlay == "mvrv":
        cond = e["btc_CapMVRVCur"] > cfg.mvrv_th
    else:
        raise ValueError(cfg.overlay)
    cond = cond.fillna(False).astype(bool).shift(1, fill_value=False).reindex(index).fillna(False)
    return one.where(~cond, cfg.cut)


def members_daily(rank: pd.DataFrame, cols: list[str], index: pd.DatetimeIndex, n: int,
                  tradable_only: bool) -> pd.DataFrame:
    """第 t 天的币池 = 日期 ≤ t−1 的最近一次周快照里当时排名 ≤ n 的币（剔除稳定币后的排名）。"""
    r = rank.reindex(columns=cols)
    m = (r <= n)
    if tradable_only:
        m = m & pd.Series({c: c in ALPACA_SLUGS for c in cols})
    m = m.reindex(index.union(m.index)).sort_index().ffill().reindex(index)
    return m.shift(1).fillna(False).astype(bool)


def raw_targets(close: pd.DataFrame, cfg: Config, ext: pd.DataFrame | None = None,
                rank: pd.DataFrame | None = None) -> pd.DataFrame:
    """缓冲前的目标权重（日历日 × 币），Σw ≤ 1；第 t 行只依赖 ≤ t 的价格与 ≤ t−1 的外部数据/快照。"""
    if cfg.top_n:
        px = close.ffill(limit=7)
        cols = list(px.columns)
    else:
        cols = list(cfg.coins)
        px = close[cols]
    sig = pd.DataFrame({k: _tsmom(px[k], cfg.tsmom_lb) for k in cols}, index=px.index)
    if cfg.sizing == "vt":
        size = pd.DataFrame({k: (cfg.target_vol / CT.ewma_vol_c(px[k])).clip(upper=1.0) for k in cols},
                            index=px.index)
    else:
        size = pd.DataFrame(1.0, index=px.index, columns=cols).where(px.notna())
    if cfg.alloc == "equal":       # 与 crypto_trend.raw_targets 完全相同
        avail = sig.notna() & size.notna()
        n = avail.sum(axis=1).replace(0, np.nan)
        w = (sig * size * avail.astype(float).div(n, axis=0)).fillna(0.0)
    elif cfg.alloc == "pooled":
        raw = (sig * size).fillna(0.0)
        tot = raw.sum(axis=1)
        w = raw.div(tot.clip(lower=1.0), axis=0)
    elif cfg.alloc == "slots":
        mem = members_daily(rank, cols, px.index, cfg.top_n, cfg.tradable_only)
        w = (sig * size).fillna(0.0).where(mem, 0.0) / cfg.top_n
    else:
        raise ValueError(cfg.alloc)
    return w.mul(overlay_mult(cfg, ext, px.index), axis=0)


def simulate(close: pd.DataFrame, cfg: Config, cost_bps: float = 30.0, rf_annual_pct: pd.Series | None = None,
             ext: pd.DataFrame | None = None, rank: pd.DataFrame | None = None, lag: int = 0,
             start=None, end=None) -> dict:
    """与 crypto_trend.simulate 相同的逐日推进（漂移 → 缓冲带成交 → 成交后持仓赚 t+1+lag 日收益）。"""
    tgt_df = raw_targets(close, cfg, ext, rank)
    cols = list(tgt_df.columns)
    px = close[cols].ffill(limit=7) if cfg.top_n else close[cols]
    tgt = tgt_df.to_numpy()
    R = px.pct_change(fill_method=None).fillna(0.0).to_numpy()
    idx = px.index
    if rf_annual_pct is not None:
        rf = rf_annual_pct.reindex(idx.union(rf_annual_pct.index)).ffill().reindex(idx).fillna(0.0)
        rfd = ((1 + rf / 100.0) ** (1 / ANN_C) - 1).to_numpy()
    else:
        rfd = np.zeros(len(idx))
    T, K = len(idx), len(cols)
    held = np.zeros(K)
    W = np.zeros((T, K))
    turn = np.zeros(T)
    for i in range(T):
        if i > 0:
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


# ---------------------------------------------------------------- 一致性指标（新采用标准）

def rolling_windows(r: pd.Series, months: int = 24, final_partial: bool = False) -> pd.Series:
    """月末步进的 months 个月滚动累计收益。锚点 = 序列起点前一天（净值 1）及之后每个月末；
    窗口终点 = 锚点 + months 个月（月末）。final_partial=True 时另加一个以最后一天为终点的窗口。"""
    r = r.fillna(0.0)
    eq = (1 + r).cumprod()
    first = r.index[0] - pd.Timedelta(days=1)
    eq = pd.concat([pd.Series([1.0], index=[first]), eq])
    me = eq.index[eq.index.is_month_end]
    me = me[me >= first]
    out = {}
    for a in me:
        b = a + pd.offsets.MonthEnd(months)
        if b > eq.index[-1]:
            break
        out[b] = eq.loc[b] / eq.loc[a] - 1
    if final_partial:
        last = eq.index[-1]
        if last not in out:
            a = last - pd.DateOffset(months=months)
            a = eq.index[eq.index <= a][-1]
            out[last] = eq.loc[last] / eq.loc[a] - 1
    return pd.Series(out, dtype=float)


def calendar_years(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0.0)).groupby(r.index.year).prod() - 1


def dev_checks(r: pd.Series, k: int) -> dict:
    t = CT.tstat(r)
    roll = rolling_windows(r, 24)
    dd = CT.max_dd(r)
    return {"t值": t, "门槛": 2 + 0.1 * k, "过t门槛": bool(t > 2 + 0.1 * k),
            "24月窗口数": int(len(roll)), "最差24月": float(roll.min()), "最差24月终点": str(roll.idxmin().date()),
            "24月全为正": bool((roll > 0).all()), "最大回撤": dd, "回撤好于-70%": bool(dd > -0.70)}
