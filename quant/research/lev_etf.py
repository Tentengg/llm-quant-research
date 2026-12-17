"""研究方向 lev_etf：只做多的 3 倍杠杆 ETF 轮动（标的指数趋势过滤 + 波动率目标定杠杆）。

经济学依据：
1. 股票风险溢价真实存在，但账户不能融资（小额现金账户），杠杆 ETF 是唯一的杠杆来源；
   其隐含融资成本 ≈ 联邦基金利率 + 0.5% + 费率 0.95%（见 lev_etf_data 的核对），低于散户融资利率。
   受杠杆约束的投资者普遍去买高 Beta 资产而不是给指数加杠杆（Frazzini–Pedersen 2014），指数本身的夏普更高。
2. 每日重置杠杆 ETF 的长期增长率 ≈ L·(μ−r) + r − L²σ²/2 − 费用：波动拖累与 σ² 成正比。
   波动率高度聚集、可预测，而预期收益并不随波动同比例上升（Moreira–Muir 2017），
   所以"低波动时 3 倍、高波动时降杠杆"近似条件凯利（L* = (μ−r)/σ²），把波动拖累集中规避掉。
3. 指数跌破 200 日均线后收益低、波动高（Faber 2007；Gayed–Bilello 2016 "Leverage for the Long Run"），
   趋势过滤让我们躲开 2000–02、2008 这类持续数年的熊市——3 倍 ETF 在这类熊市里会归零。
   亏钱给我们的：熊市里死扛杠杆 ETF、高波动震荡里被波动拖累磨损的买入持有者。

开发期网格（看任何回测结果之前写定，k = 18）：
- 指数 index：SPX（UPRO）/ NDX（TQQQ）/ MIX（各半：UPRO + TQQQ，信号用 50/50 每日再平衡的混合指数）
- 目标波动 target_vol：20% / 30% / 40%
- 防守 defensive：cash（现金，按联邦基金利率计息）/ ust_trend（剩余资金买 TLT，前提是 TLT 全收益 > 其 200 日均线，否则现金）
固定（不调参）：
- 趋势：标的全收益指数收盘 > 200 日简单均线 → 1，否则 0。
- 预测波动：max(EWMA span 10, EWMA span 60) 的年化日收益标准差（快速降杠杆、慢速加杠杆，反映波动拖累的凸性）。
- 暴露 E = 趋势 × min(3, 目标波动 / 预测波动)；3 倍 ETF 权重 = E/3；剩余 1 − E/3 进防守资产。只做多，Σw ≤ 1。
- 调仓：每周第一个交易日收盘算信号，**下一个交易日收盘成交**（T+1 收盘，比项目默认的次日开盘更保守，
  且不依赖 2005 年以前不可靠的指数开盘价）；单个品种权重变化 < 5% 净值不交易。
- 成本：5bp/边（另报 10bp）；SEC 卖出规费照引擎默认。
选择规则（事先定好）：开发期 1987-01-01 – 2019-12-31、5bp、T+1 收盘成交下，
  满足 (a) 所有滚动 36 个月（按月滑动）净收益 > 0 且 (c) 最大回撤 > −70% 的配置中，年化收益最高者（并列看 t 值）。
  开发期门槛：定稿配置日收益 t 值 > 2 + 0.1 × 18 = 3.8。没有配置满足 (a)(c) 则停止，不跑留出期。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ANN = 252
LETF_OF = {"SPX": {"SPX3": 1.0}, "NDX": {"NDX3": 1.0}, "MIX": {"SPX3": 0.5, "NDX3": 0.5}}
ASSETS = ["SPX3", "NDX3", "UST1"]


@dataclass(frozen=True)
class Config:
    index: str = "SPX"            # SPX / NDX / MIX
    target_vol: float = 0.30
    defensive: str = "cash"       # cash / ust_trend
    sma_n: int = 200
    vol_spans: tuple = (10, 60)
    lmax: float = 3.0
    freq: str = "W"               # W（定稿网格）/ M / D（只作稳健性）
    weekday: int = 0              # 每周第几个交易日出信号（0 = 第一个；只作择时运气检验）
    trend: bool = True            # False = 只做波动率目标（消融）
    vol_target: bool = True       # False = 趋势开就满 3 倍（消融，类似 Gayed–Bilello）

    @property
    def name(self) -> str:
        s = f"{self.index}|tv{int(round(self.target_vol * 100))}|{self.defensive}"
        if self.freq != "W":
            s += f"|{self.freq}"
        if self.weekday:
            s += f"|wd{self.weekday}"
        if not self.trend:
            s += "|无趋势"
        if not self.vol_target:
            s += "|无波动目标"
        return s


def grid() -> list[Config]:
    return [Config(index=i, target_vol=tv, defensive=d)
            for i in ["SPX", "NDX", "MIX"] for tv in [0.20, 0.30, 0.40] for d in ["cash", "ust_trend"]]


# ----------------------------------------------------------------------------- 信号
def index_returns(rets: pd.DataFrame, index: str) -> pd.Series:
    """信号用的标的日收益：SPX1 / NDX1 / 两者 50/50（每日再平衡）。"""
    if index == "SPX":
        return rets["SPX1"]
    if index == "NDX":
        return rets["NDX1"]
    if index == "MIX":
        return 0.5 * rets["SPX1"] + 0.5 * rets["NDX1"]      # 任一缺失 → NaN
    raise ValueError(index)


def level(r: pd.Series) -> pd.Series:
    """收益 → 净值；第一笔有效收益之前为 NaN，之后的缺失按 0 收益处理。"""
    first = r.first_valid_index()
    if first is None:
        return pd.Series(np.nan, index=r.index)
    rr = r.loc[first:].fillna(0.0)
    return (1 + rr).cumprod().reindex(r.index)


def trend_on(lv: pd.Series, n: int) -> pd.Series:
    ma = lv.rolling(n, min_periods=n).mean()
    return (lv > ma).astype(float).where(ma.notna() & lv.notna())


def vol_forecast(r: pd.Series, spans: tuple) -> pd.Series:
    vols = [r.ewm(span=s, min_periods=s).std() * np.sqrt(ANN) for s in spans]
    return pd.concat(vols, axis=1).max(axis=1, skipna=False)


def exposure(rets: pd.DataFrame, cfg: Config) -> pd.Series:
    """目标股票暴露（指数倍数，0–lmax）；第 t 行只用 ≤t 的收益。数据不足 → 0。"""
    r = index_returns(rets, cfg.index)
    tr = trend_on(level(r), cfg.sma_n) if cfg.trend else pd.Series(1.0, index=r.index).where(r.notna())
    if cfg.vol_target:
        lev = (cfg.target_vol / vol_forecast(r, cfg.vol_spans)).clip(upper=cfg.lmax)
    else:
        lev = pd.Series(cfg.lmax, index=r.index)
    return (tr * lev).fillna(0.0).rename("E")


def target_weights(rets: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """逐日目标权重（列 SPX3/NDX3/UST1），第 t 行只依赖 ≤t 的数据。Σw ≤ 1，全部 ≥ 0。"""
    E = exposure(rets, cfg)
    w = pd.DataFrame(0.0, index=rets.index, columns=ASSETS)
    for a, share in LETF_OF[cfg.index].items():
        w[a] = share * E / 3.0
    if cfg.defensive == "ust_trend":
        ut = trend_on(level(rets["UST1"]), cfg.sma_n).fillna(0.0)
        w["UST1"] = (1.0 - w[["SPX3", "NDX3"]].sum(axis=1)).clip(lower=0.0) * ut
    elif cfg.defensive != "cash":
        raise ValueError(cfg.defensive)
    return w


def signal_days(index: pd.DatetimeIndex, freq: str, weekday: int = 0) -> pd.Series:
    """出信号的日子。W：每周第 weekday 个交易日（只看本周已经过去的交易日，截断安全）；M：每月第一个交易日；D：每天。"""
    if freq == "D":
        return pd.Series(True, index=index)
    if freq == "M":
        key = pd.Series(index.year * 100 + index.month, index=index)
        return key.ne(key.shift(1))
    if freq == "W":
        iso = index.isocalendar()
        key = pd.Series(iso["year"].to_numpy() * 100 + iso["week"].to_numpy(), index=index)
        nth = key.groupby(key).cumcount()          # 本周第几个交易日（0 起）
        return pd.Series(nth.to_numpy() == weekday, index=index)
    raise ValueError(freq)


def exec_schedule(tw: pd.DataFrame, cfg: Config, lag: int = 1) -> pd.DataFrame:
    """把信号日的目标权重放到成交日（信号日之后第 lag 个交易日，lag=0 即当天收盘）。超出数据末尾的丢弃。"""
    cal = tw.index
    sig = signal_days(cal, cfg.freq, cfg.weekday)
    rows = tw[sig.to_numpy()]
    pos = cal.get_indexer(rows.index) + lag
    keep = pos < len(cal)
    out = rows[keep].copy()
    out.index = cal[pos[keep]]
    return out


def run(px: pd.DataFrame, rets: pd.DataFrame, rf_pct: pd.Series, cfg: Config, start, end,
        cost_bps: float = 5.0, lag: int = 1, threshold: float = 0.05):
    """用共享回测引擎（收盘成交模式）跑一个配置。px 为资产价格（SPX3/NDX3/UST1），收盘 = 开盘（不用开盘价）。"""
    from quant.backtest.engine import CostModel, run_backtest
    tw = target_weights(rets, cfg)
    sched = exec_schedule(tw, cfg, lag)
    cm = CostModel(slippage_bps=cost_bps)
    p = px[ASSETS]
    return run_backtest(sched, p, p, rf_annual_pct=rf_pct, costs=cm, execution="close",
                        rebalance_threshold=threshold, start=start, end=end)


# ----------------------------------------------------------------------------- 指标
def tstat(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))) if len(r) > 2 and r.std(ddof=1) > 0 else np.nan


def max_dd(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax().clip(lower=1.0) - 1).min())


def cagr(r: pd.Series) -> float:
    r = r.dropna()
    yrs = len(r) / ANN
    return float((1 + r).prod() ** (1 / yrs) - 1) if yrs > 0 else np.nan


def monthly(r: pd.Series) -> pd.Series:
    m = (1 + r.fillna(0)).groupby([r.index.year, r.index.month]).prod() - 1
    m.index = pd.PeriodIndex([pd.Period(year=y, month=mo, freq="M") for y, mo in m.index], freq="M")
    return m


def rolling_36m(r: pd.Series, months: int = 36) -> pd.Series:
    """按月滑动的 36 个月累计收益（索引 = 窗口最后一个月）。首尾月份可能不完整，按实际数据计算。"""
    lg = np.log1p(monthly(r))
    return np.expm1(lg.rolling(months).sum()).dropna()


def calendar_years(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).groupby(r.index.year).prod() - 1


def orders_per_year(W: pd.DataFrame, px: pd.DataFrame, tol: float = 0.01) -> float:
    """每年下单笔数（某品种某天成交算一笔）：成交后权重 vs 前一天权重按当日收益漂移后的权重。
    引擎的单品种不交易阈值是 5% 净值，成本归一造成的偏差 < 0.1%，用 1% 作判断阈值。"""
    if len(W) < 2:
        return 0.0
    R = px[W.columns].pct_change(fill_method=None).reindex(W.index).fillna(0.0).to_numpy()
    w = W.to_numpy()
    a = w[:-1] * (1 + R[1:])
    nav = a.sum(axis=1) + (1 - w[:-1].sum(axis=1))
    pre = a / nav[:, None]
    n = int((np.abs(w[1:] - pre) > tol).sum()) + int((np.abs(w[0]) > tol).sum())
    return n / (len(W) / ANN)


def stats(res_or_r, rf_daily: pd.Series, bench: pd.Series | None = None, s=None, e=None,
          px: pd.DataFrame | None = None) -> dict:
    """主要指标（交易日 252 年化）。res_or_r 可以是 BacktestResult 或日收益序列。"""
    is_res = hasattr(res_or_r, "returns")
    r = (res_or_r.returns if is_res else res_or_r).loc[s:e].dropna()
    rf = rf_daily.reindex(r.index).fillna(0.0)
    ex = r - rf
    roll = rolling_36m(r)
    out = {"区间": f"{r.index[0].date()}–{r.index[-1].date()}", "年化收益": cagr(r),
           "年化波动": float(r.std(ddof=1) * np.sqrt(ANN)),
           "夏普": float(ex.mean() / ex.std(ddof=1) * np.sqrt(ANN)) if ex.std(ddof=1) > 0 else np.nan,
           "t值(日均)": tstat(r), "t值(超额日均)": tstat(ex), "最大回撤": max_dd(r),
           "最差36个月": float(roll.min()) if len(roll) else np.nan,
           "36个月为正比例": float((roll > 0).mean()) if len(roll) else np.nan,
           "36个月窗口数": int(len(roll)), "区间收益": float((1 + r).prod() - 1)}
    yrs = calendar_years(r)
    out["正收益年份"] = f"{int((yrs > 0).sum())}/{len(yrs)}"
    if is_res:
        sl = slice(r.index[0], r.index[-1])
        out["年化换手(单边)"] = float(res_or_r.turnover.loc[sl].mean() * ANN)
        g = res_or_r.gross_returns.loc[sl]
        out["成本拖累(年化)"] = cagr(g) - out["年化收益"]
        W = res_or_r.weights.loc[sl]
        out["平均股票暴露(倍)"] = float(3 * W[["SPX3", "NDX3"]].sum(axis=1).mean())
        out["平均TLT权重"] = float(W["UST1"].mean()) if "UST1" in W else 0.0
        out["空仓(现金)天数占比"] = float((W.sum(axis=1) < 0.02).mean())
        if px is not None:
            out["下单笔数/年"] = orders_per_year(W, px)
    if bench is not None:
        b = bench.reindex(r.index)
        ok = b.notna()
        cov = np.cov(r[ok], b[ok])
        out["Beta(对SPY)"] = float(cov[0, 1] / cov[1, 1])
        out["相关(对SPY)"] = float(np.corrcoef(r[ok], b[ok])[0, 1])
    return out


def window_returns(r: pd.Series, windows: dict) -> dict:
    out = {}
    for k, (s, e) in windows.items():
        x = r.loc[s:e]
        if len(x) and x.index[0] <= pd.Timestamp(s) + pd.Timedelta(days=7) and x.index[-1] >= pd.Timestamp(e) - pd.Timedelta(days=7):
            out[k] = {"区间收益": float((1 + x).prod() - 1), "最大回撤": max_dd(x)}
    return out
