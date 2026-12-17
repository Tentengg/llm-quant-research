"""指数 ETF 日内/隔夜规律：两个独立假设的信号与日收益计算（不依赖通用回测引擎）。

假设 1 —— 日内动量（Gao, Han, Li & Zhou 2018）：
    r1  = 前收盘 → 10:00 的收益（含隔夜；前收盘按除息调整到当天的原始价格口径）
    r12 = 15:00 → 15:30 的收益（第 12 个半小时）
    第 t 天 15:30 根据信号定方向，在 15:30 那根分钟线的收盘价（≈15:31）进场，按官方收盘价（MOC）平仓。
    第 t 天的信号只用 15:30 以前的分钟线和 t−1 及以前的日线（见 tests/test_research_intraday.py 截断测试）。

假设 2 —— 隔夜收益效应（Cliff, Cooper & Gulen 2008；Lou, Polk & Skouras 2019）：
    隔夜 = 前收盘 → 今开盘（复权）；日内 = 今开盘 → 今收盘。
    隔夜仓位 on[t]（t−1 收盘买入、t 开盘卖出）与日内仓位 id[t]（t 开盘到 t 收盘）都只用 t−1 收盘及以前的信息决定。

无风险利率约定：利息按"日终余额"计——收盘后持有现金的部分获得当天 rf，收盘后持有 ETF 的部分没有 rf。
成本：每边 c（默认 2bp），按成交的资金比例收取。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ============================================================== 交易日历（事前可知）
def early_close_days(dates) -> set:
    """NYSE 13:00 提前收盘日（规则：7/3 若为工作日且 7/4 不是周一/周六日以外的休市日；感恩节次日；12/24 工作日）。"""
    out = set()
    for d in pd.DatetimeIndex(dates):
        if d.month == 11 and d.day_of_week == 4 and 23 <= d.day <= 29:      # 感恩节（第 4 个周四）次日
            out.add(d.normalize())
        if d.month == 12 and d.day == 24 and d.day_of_week < 5:
            out.add(d.normalize())
        if d.month == 7 and d.day == 3 and d.day_of_week < 4:               # 7/3 周一至周四（7/4 为周二至周五）
            out.add(d.normalize())
    return out


def session_times(day: pd.Timestamp, early: set) -> dict:
    """返回当天关键时间点（美东 naive）。提前收盘日整体平移：收盘 13:00，"最后半小时" 12:30–13:00。"""
    d = pd.Timestamp(day).normalize()
    close = d + pd.Timedelta(hours=13) if d in early else d + pd.Timedelta(hours=16)
    return {"t10": d + pd.Timedelta(hours=10), "entry": close - pd.Timedelta(minutes=30),
            "t_m60": close - pd.Timedelta(minutes=60), "sclose": close}


# ============================================================== 假设 1：分钟线特征
def intraday_features(bars: pd.DataFrame, close_raw: pd.DataFrame, adj_close: pd.DataFrame,
                      early: set | None = None) -> pd.DataFrame:
    """每个 (date, symbol) 一行。只用：当天 entry 时刻（15:30）以前开始的分钟线 + 前一日日线。
    另外给出 entry 价格（15:30 那根分钟线的收盘价）与 r_last（entry → 官方收盘），后者是"结果"不是信号。

    bars: symbol, timestamp(美东 naive, 分钟线开始时间), open, close, volume
    close_raw / adj_close: 日期 × 代码（原始收盘价 / 复权收盘价）
    """
    b = bars.copy()
    b["date"] = b["timestamp"].dt.normalize()
    dates = pd.DatetimeIndex(sorted(b["date"].unique()))
    early = early_close_days(dates) if early is None else early
    sess = {d: session_times(d, early) for d in dates}
    f = adj_close / close_raw                                   # 复权因子
    prev_adj = (close_raw.shift(1) * f.shift(1) / f)            # 前收盘，折算到当天原始价格口径（除息调整）
    rows = []
    for (sym, d), g in b.groupby(["symbol", "date"], sort=True):
        g = g.sort_values("timestamp")
        s = sess[d]
        pre = g[g["timestamp"] < s["entry"]]                    # 信号只能用这些
        first = pre[pre["timestamp"] < s["t10"]]
        if len(first) < 5 or sym not in prev_adj.columns or d not in prev_adj.index:
            continue
        p10 = first["close"].iloc[-1]
        pc = prev_adj.at[d, sym]
        h12 = pre[pre["timestamp"] >= s["t_m60"]]
        p_m60 = pre[pre["timestamp"] < s["t_m60"]]["close"]
        p_1530 = pre["close"].iloc[-1]
        lr = np.log(first["close"]).diff().dropna()
        lr_all = np.log(pre["close"]).diff().dropna()
        ent = g[g["timestamp"] >= s["entry"]]
        entry_px = ent["close"].iloc[0] if len(ent) else np.nan
        cl = close_raw.at[d, sym] if d in close_raw.index else np.nan
        rows.append({"date": d, "symbol": sym, "r1": p10 / pc - 1 if pc > 0 else np.nan,
                     "r_on": first["open"].iloc[0] / pc - 1 if pc > 0 else np.nan,
                     "r12": p_1530 / p_m60.iloc[-1] - 1 if len(p_m60) and len(h12) else np.nan,
                     "r_mid": p_1530 / p10 - 1,
                     "vol1": float(first["volume"].sum()), "rv1": float(np.sqrt((lr ** 2).sum())),
                     "rv_day": float(np.sqrt((lr_all ** 2).sum())),
                     "entry_px": entry_px, "close_px": cl,
                     "r_last": cl / entry_px - 1 if entry_px > 0 else np.nan,
                     "early": d in early})
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


@dataclass(frozen=True)
class MomConfig:
    """日内动量配置。filter: all | highvol | highvolume | macro | big | agree12。side: ls（多空）| long（只做多）"""
    syms: tuple = ("SPY",)
    filter: str = "all"
    side: str = "ls"
    signal: str = "r1"          # r1 | r1+r12（两者同号才交易，等价于 filter=agree12）
    lookback: int = 20          # 条件变量的滚动窗口（只用过去，不含当天）


def macro_days(dates) -> set:
    """宏观公告日：FOMC 议息声明日 + 非农就业报告日（近似为每月第一个周五）。"""
    from quant.research.calendar_effects import FOMC_SCHEDULED
    d = pd.DatetimeIndex(dates)
    nfp = d[(d.day_of_week == 4) & (d.day <= 7)]
    return set(pd.DatetimeIndex(FOMC_SCHEDULED)) | set(nfp)


def mom_positions(feat: pd.DataFrame, cfg: MomConfig) -> pd.DataFrame:
    """日期 × 代码 的最后半小时仓位（+1/−1/0）。条件变量的阈值只用之前的交易日（shift(1) 滚动）。"""
    out = {}
    for sym in cfg.syms:
        x = feat.xs(sym, level="symbol").sort_index()
        sig = np.sign(x["r1"]).fillna(0.0)
        if cfg.filter == "agree12" or cfg.signal == "r1+r12":
            sig = sig.where(np.sign(x["r12"]) == sig, 0.0)
        if cfg.filter == "highvol":
            thr = x["rv1"].rolling(cfg.lookback, min_periods=cfg.lookback).median().shift(1)
            sig = sig.where(x["rv1"] > thr, 0.0)
        elif cfg.filter == "highvolume":
            thr = x["vol1"].rolling(cfg.lookback, min_periods=cfg.lookback).mean().shift(1)
            sig = sig.where(x["vol1"] > thr, 0.0)
        elif cfg.filter == "macro":
            sig = sig.where(x.index.isin(list(macro_days(x.index))), 0.0)
        elif cfg.filter == "big":
            thr = x["r1"].abs().rolling(cfg.lookback, min_periods=cfg.lookback).median().shift(1)
            sig = sig.where(x["r1"].abs() > thr, 0.0)
        if cfg.side == "long":
            sig = sig.clip(lower=0.0)
        out[sym] = sig
    return pd.DataFrame(out).fillna(0.0)


def mom_returns(feat: pd.DataFrame, pos: pd.DataFrame, rf_daily: pd.Series, cost_bps: float = 2.0) -> dict:
    """等权分配到 cfg.syms：每个代码 1/n 资金，最后半小时持有 pos，其余时间现金（日终现金 → 全天 rf）。"""
    n = pos.shape[1]
    rl = pd.DataFrame({s: feat.xs(s, level="symbol")["r_last"] for s in pos.columns}).reindex(pos.index)
    pos = pos.where(rl.notna(), 0.0)                 # 缺进场/收盘价（极少）视为没成交
    rl = rl.fillna(0.0)
    gross_x = (pos * rl).sum(axis=1) / n
    cost = 2 * cost_bps / 1e4 * pos.abs().sum(axis=1) / n
    rf = rf_daily.reindex(pos.index).fillna(0.0)
    return {"net": rf + gross_x - cost, "gross": rf + gross_x, "excess_net": gross_x - cost,
            "turnover": 2 * pos.abs().sum(axis=1) / n}


# ============================================================== 假设 2：隔夜 / 日内
def on_id_returns(open_: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """复权口径：隔夜 = open[t]/close[t−1] − 1；日内 = close[t]/open[t] − 1。"""
    return open_ / close.shift(1) - 1, close / open_ - 1


@dataclass(frozen=True)
class OnConfig:
    """隔夜策略配置。
    mode:
      overnight   只持有隔夜（每天收盘买、开盘卖）
      vix_switch  平时一直持有；前一日 VIX 收盘 > 阈值（过去 252 日分位）时只持有隔夜
      trend       SPY 收盘 > 200 日均线时一直持有；否则只持有隔夜
      reversal    只在当天日内收益 < 0 时持有当晚隔夜（Akbas 等 2022 隔夜-日内反转）。
                  注意：用当天收盘价算日内收益再按收盘成交，实盘只能用 15:50 左右的价格近似（MOC 截止），有轻微前视。
    """
    weights: dict = field(default_factory=lambda: {"SPY": 1.0})
    mode: str = "overnight"
    q: float = 0.8              # vix_switch 的分位阈值

    def __hash__(self):
        return hash((tuple(sorted(self.weights.items())), self.mode, self.q))


def on_positions(close: pd.DataFrame, open_: pd.DataFrame, cfg: OnConfig, vix: pd.Series | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (on, id)：on[t] = t−1 收盘到 t 开盘的持仓，id[t] = t 开盘到收盘的持仓。只用 t−1 收盘及以前的数据。"""
    syms = list(cfg.weights)
    w = pd.Series(cfg.weights)
    idx = close.index
    one = pd.DataFrame(1.0, index=idx, columns=syms) * w
    zero = one * 0.0
    if cfg.mode == "overnight":
        return one, zero
    if cfg.mode == "vix_switch":
        thr = vix.rolling(252, min_periods=126).quantile(cfg.q)
        hi = (vix > thr).shift(1, fill_value=False).reindex(idx).fillna(False)        # 用 t−1 收盘的 VIX
        idp = one.mul(~hi, axis=0)
        return one, idp
    if cfg.mode == "trend":
        spy = close["SPY"]
        up = (spy > spy.rolling(200, min_periods=200).mean()).shift(1, fill_value=False).reindex(idx).fillna(False)
        return one, one.mul(up, axis=0)
    if cfg.mode == "reversal":
        intra = (close / open_ - 1)[syms]
        hold = (intra < 0).shift(1, fill_value=False).astype(float)                    # t−1 日内收益 < 0 → t−1 收盘买入
        return hold * w, zero
    raise ValueError(cfg.mode)


def on_strategy_returns(on: pd.DataFrame, idp: pd.DataFrame, r_on: pd.DataFrame, r_id: pd.DataFrame,
                        rf_daily: pd.Series, cost_bps: float = 2.0) -> dict:
    """日收益：先隔夜（未投资部分按日终余额拿 rf），再日内；成交量 = 开盘 |id−on| + 收盘 |on[t+1]−id[t]|。"""
    rf = rf_daily.reindex(on.index).fillna(0.0)
    a = (on * r_on[on.columns].fillna(0.0)).sum(axis=1)
    b = (idp * r_id[idp.columns].fillna(0.0)).sum(axis=1)
    cash_eod_prev = 1.0 - on.sum(axis=1)
    gross = (1 + a + cash_eod_prev * rf) * (1 + b) - 1
    t_open = (idp - on).abs().sum(axis=1)
    t_close = (on.shift(-1) - idp).abs().sum(axis=1).fillna(0.0)        # 当天收盘为明晚隔夜调仓（计入当天）
    turn = t_open + t_close
    net = gross - cost_bps / 1e4 * turn
    return {"net": net, "gross": gross, "turnover": turn}


# ============================================================== 统计
def tstat(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")


def nw_tstat(x: pd.Series, lags: int = 5) -> float:
    """Newey-West t 值（均值）。"""
    x = x.dropna().to_numpy()
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))
