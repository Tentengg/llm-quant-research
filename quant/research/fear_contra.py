"""fear_contra：新闻恐慌飙升后逆向加杠杆（"在炮声中买入"）。

思路：战争、政治危机、政策冲击、市场恐慌时，情绪化抛售和被动减仓把价格压到合理价值以下，预期风险溢价上升；
只做多的投资者在恐慌"见顶回落"之后加仓（2–3 倍 ETF），赚的是提供流动性的补偿。恐慌还在上升时不接飞刀（现金）。

恐慌来源（每个都转成"越大越恐慌"的序列 f，按观测日期）：
- EPU：经济政策不确定性日度指数，f = log(1+EPU)
- GPR：地缘政治风险日度指数（GPRD），f = log(1+GPR)
- NEWS：旧金山联储每日新闻情绪，f = −情绪（经济新闻悲观度）
- VIX：市场隐含波动率（对照组，不是新闻），f = log(VIX)
- COMBO：EPU、GPR、NEWS 三者的并集（任何一种新闻恐慌）

状态（每个交易日 t 收盘后计算，新闻指数只用观测日期 ≤ 交易日 t−lag 的值）：
- f7、f30 = 最近 7 / 30 个日历日的均值；pct = f30 在过去 756 个交易日（至少 252）里的分位数（只用过去，尺度无关）
- 恐慌升高 E = pct ≥ 0.8 且 标普 500 价格指数比过去 252 个交易日最高收盘低 ≥ 5%（恐慌确实造成了抛售）
- R（恐慌升高且仍在上升，f7 > f30）→ 敞口 x_rise（默认 0 = 现金）
- F（恐慌升高但已回落，f7 ≤ f30）→ 敞口 lev（2 = SSO，3 = UPRO）
- 其他 N → 1 倍 SPY
COMBO：E = 任一来源 pct ≥ 0.8（且回撤条件）；R = 任一"已升高"的来源仍在上升；否则 F。

执行：t 日收盘后算信号，t+1 日收盘成交（保守：给发布/下单留一整天），t+2 日起承担新仓位的收益。
始终 100% 持有一个品种或现金：只做多、Σw ≤ 1、不用保证金（杠杆来自杠杆 ETF 本身）。
成本：按 |Δw| 收，杠杆 ETF 5bp/边，SPY 2bp/边（另报 5bp）。现金按 3 个月国债收益率按日历天数计息。

合成杠杆序列（真实 ETF 上市前）：r_L = L×r_TR − (L−1)×(T-bill+0.5%)×Δ天/365 − 0.95%×Δ天/365；
SPY 上市前 = 标普全收益 − 0.0945%×Δ天/365。标普全收益：^SP500TR（1988-01-05 起），之前 ^GSPC + 3.6%/年股息近似
（Yahoo 的 VFINX 1985–86 年复权收益明显偏低 → 不用）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quant.backtest import metrics as M

NEWS_SOURCES = ("EPU", "GPR", "NEWS")
SOURCES = ("EPU", "GPR", "NEWS", "COMBO", "VIX")
ASSETS = ("SPY1", "SPX2", "SPX3")          # 1× SPY、2×（SSO）、3×（UPRO）
REAL = {"SPY1": "SPY", "SPX2": "SSO", "SPX3": "UPRO"}
SPY_ER, LEV_ER, LEV_SPREAD, GSPC_DIV = 0.000945, 0.0095, 0.005, 0.036
TR_START = pd.Timestamp("1988-01-05")      # ^SP500TR 第一笔日收益


@dataclass(frozen=True)
class Config:
    source: str = "COMBO"
    lev: int = 3                 # F 状态的杠杆倍数（2 或 3）
    x_rise: float = 0.0          # R 状态的敞口（0 = 现金，1 = SPY）
    lag: int = 5                 # 新闻指数发布滞后（交易日）；VIX 是当日收盘行情，滞后恒为 0
    short: str = "7D"
    long: str = "30D"
    window: int = 756
    min_obs: int = 252
    thresh: float = 0.8
    dd: float = -0.05
    dd_window: int = 252

    @property
    def name(self) -> str:
        r = "现金" if self.x_rise == 0 else f"{self.x_rise:g}x"
        return f"{self.source}|F{self.lev}x|R{r}|lag{self.lag if self.source != 'VIX' else 0}"


def grid() -> list[Config]:
    """开发期网格（事先定好）：5 个来源 × F 状态杠杆 {2, 3}，R 状态固定为现金，其余参数固定。"""
    return [Config(source=s, lev=l) for s in SOURCES for l in (2, 3)]


# ----------------------------------------------------------------------------- 恐慌序列
def fear_obs(data: dict, source: str) -> pd.Series:
    """按观测日期的恐慌序列（越大越恐慌）。"""
    idx = data["idx"]
    if source == "EPU":
        return np.log1p(idx["EPU"].astype(float)).rename("EPU")
    if source == "GPR":
        return np.log1p(idx["GPRD"].astype(float)).rename("GPR")
    if source == "NEWS":
        return (-idx["NEWS_SENT"].astype(float)).rename("NEWS")
    if source == "VIX":
        return np.log(data["close"]["^VIX"].dropna().astype(float)).rename("VIX")
    raise ValueError(source)


def smooth(f: pd.Series, window: str) -> pd.Series:
    """日历天数的尾部均值（只用观测日期 ≤ d 的值）。"""
    f = f.dropna().sort_index()
    minp = 3 if window == "7D" else 15
    return f.rolling(window, min_periods=minp).mean()


def to_trading(s: pd.Series, cal: pd.DatetimeIndex, lag: int) -> pd.Series:
    """把按观测日期的序列对齐到交易日历：观测日 d 先映射到 ≥ d 的第一个交易日，再往后推 lag 个交易日才可用。
    同一交易日可用多个观测时取最新的一个；之后前值填充。"""
    s = s.dropna()
    pos = cal.searchsorted(s.index, side="left") + lag
    ok = pos < len(cal)
    out = pd.Series(s.to_numpy()[ok], index=cal[pos[ok]])
    out = out[~out.index.duplicated(keep="last")]
    return out.reindex(cal).ffill()


def source_parts(data: dict, source: str, cfg: Config, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """单一来源在交易日历上的 f7、f30、pct（分位数）。"""
    f = fear_obs(data, source)
    lag = 0 if source == "VIX" else cfg.lag
    f7 = to_trading(smooth(f, cfg.short), cal, lag)
    f30 = to_trading(smooth(f, cfg.long), cal, lag)
    pct = f30.rolling(cfg.window, min_periods=cfg.min_obs).rank(pct=True)
    return pd.DataFrame({"f7": f7, "f30": f30, "pct": pct})


def drawdown_252(close: pd.Series, window: int = 252) -> pd.Series:
    """标普 500 价格指数相对过去 window 个交易日最高收盘的回撤（含当天）。"""
    c = close.dropna()
    return (c / c.rolling(window, min_periods=window).max() - 1).reindex(close.index)


def states(data: dict, cfg: Config) -> pd.Series:
    """每个交易日收盘后的状态：'N' / 'R' / 'F'；输入不全时为 NaN。"""
    close = data["close"]
    cal = close.index
    dd = drawdown_252(close["^GSPC"], cfg.dd_window)
    srcs = NEWS_SOURCES if cfg.source == "COMBO" else (cfg.source,)
    parts = {s: source_parts(data, s, cfg, cal) for s in srcs}
    valid = dd.notna()
    elev_any = pd.Series(False, index=cal)
    rise_any = pd.Series(False, index=cal)
    for s, p in parts.items():
        valid &= p["pct"].notna() & p["f7"].notna()
        el = p["pct"] >= cfg.thresh
        elev_any |= el
        rise_any |= el & (p["f7"] > p["f30"])
    e = elev_any & (dd <= cfg.dd)
    st = pd.Series(np.where(e & rise_any, "R", np.where(e, "F", "N")), index=cal, dtype=object)
    st[~valid] = np.nan
    return st


def target_weights(st: pd.Series, cfg: Config) -> pd.DataFrame:
    """状态 → 目标权重（100% 持有一个品种或现金）。NaN 状态行保持 NaN（不交易、不开始）。"""
    w = pd.DataFrame(0.0, index=st.index, columns=list(ASSETS))
    w.loc[st == "N", "SPY1"] = 1.0
    if cfg.x_rise > 0:
        w.loc[st == "R", "SPY1"] = float(cfg.x_rise)
    w.loc[st == "F", "SPX3" if cfg.lev == 3 else "SPX2"] = 1.0
    w[st.isna()] = np.nan
    return w


# ----------------------------------------------------------------------------- 资产收益
def asset_returns(data: dict, real: bool = True) -> pd.DataFrame:
    """交易日历上的日收益：TR（标普全收益）、SPY1、SPX2、SPX3、CASH、QQQ（基准）。
    real=False 时全部用合成序列（用于核对）。第一天为 NaN。"""
    close = data["close"]
    cal = close.index
    days = pd.Series(cal, index=cal).diff().dt.days
    ret = close.pct_change(fill_method=None)
    gspc = ret["^GSPC"] + GSPC_DIV / 252
    tr = ret["^SP500TR"].where(cal >= TR_START, gspc.where(cal < TR_START))
    tb = data["tb"].reindex(data["tb"].index.union(cal)).ffill().reindex(cal).shift(1) / 100.0  # 前一交易日已知利率
    cash = tb * days / 365
    out = {"TR": tr, "CASH": cash}
    syn = {"SPY1": tr - SPY_ER * days / 365}
    for L, a in ((2, "SPX2"), (3, "SPX3")):
        syn[a] = L * tr - (L - 1) * (tb + LEV_SPREAD) * days / 365 - LEV_ER * days / 365
    for a, s in syn.items():
        rr = ret[REAL[a]] if (real and REAL[a] in ret) else pd.Series(np.nan, index=cal)
        out[a] = rr.where(rr.notna(), s)
    q = ret["QQQ"] if "QQQ" in ret else pd.Series(np.nan, index=cal)
    out["QQQ"] = q.where(q.notna(), ret["^NDX"].where(cal < pd.Timestamp("1999-03-11")))  # 1999 前用 ^NDX 价格（不含股息，保守）
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- 回测
def simulate(w_target: pd.DataFrame, rets: pd.DataFrame, cost_spy_bps: float = 2.0, cost_lev_bps: float = 5.0,
             start=None, end=None) -> dict:
    """t 日的目标在 t+1 日收盘成交：w_exec(d) = w_target(d−1)（d 日收盘后持有的权重）。
    d 日收益 = Σ w_exec(d−1)·r(d) + (1 − Σ w_exec(d−1))·r_cash(d) − Σ|w_exec(d) − w_exec(d−1)|·成本。
    回测从 start（且目标权重有效）之后开始，起点当天按 start 前一天的目标建仓。"""
    cal = rets.index
    tw = w_target.reindex(cal)
    w_exec = tw.shift(1)
    if start is not None:
        cal = cal[cal >= pd.Timestamp(start)]
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end)]
    first = w_exec.loc[cal].dropna(how="any").index.min()
    cal = cal[cal >= first]
    W = w_exec.loc[cal].ffill().fillna(0.0)
    c = pd.Series({"SPY1": cost_spy_bps, "SPX2": cost_lev_bps, "SPX3": cost_lev_bps}) / 1e4
    R = rets.loc[cal, list(ASSETS)].fillna(0.0)
    Wprev = W.shift(1)
    Wprev.iloc[0] = 0.0                                   # 起点之前空仓：第一天收盘建仓、付成本
    gross = (Wprev * R).sum(axis=1) + (1 - Wprev.sum(axis=1)) * rets.loc[cal, "CASH"].fillna(0.0)
    dw = (W - Wprev).abs()
    cost = (dw * c).sum(axis=1)
    net = (1 + gross) * (1 - cost) - 1
    return {"returns": net.rename("ret"), "gross": gross.rename("gross"), "weights": W, "turnover": dw.sum(axis=1),
            "cost": cost, "exposure": (W * pd.Series({"SPY1": 1.0, "SPX2": 2.0, "SPX3": 3.0})).sum(axis=1)}


def run(data: dict, cfg: Config, start=None, end=None, cost_spy_bps: float = 2.0, cost_lev_bps: float = 5.0) -> dict:
    st = states(data, cfg)
    tw = target_weights(st, cfg)
    rets = asset_returns(data)
    res = simulate(tw, rets, cost_spy_bps, cost_lev_bps, start, end)
    res["states"] = st.reindex(res["returns"].index)
    res["states_raw"] = st
    res["rets"] = rets
    return res


def first_valid(data: dict, cfg: Config) -> pd.Timestamp:
    st = states(data, cfg)
    return st.dropna().index.min()


# ----------------------------------------------------------------------------- 指标
def tstat(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))) if len(r) > 2 and r.std() > 0 else np.nan


def rolling_36m(r: pd.Series, months: int = 36) -> pd.Series:
    """月末净值上的滚动 36 个月收益（起点净值 = 1 也算一个点）。索引 = 窗口结束月末。"""
    eq = (1 + r.fillna(0)).cumprod()
    me = eq.resample("ME").last()
    me = pd.concat([pd.Series([1.0], index=[r.index.min() - pd.Timedelta(days=1)]), me])
    out = me / me.shift(months) - 1
    return out.dropna()


def stats(r: pd.Series, rf_daily: pd.Series, bench: pd.Series | None = None, turnover: pd.Series | None = None,
          gross: pd.Series | None = None) -> dict:
    r = r.dropna()
    out = {"起": str(r.index.min().date()), "止": str(r.index.max().date()),
           "年化": M.cagr(r), "波动": M.ann_vol(r), "夏普": M.sharpe(r, rf_daily),
           "最大回撤": M.max_drawdown(r), "t值(日均)": tstat(r), "t值(超额rf)": tstat(r - rf_daily.reindex(r.index).fillna(0))}
    if bench is not None:
        b = bench.reindex(r.index)
        beta, corr = M.beta_corr(r, b)
        out.update({"Beta": beta, "与基准相关": corr, "超额年化(相对基准)": M.cagr(r) - M.cagr(b.fillna(0)),
                    "t值(减基准日收益)": tstat(r - b.fillna(0))})
    if turnover is not None:
        out["年换手(单边)"] = float(turnover.reindex(r.index).fillna(0).mean() * 252)
    if gross is not None:
        out["成本拖累(年化)"] = M.cagr(gross.reindex(r.index)) - M.cagr(r)
    roll = rolling_36m(r)
    if len(roll):
        out["最差滚动36月"] = float(roll.min())
        out["最差滚动36月结束于"] = str(roll.idxmin().date())
        out["滚动36月为负的窗口数"] = int((roll <= 0).sum())
        out["滚动36月窗口数"] = int(len(roll))
    return out


def episodes(st: pd.Series, gap: int = 21) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """恐慌事件 = 连续处于 R/F 状态的区间；间隔不超过 gap 个交易日的合并为同一事件。"""
    on = st.isin(["R", "F"]).to_numpy()
    idx = st.index
    eps, i, n = [], 0, len(on)
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        last = i
        while j < n:
            if on[j]:
                last = j
            elif j - last > gap:
                break
            j += 1
        eps.append((idx[i], idx[last]))
        i = last + 1
    return eps


def episode_table(res: dict, bench: pd.Series, gap: int = 21, hold_after: int = 2) -> pd.DataFrame:
    """每个恐慌事件里策略相对"默认 1 倍 SPY"的贡献。事件区间向后多算 hold_after 天（t+1 收盘成交的执行延迟）。"""
    r = res["returns"]
    st = res["states"]
    rows = []
    idx = r.index
    for s, e in episodes(st, gap):
        j = min(idx.searchsorted(e) + hold_after, len(idx) - 1)
        sl = slice(s, idx[j])
        rs, bs = r.loc[sl], bench.reindex(r.index).loc[sl].fillna(0)
        rows.append({"开始": s.date(), "结束": idx[j].date(), "交易日": len(rs),
                     "F天数": int((st.loc[sl] == "F").sum()), "R天数": int((st.loc[sl] == "R").sum()),
                     "策略收益": float((1 + rs).prod() - 1), "SPY收益": float((1 + bs).prod() - 1),
                     "对数超额": float(np.log1p(rs).sum() - np.log1p(bs).sum())})
    return pd.DataFrame(rows)


def without_episode(res: dict, bench: pd.Series, start, end) -> pd.Series:
    """把某个事件期间的策略收益换成 1 倍 SPY（默认状态），用于"去掉最好的一个事件"的稳健性。"""
    r = res["returns"].copy()
    sl = (r.index >= pd.Timestamp(start)) & (r.index <= pd.Timestamp(end))
    r[sl] = bench.reindex(r.index)[sl].fillna(0)
    return r


def to_trading_days(r_cal: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """7×24 的日历日收益并到交易日：周末/假日的收益复利计入之后第一个交易日（与 crypto_trend 一致）。"""
    r_cal = r_cal.dropna()
    pos = trading_days.searchsorted(r_cal.index, side="left")
    ok = pos < len(trading_days)
    g = np.log1p(r_cal[ok]).groupby(trading_days[pos[ok]]).sum()
    return np.expm1(g).reindex(trading_days).fillna(0.0)


def cfg_dict(cfg: Config) -> dict:
    d = asdict(cfg)
    d["name"] = cfg.name
    return d
