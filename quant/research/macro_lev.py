"""macro_lev：用宏观状态给 2 倍杠杆标普 500 择时（月度调仓，只做多）。

思路：杠杆股票的大亏损几乎都来自衰退和信用/货币紧缩，这些在宏观数据里（不完美地）有迹可循。
宏观良好 → 持有 2× 标普（SSO 类）；风险上升 → 降到 1×（SPY）或撤到现金/国债。

三个宏观"恶化"标志（全部是"当前值 > 自身过去 12 个月均值"，不调阈值）：
- U 劳动力：失业率（ALFRED 实时版本，再叠加 40 天发布滞后）> 12 个月均值      —— 衰退的同步指标（Livermore 2016 GTT）
- C 信用：穆迪 BAA−AAA 利差（月均，次月 8 日才算可得）> 12 个月均值               —— 违约风险/金融压力
- T 货币：3 个月国库券利率 TB3MS（月均，同上）> 12 个月均值 = 加息周期             —— 紧缩，且直接抬高杠杆 ETF 的融资成本
  反过来 TB3MS < 12 个月均值 = 降息周期（"bond" 版本的避险资产在降息周期持有中期国债，否则现金）
价格趋势 P：标普价格指数月末收盘 > 最近 10 个月末收盘均值（含当月），只用于让宏观数据在底部滞后时能及时回场。

规则（月末最后一个交易日出信号，下一个交易日收盘成交，再下一天起计收益）：
- gtt    ：W 且 价格在趋势下方 → 避险；否则 2×                       （Livermore 的 growth-trend timing）
- ladder ：风险旗数 = W + (价格在趋势下方)：0 → 2×，1 → 1×（SPY），2 → 避险
- macro  ：W → 避险；否则 2×                                           （纯宏观，无价格过滤）
W 两种：U（只看失业率）/ maj（U、C、T 三票里至少两票）。

合成资产（日频，按日历日计提）：
- LEV  = 2 × 标普全收益 − 1 × (国库券 + 0.5%/年) − 0.95%/年（SSO 类）
- SPX  = 标普全收益 − 0.0945%/年（SPY）
- BOND = 10 年期国债平价债券（由 DGS10 收益率推算，含票息）− 0.15%/年（IEF 类）
- CASH = 国库券 − 0.10%/年（BIL/SGOV 类）
标普全收益：1988 年起用 ^SP500TR；之前用 ^GSPC 价格 + Shiller 月度股息率按日历日计提。
国库券：FRED DTB3（日频），用前一交易日的利率。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.research import macro_lev_data as D

FIRST_DECISION = pd.Timestamp("1960-03-31")    # ALFRED 失业率最早版本 1960-03
DEV_START, DEV_END = "1960-04-01", "2019-12-31"
HO_START, HO_END = "2020-01-01", "2026-11-20"

UNRATE_LAG_DAYS = 40                            # config/settings.yaml macro.UNRATE.lag_days
MONTHLY_LAG = pd.DateOffset(months=1, days=7)   # 月均市场数据：观测月 M（记在 M-01）到 M+1 月 8 日才算可得
SMA_MONTHS = 10
LEV = 2.0                                       # 由 1987 崩盘压力测试事先定死（见 macro_lev_run.design）
LEV_SPREAD, LEV_EXP, SPY_EXP, IEF_EXP, BIL_EXP = 0.005, 0.0095, 0.000945, 0.0015, 0.0010
COSTS_MAIN = {"LEV": 5.0, "SPX": 2.0, "BOND": 2.0, "CASH": 2.0}   # 基点/边
COSTS_ALL5 = {"LEV": 5.0, "SPX": 5.0, "BOND": 5.0, "CASH": 5.0}
ASSETS = ["LEV", "SPX", "BOND", "CASH"]


@dataclass(frozen=True)
class Config:
    rule: str           # gtt | ladder | macro
    wset: str           # U | maj | UC（U 或 C）
    riskoff: str        # cash | bond
    smooth: bool = False   # 第二轮：标志改用"最近 3 个月均值 > 12 个月均值"（防止逐月翻转）
    tcap: bool = False     # 第二轮：加息周期（T）里最多 1×（不加杠杆）

    @property
    def name(self) -> str:
        return f"{self.rule}|{self.wset}|{self.riskoff}" + ("|s3" if self.smooth else "") + ("|tcap" if self.tcap else "")


def grid_round1() -> list[Config]:
    out = [Config(r, w, o) for r in ("gtt", "ladder") for w in ("U", "maj") for o in ("cash", "bond")]
    out += [Config("macro", w, "cash") for w in ("U", "maj")]
    return out


def grid_round2() -> list[Config]:
    """第一轮全部不满足 (a) 之后、按诊断出的三个失败模式设计（2026-12-04，跑之前写定）：
    1987（劳动力/信用都正常，只有短端利率在升）、1976–81（高利率下 2× 融资成本 + 来回打脸）、2000–03（标志逐月翻转导致熊市中途回到 2×）。
    → 标志用 3 个月均值平滑；W = 失业率或信用利差恶化；加息周期最多 1×；避险资产不变。"""
    return [Config(r, "UC", o, smooth=True, tcap=True) for r in ("gtt", "ladder") for o in ("cash", "bond")]


def grid() -> list[Config]:
    return grid_round1() + grid_round2()


# ---------------------------------------------------------------- 时点正确的宏观状态
def decision_dates(cal: pd.DatetimeIndex, first=FIRST_DECISION) -> pd.DatetimeIndex:
    d = D.decision_dates(cal)
    return d[d >= first]


def _vintage_dict(vint: pd.DataFrame) -> dict:
    return {v: g.set_index("obs_date")["value"].sort_index() for v, g in vint.groupby("vintage_date")}


def unrate_state(vint: pd.DataFrame, dates: pd.DatetimeIndex, lag_days: int = UNRATE_LAG_DAYS) -> pd.DataFrame:
    """每个决策日 d：取 vintage_date ≤ d 的最新版本，版本内只用 obs_date + lag ≤ d 的观测；
    最新值与（同一版本）最近 12 个观测月的均值比较。缺失月份（如 2025-10 政府停摆）自动跳过。"""
    vd = _vintage_dict(vint)
    keys = np.array(sorted(vd))
    rows = []
    for d in dates:
        k = keys[keys <= np.datetime64(d)]
        if len(k) == 0:
            rows.append((np.nan, np.nan, np.nan, pd.NaT))
            continue
        s = vd[pd.Timestamp(k[-1])]
        s = s[s.index + pd.Timedelta(days=lag_days) <= d]
        if s.empty:
            rows.append((np.nan, np.nan, np.nan, pd.NaT))
            continue
        last = s.index[-1]
        win = s[s.index > last - pd.DateOffset(months=12)]
        w3 = s[s.index > last - pd.DateOffset(months=3)]
        rows.append((float(s.iloc[-1]), float(win.mean()), float(w3.mean()), last))
    out = pd.DataFrame(rows, index=dates, columns=["u_last", "u_ma12", "u_avg3", "u_obs"])
    out["U"] = out["u_last"] > out["u_ma12"]
    return out


def monthly_state(s: pd.Series, dates: pd.DatetimeIndex, lag=MONTHLY_LAG, prefix: str = "x") -> pd.DataFrame:
    """月度序列（记在每月 1 日）：观测在 obs_date + lag 之后才可用；最新可得值 vs 最近 12 个月均值。"""
    s = s.dropna().sort_index()
    avail = s.index + lag
    rows = []
    for d in dates:
        sub = s[avail <= d]
        if sub.empty:
            rows.append((np.nan, np.nan, np.nan, pd.NaT))
            continue
        last = sub.index[-1]
        win = sub[sub.index > last - pd.DateOffset(months=12)]
        w3 = sub[sub.index > last - pd.DateOffset(months=3)]
        rows.append((float(sub.iloc[-1]), float(win.mean()), float(w3.mean()), last))
    return pd.DataFrame(rows, index=dates, columns=[f"{prefix}_last", f"{prefix}_ma12", f"{prefix}_avg3", f"{prefix}_obs"])


def price_state(gspc: pd.Series, dates: pd.DatetimeIndex, n: int = SMA_MONTHS) -> pd.DataFrame:
    """月末收盘 vs 最近 n 个月末收盘均值（含当月）；月末序列取自价格自身的全部历史（不只是决策日），只用 ≤ d 的月末。"""
    g = gspc.dropna()
    me_all = g.reindex(D.decision_dates(g.index))
    sma_all = me_all.rolling(n, min_periods=n).mean()
    me = g.reindex(dates)
    sma = sma_all.reindex(dates)
    return pd.DataFrame({"px": me, "sma": sma, "P": me > sma})


def macro_state(inp: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    u = unrate_state(inp["vint"], dates)
    spread = (inp["fred"]["BAA"] - inp["fred"]["AAA"]).dropna()
    c = monthly_state(spread, dates, prefix="c")
    t = monthly_state(inp["fred"]["TB3MS"], dates, prefix="t")
    p = price_state(inp["gspc"], dates)
    st = pd.concat([u, c, t, p], axis=1)
    st["C"] = st["c_last"] > st["c_ma12"]
    st["T"] = st["t_last"] > st["t_ma12"]
    st["easing"] = st["t_last"] < st["t_ma12"]
    st["M"] = st[["U", "C", "T"]].sum(axis=1)
    st["U3"] = st["u_avg3"] > st["u_ma12"]
    st["C3"] = st["c_avg3"] > st["c_ma12"]
    st["T3"] = st["t_avg3"] > st["t_ma12"]
    st["easing3"] = st["t_avg3"] < st["t_ma12"]
    return st


def targets(st: pd.DataFrame, cfg: Config) -> pd.Series:
    """每个决策日的目标资产（LEV / SPX / BOND / CASH）。"""
    sfx = "3" if cfg.smooth else ""
    U, C, T = (st[f"{x}{sfx}"].astype(bool) for x in ("U", "C", "T"))
    if cfg.wset == "U":
        w = U
    elif cfg.wset == "maj":
        w = (U.astype(int) + C.astype(int) + T.astype(int)) >= 2
    elif cfg.wset == "UC":
        w = U | C
    else:
        raise ValueError(cfg.wset)
    down = ~st["P"].astype(bool)
    easing = st["easing3" if cfg.smooth else "easing"].astype(bool)
    off = np.where((cfg.riskoff == "bond") & easing, "BOND", "CASH")
    if cfg.rule == "gtt":
        lab = np.where(w & down, off, "LEV")
    elif cfg.rule == "ladder":
        flags = w.astype(int) + down.astype(int)
        lab = np.select([flags == 0, flags == 1], ["LEV", "SPX"], default=off)
    elif cfg.rule == "macro":
        lab = np.where(w, off, "LEV")
    else:
        raise ValueError(cfg.rule)
    if cfg.tcap:
        lab = np.where((lab == "LEV") & T.to_numpy(), "SPX", lab)
    ok = st[["u_last", "c_last", "t_last", "sma"]].notna().all(axis=1)
    return pd.Series(np.where(ok, lab, "CASH"), index=st.index, name=cfg.name)


# ---------------------------------------------------------------- 合成资产收益
def sp_total_return(px: pd.DataFrame, shiller: pd.DataFrame) -> pd.Series:
    g = px["^GSPC"].dropna()
    days = g.index.to_series().diff().dt.days
    dy = (shiller["D"] / shiller["P"]).dropna()
    dy_d = dy.reindex(g.index.union(dy.index)).ffill().reindex(g.index)
    tr = g.pct_change(fill_method=None) + dy_d * days / 365.0
    if "^SP500TR" in px:
        t = px["^SP500TR"].dropna()
        rt = t.pct_change(fill_method=None).iloc[1:]
        rt = rt[rt.index.isin(g.index)]
        # ^SP500TR 若有缺日，缺日之后那一天的收益跨了两天，不能直接替换 → 只在相邻交易日都有数据时替换
        prev_ok = t.index.to_series().shift(1).reindex(rt.index) == g.index.to_series().shift(1).reindex(rt.index)
        rt = rt[prev_ok]
        tr.loc[rt.index] = rt
    return tr.rename("SPTR")


def _daily_from_monthly(m: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """月均收益率（记在 1 日）→ 放在月中、按日线性插值（只用于 1962 年以前缺少日度 10 年期收益率时的债券收益）。"""
    mid = m.copy()
    mid.index = m.index + pd.Timedelta(days=14)
    full = mid.reindex(mid.index.union(cal)).interpolate(method="time").reindex(cal)
    return full


def par_bond_return(y: pd.Series, days: pd.Series, n_years: float = 10.0) -> pd.Series:
    """常数期限平价债券日收益：昨天按收益率 y0 买入票息 = y0 的 n 年债，今天按 y1 定价，加上票息计提。"""
    y0 = y.shift(1) / 100.0
    y1 = y / 100.0
    k = 2 * n_years
    h = y1 / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        annuity = np.where(np.abs(h) > 1e-12, (1 - (1 + h) ** (-k)) / h, k)
    price = (y0 / 2) * annuity + (1 + h) ** (-k)
    return pd.Series(price - 1.0, index=y.index) + y0 * days / 365.0


def asset_returns(inp: dict) -> pd.DataFrame:
    cal = inp["cal"]
    days = cal.to_series().diff().dt.days.fillna(1).astype(float)
    tr = inp["sptr"].reindex(cal)
    rf = inp["fred"]["DTB3"]
    rf = rf.reindex(rf.index.union(cal)).ffill().reindex(cal)
    rf_prev = rf.shift(1).bfill() / 100.0
    y10 = inp["fred"]["DGS10"]
    y10 = y10.reindex(y10.index.union(cal)).ffill().reindex(cal)
    early = _daily_from_monthly(inp["fred"]["GS10"], cal)
    y10 = y10.where(y10.notna(), early)
    acc = days / 365.0
    out = pd.DataFrame(index=cal)
    out["LEV"] = LEV * tr - ((LEV - 1) * (rf_prev + LEV_SPREAD) + LEV_EXP) * acc
    out["LEV3"] = 3.0 * tr - (2.0 * (rf_prev + LEV_SPREAD) + LEV_EXP) * acc
    out["SPX"] = tr - SPY_EXP * acc
    out["BOND"] = par_bond_return(y10, days) - IEF_EXP * acc
    out["CASH"] = (rf_prev - BIL_EXP) * acc
    out["RF"] = rf_prev * acc                 # 夏普用的无风险收益
    return out.fillna(0.0)                    # 只有第一天（无前值）是 NaN


def build_inputs(end: str) -> dict:
    """所有输入截断到 end（开发期 end = 2019-12-31）。"""
    px = D.load_yahoo(end)
    fred = D.load_fred(end)
    vint = D.load_alfred(end)
    shiller = D.load_shiller()
    shiller = shiller.loc[:end]
    gspc = px["^GSPC"].dropna()
    cal = gspc.index[gspc.index >= pd.Timestamp("1954-01-05")]
    inp = {"px": px, "fred": fred, "vint": vint, "gspc": gspc, "cal": cal,
           "sptr": sp_total_return(px, shiller)}
    inp["assets"] = asset_returns(inp)
    return inp


# ---------------------------------------------------------------- 回测
def holdings(tgt: pd.Series, cal: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """决策日 d 的目标在下一个交易日收盘成交；返回 (每天赚收益的资产, 每天收盘后持有的资产)。"""
    pos = cal.searchsorted(tgt.index, side="right")          # d 之后的第一个交易日 = 成交日
    ok = pos < len(cal)
    ex = pd.Series(tgt.to_numpy()[ok], index=cal[pos[ok]])
    ex = ex[~ex.index.duplicated(keep="last")]
    held_after_close = ex.reindex(cal).ffill().fillna("CASH")  # 当天收盘后持有
    earn = held_after_close.shift(1).fillna("CASH")            # 当天赚的是前一天收盘后持有的资产
    return earn, held_after_close


def simulate(assets: pd.DataFrame, tgt: pd.Series, costs: dict = COSTS_MAIN, start=None, end=None) -> dict:
    cal = assets.index
    earn, held = holdings(tgt, cal)
    r_asset = pd.Series(assets[ASSETS].to_numpy()[np.arange(len(cal)), [ASSETS.index(a) for a in earn]], index=cal)
    switch = held != earn
    c = np.where(switch, [(costs[a] + costs[b]) / 1e4 for a, b in zip(earn, held)], 0.0)
    gross = r_asset
    net = (1 + gross) * (1 - c) - 1
    out = {"returns": net, "gross": gross, "held": earn, "switch": pd.Series(switch, index=cal),
           "cost": pd.Series(c, index=cal)}
    if start is not None or end is not None:
        out = {k: v.loc[start:end] for k, v in out.items()}
    return out


# ---------------------------------------------------------------- 指标
def years_between(idx: pd.DatetimeIndex) -> float:
    return max((idx[-1] - idx[0]).days + 1, 1) / 365.25


def monthly_returns(r: pd.Series) -> pd.Series:
    return (1 + r).groupby([r.index.year, r.index.month]).prod() - 1


def rolling_36m(r: pd.Series, n: int = 36) -> pd.Series:
    m = monthly_returns(r)
    lg = np.log1p(m.to_numpy())
    if len(lg) < n:
        return pd.Series(dtype=float)
    cs = np.concatenate([[0.0], np.cumsum(lg)])
    w = np.exp(cs[n:] - cs[:-n]) - 1
    idx = [f"{a}-{b:02d}" for a, b in m.index[n - 1:]]     # 窗口结束月
    return pd.Series(w, index=idx)


def rolling_days(r: pd.Series, n: int = 756) -> pd.Series:
    lg = np.log1p(r.to_numpy())
    cs = np.concatenate([[0.0], np.cumsum(lg)])
    return pd.Series(np.exp(cs[n:] - cs[:-n]) - 1, index=r.index[n - 1:])


def max_dd(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax().clip(lower=1.0) - 1).min())


def tstat(x: pd.Series) -> float:
    x = x.dropna()
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(len(x))) if sd > 0 else np.nan


def yearly(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1


def stats(r: pd.Series, rf: pd.Series, bench: pd.Series | None = None, res: dict | None = None) -> dict:
    r = r.dropna()
    ex = r - rf.reindex(r.index).fillna(0.0)
    yrs = years_between(r.index)
    roll = rolling_36m(r)
    out = {"区间": f"{r.index[0].date()}–{r.index[-1].date()}",
           "年化收益": float((1 + r).prod() ** (1 / yrs) - 1), "年化波动": float(r.std(ddof=1) * np.sqrt(252)),
           "夏普": float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)), "t值(日均)": tstat(r), "t值(超额日均)": tstat(ex),
           "最大回撤": max_dd(r), "区间收益": float((1 + r).prod() - 1),
           "最差滚动36月": float(roll.min()) if len(roll) else np.nan,
           "最差36月结束于": str(roll.idxmin()) if len(roll) else "",
           "滚动36月为负个数": int((roll <= 0).sum()), "滚动36月窗口数": int(len(roll)),
           "日历年为正比例": float((yearly(r) > 0).mean())}
    if bench is not None:
        b = bench.reindex(r.index)
        ok = b.notna()
        cv = np.cov(r[ok], b[ok])
        out["Beta"] = float(cv[0, 1] / cv[1, 1])
        out["相关(对标普)"] = float(np.corrcoef(r[ok], b[ok])[0, 1])
    if res is not None:
        h = res["held"].loc[r.index]
        out["换仓次数/年"] = float(res["switch"].loc[r.index].sum() / yrs)
        out["成本拖累(年化)"] = float(res["cost"].loc[r.index].sum() / yrs)
        for a in ASSETS:
            out[f"时间占比_{a}"] = float((h == a).mean())
        out["平均杠杆"] = float(h.map({"LEV": LEV, "SPX": 1.0, "BOND": 0.0, "CASH": 0.0}).mean())
    return out
