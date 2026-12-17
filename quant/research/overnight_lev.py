"""overnight_lev：只持隔夜（收盘集合竞价买入、次日开盘集合竞价卖出），可通过 2×/3× ETF 加杠杆。

记号（t = 交易日）
- 隔夜段 on[t]：t−1 收盘 → t 开盘；日内段 id[t]：t 开盘 → t 收盘。
- 复权价格（分红+拆股）：r_on = open[t]/close[t−1] − 1，r_id = close[t]/open[t] − 1，r_cc = close[t]/close[t−1] − 1。

决策时点（无前视）
- 隔夜仓位 w_on[t]（t−1 收盘买入）：MOC 单须在 t−1 日 15:50 前提交 → 只用 t−2 及以前的收盘数据。
- 日内仓位 w_id[t]（t 开盘时持有）：MOO 单须在 t 日 9:28 前提交 → 只用 t−1 及以前的收盘数据。

合成杠杆序列（真实 ETF 上市之前；之后用真实 ETF 价格）
- 年化拖累 a = (L−1)·(rf + 0.5%) + 0.95%（融资利差 + 费率），按日历时间计提：
  全日 d_cc = a·日历天数/365；隔夜段 d_on = a·隔夜小时/8760（工作日 17.5 小时，周末 65.5 小时，提前收盘日 +3 小时）。
  因为一周 168 小时里隔夜占 135.5 小时，只持隔夜要承担约 81% 的融资和费用。
- syn_cc = L·u_cc − d_cc；syn_on = L·u_on − d_on；syn_id = (1+syn_cc)/(1+syn_on) − 1
  （每日在收盘重置杠杆：开盘后的日内段相对开盘价的有效杠杆是 L(1+u_on)/(1+L·u_on)，由 cc 与 on 推出，保持一致）。

现金：日终现金按 rf（DFF，前一日公布值）× 日历天数/365 计息；日内现金不计息。
成本：每边 c（占成交金额），开盘与收盘各按 |Δw| 计。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SPREAD = 0.005
ER = 0.0095
REAL = {("S", 1): "SPY", ("S", 2): "SSO", ("S", 3): "UPRO", ("N", 1): "QQQ", ("N", 2): "QLD", ("N", 3): "TQQQ"}
UNDER = {"S": "SPY", "N": "QQQ"}
N_START = pd.Timestamp("2000-01-03")      # 组合版（B）里纳指腿从这天起加入（QQQ 上市 1999-03-10 + 200 日均线预热）
S_START = pd.Timestamp("1994-01-03")      # S 腿评估起点（SPY 1993-01-29 上市 + 预热）


# ============================================================== 时间与分段收益
def calendar_hours(idx: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series, pd.Series]:
    """返回 (日历天数, 隔夜小时, 日内小时)，均以 t 行表示 t−1 收盘 → t 收盘这段。"""
    from quant.research.intraday import early_close_days
    idx = pd.DatetimeIndex(idx)
    days = pd.Series(idx, index=idx).diff().dt.days.astype(float)
    early = early_close_days(idx)
    prev_early = pd.Series([d in early for d in idx], index=idx).shift(1, fill_value=False)
    cur_early = pd.Series([d in early for d in idx], index=idx)
    h_on = days * 24 - 6.5 + 3.0 * prev_early.astype(float)
    h_id = pd.Series(6.5, index=idx) - 3.0 * cur_early.astype(float)
    h_on.iloc[0] = np.nan
    return days, h_on, h_id


def seg_returns(open_: pd.Series, close: pd.Series) -> dict:
    return {"on": open_ / close.shift(1) - 1, "id": close / open_ - 1, "cc": close / close.shift(1) - 1}


def synthetic(u: dict, rf_pct: pd.Series, L: float, spread: float = SPREAD, er: float = ER) -> dict:
    idx = u["cc"].index
    days, h_on, _ = calendar_hours(idx)
    a = (L - 1) * (rf_pct.reindex(idx) / 100 + spread) + er
    d_cc = a * days / 365.0
    d_on = a * h_on / 8760.0
    cc = (L * u["cc"] - d_cc).clip(lower=-0.99)
    on = (L * u["on"] - d_on).clip(lower=-0.99)
    return {"on": on, "id": (1 + cc) / (1 + on) - 1, "cc": cc}


def asset_returns(w: dict, under: str, L: int, real_from: str = "inception") -> dict:
    """某指数（S/N）L 倍资产的分段收益：真实 ETF 上市后用真实价格（上市首日因缺前收盘仍用合成），之前用合成。
    real_from="never" 时全程合成（用于核对）。"""
    u_t = UNDER[under]
    u = seg_returns(w["open"][u_t], w["close"][u_t])
    if L == 1:
        return u
    syn = synthetic(u, w["rf_pct"], L)
    if real_from == "never":
        return syn
    tk = REAL[(under, L)]
    real = seg_returns(w["open"][tk], w["close"][tk])
    ok = real["on"].notna() & real["id"].notna()
    return {k: real[k].where(ok, syn[k]) for k in ["on", "id", "cc"]}


# ============================================================== 配置与信号
@dataclass(frozen=True)
class Config:
    """mix: 腿 → 资金权重（S/N；组合版 B 的 N 腿在 N_START 之前并入 S 腿）。
    mode:
      on       只持隔夜，杠杆 L
      trend    标的（1×，复权收盘）在 200 日均线上方 → L 倍隔夜；否则 1× 隔夜（每条腿各自判断）
      vol      波动管理：有效杠杆 = min(L, L·σ_ref/σ̂)，σ̂ = 标的隔夜收益 EWMA(span 40) 年化波动，
               σ_ref = σ̂ 的扩张中位数（≥ 126 个观测，保证评估起点前可用）；用 L 倍 ETF 的部分仓位实现（其余现金）
      trend_cash  在 200 日均线上方 → L 倍隔夜；否则空仓（现金）
      trend_vol   在 200 日均线上方 → 波动管理的 L 倍隔夜（同 vol）；否则空仓（现金）
    """
    name: str
    mix: tuple = (("S", 1.0),)
    L: int = 3
    mode: str = "on"


CANDIDATES = [
    Config("S3_on", (("S", 1.0),), 3, "on"),
    Config("N3_on", (("N", 1.0),), 3, "on"),
    Config("B3_on", (("S", 0.5), ("N", 0.5)), 3, "on"),
    Config("N3_trend", (("N", 1.0),), 3, "trend"),
    Config("B3_trend", (("S", 0.5), ("N", 0.5)), 3, "trend"),
    Config("N3_vol", (("N", 1.0),), 3, "vol"),
    Config("B3_vol", (("S", 0.5), ("N", 0.5)), 3, "vol"),
    # ---- 第二批（2026-12-04，第一批 7 个全部在 2000–03 滚动 36 月窗口为负之后加入；仍只看 ≤2019，全部计入 k）
    # 诊断：B3_trend 在下跌趋势里退回 1× 隔夜，2001–02 年隔夜溢价为负（SPY 2001–04 隔夜 −1bp/日）→ 改为空仓；
    # 2000-04 这类崩盘开始时价格仍在均线上方 → 叠加波动管理；再加一个 2× 杠杆版本作为杠杆敏感性。
    Config("B3_trend_cash", (("S", 0.5), ("N", 0.5)), 3, "trend_cash"),
    Config("B3_trend_vol", (("S", 0.5), ("N", 0.5)), 3, "trend_vol"),
    Config("B2_trend_cash", (("S", 0.5), ("N", 0.5)), 2, "trend_cash"),
]
PRIOR_K = 7                     # intraday_prereg.md 假设 2 的 O1–O7（同一族，计入 k）
K = PRIOR_K + len(CANDIDATES)


def start_of(cfg: Config) -> pd.Timestamp:
    return N_START if dict(cfg.mix).get("S", 0) == 0 else S_START


def leg_weights(idx: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """各腿资金权重（日期 × 腿）：组合版在 N_START 之前把 N 的权重并入 S。"""
    mix = dict(cfg.mix)
    out = pd.DataFrame({k: float(v) for k, v in mix.items()}, index=idx)
    if "S" in mix and "N" in mix:
        pre = idx < N_START
        out.loc[pre, "S"] = 1.0
        out.loc[pre, "N"] = 0.0
    return out


def leverage_signal(w: dict, under: str, cfg: Config) -> pd.Series:
    """t 行 = 用于 t−1 收盘 → t 开盘这段隔夜的有效杠杆（只用 t−2 及以前的收盘）。"""
    u_t = UNDER[under]
    close, open_ = w["close"][u_t], w["open"][u_t]
    idx = close.index
    sma = close.rolling(200, min_periods=200).mean()
    up = (close > sma).where(sma.notna())
    r_on = open_ / close.shift(1) - 1
    sig = np.sqrt((r_on ** 2).ewm(span=40, min_periods=40).mean() * 252)
    ref = sig.expanding(min_periods=126).median()
    vlev = (cfg.L * ref / sig).clip(upper=float(cfg.L))
    if cfg.mode == "on":
        return pd.Series(float(cfg.L), index=idx)
    if cfg.mode == "trend":
        lev = pd.Series(np.where(up == True, float(cfg.L), 1.0), index=idx).where(up.notna())  # noqa: E712
    elif cfg.mode == "vol":
        lev = vlev
    elif cfg.mode == "trend_cash":
        lev = pd.Series(np.where(up == True, float(cfg.L), 0.0), index=idx).where(up.notna())  # noqa: E712
    elif cfg.mode == "trend_vol":
        lev = pd.Series(np.where(up == True, vlev, 0.0), index=idx).where(up.notna() & vlev.notna())  # noqa: E712
    else:
        raise ValueError(cfg.mode)
    return lev.shift(2)                          # 统一规则：t−2 收盘及以前的数据决定 t−1 收盘买入的隔夜仓位


def positions(w: dict, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (w_on, w_id)：列 = 资产代号（如 'S3','S1','N3'），值 = 占净值比例。只持隔夜 → w_id = 0。
    有效杠杆 lev 用 L 倍资产实现：lev ≥ 1 且模式为 trend 时，lev=1 用 1× 资产；vol 模式用 L 倍资产的 lev/L 仓位。"""
    idx = w["close"].index
    legs = leg_weights(idx, cfg)
    cols = {}
    for under in legs.columns:
        lev = leverage_signal(w, under, cfg)
        lw = legs[under]
        if cfg.mode == "trend":
            hi = (lev == cfg.L)
            cols[f"{under}{cfg.L}"] = (lw * hi).where(lev.notna())
            cols[f"{under}1"] = (lw * (~hi)).where(lev.notna())
        else:
            cols[f"{under}{cfg.L}"] = (lw * lev / cfg.L).where(lev.notna())
    w_on = pd.DataFrame(cols).fillna(0.0)
    return w_on, w_on * 0.0


def simulate(w: dict, w_on: pd.DataFrame, w_id: pd.DataFrame, cost_bps: float, start=None, end=None,
             assets: dict | None = None) -> dict:
    """日收益（t−1 收盘 → t 收盘）。"""
    idx = w["close"].index
    if assets is None:
        assets = {c: asset_returns(w, c[0], int(c[1:])) for c in w_on.columns}
    r_on = pd.DataFrame({c: assets[c]["on"] for c in w_on.columns}).reindex(idx)
    r_id = pd.DataFrame({c: assets[c]["id"] for c in w_id.columns}).reindex(idx)
    days, _, _ = calendar_hours(idx)
    rf_cash = (w["rf_pct"].reindex(idx) / 100 * days / 365).fillna(0.0)
    on_ = w_on.reindex(idx).fillna(0.0).where(r_on.notna(), 0.0)
    id_ = w_id.reindex(idx).fillna(0.0).where(r_id.notna(), 0.0)
    a = (on_ * r_on.fillna(0.0)).sum(axis=1)
    b = (id_ * r_id.fillna(0.0)).sum(axis=1)
    cash_on = 1.0 - on_.sum(axis=1)
    gross = (1 + a + cash_on * rf_cash) * (1 + b) - 1
    t_open = (id_ - on_).abs().sum(axis=1)
    t_close = (on_.shift(-1) - id_).abs().sum(axis=1).fillna(0.0)
    turn = t_open + t_close
    net = gross - cost_bps / 1e4 * turn
    sl = slice(start, end)
    rf_d = (w["rf_pct"].reindex(idx) / 100 * days / 365).fillna(0.0)
    return {"net": net.loc[sl], "gross": gross.loc[sl], "turnover": turn.loc[sl], "rf": rf_d.loc[sl],
            "w_on": on_.loc[sl], "lev": (on_ * pd.Series({c: int(c[1:]) for c in on_.columns})).sum(axis=1).loc[sl]}


def run(w: dict, cfg: Config, cost_bps: float, start=None, end=None) -> dict:
    w_on, w_id = positions(w, cfg)
    s = start if start is not None else start_of(cfg)
    return simulate(w, w_on, w_id, cost_bps, s, end)


# ============================================================== 指标
def tstat(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")


def cagr(r: pd.Series) -> float:
    r = r.dropna()
    return float((1 + r).prod() ** (252 / len(r)) - 1) if len(r) else float("nan")


def max_dd(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax().clip(lower=1.0) - 1).min())


def monthly(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def rolling36(r: pd.Series) -> pd.Series:
    """所有完整的 36 个日历月窗口（月末到月末）的累计收益，索引 = 窗口最后一个月。
    首尾不完整的月份不作为窗口端点（首月若不是从月初开始则剔除）。"""
    m = monthly(r)
    first_day = r.index.min()
    if first_day.day > 7:
        m = m.iloc[1:]
    lg = np.log1p(m)
    return np.expm1(lg.rolling(36).sum()).dropna()


def yearly(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1


def summary(res: dict, bench: pd.Series | None = None) -> dict:
    r, g, rf = res["net"].dropna(), res["gross"], res["rf"]
    ex = r - rf.reindex(r.index).fillna(0.0)
    r36 = rolling36(r)
    out = {"起": str(r.index.min().date()), "止": str(r.index.max().date()), "年化": cagr(r),
           "波动": float(r.std() * np.sqrt(252)), "夏普": float(ex.mean() / ex.std() * np.sqrt(252)),
           "最大回撤": max_dd(r), "t(超额)": tstat(ex), "t(日收益)": tstat(r),
           "最差36月": float(r36.min()) if len(r36) else float("nan"),
           "36月为正%": float((r36 > 0).mean() * 100) if len(r36) else float("nan"),
           "年化换手": float(res["turnover"].reindex(r.index).mean() * 252),
           "成本拖累": cagr(g.reindex(r.index)) - cagr(r),
           "平均杠杆": float(res["lev"].reindex(r.index).mean()) if "lev" in res else float("nan")}
    if bench is not None:
        b = bench.reindex(r.index)
        ok = b.notna()
        cov = np.cov(r[ok], b[ok])
        out["Beta"] = float(cov[0, 1] / cov[1, 1])
        out["corrSPY"] = float(np.corrcoef(r[ok], b[ok])[0, 1])
    return out


CRISES = {"2000–02 科网泡沫": ("2000-03-24", "2002-10-09"), "2008 金融危机": ("2007-10-09", "2009-03-09"),
          "2018-02 波动率爆炸": ("2018-01-26", "2018-02-08"), "2018 Q4": ("2018-10-01", "2018-12-24"),
          "2020 新冠闪崩": ("2020-02-19", "2020-03-23"), "2022 熊市": ("2022-01-03", "2022-10-12")}


def crisis_table(r: pd.Series, refs: dict[str, pd.Series]) -> pd.DataFrame:
    rows = {}
    for nm, (s, e) in CRISES.items():
        x = r.loc[s:e]
        if len(x) < 3:
            continue
        rows[nm] = {"本策略": float((1 + x).prod() - 1), **{k: float((1 + v.loc[s:e]).prod() - 1) for k, v in refs.items()}}
    return pd.DataFrame(rows).T
