"""财报公告溢价（earnings announcement premium，方向名 earn_premium）：可预期公告日、持仓窗口、组合仓位。

文献：Beaver 1968；Frazzini & Lamont 2007；Barber, De George, Lehavy & Trueman 2013；Savor & Wilson 2016。
只利用"即将公告"这件事，不看财报内容（与 PEAD 不同）。

时点规则（防未来函数）：
- 实际公告 → 反应日 R：公告时刻 < 16:00（盘前/盘中）→ 公告日当天（非交易日则顺延）；≥ 16:00（盘后）→ 下一个交易日。
  一条实际公告从 R 当天收盘起才算"已知"（盘后公告最早在 R 开盘前公开，按 R 收盘才使用，偏保守）。
- 预测：每条已知的实际公告（反应日 R_j）给出"一年后同季度"的预测反应日 P = R_j + LAG 个日历日之后的第一个交易日
  （LAG = 364 = 52 周，星期几不变）。预测在 R_j 收盘后即可知，远早于建仓。
- 交易日历是交易所事先公布的日程（不是行情信息），截断测试中两次计算用同一份日历；行情、成分、财报都截断。
- 持仓（第 t 行 = t 收盘后的目标，t+1 开盘成交）：
  * 进场：t ≥ pos(P) − k − 1，即在 P 之前第 k 个交易日开盘买入（k ≥ 1 才能拿到盘后公告的隔夜跳空）。
  * 固定出场（exit="fixed"）：t ≤ pos(P) + m − 2，即第 P+m 个交易日开盘卖出。
  * 自适应出场（exit="adaptive"）：一旦观察到实际公告（反应日 R_a ≥ P − 45 个日历日，且 R_a 已知），
    在 R_a + m 开盘卖出（行 t ≤ pos(R_a) + m − 2）；尚未公告则继续持有，最晚到 pos(P) + CAP 行。
    若实际公告早于进场（行 pos(R_a)+m−2 < 进场行），则不进场。只用 ≤ t 已发生的公告。
- 组合：第 t 天活跃且是当天成分股、当天有收盘价的股票，每只 1/max(N, NMIN)（单只上限 1/NMIN，总多头 ≤ 1）。
  对冲版：SPY 空头 = Σ w_i·β_i（β 为过去 252 日滚动 OLS，至少 126 个观测，截到 [0.3, 2.5]，缺失记 1）。
  只做多版（SPY 底仓替换）：多头不足 1 的部分持有 SPY。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LAG_DAYS = 364
MATCH_BACK_DAYS = 45      # 自适应出场：把 P 之前 45 天以内的实际公告视为"本次"公告
CAP = 10                  # 自适应出场：预测日之后最多再等 10 个交易日
NMIN = 20


@dataclass(frozen=True)
class EPConfig:
    k: int = 2                 # 预测反应日之前第 k 个交易日开盘进场
    m: int = 1                 # （预测 / 实际）反应日之后第 m 个交易日开盘出场
    exit: str = "fixed"        # fixed | adaptive

    @property
    def name(self) -> str:
        return f"k{self.k}_m{self.m}_{self.exit}"


# ------------------------------------------------------------------ 时点
def reaction_days(earn: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """实际公告 → 反应日 R（交易日）。返回 ticker, announce_ts, R（超出日历末尾的丢弃）。"""
    cal = pd.DatetimeIndex(cal).sort_values()
    e = earn[["ticker", "announce_ts", "announce_date"]].dropna(subset=["announce_ts"]).copy()
    d = pd.to_datetime(e["announce_date"]).dt.normalize().to_numpy()
    amc = (pd.to_datetime(e["announce_ts"]).dt.hour >= 16).to_numpy()
    pos = cal.searchsorted(d, side="left")                  # 当天或之后第一个交易日
    pos_amc = cal.searchsorted(d, side="right")              # 严格之后的第一个交易日
    pos = np.where(amc, pos_amc, pos)
    ok = pos < len(cal)
    e = e[ok].copy()
    e["R"] = cal[pos[ok]]
    e = e.sort_values(["ticker", "R"]).drop_duplicates(["ticker", "R"]).reset_index(drop=True)
    return e[["ticker", "announce_ts", "R"]]


def forecasts(rx: pd.DataFrame, cal: pd.DatetimeIndex, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    """每条实际公告给出一年后的预测反应日 P（第一个 ≥ R + lag 的交易日）。返回 ticker, src_R, P。"""
    cal = pd.DatetimeIndex(cal).sort_values()
    tgt = (rx["R"] + pd.Timedelta(days=lag_days)).to_numpy()
    pos = cal.searchsorted(tgt, side="left")
    ok = pos < len(cal)
    f = pd.DataFrame({"ticker": rx["ticker"].to_numpy()[ok], "src_R": rx["R"].to_numpy()[ok], "P": cal[pos[ok]]})
    return f.drop_duplicates(["ticker", "P"]).reset_index(drop=True)


def forecast_errors(rx: pd.DataFrame, fc: pd.DataFrame, cal: pd.DatetimeIndex, window: int = 30) -> pd.DataFrame:
    """（只用于报告）每个预测找最近的实际反应日，误差 = 实际 − 预测（交易日；正 = 实际晚于预测）。
    ±window 个日历日内没有实际公告的记为未匹配（NaN）。"""
    cal = pd.DatetimeIndex(cal)
    out = []
    act = {t: g["R"].to_numpy() for t, g in rx.groupby("ticker")}
    for t, g in fc.groupby("ticker"):
        a = act.get(t)
        P = g["P"].to_numpy()
        err = np.full(len(P), np.nan)
        if a is not None and len(a):
            j = np.searchsorted(a, P)
            cand = np.stack([a[np.clip(j - 1, 0, len(a) - 1)], a[np.clip(j, 0, len(a) - 1)]])
            dd = np.abs((cand - P[None, :]) / np.timedelta64(1, "D"))
            best = cand[np.argmin(dd, axis=0), np.arange(len(P))]
            ok = dd.min(axis=0) <= window
            err[ok] = cal.get_indexer(best[ok]) - cal.get_indexer(P[ok])
        out.append(pd.DataFrame({"ticker": t, "P": P, "err_td": err}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ 持仓窗口
def active_matrix(rx: pd.DataFrame, fc: pd.DataFrame, cal: pd.DatetimeIndex, tickers, cfg: EPConfig,
                  rows: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """日期 × 股票 的布尔矩阵：第 t 行该股票是否处于持仓窗口。只用已知（R ≤ t）的实际公告与由其导出的预测。
    cal 是完整交易日历（可以延伸到行情之后），rows 是要输出的行（默认 = cal）。"""
    cal = pd.DatetimeIndex(cal)
    rows = cal if rows is None else pd.DatetimeIndex(rows)
    cols = pd.Index(tickers)
    A = np.zeros((len(cal), len(cols)), dtype=bool)
    ci = cols.get_indexer(fc["ticker"])
    pP = cal.get_indexer(fc["P"])
    psrc = cal.get_indexer(fc["src_R"])
    acts = {t: cal.get_indexer(g["R"]) for t, g in rx.groupby("ticker")}
    actd = {t: g["R"].to_numpy() for t, g in rx.groupby("ticker")}
    k, m = cfg.k, cfg.m
    assert k >= 1 and m >= 1
    for c, p, s, tk, P in zip(ci, pP, psrc, fc["ticker"].to_numpy(), fc["P"].to_numpy()):
        if c < 0 or p < 0:
            continue
        lo = max(p - k - 1, s + 1)                 # 预测必须在其来源公告已知之后才能用
        if cfg.exit == "fixed":
            hi = p + m - 2
        else:
            hi = p + CAP
            a_pos, a_d = acts.get(tk), actd.get(tk)
            if a_pos is not None:
                sel = a_d >= P - np.timedelta64(MATCH_BACK_DAYS, "D")
                if sel.any():
                    # 本次实际公告的反应日 ra（第 ra 行收盘才已知）。不持有的第一行是 ra+m−1 ≥ ra（m ≥ 1），
                    # 即只有在已经观察到公告之后才改变决定；进场前已公告（lo > ra+m−2 ⇒ lo ≥ ra）同理。
                    ra = a_pos[sel].min()
                    hi = min(hi, ra + m - 2)
        if hi >= lo:
            A[lo:hi + 1, c] = True
    out = pd.DataFrame(A, index=cal, columns=cols)
    return out.reindex(rows).fillna(False).astype(bool)


# ------------------------------------------------------------------ 组合
def rolling_beta(ret: pd.DataFrame, mkt: pd.Series, win: int = 252, minp: int = 126) -> pd.DataFrame:
    """滚动 OLS β（第 t 行只用 ≤ t 的收益）。"""
    x = mkt.reindex(ret.index)
    valid = ret.notna() & x.notna().to_numpy()[:, None]
    X = pd.DataFrame(np.where(valid, x.to_numpy()[:, None], np.nan), index=ret.index, columns=ret.columns)
    Y = ret.where(valid)
    mx = X.rolling(win, min_periods=minp).mean()
    my = Y.rolling(win, min_periods=minp).mean()
    cxy = (X * Y).rolling(win, min_periods=minp).mean() - mx * my
    vx = (X * X).rolling(win, min_periods=minp).mean() - mx * mx
    return cxy / vx


def target_weights(active: pd.DataFrame, elig: pd.DataFrame, beta: pd.DataFrame | None, mode: str) -> pd.DataFrame:
    """mode: hedged（SPY β 对冲）| long（多头不足 1 的部分持有 SPY）| names（只持有公告股，其余现金）。"""
    a = active.reindex(index=elig.index, columns=elig.columns).fillna(False).astype(bool) & elig
    n = a.sum(axis=1).astype(float)
    w = a.astype(float).div(np.maximum(n, NMIN), axis=0)
    w = w.loc[:, a.any(axis=0)]
    if mode == "hedged":
        b = (beta.reindex(index=w.index, columns=w.columns) if beta is not None
             else pd.DataFrame(1.0, index=w.index, columns=w.columns))
        b = b.fillna(1.0).clip(0.3, 2.5)
        w["SPY"] = -(w * b).sum(axis=1)
    elif mode == "long":
        w["SPY"] = 1.0 - w.sum(axis=1)
    elif mode != "names":
        raise ValueError(mode)
    return w


def build(earn: pd.DataFrame, cal: pd.DatetimeIndex, elig: pd.DataFrame, beta: pd.DataFrame | None,
          cfg: EPConfig, mode: str) -> pd.DataFrame:
    """一步到位：财报（已截断到 ≤ 数据终点）→ 目标权重（行 = elig.index）。"""
    rx = reaction_days(earn, cal)
    rx = rx[rx["R"] <= elig.index.max()]          # 只用已经发生的公告
    fc = forecasts(rx, cal)
    act = active_matrix(rx, fc, cal, elig.columns, cfg, rows=elig.index)
    return target_weights(act, elig, beta, mode)
