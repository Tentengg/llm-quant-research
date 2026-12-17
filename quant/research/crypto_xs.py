"""加密货币截面因子（动量 / 反转），只做多。

币池：每周 CoinMarketCap 历史快照里**当时**市值前 N（剔除稳定币/包装币），包含后来消失的币
（只要能拿到日线价格；拿不到价格的部分如实报告覆盖率和偏差估计）。
信号在快照日 d 的 UTC 收盘（d 日日线收盘 = d+1 日 00:00 UTC）后计算，只用 ≤ d 的价格与 ≤ d 的排名。
成交：主口径按 d 日收盘价成交（≈ d+1 日 00:00 开盘价，7×24 市场两者相同），另报告多滞后 1 天的稳健性。
成本：主口径 30bp/边（当时排名 > 20 的币 50bp/边），另报告 15/30/50bp 平价。现金不计息。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 365


# ------------------------------------------------------------------ 信号
def universe(rank: pd.DataFrame, d: pd.Timestamp, N: int) -> list[str]:
    r = rank.loc[d].dropna().sort_values()
    return list(r[r <= N].index)


_PEG_CACHE: dict = {}


def pit_universe(px: pd.DataFrame, rank: pd.DataFrame, d: pd.Timestamp, N: int, slots: bool = False) -> list[str]:
    """d 日当时市值前 N（先剔除挂钩资产再数 N）；只保留有价格列的币（无日线的币计入覆盖缺口）。"""
    cand = [c for c in universe(rank, d, N + 25) if c in px.columns]
    win = px.loc[d - pd.Timedelta(days=89):d, cand]
    key = (d, tuple(cand), round(float(np.nansum(win.to_numpy())), 6), win.shape)
    if key not in _PEG_CACHE:
        _PEG_CACHE[key] = drop_pegged(px, d, cand)
    keep = set(_PEG_CACHE[key])
    # 排名本身也要剔除挂钩资产后再数（没有价格的币按原排名占位——它们是覆盖缺口，不能让后面的币顶上来）
    allr = universe(rank, d, N + 25)
    out, sl = [], []
    for c in allr:
        if c in px.columns and c not in keep:
            continue
        sl.append(c)
        if len(sl) > N:
            sl.pop()
            break
        if c in keep:
            out.append(c)
    return sl if slots else out


def drop_pegged(px: pd.DataFrame, d: pd.Timestamp, names: list[str]) -> list[str]:
    """剔除挂钩资产（只用 d 及以前 90 天的价格，时点正确）：
    稳定币（≥80% 的日子价格在 0.97–1.03 美元）；包装/质押币（与 BTC/ETH/SOL 日收益相关 > 0.99 且价格比几乎不变）。"""
    win = px.loc[d - pd.Timedelta(days=89):d]
    keep = []
    anchors = [a for a in ("bitcoin", "ethereum", "solana", "bnb", "binance-coin") if a in win.columns]
    ra = win[anchors].pct_change()
    for c in names:
        s = win[c].dropna() if c in win.columns else pd.Series(dtype=float)
        if len(s) >= 20 and ((s > 0.97) & (s < 1.03)).mean() >= 0.8:
            continue
        if c not in anchors and len(s) >= 20:
            rc = win[c].pct_change()
            pegged = False
            for a in anchors:
                both = pd.concat([rc, ra[a]], axis=1).dropna()
                if len(both) >= 20 and both.corr().iloc[0, 1] > 0.99:
                    ratio = (win[c] / win[a]).dropna()
                    if ratio.std() / ratio.mean() < 0.02:
                        pegged = True
                        break
            if pegged:
                continue
        keep.append(c)
    return keep


def target_weights(px: pd.DataFrame, rank: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """返回 行 = 调仓信号日（rank.index 的子集）、列 = 币 的目标权重（只做多，和 ≤ 1）。

    px：日收盘宽表（未前向填充，缺失 = 当天没价格）；rank：周快照排名宽表（剔除稳定币后重排，200 名外 NaN）。
    第 d 行只用 px.loc[:d] 和 rank.loc[:d]。
    """
    N, L, k = cfg["N"], cfg["L"], cfg["k"]
    side, wmode = cfg.get("side", "mom"), cfg.get("weight", "ew")
    every, filt = cfg.get("rebal_weeks", 1), cfg.get("filter")
    tradable = cfg.get("tradable")            # None 或 可持有的币集合（币池 = 前 N ∩ 可交易）
    pool = cfg.get("pool", "pit")             # pit = 当时前 N；fixed = 固定币单（幸存者对照）
    fixed = cfg.get("fixed_set")
    px = px.sort_index()
    dates = [d for d in rank.index if d <= px.index[-1]]
    dates = dates[::every] if every > 1 else dates
    lr = np.log(px).diff()
    out = {}
    for d in dates:
        if d not in px.index:
            continue
        names = pit_universe(px, rank, d, N) if pool != "fixed" else [c for c in fixed if c in px.columns]
        if tradable is not None:
            names = [c for c in names if c in tradable]
        w = pd.Series(0.0, index=px.columns)
        if filt == "btc_ma200" and "bitcoin" in px.columns:
            b = px["bitcoin"].loc[:d].dropna()
            if len(b) >= 200 and b.iloc[-1] < b.iloc[-200:].mean():
                out[d] = w
                continue
        p_now = px.loc[d, names]
        lag_d = d - pd.Timedelta(days=L)
        hist = px.loc[:lag_d, names].iloc[-3:]          # 允许回看日最多缺 2 天
        p_then = hist.ffill().iloc[-1] if len(hist) else pd.Series(np.nan, index=names)
        score = (p_now / p_then - 1).replace([np.inf, -np.inf], np.nan).dropna()
        if side == "ew":                                  # 同池等权（基准）
            sel = list(score.index)
        elif side == "mom":
            sel = list(score.sort_values(ascending=False).index[:k])
        else:                                             # rev：买过去 L 天最差的
            sel = list(score.sort_values(ascending=True).index[:k])
        if not sel:
            out[d] = w
            continue
        if wmode == "iv":
            vol = lr.loc[:d, sel].iloc[-30:].std()
            iv = 1 / vol.replace(0, np.nan)
            iv = iv.fillna(iv.median() if iv.notna().any() else 1.0)
            w[sel] = iv / iv.sum()
        else:
            w[sel] = 1.0 / len(sel)
        out[d] = w
    return pd.DataFrame(out).T.fillna(0.0)


# ------------------------------------------------------------------ 回测
def simulate(tw: pd.DataFrame, px: pd.DataFrame, cost_bps, lag: int = 0, start=None, end=None,
             dead_haircut: float = 0.0) -> dict:
    """日度模拟。tw 第 d 行在 d 日收盘（lag=0）或 d+lag 日收盘成交，从下一日起承担涨跌。

    cost_bps：标量（bp/边）或 DataFrame（同 tw 形状，逐币 bp/边）。
    持有的币若价格中断（数据结束/退市），按最后价格估值；dead_haircut>0 时在调仓卖出那天额外扣该比例。
    """
    cols = list(tw.columns)
    cal = pd.date_range(px.index.min(), px.index.max(), freq="D")
    P = px.reindex(index=cal, columns=cols)
    alive = P.notna()
    AL = alive.to_numpy()
    last_obs = P.apply(lambda s: s.last_valid_index())
    PF = P.ffill()
    R = (PF / PF.shift(1) - 1).fillna(0.0).to_numpy()
    tw = tw.sort_index()
    exec_day = {cal[cal.searchsorted(d + pd.Timedelta(days=lag))]: d for d in tw.index
                if d + pd.Timedelta(days=lag) <= cal[-1]}
    s = pd.Timestamp(start) if start is not None else tw.index.min()
    e = pd.Timestamp(end) if end is not None else cal[-1]
    first = min(exec_day) if exec_day else s
    idx = [i for i, d in enumerate(cal) if max(s, first) <= d <= e]
    if isinstance(cost_bps, pd.DataFrame):
        CB = cost_bps.reindex(index=tw.index, columns=cols).fillna(50.0)
    else:
        CB = None
    w = np.zeros(len(cols))
    rets, gross, tos, costs, dates, dead_events = [], [], [], [], [], 0
    started = False
    for i in idx:
        d = cal[i]
        # 1) 当日涨跌（持有昨日收盘后的仓位）
        if started:
            r = R[i]
            grow = w * (1 + r)
            nav = grow.sum() + (1 - w.sum())
            day_ret = nav - 1
            w = grow / nav
        else:
            day_ret = 0.0
        to = c = 0.0
        # 2) 收盘调仓
        if d in exec_day:
            sig = exec_day[d]
            tgt = tw.loc[sig].to_numpy(float)
            # 当天没有价格的币不能买入新仓；已经停止报价的持仓按最后价卖出
            tgt = np.where(AL[i] | (tgt == 0), tgt, 0.0)
            if tgt.sum() > 1 + 1e-9:
                tgt = tgt / tgt.sum()
            delta = tgt - w
            if dead_haircut > 0:
                dead = (~AL[i]) & (w > 0) & (delta < 0) & \
                       np.array([lo is not None and lo < d for lo in last_obs], dtype=bool)
                if dead.any():
                    dead_events += int(dead.sum())
                    day_ret -= float((w[dead] * dead_haircut).sum()) * (1 + day_ret)
            bps = CB.loc[sig].to_numpy(float) if CB is not None else np.full(len(cols), float(cost_bps))
            c = float((np.abs(delta) * bps / 1e4).sum())
            to = float(np.abs(delta).sum())
            w = tgt.copy()
            day_ret = (1 + day_ret) * (1 - c) - 1
            started = True
        if started:
            rets.append(day_ret)
            gross.append(day_ret + c)
            tos.append(to)
            costs.append(c)
            dates.append(d)
    ix = pd.DatetimeIndex(dates)
    return {"ret": pd.Series(rets, ix), "gross": pd.Series(gross, ix), "turnover": pd.Series(tos, ix),
            "cost": pd.Series(costs, ix), "dead_events": dead_events}


def tiered_costs(tw: pd.DataFrame, rank: pd.DataFrame, base: float = 30.0, small: float = 50.0,
                 cut: int = 20) -> pd.DataFrame:
    """主口径：信号日排名 ≤ cut 的币 base bp/边，其余 small bp/边。"""
    r = rank.reindex(index=tw.index, columns=tw.columns)
    return pd.DataFrame(np.where(r <= cut, base, small), index=tw.index, columns=tw.columns)


# ------------------------------------------------------------------ 指标（365 天年化，rf = 0）
def stats(r: pd.Series, bench: pd.Series | None = None, res: dict | None = None) -> dict:
    r = r.dropna()
    if len(r) < 30:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / DAYS
    sd = r.std(ddof=1)
    out = {"年化": float(eq.iloc[-1] ** (1 / yrs) - 1), "波动": float(sd * np.sqrt(DAYS)),
           "夏普": float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else np.nan,
           "回撤": float((eq / eq.cummax().clip(lower=1) - 1).min()),
           "t": float(r.mean() / sd * np.sqrt(len(r))) if sd > 0 else np.nan}
    if bench is not None:
        df = pd.concat([r, bench], axis=1, join="inner").dropna()
        if len(df) > 30:
            cv = np.cov(df.iloc[:, 0], df.iloc[:, 1])
            out["beta_btc"] = float(cv[0, 1] / cv[1, 1])
            ex = df.iloc[:, 0] - df.iloc[:, 1]
            out["超额t_vs_btc"] = float(ex.mean() / ex.std(ddof=1) * np.sqrt(len(ex)))
    if res is not None:
        to = res["turnover"].reindex(r.index).fillna(0)
        out["年换手"] = float(to.sum() / yrs)
        out["成本拖累"] = float(res["cost"].reindex(r.index).fillna(0).sum() / yrs)
    return {k: round(v, 3) for k, v in out.items()}


def excess_t(r: pd.Series, b: pd.Series) -> float:
    df = pd.concat([r, b], axis=1, join="inner").dropna()
    ex = df.iloc[:, 0] - df.iloc[:, 1]
    return float(ex.mean() / ex.std(ddof=1) * np.sqrt(len(ex)))
