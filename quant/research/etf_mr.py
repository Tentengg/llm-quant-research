"""ETF 短期均值回复 / 配对交易：信号构建（纯函数，第 t 行只用 t 及以前的收盘价）。

经济学依据：短期反转 = 给市场提供流动性的报酬（Lehmann 1990；Nagel 2012：反转收益随 VIX 升高）。
在 ETF 层面，资金流冲击（申赎、杠杆 ETF 再平衡、机构调仓）会让价格暂时偏离，几天内回补。
配对交易（Gatev, Goetzmann & Rouwenhorst 2006）：高度同质资产的价差偏离会回复，但收益近年衰减。

配置族：
- cs   : 截面反转（多空、美元中性、总杠杆 1）。分数 = −(L 日收益 / (日波动·√L)) 去截面均值；
         每日按分数线性分配权重，再对最近 H 天的权重取平均（重叠持有 H 天）。可选 VIX 放大。
- lo   : 只做多：每天买入分数最高（最超跌）的 K 只，等权，H 天重叠持有；对照组 = 同一池子等权。
- pairs: 固定经济学配对，滚动 W 日对数价格回归求对冲比例，价差 z 超过 z_in 反向建仓，z 过 0 或持有满 max_hold 天平仓。
- gatev: Gatev 等（2006）滚动选对：每月初用过去 252 日标准化价格的 SSD 选前 N 对，交易 126 天，2σ 开仓、穿越平仓。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
           "SMH", "ITA", "KRE", "XBI"]
COUNTRIES = ["EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL", "EWM", "EWN", "EWO",
             "EWP", "EWQ", "EWS", "EWT", "EWU", "EWW", "EWY", "EWZ", "EZA"]
BROAD = ["SPY", "QQQ", "IWM", "DIA", "EFA", "EEM"]
OTHER = ["TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "GLD", "SLV", "USO", "DBC"]
# 事先按经济学同质性列出的配对（不看数据）
PAIRS = [("SPY", "DIA"), ("SPY", "QQQ"), ("SPY", "IWM"), ("QQQ", "XLK"), ("XLK", "SMH"),
         ("XLF", "KRE"), ("XLE", "USO"), ("GLD", "SLV"), ("TLT", "IEF"), ("IEF", "TIP"),
         ("LQD", "IEF"), ("HYG", "LQD"), ("EWA", "EWC"), ("EFA", "EWU"), ("EWG", "EWQ"),
         ("EWN", "EWG"), ("EWH", "EWS"), ("EWT", "EWY"), ("EFA", "EZA"), ("EWP", "EWI")]
GATEV_UNIVERSE = SECTORS + COUNTRIES + BROAD + OTHER


def _universe(close: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    return close.reindex(columns=[c for c in names if c in close.columns])


def reversal_score(close: pd.DataFrame, L: int, vol_win: int = 60) -> pd.DataFrame:
    """越大 = 越超跌（相对同池子）。只用 t 及以前的数据。"""
    r = close.pct_change(fill_method=None)
    rl = close / close.shift(L) - 1
    vol = r.rolling(vol_win, min_periods=40).std()
    z = rl / (vol * np.sqrt(L))
    z = z.where(close.notna() & z.notna() & np.isfinite(z))
    return -(z.sub(z.mean(axis=1), axis=0))


def vix_multiplier(vix: pd.Series, win: int = 252) -> pd.Series:
    """VIX 相对过去一年中位数的倍数，截在 [0.5, 2]。"""
    med = vix.rolling(win, min_periods=120).median()
    return (vix / med).clip(0.5, 2.0)


def cs_weights(close: pd.DataFrame, names: list[str], L: int, H: int, vix: pd.Series | None = None,
               min_names: int = 6) -> pd.DataFrame:
    px = _universe(close, names)
    s = reversal_score(px, L)
    w = s.div(s.abs().sum(axis=1), axis=0)
    w[s.notna().sum(axis=1) < min_names] = 0.0
    w = w.fillna(0.0)
    if vix is not None:
        w = w.mul(vix_multiplier(vix).reindex(w.index).fillna(1.0), axis=0)
    return w.rolling(H, min_periods=1).mean()


def lo_weights(close: pd.DataFrame, names: list[str], L: int, H: int, K: int, min_names: int = 6) -> pd.DataFrame:
    px = _universe(close, names)
    s = reversal_score(px, L)
    rk = s.rank(axis=1, ascending=False, method="first")
    w = (rk <= K).astype(float).div(K)
    w[s.notna().sum(axis=1) < min_names] = 0.0
    return w.rolling(H, min_periods=1).mean()


def ew_weights(close: pd.DataFrame, names: list[str], L: int, min_names: int = 6) -> pd.DataFrame:
    """对照组：与 lo 同一可选池子（分数有效的 ETF）等权。"""
    px = _universe(close, names)
    ok = reversal_score(px, L).notna()
    w = ok.astype(float).div(ok.sum(axis=1).replace(0, np.nan), axis=0)
    w[ok.sum(axis=1) < min_names] = 0.0
    return w.fillna(0.0)


def _pair_state(z: np.ndarray, z_in: float, z_out: float, max_hold: int) -> np.ndarray:
    """价差多空状态：+1 = 做多价差（买 a 卖 b），−1 = 做空价差。逐日推进，只用当天及以前的 z。"""
    pos = np.zeros(len(z))
    cur, held = 0, 0
    for i, v in enumerate(z):
        if not np.isfinite(v):
            cur, held = 0, 0
        elif cur == 0:
            if v > z_in:
                cur, held = -1, 0
            elif v < -z_in:
                cur, held = 1, 0
        else:
            held += 1
            if (cur == 1 and v >= -z_out) or (cur == -1 and v <= z_out) or held >= max_hold:
                cur, held = 0, 0
        pos[i] = cur
    return pos


def pair_weights(close: pd.DataFrame, pairs=PAIRS, W: int = 60, z_in: float = 2.0, z_out: float = 0.0,
                 max_hold: int = 20) -> pd.DataFrame:
    pairs = [(a, b) for a, b in pairs if a in close.columns and b in close.columns]
    out = pd.DataFrame(0.0, index=close.index, columns=sorted({x for p in pairs for x in p}))
    n = len(pairs)
    for a, b in pairs:
        la, lb = np.log(close[a]), np.log(close[b])
        ok = la.notna() & lb.notna()
        la, lb = la.where(ok), lb.where(ok)
        ma, mb = la.rolling(W, min_periods=W).mean(), lb.rolling(W, min_periods=W).mean()
        cov = la.rolling(W, min_periods=W).cov(lb)
        vb, va = lb.rolling(W, min_periods=W).var(), la.rolling(W, min_periods=W).var()
        beta = (cov / vb).clip(0.2, 5.0)
        mean_s = ma - beta * mb
        sd_s = np.sqrt((va - 2 * beta * cov + beta ** 2 * vb).clip(lower=1e-12))
        z = ((la - beta * lb) - mean_s) / sd_s
        pos = pd.Series(_pair_state(z.to_numpy(float), z_in, z_out, max_hold), index=close.index)
        # 美元头寸：a 腿 1，b 腿 beta（对数价格弹性），总杠杆归一到 1/n
        ga, gb = 1.0 / (1 + beta), beta / (1 + beta)
        out[a] += (pos * ga / n).fillna(0.0)
        out[b] -= (pos * gb / n).fillna(0.0)
    return out


def month_starts(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    m = idx.to_period("M")
    first = np.r_[True, m[1:] != m[:-1]]
    return idx[first]


def gatev_weights(close: pd.DataFrame, names=GATEV_UNIVERSE, n_pairs: int = 10, form: int = 252,
                  trade: int = 126, z_in: float = 2.0) -> pd.DataFrame:
    """每个月初开一个新组（共 trade/21 ≈ 6 组重叠），每组 n_pairs 对，每对总杠杆 1/(n_pairs·组数)。"""
    px = _universe(close, names)
    idx = px.index
    n_coh = int(round(trade / 21))
    out = np.zeros(px.shape)
    cols = {c: i for i, c in enumerate(px.columns)}
    P = px.to_numpy(float)
    for d in month_starts(idx):
        t = idx.get_loc(d)
        if t < form:
            continue
        win = P[t - form + 1:t + 1]
        okc = np.isfinite(win).all(axis=0)
        names_ok = [c for c in px.columns if okc[cols[c]]]
        if len(names_ok) < 4:
            continue
        sub = win[:, [cols[c] for c in names_ok]]
        norm = sub / sub[0]
        # SSD 选对（对所有组合向量化）
        ii, jj = np.triu_indices(len(names_ok), 1)
        ssd = ((norm[:, ii] - norm[:, jj]) ** 2).sum(axis=0)
        best = np.argsort(ssd)[:n_pairs]
        end = min(t + trade, len(idx) - 1)
        for k in best:
            a, b = names_ok[ii[k]], names_ok[jj[k]]
            sig = (norm[:, ii[k]] - norm[:, jj[k]]).std(ddof=1)
            if not sig > 0:
                continue
            ca, cb = P[t:end + 1, cols[a]] / win[0, cols[a]], P[t:end + 1, cols[b]] / win[0, cols[b]]
            spread = (ca - cb) / sig
            # 穿越平仓：z_out=0，持有期不设上限（组到期即平）
            pos = _pair_state(spread, z_in, 0.0, 10 ** 9)
            if end == t + trade:
                pos[-1] = 0.0  # 组到期日平仓（只在真实到期日；数据截断时不强平，保证截断一致）
            g = 0.5 / (n_pairs * n_coh)
            # 价差 = a − b：价差过高 → 做空 a、做多 b
            out[t:end + 1, cols[a]] += pos * g
            out[t:end + 1, cols[b]] -= pos * g
    return pd.DataFrame(out, index=idx, columns=px.columns)


def config_grid() -> dict:
    """开发期全部登记配置（顺序 = 尝试顺序）。"""
    return {
        "cs_sec_L5_H5": ("cs", dict(names=SECTORS, L=5, H=5)),
        "cs_sec_L10_H10": ("cs", dict(names=SECTORS, L=10, H=10)),
        "cs_sec_L5_H5_vix": ("cs", dict(names=SECTORS, L=5, H=5, vix=True)),
        "cs_ctry_L5_H5": ("cs", dict(names=COUNTRIES, L=5, H=5)),
        "cs_ctry_L10_H10": ("cs", dict(names=COUNTRIES, L=10, H=10)),
        "cs_ctry_L5_H5_vix": ("cs", dict(names=COUNTRIES, L=5, H=5, vix=True)),
        "pairs_fixed_W60": ("pairs", dict(W=60, z_in=2.0, z_out=0.0, max_hold=20)),
        "gatev_top10": ("gatev", dict(n_pairs=10)),
        "lo_sec_L5_H5_K3": ("lo", dict(names=SECTORS, L=5, H=5, K=3)),
        "lo_ctry_L5_H5_K5": ("lo", dict(names=COUNTRIES, L=5, H=5, K=5)),
        # 第二批（看过前 10 个结果后加：毛夏普为正但换手吃光，试更长周期 / 更大截面）
        "cs_sec_L21_H21": ("cs", dict(names=SECTORS, L=21, H=21)),
        "cs_ctry_L21_H21": ("cs", dict(names=COUNTRIES, L=21, H=21)),
        "cs_all_L5_H5_vix": ("cs", dict(names=SECTORS + COUNTRIES, L=5, H=5, vix=True)),
        "cs_all_L10_H10_vix": ("cs", dict(names=SECTORS + COUNTRIES, L=10, H=10, vix=True)),
    }


def build(close: pd.DataFrame, kind: str, prm: dict) -> pd.DataFrame:
    prm = dict(prm)
    if kind == "cs":
        vix = close["^VIX"] if prm.pop("vix", False) else None
        return cs_weights(close, vix=vix, **prm)
    if kind == "lo":
        return lo_weights(close, **prm)
    if kind == "pairs":
        return pair_weights(close, **prm)
    if kind == "gatev":
        return gatev_weights(close, **prm)
    raise ValueError(kind)


def benchmark_for(close: pd.DataFrame, kind: str, prm: dict) -> pd.DataFrame | None:
    if kind != "lo":
        return None
    return ew_weights(close, prm["names"], prm["L"])
