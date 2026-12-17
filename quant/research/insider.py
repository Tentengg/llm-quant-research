"""内部人公开市场买入（SEC Form 4，交易代码 P）事件组合。

经济学：高管/董事比市场更了解公司前景；卖出多出于流动性/分散化，买入（自掏腰包）才是有信息含量的信号。
文献：Lakonishok & Lee (2001)；Cohen, Malloy & Pomorski (2012) 剔除"例行"内部人后的机会型买入；
Alldredge & Blank (2019) 多名内部人集中买入更强。

无未来函数约定：
- 信息可用日 = FILING_DATE（不是交易日）。申报日 f 之后的第一个交易日开盘才能交易：
  信号行 s = 第一个 ≥ f 的交易日，回测引擎 next_open 在 s+1 开盘成交。
- 第 t 行的仓位只用 FILING_DATE ≤ t 的申报、≤ t 的收盘价（Beta 用滚动窗口）。
- "例行"内部人分类只用该内部人申报日早于事件申报日的交易（且只看之前 3 个完整日历年）。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from quant.data.universe import map_symbol, yf_symbol

BAD_TITLE = ("PREFERRED", "NOTE", "DEBENTURE", "WARRANT", "DEPOSITARY", "OPTION", "RIGHT", "UNIT", "BOND", "PFD")
CEO_CFO = ("CEO", "CFO", "CHIEF EXECUTIVE", "CHIEF FINANCIAL", "PRINCIPAL EXECUTIVE", "PRINCIPAL FINANCIAL")


@dataclass(frozen=True)
class Config:
    min_value: float = 25_000.0     # 单个事件（发行人-内部人-申报日）最低买入金额（美元）
    hold: int = 63                  # 持有交易日数（信号行起算）
    min_insiders: int = 1           # 回看 cluster_days 个日历日内不同内部人数（含当天）
    cluster_days: int = 30
    who: str = "officer_director"   # officer_director | ceo_cfo
    routine: str = "any"            # any | opportunistic（CMP：过去 3 年每年都交易、但非同月例行）| non_routine
    min_names: int = 20             # 等权分母下限：每只最多 1/min_names，剩余现金
    mode: str = "hedged"            # hedged（多头 + SPY Beta 对冲）| long（只做多，剩余现金）


def with_cfg(c: Config, **kw) -> Config:
    return replace(c, **kw)


# ---------------------------------------------------------------------------
# 1. 清洗：原始 P/S 交易 → 干净的内部人买入事件
# ---------------------------------------------------------------------------
def clean_trades(raw: pd.DataFrame) -> pd.DataFrame:
    """Form 4 / 4/A 的公开市场买卖，去掉修正/重复申报造成的重复，映射证券代码。"""
    df = raw[raw["document_type"].isin(["4", "4/A"])].copy()
    df = df[df["filing_date"].notna() & df["trans_date"].notna()]
    title = df["security_title"].fillna("").str.upper()
    df = df[~title.str.contains("|".join(BAD_TITLE), regex=True)]
    df = df[(df["trans_shares"] > 0) & (df["trans_pricepershare"] > 0)]
    lag = (df["filing_date"] - df["trans_date"]).dt.days
    df = df[(lag >= 0) & (lag <= 90)]
    want = np.where(df["trans_code"] == "P", "A", "D")
    df = df[df["trans_acquired_disp_cd"].fillna("") == want]
    # 修正申报（4/A）与重复申报：同一发行人-报告人-交易日-股数-价格只保留最早的申报
    df = df.sort_values(["filing_date", "document_type"])
    df = df.drop_duplicates(["issuercik", "owner_cik", "trans_date", "trans_code", "trans_shares",
                             "trans_pricepershare"], keep="first")
    sym = df["issuertradingsymbol"].fillna("").str.upper().str.strip().map(yf_symbol)
    df["ticker"] = [map_symbol(s, d) for s, d in zip(sym, df["filing_date"])]
    rel = df["relationship"].fillna("").str.upper()
    df["is_od"] = rel.str.contains("OFFICER") | rel.str.contains("DIRECTOR")
    t = df["title"].fillna("").str.upper()
    df["is_ceo_cfo"] = t.str.contains("|".join(CEO_CFO), regex=True)
    df["value"] = df["trans_shares"] * df["trans_pricepershare"]
    return df[["ticker", "issuercik", "owner_cik", "filing_date", "trans_date", "trans_code", "trans_shares",
               "trans_pricepershare", "value", "is_od", "is_ceo_cfo", "document_type"]].reset_index(drop=True)


def price_sanity(tr: pd.DataFrame, close_raw: pd.DataFrame, tol: float = 0.5) -> pd.DataFrame:
    """申报价格与交易日未复权收盘价偏离超过 tol 的视为单位/录入错误，剔除（也剔除代码映射错的）。"""
    cr = close_raw.ffill(limit=5).stack()
    cr.index.names = ["trans_date", "ticker"]
    px = cr.reindex(pd.MultiIndex.from_arrays([tr["trans_date"], tr["ticker"]])).to_numpy()
    ok = np.isfinite(px) & (np.abs(tr["trans_pricepershare"].to_numpy() / px - 1) < tol)
    return tr[ok].reset_index(drop=True)


def classify_routine(tr: pd.DataFrame) -> pd.Series:
    """CMP (2012)：对每笔买入，看该内部人（owner_cik，跨公司）过去 3 个完整日历年 Y-1..Y-3 的交易（P 或 S，
    且申报日早于本笔申报日）。三年每年都在同一日历月交易 → routine；三年每年都有交易但不满足 → opportunistic；
    否则 unclassified。返回与 tr 对齐的字符串 Series。"""
    y = tr["trans_date"].dt.year.to_numpy()
    m = tr["trans_date"].dt.month.to_numpy()
    out = np.array(["unclassified"] * len(tr), dtype=object)
    for owner, idx in tr.groupby("owner_cik").indices.items():
        if len(idx) < 3:
            continue
        sub = tr.iloc[idx]
        fd = sub["filing_date"].to_numpy()
        yy, mm = y[idx], m[idx]
        for j in np.where(sub["trans_code"].to_numpy() == "P")[0]:
            prior = fd < fd[j]
            Y = yy[j]
            years = [prior & (yy == Y - k) for k in (1, 2, 3)]
            if not all(s.any() for s in years):
                continue
            same = all((s & (mm == mm[j])).any() for s in years)
            out[idx[j]] = "routine" if same else "opportunistic"
    return pd.Series(out, index=tr.index)


def buy_events(tr: pd.DataFrame) -> pd.DataFrame:
    """买入事件：发行人-内部人-申报日 一行（同一申报日多笔合并），附带分类。"""
    b = tr[tr["trans_code"] == "P"].copy()
    if "routine" not in b:
        b["routine"] = classify_routine(tr).loc[b.index]
    rank = {"routine": 2, "opportunistic": 0, "unclassified": 1}
    b["rk"] = b["routine"].map(rank)
    g = b.groupby(["ticker", "owner_cik", "filing_date"])
    ev = g.agg(value=("value", "sum"), is_od=("is_od", "max"), is_ceo_cfo=("is_ceo_cfo", "max"),
               rk=("rk", "max")).reset_index()
    ev["routine"] = ev["rk"].map({v: k for k, v in rank.items()})
    return ev.drop(columns="rk")


# ---------------------------------------------------------------------------
# 2. 信号：事件 → 每个交易日的持仓名单
# ---------------------------------------------------------------------------
def signal_rows(ev: pd.DataFrame, dates: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """筛选合格事件并给出 (ticker, 信号行位置)。第 t 行只依赖 filing_date ≤ t 的事件。"""
    e = ev[ev["is_od"]]
    if cfg.who == "ceo_cfo":
        e = e[e["is_ceo_cfo"]]
    if cfg.routine == "opportunistic":
        e = e[e["routine"] == "opportunistic"]
    elif cfg.routine == "non_routine":
        e = e[e["routine"] != "routine"]
    e = e[e["value"] >= cfg.min_value]
    e = e[e["filing_date"] <= dates[-1]]
    if e.empty:
        return pd.DataFrame(columns=["ticker", "pos"])
    if cfg.min_insiders > 1:
        # 同一股票：截至本申报日（含）回看 cluster_days 日历日内不同内部人数
        keep = []
        for tk, sub in e.sort_values("filing_date").groupby("ticker"):
            fd = sub["filing_date"].to_numpy()
            ow = sub["owner_cik"].to_numpy()
            for i in range(len(sub)):
                lo = fd[i] - np.timedelta64(cfg.cluster_days, "D")
                win = (fd >= lo) & (fd <= fd[i])
                if len(set(ow[win])) >= cfg.min_insiders:
                    keep.append(sub.index[i])
        e = e.loc[keep]
    pos = dates.searchsorted(e["filing_date"].to_numpy(), side="left")
    out = pd.DataFrame({"ticker": e["ticker"].to_numpy(), "pos": pos})
    return out[out["pos"] < len(dates)].drop_duplicates()


def holdings(ev: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str], member: pd.DataFrame,
             close: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """日期 × 股票 布尔：信号行 s 起持有 hold 行（s..s+hold-1）。入场要求 s 当天是成分股且有收盘价。"""
    sig = signal_rows(ev, dates, cfg)
    sig = sig[sig["ticker"].isin(tickers)]
    col = {t: i for i, t in enumerate(tickers)}
    M = member.reindex(index=dates, columns=tickers).fillna(False).to_numpy(bool)
    C = np.isfinite(close.reindex(index=dates, columns=tickers).to_numpy(float))
    H = np.zeros((len(dates), len(tickers)), dtype=np.int32)    # 差分数组
    for tk, p in zip(sig["ticker"], sig["pos"]):
        j = col[tk]
        if not (M[p, j] and C[p, j]):
            continue
        H[p, j] += 1
        if p + cfg.hold < len(dates):
            H[p + cfg.hold, j] -= 1
    held = np.cumsum(H, axis=0) > 0
    held &= C                                                 # 没有价格的日子不持有（退市）
    return pd.DataFrame(held, index=dates, columns=tickers)


def rolling_beta(close: pd.DataFrame, spy: pd.Series, window: int = 252, minp: int = 126) -> pd.DataFrame:
    """滚动 Beta（只用 ≤ t 的收益），向 1 收缩 1/3（Blume）。"""
    r = close.pct_change(fill_method=None)
    m = spy.reindex(close.index).pct_change(fill_method=None)
    cov = r.rolling(window, min_periods=minp).cov(m)
    var = m.rolling(window, min_periods=minp).var()
    b = cov.div(var, axis=0)
    return (2 / 3 * b + 1 / 3).clip(0.2, 3.0).fillna(1.0)


def target_weights(ev: pd.DataFrame, close: pd.DataFrame, member: pd.DataFrame, spy: pd.Series,
                   cfg: Config) -> pd.DataFrame:
    """目标权重。只在持仓名单变化的日子输出一行（其余日子不调仓，让仓位自然漂移，减少换手）。"""
    dates = close.index
    tickers = list(close.columns)
    held = holdings(ev, dates, tickers, member, close, cfg)
    n = held.sum(axis=1)
    w = held.div(np.maximum(n, cfg.min_names), axis=0).astype(float)
    if cfg.mode == "hedged":
        beta = rolling_beta(close, spy)
        w["SPY"] = -(w * beta.reindex(columns=tickers)).sum(axis=1)
    else:
        w["SPY"] = 0.0
    change = held.ne(held.shift(1, fill_value=False)).any(axis=1)
    change.iloc[0] = True
    return w.loc[change]
