"""基本面因子（按时点对齐）。

由 SEC companyfacts 原始记录构造每个季度末的指标，再按"所用数据中最晚的申报日"决定何时可用：
申报日 d 之后的第一个交易日起才进入信号（与财报特征同一规则）。

因子（都是学术上在大盘股中长期有效的类别）：
- 价值：账面市值比 bm、盈利收益率 ey、销售/市值 sp、经营现金流/市值 cfy
- 质量：毛利/总资产 gpa（Novy-Marx）、ROE、应计项目 accruals（越高越差）、杠杆 leverage
- 成长/投资：资产增长 asset_growth（越高越差）、销售增长 sales_growth、股本净发行 issuance（越高越差）
- 规模：log_mcap（真实市值）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.data import Panel
from quant.data.fundamentals import FLOW_TAGS, INSTANT_TAGS, SHARE_TAGS

FUND_FEATURES = ["bm", "ey", "sp", "cfy", "gpa", "roe", "accruals", "leverage",
                 "asset_growth", "sales_growth", "issuance", "log_mcap"]
STALE_DAYS = 400  # 超过这么久没有新申报的数据视为失效


def _priority(concept: str, tag: str) -> int:
    tags = FLOW_TAGS.get(concept) or INSTANT_TAGS.get(concept) or [t for _, t in SHARE_TAGS.get(concept, [])]
    return tags.index(tag) if tag in tags else 99


def first_filed(raw: pd.DataFrame) -> pd.DataFrame:
    """同一 (概念, 起, 止) 只保留最早申报的数值；同日申报按标签优先级。"""
    df = raw.copy()
    df["prio"] = [_priority(c, t) for c, t in zip(df["concept"], df["tag"])]
    df = df.sort_values(["filed", "prio"])
    return df.drop_duplicates(["concept", "start", "end"], keep="first")


def quarterly_flows(df: pd.DataFrame, concept: str) -> pd.DataFrame:
    """单季度数值 (end, val, avail)。
    来源一：直接披露的单季（约 90 天）。
    来源二：同一财年起点的"年初至今"累计值（约 90/180/270/365 天）相邻相减——现金流量表通常只给累计值，
           第四季度也由 全年 − 前三季度累计 得到。可用日 = 两期中较晚的申报日。
    同一季度两种来源都有时，取最早可用的那个。"""
    f = df[df["concept"] == concept].dropna(subset=["start"])
    dur = (f["end"] - f["start"]).dt.days
    direct = f[(dur >= 80) & (dur <= 100)][["start", "end", "val", "filed"]]
    rows = [direct.rename(columns={"filed": "avail"})]
    ytd = f[((dur >= 80) & (dur <= 100)) | ((dur >= 170) & (dur <= 190)) | ((dur >= 260) & (dur <= 285))
            | ((dur >= 350) & (dur <= 380))]
    for s0, g in ytd.groupby("start"):
        g = g.sort_values(["end", "filed"]).drop_duplicates("end", keep="first")
        e, v, fl = g["end"].to_numpy(), g["val"].to_numpy(), g["filed"].to_numpy()
        for i in range(1, len(g)):
            gap = (e[i] - e[i - 1]) / np.timedelta64(1, "D")
            if 80 <= gap <= 100:
                rows.append(pd.DataFrame({"start": [pd.Timestamp(e[i - 1]) + pd.Timedelta(days=1)], "end": [e[i]],
                                          "val": [v[i] - v[i - 1]], "avail": [max(fl[i], fl[i - 1])]}))
    # 来源三：全年 − 三个直接披露的单季（公司分别披露单季、没有累计值时）
    q = direct
    fy = f[(dur >= 350) & (dur <= 380)][["start", "end", "val", "filed"]]
    for s0, e0, v0, fl0 in fy.itertuples(index=False):
        inside = q[(q["start"] >= s0 - pd.Timedelta(days=10)) & (q["end"] <= e0 - pd.Timedelta(days=60))]
        if len(inside) == 3:
            rows.append(pd.DataFrame({"start": [inside["end"].max() + pd.Timedelta(days=1)], "end": [e0],
                                      "val": [v0 - inside["val"].sum()], "avail": [max(fl0, inside["filed"].max())]}))
    out = pd.concat(rows, ignore_index=True)
    if out.empty:
        return pd.DataFrame(columns=["end", "val", "avail"])
    out["end"] = pd.to_datetime(out["end"]).dt.normalize()
    out = out.sort_values(["end", "avail"]).drop_duplicates("end", keep="first")
    return out[["end", "val", "avail"]].reset_index(drop=True)


def ttm(qf: pd.DataFrame) -> pd.DataFrame:
    """滚动四个季度合计；要求四个季度连续（跨度 ≤ 300 天）。"""
    if len(qf) < 4:
        return pd.DataFrame(columns=["end", "val", "avail"])
    v, e, a = qf["val"].to_numpy(), qf["end"].to_numpy(), qf["avail"].to_numpy()
    rows = []
    for i in range(3, len(qf)):
        if (e[i] - e[i - 3]) / np.timedelta64(1, "D") <= 300:
            rows.append((e[i], v[i - 3:i + 1].sum(), a[i - 3:i + 1].max()))
    return pd.DataFrame(rows, columns=["end", "val", "avail"])


def instants(df: pd.DataFrame, concept: str) -> pd.DataFrame:
    f = df[df["concept"] == concept][["end", "val", "filed"]].sort_values(["end", "filed"])
    return f.drop_duplicates("end", keep="first").rename(columns={"filed": "avail"}).reset_index(drop=True)


def _asof(series: pd.DataFrame, when: pd.Timestamp, tol_days: int = 45) -> tuple[float, pd.Timestamp] | None:
    """series 中期末日期离 when 最近（±tol_days）的那条。"""
    if series.empty:
        return None
    d = (series["end"] - when).dt.days.abs()
    i = d.idxmin()
    return (series.at[i, "val"], series.at[i, "avail"]) if d[i] <= tol_days else None


def quarter_table(raw_t: pd.DataFrame) -> pd.DataFrame:
    """单只股票：每个季度末一行，含各指标及其可用日期。"""
    df = first_filed(raw_t)
    flows = {c: ttm(quarterly_flows(df, c)) for c in FLOW_TAGS}
    inst = {c: instants(df, c) for c in list(INSTANT_TAGS) + list(SHARE_TAGS)}
    ends = inst["assets"]["end"] if not inst["assets"].empty else pd.Series(dtype="datetime64[ns]")
    rows = []
    for E in ends:
        row, av = {"end": E}, []

        def get(kind, c, when=E, tol=45, key=None):
            hit = _asof((flows if kind == "f" else inst)[c], when, tol)
            if hit is not None:
                row[key or c] = hit[0]
                av.append(hit[1])

        for c in FLOW_TAGS:
            get("f", c, tol=10)
        for c in INSTANT_TAGS:
            get("i", c, tol=10)
        get("i", "shares", tol=120)                      # 封面股数日期通常在期末之后
        get("i", "assets", E - pd.Timedelta(days=365), key="assets_lag4")
        get("f", "revenue", E - pd.Timedelta(days=365), key="revenue_lag4")
        get("i", "shares", E - pd.Timedelta(days=365), tol=120, key="shares_lag4")
        sh = _asof(inst["shares"], E, 120)
        row["shares_end"] = inst["shares"].loc[(inst["shares"]["end"] - E).dt.days.abs().idxmin(), "end"] if sh else pd.NaT
        row["avail"] = max(av) if av else pd.NaT
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["end", "avail"])


def daily_fundamentals(p: Panel, raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """把季度表按可用日期铺到交易日历上，并计算因子（宽表：日期 × 股票）。"""
    cal = p.close.index
    cols = p.close.columns
    base = ["revenue", "cogs", "gross_profit", "net_income", "cfo", "assets", "liabilities", "equity",
            "shares", "assets_lag4", "revenue_lag4", "shares_lag4"]
    M = {k: pd.DataFrame(np.nan, index=cal, columns=cols) for k in base + ["mcap"]}
    for t, g in raw.groupby("ticker"):
        if t not in cols:
            continue
        qt = quarter_table(g).dropna(subset=["avail"])
        if qt.empty:
            continue
        qt = qt.sort_values(["avail", "end"]).drop_duplicates("avail", keep="last")
        pos = cal.searchsorted(qt["avail"].to_numpy(), side="right")   # 申报日之后的第一个交易日
        keep = pos < len(cal)
        qt, pos = qt[keep], pos[keep]
        for k in base:
            if k in qt:
                s = pd.Series(np.nan, index=cal)
                s.iloc[pos] = qt[k].to_numpy()
                M[k][t] = s.ffill(limit=int(STALE_DAYS * 252 / 365))
        # 市值：申报的股数 × 股数日期的真实股价 × 之后的复权价格涨跌（对拆股不敏感）
        if "shares" in qt and qt["shares"].notna().any():
            ref = pd.Series(np.nan, index=cal)
            se = qt["shares_end"].fillna(qt["end"])
            ref_pos = np.clip(cal.searchsorted(se.to_numpy(), side="right") - 1, 0, len(cal) - 1)
            raw_ref = p.close_raw[t].to_numpy()[ref_pos]
            adj_ref = p.close[t].to_numpy()[ref_pos]
            ref.iloc[pos] = qt["shares"].to_numpy() * raw_ref / adj_ref
            M["mcap"][t] = ref.ffill(limit=int(STALE_DAYS * 252 / 365)) * p.close[t]
    gp = M["gross_profit"].fillna(M["revenue"] - M["cogs"])
    mcap = M["mcap"].where(M["mcap"] > 0)
    assets = M["assets"].where(M["assets"] > 0)
    eq_pos = M["equity"].where(M["equity"] > 0)
    return {
        "bm": M["equity"] / mcap,
        "ey": M["net_income"] / mcap,
        "sp": M["revenue"] / mcap,
        "cfy": M["cfo"] / mcap,
        "gpa": gp / assets,
        "roe": M["net_income"] / eq_pos,
        "accruals": (M["net_income"] - M["cfo"]) / assets,
        "leverage": M["liabilities"] / assets,
        "asset_growth": M["assets"] / M["assets_lag4"].where(M["assets_lag4"] > 0) - 1,
        "sales_growth": M["revenue"] / M["revenue_lag4"].where(M["revenue_lag4"] > 0) - 1,
        "issuance": M["shares"] / M["shares_lag4"].where(M["shares_lag4"] > 0) - 1,
        "log_mcap": np.log(mcap),
    }
