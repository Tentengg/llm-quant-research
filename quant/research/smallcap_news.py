"""中小盘新闻信号（严格按 quant/research/smallcap_news_prereg.md 执行）。

    uv run python -m quant.research.smallcap_news select   # 按流动性选出要打分的股票，写 data/smallcap_eligible.parquet
    uv run python -m quant.research.smallcap_news eval     # 打分完成后运行检验
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import Panel, benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import news, storage
from quant.features import news_features as NF
from quant.llm import news_scorer as ns

A_SEG = ("2026-04-29", "2026-05-31")
B_START = "2026-06-01"
TOP_N = 30
MIN_PRICE, MIN_DV = 3.0, 2_000_000


def small_panel() -> Panel:
    df = storage.load("prices_smallcap")
    etf = load_panel(["IWM", "SPY"], kind="etf")
    piv = lambda f: df.pivot(index="date", columns="ticker", values=f).reindex(etf.close.index)
    j = lambda a, b: a.join(b, how="left")
    return Panel(open=j(piv("open"), etf.open), close=j(piv("close"), etf.close),
                 close_raw=j(piv("close_raw"), etf.close_raw), dollar_volume=j(piv("dollar_volume"), etf.dollar_volume),
                 rf_annual_pct=etf.rf_annual_pct)


def select() -> pd.DataFrame:
    df = storage.load("prices_smallcap")
    g = df[df["date"] >= "2026-01-01"].groupby("ticker").agg(px=("close_raw", "median"), dv=("dollar_volume", "median"))
    elig = g[(g["px"] >= MIN_PRICE) & (g["dv"] >= MIN_DV)].reset_index()
    storage.save(elig, "smallcap_eligible")
    return elig


def eligible_mask(p: Panel, tickers: list[str]) -> pd.DataFrame:
    cols = [t for t in tickers if t in p.close.columns]
    adv = p.dollar_volume[cols].rolling(20, min_periods=15).median()
    return (p.close_raw[cols] >= MIN_PRICE) & (adv >= MIN_DV) & p.close[cols].notna()


def daily_signal(cal: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    sc = NF.map_tickers(NF.prefer_best_model(ns.load_scores()))
    sc = sc[(sc["model"] == ns.OPENAI_MODEL) & (sc["ticker"] != ns.MARKET) & (sc["relevance"] >= 0.5)].copy()
    syms = news.load().set_index("id")["symbols"].map(
        lambda s: {str(t).upper().replace(".", "-") for t in s} if s is not None else set())
    sc = sc[[t in syms.get(i, set()) for i, t in zip(sc["id"], sc["ticker"])]]   # 清洗规则 2.2
    sc = sc[sc["ticker"].isin(cols)]
    sc["day"] = NF.assign_trading_day(sc["created_at"], cal).values
    sc = sc.dropna(subset=["day"])
    sc["v"] = sc["direction"] * sc["magnitude"] * sc["relevance"] * sc["confidence"]
    return sc.groupby(["day", "ticker"])["v"].sum().unstack().reindex(index=cal, columns=cols)


def ic_series(s, y, min_names=10):
    out = {}
    for d in s.index:
        a, b = s.loc[d], y.loc[d]
        m = a.notna() & (a != 0) & b.notna()
        if m.sum() >= min_names:
            out[d] = a[m].corr(b[m], method="spearman")
    return pd.Series(out, dtype=float)


def cohort(s: pd.DataFrame, beta: pd.Series, long_only: bool = False) -> pd.DataFrame:
    rows = {}
    for d in s.index:
        x = s.loc[d].dropna()
        pos, neg = x[x > 0].nlargest(TOP_N), x[x < 0].nsmallest(TOP_N)
        if len(pos) == 0 or (not long_only and len(neg) == 0):
            rows[d] = pd.Series(dtype=float)
            continue
        w = pd.Series(1 / len(pos), index=pos.index)
        if not long_only:
            w = pd.concat([w, pd.Series(-1 / len(neg), index=neg.index)])
        b = float(beta.get(d, 1.0)) if pd.notna(beta.get(d, np.nan)) else 1.0
        w["IWM"] = -float(w.sum()) * float(np.clip(b, 0.2, 3.0)) if not long_only else 0.0
        rows[d] = w
    return pd.DataFrame(rows).T.fillna(0.0)


def evaluate() -> dict:
    p = small_panel()
    cal = p.close.index[p.close.index >= "2026-02-01"]
    elig_t = storage.load("smallcap_eligible")["ticker"].tolist()
    E = eligible_mask(p, elig_t).loc[cal]
    cols = list(E.columns)
    s = daily_signal(cal, cols).where(E)
    o = p.open[cols].loc[cal]
    def resid(h):
        fwd = (o.shift(-(h + 1)) / o.shift(-1) - 1).where(E)
        return fwd.sub(fwd.mean(axis=1), axis=0)
    ic1, ic5 = ic_series(s, resid(1)), ic_series(s, resid(5))
    r = p.close.pct_change(fill_method=None)
    # 组合的 IWM 对冲 Beta：股票池等权组合对 IWM 的 60 日 Beta（逐日，只用过去数据）
    pool = r[cols].where(E.reindex(r.index).fillna(False)).mean(axis=1)
    beta = pool.rolling(60, min_periods=40).cov(r["IWM"]) / r["IWM"].rolling(60, min_periods=40).var()
    cm = CostModel(slippage_bps=15, sec_fee_rate=0.0000278, borrow_annual=0.03, financing_spread_annual=0.01)
    S = s.loc["2026-04-29":]
    variants = {"N1 多空": cohort(S, beta), "N5 多空": cohort(S, beta).rolling(5, min_periods=1).mean(),
                "N1 只做多": cohort(S, beta, long_only=True),
                "N5 只做多": cohort(S, beta, long_only=True).rolling(5, min_periods=1).mean()}
    bench, rf = benchmark_returns("IWM"), p.rf_daily
    res, out = {}, {}

    def seg(rr, a, e=None):
        rr = rr.loc[a:e] if e else rr.loc[a:]
        return {"天数": int(len(rr)), "年化": M.cagr(rr), "夏普": M.sharpe(rr, rf), "回撤": M.max_drawdown(rr)}

    def icstat(ic, a, e=None):
        x = ic.loc[a:e] if e else ic.loc[a:]
        return (float(x.mean()), float(x.mean() / x.std() * np.sqrt(x.count())) if x.count() > 2 else np.nan, int(x.count()))

    for k, w in variants.items():
        bt = run_backtest(w, p.open, p.close, rf_annual_pct=p.rf_annual_pct, costs=cm, start="2026-04-30")
        res[k] = bt
        out[k] = {"A段(参考)": seg(bt.returns, *A_SEG), "B段(决策)": seg(bt.returns, B_START),
                  "年化换手": float(bt.turnover.mean() * 252),
                  "成本拖累": float(M.cagr(bt.gross_returns) - M.cagr(bt.returns))}
    cover = {"股票池平均每日只数": float(E.sum(axis=1).loc[B_START:].mean()),
             "每日平均有信号股票数": float((s.notna() & (s != 0)).sum(axis=1).loc[B_START:].mean())}
    ics = {"IC1 B段(均值,t,天数)": icstat(ic1, B_START), "IC5 B段(均值,t,天数)": icstat(ic5, B_START),
           "IC1 A段": icstat(ic1, *A_SEG), "IC5 A段": icstat(ic5, *A_SEG)}
    ic_ok = (ics["IC1 B段(均值,t,天数)"][1] or 0) > 2 or (ics["IC5 B段(均值,t,天数)"][1] or 0) > 2
    sr_ok = max(out["N1 多空"]["B段(决策)"]["夏普"] or -9, out["N5 多空"]["B段(决策)"]["夏普"] or -9) > 1
    result = {"覆盖": cover, "IC": ics, "组合": out,
              "采用标准": {"IC t>2": ic_ok, "多空夏普>1": sr_ok, "结论": "通过" if ic_ok and sr_ok else "未通过"}}
    report.save("smallcap_news", res, bench, rf)
    (ROOT / "reports" / "smallcap_news" / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1, default=lambda v: round(float(v), 4)), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1, default=lambda v: round(float(v), 4)))
    return result


if __name__ == "__main__":
    {"select": lambda: print(select().describe()), "eval": evaluate}[sys.argv[1] if len(sys.argv) > 1 else "eval"]()
