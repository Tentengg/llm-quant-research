"""新闻 + 大模型信号检验（严格按 quant/research/news_prereg.md 版本 2/2.1 执行）。

    uv run python -m quant.research.news_eval

说明：新闻只有 2026-04-29 以后的数据，这段时间与价格测试集末尾重叠。按事先登记，这里只检验新闻信号本身，
不据此修改任何价格策略；A 段（≤2026-05-31）只作参考，是否采用只看 B 段（2026-06-01 起，打分模型训练截止之后）。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import Panel, benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage, universe
from quant.features import news_features as NF
from quant.llm import news_scorer as ns

A_SEG = ("2026-04-29", "2026-05-31")
B_SEG = ("2026-06-01", None)
TOP_N = 20
MIN_REL = 0.5


def panel() -> Panel:
    sp = load_panel(None, kind="stock")
    etf = load_panel(["SPY"], kind="etf")
    j = lambda a, b: a.join(b, how="left")
    return Panel(open=j(sp.open, etf.open), close=j(sp.close, etf.close), close_raw=j(sp.close_raw, etf.close_raw),
                 dollar_volume=j(sp.dollar_volume, etf.dollar_volume), rf_annual_pct=sp.rf_annual_pct)


def daily_signal(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """s(t, ticker) = Σ 方向 × 强度 × 相关度 × 置信度（relevance ≥ 0.5 的文章；按收盘前 5 分钟规则归到交易日）。"""
    sc = NF.map_tickers(NF.prefer_best_model(ns.load_scores()))
    sc = sc[(sc["ticker"] != ns.MARKET) & (sc["relevance"] >= MIN_REL)].copy()
    # 版本 2.2 清洗规则：只采用新闻原始 symbols 标签里确实包含的公司（防止匿名化误配，例如 "U.S." → USB）
    from quant.data import news
    syms = news.load().set_index("id")["symbols"].map(
        lambda s: {str(t).upper().replace(".", "-") for t in s} if s is not None else set())
    in_tags = [t in syms.get(i, set()) for i, t in zip(sc["id"], sc["ticker"])]
    sc = sc[in_tags]
    sc["day"] = NF.assign_trading_day(sc["created_at"], cal).values
    sc = sc.dropna(subset=["day"])
    sc["v"] = sc["direction"] * sc["magnitude"] * sc["relevance"] * sc["confidence"]
    s = sc.groupby(["day", "ticker"])["v"].sum().unstack()
    return s.reindex(cal)


def forward_sector_neutral(p: Panel, h: int, sectors: pd.Series, elig: pd.DataFrame) -> pd.DataFrame:
    fwd = (p.open.shift(-(h + 1)) / p.open.shift(-1) - 1).where(elig)
    out = fwd.copy() * np.nan
    for _, cols in sectors.groupby(sectors).groups.items():
        cols = [c for c in cols if c in fwd.columns]
        if cols:
            sub = fwd[cols]
            out[cols] = sub.sub(sub.mean(axis=1), axis=0)
    return out


def ic_series(s: pd.DataFrame, y: pd.DataFrame, min_names: int = 10) -> pd.Series:
    vals = {}
    for d in s.index:
        a, b = s.loc[d], y.loc[d]
        m = a.notna() & (a != 0) & b.notna()
        if m.sum() >= min_names:
            vals[d] = a[m].corr(b[m], method="spearman")
    return pd.Series(vals, dtype=float)


def cohort_weights(s: pd.DataFrame, beta: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for d in s.index:
        x = s.loc[d].dropna()
        pos, neg = x[x > 0].nlargest(TOP_N), x[x < 0].nsmallest(TOP_N)
        if len(pos) == 0 or len(neg) == 0:
            rows[d] = pd.Series(dtype=float)
            continue
        w = pd.concat([pd.Series(1 / len(pos), index=pos.index), pd.Series(-1 / len(neg), index=neg.index)])
        b = beta.loc[d].reindex(w.index).fillna(1.0).clip(0.2, 3.0)
        w["SPY"] = -float((w * b).sum())
        rows[d] = w
    return pd.DataFrame(rows).T.fillna(0.0)


def seg_stats(r: pd.Series, ic1: pd.Series, ic5: pd.Series, bench, rf, seg) -> dict:
    s, e = pd.Timestamp(seg[0]), pd.Timestamp(seg[1]) if seg[1] else r.index.max()
    rr = r.loc[s:e]
    f = lambda ic: (float(ic.loc[s:e].mean()), float(ic.loc[s:e].mean() / ic.loc[s:e].std() * np.sqrt(ic.loc[s:e].count()))
                    if ic.loc[s:e].count() > 2 else np.nan, int(ic.loc[s:e].count()))
    return {"天数": int(len(rr)), "年化": M.cagr(rr), "夏普": M.sharpe(rr, rf), "回撤": M.max_drawdown(rr),
            "IC1(均值,t,天数)": f(ic1), "IC5(均值,t,天数)": f(ic5)}


def main() -> None:
    p = panel()
    cal = p.close.index[p.close.index >= "2026-01-01"]
    sectors = storage.load("sp500_sectors").set_index("ticker")["sector"].reindex(p.close.columns).fillna("Unknown")
    member = universe.membership_mask(storage.load("sp500_intervals"), cal).reindex(columns=p.close.columns).fillna(False)
    elig = member & p.close.loc[cal].notna()
    s = daily_signal(cal).reindex(columns=p.close.columns).where(elig)
    pc = Panel(open=p.open.loc[cal], close=p.close.loc[cal], close_raw=p.close_raw.loc[cal],
               dollar_volume=p.dollar_volume.loc[cal], rf_annual_pct=p.rf_annual_pct.loc[cal])
    y1 = forward_sector_neutral(pc, 1, sectors, elig)
    y5 = forward_sector_neutral(pc, 5, sectors, elig)
    ic1, ic5 = ic_series(s, y1), ic_series(s, y5)
    r = p.close.pct_change(fill_method=None)
    m = r["SPY"]
    beta = (r.rolling(252, min_periods=120).cov(m).div(m.rolling(252, min_periods=120).var(), axis=0)).loc[cal]
    cw = cohort_weights(s.loc["2026-04-29":], beta)
    n1 = cw
    n5 = cw.rolling(5, min_periods=1).mean()          # 每天新进 1/5，持有 5 天（重叠持仓）
    bench, rf = benchmark_returns("SPY"), p.rf_daily
    out, res = {}, {}
    for name, w in {"N1 持有1天": n1, "N5 持有5天": n5}.items():
        bt = run_backtest(w, p.open, p.close, rf_annual_pct=p.rf_annual_pct, costs=CostModel.from_settings(),
                          start="2026-04-30")
        res[name] = bt
        out[name] = {"A段(参考)": seg_stats(bt.returns, ic1, ic5, bench, rf, A_SEG),
                     "B段(决策)": seg_stats(bt.returns, ic1, ic5, bench, rf, B_SEG),
                     "年化换手": float(bt.turnover.mean() * 252), "成本拖累": float(M.cagr(bt.gross_returns) - M.cagr(bt.returns))}
    cover = {"有新闻信号的股票日": int((s.notna() & (s != 0)).sum().sum()),
             "每日平均有信号股票数": float((s.notna() & (s != 0)).sum(axis=1).loc["2026-05-01":].mean())}
    b = out["N1 持有1天"]["B段(决策)"]
    b5 = out["N5 持有5天"]["B段(决策)"]
    ic_ok = (b["IC1(均值,t,天数)"][1] or 0) > 2 or (b["IC5(均值,t,天数)"][1] or 0) > 2
    sr_ok = (b["夏普"] or 0) > 1 or (b5["夏普"] or 0) > 1
    verdict = "通过" if (ic_ok and sr_ok) else "未通过"
    print(json.dumps({"覆盖": cover, "结果": out, "采用标准": {"IC t>2": ic_ok, "夏普>1": sr_ok, "结论": verdict}},
                     ensure_ascii=False, indent=1, default=lambda x: round(float(x), 4)))
    report.save("news_eval", res, bench, rf)
    (ROOT / "reports" / "news_eval" / "verdict.json").write_text(
        json.dumps({"verdict": verdict, "ic_ok": ic_ok, "sharpe_ok": sr_ok}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
