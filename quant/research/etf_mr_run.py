"""ETF 短期均值回复的回测脚本。

    uv run python -m quant.research.etf_mr_run dev        # 开发期：全部登记配置，输入截断到 2019-12-31
    uv run python -m quant.research.etf_mr_run holdout    # 留出期 2020-01-01 – 2026-11-20，只跑一次（锁文件）

留出期跑的配置从 etf_mr_prereg.md 里 "FINAL:" 行读取（登记后不得修改）。
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from quant.backtest import metrics as M, report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.research import etf_mr as R

OUT = ROOT / "reports" / "research_etf_mr"
LOCK = OUT / "HOLDOUT_DONE.json"
PREREG = ROOT / "quant" / "research" / "etf_mr_prereg.md"
DEV = ("2005-01-01", "2019-12-31")
HOLD = ("2020-01-01", "2026-11-20")
SEGS = {"2020–22": ("2020-01-01", "2022-12-31"), "2023–26": ("2023-01-01", "2026-11-20"),
        "2020 闪崩": ("2020-02-19", "2020-03-23"), "2022 熊市": ("2022-01-03", "2022-10-12"),
        "2025 关税": ("2025-02-19", "2025-04-08")}


def load(cut):
    p = load_panel(None, kind="etf")
    ex = storage.load("prices_extra_etf_mr")
    ex = ex[ex["ticker"] != "SPY"]
    cal = p.close.index
    for f in ("open", "close"):
        wide = ex.pivot(index="date", columns="ticker", values=f).sort_index()
        wide.index = pd.DatetimeIndex(wide.index)
        merged = pd.concat([getattr(p, f), wide.reindex(cal)], axis=1)
        setattr(p, f, merged.loc[:cut])
    p.rf_annual_pct = p.rf_annual_pct.loc[:cut]
    return p


def bt(w, p, start, end, bps=5.0):
    cm = CostModel.from_settings() if bps == 5.0 else CostModel(slippage_bps=bps)
    if bps == 0:
        cm = CostModel.zero()
    return run_backtest(w[w.index >= "2004-03-01"], p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                        costs=cm, start=start, end=end)


def tstat(r: pd.Series, rf: pd.Series) -> float:
    ex = (r - rf.reindex(r.index).fillna(0.0)).dropna()
    return float(ex.mean() / ex.std(ddof=1) * np.sqrt(len(ex)))


def stats(res, p, bench, others: dict, s, e) -> dict:
    r = res.returns.loc[s:e]
    sm = M.summary(r, bench, p.rf_daily, res.turnover, res.gross_returns)
    out = {k: sm.get(k) for k in ["年化收益", "年化波动", "夏普", "最大回撤", "Beta", "相关系数",
                                   "年化换手(单边)", "成本拖累(年化)"]}
    out["corrSPY"] = out.pop("相关系数")
    out["t"] = tstat(r, p.rf_daily)
    out["平均总杠杆"] = float(res.exposure["gross"].loc[s:e].mean())
    for k, o in others.items():
        out[f"corr_{k}"] = float(r.corr(o.reindex(r.index)))
    out["危机"] = {row["窗口"]: round(row["策略"], 4) for _, row in M.crisis_table(r, bench).iterrows()}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def reference_returns(p, start, end) -> dict:
    from quant.portfolio import core_hedge
    from quant.strategies import trend
    wc, _ = trend.target_weights(p.close[[c for c in p.close.columns if c in _etf_cols()]])
    c = bt(wc, p, start, end).returns
    ch = bt(core_hedge.weights(p.close[[c for c in p.close.columns if c in _etf_cols()]]), p, start, end).returns
    return {"C": c, "core_hedge": ch}


def _etf_cols():
    return set(load_panel(None, kind="etf").close.columns)


def run_one(name, p, start, end, bench, refs, extra_bps=()):
    kind, prm = R.config_grid()[name]
    w = R.build(p.close, kind, prm)
    res = bt(w, p, start, end)
    out = {"5bp": stats(res, p, bench, refs, start, end)}
    r0 = bt(w, p, start, end, 0.0).returns.loc[start:end]
    out["0bp_夏普"] = round(M.sharpe(r0, p.rf_daily), 3)
    out["0bp_t"] = round(tstat(r0, p.rf_daily), 3)
    out["0bp_分段夏普"] = {f"{y0}–{y0 + 4}": round(M.sharpe(r0.loc[str(y0):str(y0 + 4)], p.rf_daily), 2)
                         for y0 in range(r0.index[0].year, r0.index[-1].year + 1, 5)}
    for b in extra_bps:
        out[f"{b:g}bp"] = stats(bt(w, p, start, end, b), p, bench, refs, start, end)
    bw = R.benchmark_for(p.close, kind, prm)
    if bw is not None:
        rb = bt(bw, p, start, end)
        act = res.returns - rb.returns
        out["对照等权"] = stats(rb, p, bench, refs, start, end)
        out["超额_vs_等权"] = {"年化": round(float(act.mean() * 252), 4),
                             "跟踪误差": round(float(act.std() * np.sqrt(252)), 4),
                             "IR": round(float(act.mean() / act.std() * np.sqrt(252)), 3),
                             "t": round(float(act.mean() / act.std() * np.sqrt(len(act))), 3)}
    return out, res


def dev():
    p = load(DEV[1])
    bench = benchmark_returns("SPY").loc[:DEV[1]]
    refs = reference_returns(p, *DEV)
    out = {}
    for name in R.config_grid():
        kind, prm = R.config_grid()[name]
        extra = (10.0,) if (kind in ("cs", "lo") and prm["names"] == R.COUNTRIES) or kind == "gatev" else ()
        out[name], _ = run_one(name, p, *DEV, bench, refs, extra)
        s = out[name]["5bp"]
        print(f"{name:22s} SR {s['夏普']:6.2f} t {s['t']:6.2f} CAGR {s['年化收益']:7.2%} vol {s['年化波动']:6.2%} "
              f"DD {s['最大回撤']:7.2%} TO {s['年化换手(单边)']:6.1f} drag {s['成本拖累(年化)']:6.2%} "
              f"gross SR {out[name]['0bp_夏普']:5.2f} t {out[name]['0bp_t']:5.2f} {out[name]['0bp_分段夏普']} corrC {s['corr_C']:5.2f}"
              + (f"  act t {out[name]['超额_vs_等权']['t']:5.2f}" if "超额_vs_等权" in out[name] else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def final_configs() -> list[str]:
    m = re.search(r"^FINAL:\s*(.+)$", PREREG.read_text(encoding="utf-8"), re.M)
    if not m:
        raise SystemExit("prereg 里没有 FINAL: 行，先登记")
    return [x.strip() for x in m.group(1).split(",") if x.strip()]


def holdout():
    if LOCK.exists():
        raise SystemExit(f"留出期已经跑过（{LOCK}），拒绝再次运行")
    names = final_configs()
    OUT.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps({"started": datetime.now().isoformat(timespec="seconds"), "configs": names},
                               ensure_ascii=False), encoding="utf-8")
    p = load(HOLD[1])
    bench = benchmark_returns("SPY").loc[:HOLD[1]]
    refs = reference_returns(p, *HOLD)
    out, results = {}, {}
    for name in names:
        kind, prm = R.config_grid()[name]
        extra = (10.0,) if kind == "gatev" or prm.get("names") == R.COUNTRIES else ()
        res_all, res = run_one(name, p, *HOLD, bench, refs, extra)
        r = res.returns.loc[HOLD[0]:HOLD[1]]
        res_all["分段"] = {}
        for seg, (s, e) in SEGS.items():
            rs = r.loc[s:e]
            res_all["分段"][seg] = {"区间收益": round(float((1 + rs).prod() - 1), 4),
                                   "夏普": round(M.sharpe(rs, p.rf_daily), 3) if len(rs) > 20 else None,
                                   "最大回撤": round(M.max_drawdown(rs), 4)}
        ch = refs["core_hedge"].reindex(r.index)
        combo = 0.8 * ch + 0.2 * r
        res_all["core_hedge"] = {
            "corr": round(float(r.corr(ch)), 4),
            "core_hedge 夏普": round(M.sharpe(ch, p.rf_daily), 3), "core_hedge 回撤": round(M.max_drawdown(ch), 4),
            "80/20 夏普": round(M.sharpe(combo, p.rf_daily), 3), "80/20 回撤": round(M.max_drawdown(combo), 4),
            "core_hedge 年化": round(M.cagr(ch), 4), "80/20 年化": round(M.cagr(combo), 4)}
        s5 = res_all["5bp"]
        res_all["采用"] = bool(s5["夏普"] > 0.5 and s5["t"] > 2)
        if "超额_vs_等权" in res_all:
            res_all["采用"] = bool(res_all["采用"] and res_all["超额_vs_等权"]["t"] > 2)
        out[name], results[name] = res_all, res
        print(name, json.dumps(res_all, ensure_ascii=False, default=str))
    report.save("research_etf_mr", results, bench, p.rf_daily)
    (OUT / "holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    LOCK.write_text(json.dumps({"started": json.loads(LOCK.read_text())["started"],
                                "finished": datetime.now().isoformat(timespec="seconds"), "configs": names,
                                "adopted": {k: v["采用"] for k, v in out.items()}}, ensure_ascii=False),
                    encoding="utf-8")


if __name__ == "__main__":
    {"dev": dev, "holdout": holdout}[sys.argv[1]]()
