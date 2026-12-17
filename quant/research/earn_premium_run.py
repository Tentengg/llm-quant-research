"""财报公告溢价研究流程。

    uv run python -m quant.research.earn_premium_run diag      # 开发期（≤2019）：数据覆盖、预测误差、事件研究
    uv run python -m quant.research.earn_premium_run dev       # 开发期（2008-07 – 2019）：候选配置回测
    uv run python -m quant.research.earn_premium_run holdout   # 留出期 2020-01-01 – 2026-11-20（定稿后只跑一次，锁文件）

开发期把行情、成分、财报全部截断到 2019-12-31；交易日历（交易所日程）不截断。
"""
from __future__ import annotations

import dataclasses
import json
import sys

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.data.universe import membership_mask
from quant.research import earn_premium as EP

OUT = ROOT / "reports" / "research_earn_premium"
DEV_END = pd.Timestamp("2019-12-31")
HOLD = ("2020-01-01", "2026-11-20")
DEV = ("2008-07-01", "2019-12-31")
SUB = {"2008-07–2013": ("2008-07-01", "2013-12-31"), "2014–2019": ("2014-01-01", "2019-12-31")}
THRESH = 0.002            # 单只权重变动 < 0.2% 不调（减少 1/N 漂移带来的换手）

# 开发期候选（事先写定的网格，全部计入配置数）
GRID = [EP.EPConfig(k, m, ex) for ex in ("fixed", "adaptive") for k in (2, 5) for m in (1, 2)]


# ------------------------------------------------------------------ 数据
def trading_calendar() -> pd.DatetimeIndex:
    """交易所日程：SPY 的全部交易日 + 之后 90 个工作日（预测日落在数据之后时用）。"""
    e = load_panel(["SPY"], kind="etf").close.index
    ext = pd.bdate_range(e.max() + pd.Timedelta(days=1), periods=90)
    return e.append(ext)


def load(cut) -> dict:
    cut = pd.Timestamp(cut)
    p = load_panel(None, kind="stock")
    etf = load_panel(None, kind="etf")
    sl = lambda df: df.loc[:cut]
    o, c = sl(p.open), sl(p.close)
    spy_o, spy_c = sl(etf.open["SPY"]).reindex(c.index), sl(etf.close["SPY"]).reindex(c.index)
    o, c = o.drop(columns=["SPY"], errors="ignore"), c.drop(columns=["SPY"], errors="ignore")
    iv = storage.load("sp500_intervals")
    mem = membership_mask(iv, c.index).reindex(columns=c.columns, fill_value=False)
    elig = mem & c.notna()
    ret = c.pct_change(fill_method=None)
    mkt = spy_c.pct_change(fill_method=None)
    beta = EP.rolling_beta(ret, mkt)
    earn = storage.load("earnings")
    earn = earn[pd.to_datetime(earn["announce_date"]) <= cut]
    O = o.assign(SPY=spy_o)
    C = c.assign(SPY=spy_c)
    return dict(open=O, close=C, elig=elig, beta=beta, earn=earn, ret=ret, mkt=mkt,
                rf_pct=sl(p.rf_annual_pct), rf=sl(p.rf_daily), cal=trading_calendar(), etf=etf, cut=cut)


def cost(bps=5.0) -> CostModel:
    cm = CostModel.from_settings()
    cm.slippage_bps = bps
    cm.borrow_annual = 0.003
    return cm


def bt(w, d, start, end, bps=5.0):
    return run_backtest(w, d["open"], d["close"], rf_annual_pct=d["rf_pct"], costs=cost(bps),
                        rebalance_threshold=THRESH, start=start, end=end)


def tstat(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std(ddof=1) * np.sqrt(len(r)))


def summ(res, bench, rf) -> dict:
    s = M.summary(res.returns, bench, rf, res.turnover, res.gross_returns)
    s["t值(日均)"] = tstat(res.returns)
    s["平均多头"] = float(res.exposure["long"].mean())
    return s


SHOW = ["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "Beta", "相关系数", "年化换手(单边)", "成本拖累(年化)",
        "平均多头"]


def other_returns(etf, start, end) -> dict[str, pd.Series]:
    """策略 C、core_hedge v1 的日收益（ETF 面板，只用于相关性与 80/20 组合）。"""
    from quant.portfolio import core_hedge
    from quant.strategies import trend
    cut = pd.Timestamp(end)
    o, c = etf.open.loc[:cut], etf.close.loc[:cut]
    rf = etf.rf_annual_pct.loc[:cut]
    wc, _ = trend.target_weights(c)
    rc = run_backtest(wc[wc.index >= "2004-06-01"], o, c, rf_annual_pct=rf, costs=CostModel.from_settings(),
                      start="2005-01-01", end=cut).returns
    wh = core_hedge.weights(c)
    rh = run_backtest(wh, o, c, rf_annual_pct=rf, costs=CostModel.from_settings(), start="2006-01-01",
                      end=cut).returns
    return {"C": rc.loc[start:end], "core_hedge": rh.loc[start:end]}


# ------------------------------------------------------------------ 诊断
def diag() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(DEV_END)
    cal, elig = d["cal"], d["elig"]
    earn = d["earn"]
    lines = ["# 开发期诊断（数据 ≤ 2019-12-31）\n"]
    yr = pd.to_datetime(earn["announce_date"]).dt.year
    cov = earn.groupby(yr).agg(公告数=("ticker", "size"), 公司数=("ticker", "nunique"))
    # 成分股 × 有行情 中有财报记录的比例
    et = set(earn["ticker"])
    has = elig.loc[:, [c in et for c in elig.columns]].sum(axis=1)
    cov2 = pd.DataFrame({"成分且有行情": elig.sum(axis=1), "其中有财报数据": has}).resample("YE").mean().round(0)
    cov2.index = cov2.index.year
    lines += ["\n## 财报数据覆盖（≤2019）\n", cov.loc[2005:].to_markdown(), "\n", cov2.to_markdown()]
    rx = EP.reaction_days(earn, cal)
    rx = rx[rx["R"] <= DEV_END]
    fc = EP.forecasts(rx, cal)
    fc = fc[(fc["P"] >= "2009-01-01") & (fc["P"] <= "2019-11-30")]
    fe = EP.forecast_errors(rx, fc, cal)
    # 只看预测时为成分股且有行情的
    r_i = elig.index.get_indexer(fe["P"])
    c_i = elig.columns.get_indexer(fe["ticker"])
    ok = (r_i >= 0) & (c_i >= 0)
    inu = np.zeros(len(fe), bool)
    inu[ok] = elig.to_numpy()[r_i[ok], c_i[ok]]
    fe = fe[inu]
    e = fe["err_td"]
    dist = {"预测数": len(fe), "±30 天内找到实际公告": float(e.notna().mean()),
            "误差=0": float((e == 0).mean()), "|误差|≤1": float((e.abs() <= 1).mean()),
            "|误差|≤2": float((e.abs() <= 2).mean()), "|误差|≤5": float((e.abs() <= 5).mean()),
            "实际早于预测(误差<0)": float((e < 0).mean()), "实际晚于预测(误差>0)": float((e > 0).mean()),
            "误差中位数": float(e.median()), "|误差|均值": float(e.abs().mean())}
    hist = e.clip(-10, 10).value_counts(normalize=True).sort_index()
    lines += ["\n## 预测误差（实际反应日 − 预测反应日，交易日；预测 = 一年前同季度反应日 + 364 天）\n",
              pd.Series(dist).to_frame("值").to_markdown(), "\n", hist.round(4).to_frame("占比").to_markdown()]
    # 事件研究：超额收益 AR = r_i − β_{t−1}·r_SPY，按相对预测日 / 实际日的交易日偏移平均
    ret, mkt, beta = d["ret"], d["mkt"], d["beta"].shift(1).fillna(1.0).clip(0.3, 2.5)
    ar = (ret - beta.mul(mkt, axis=0)).where(elig)
    A = ar.to_numpy()
    offs = range(-10, 6)

    def profile(ev: pd.DataFrame, col: str) -> pd.Series:
        ri = ar.index.get_indexer(ev[col])
        ci = ar.columns.get_indexer(ev["ticker"])
        # ar 的行 = 截断后的交易日（交易日历的连续一段），按行位置偏移
        out = {}
        for k in offs:
            rr = ri + k
            ok = (ci >= 0) & (ri >= 0) & (rr >= 0) & (rr < len(ar))
            v = A[rr[ok], ci[ok]]
            v = v[np.isfinite(v)]
            out[k] = (v.mean() * 1e4, v.mean() / v.std() * np.sqrt(len(v)), len(v))
        return pd.DataFrame(out, index=["bp", "t(朴素)", "n"]).T

    i0 = cal.get_loc(ar.index[0])
    assert (cal[i0:i0 + len(ar)] == ar.index).all()
    ev_act = rx[(rx["R"] >= "2009-01-01") & (rx["R"] <= "2019-11-30")]
    pa = profile(fc, "P")
    pb = profile(ev_act, "R")
    prof = pd.concat({"相对预测日P": pa, "相对实际日R（不可交易，仅对照）": pb}, axis=1)
    lines += ["\n## 事件研究：β 调整超额收益（收盘到收盘，0 = 反应日）2009–2019\n", prof.round(2).to_markdown()]
    for nm, (s, e2) in SUB.items():
        f2 = fc[(fc["P"] >= s) & (fc["P"] <= e2)]
        lines += [f"\n### 相对预测日 P：{nm}\n", profile(f2, "P").round(2).to_markdown()]
    (OUT / "diag_dev.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


# ------------------------------------------------------------------ 开发期
def dev() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(DEV_END)
    bench = d["mkt"].rename("SPY")
    rf = d["rf"]
    res, rows = {}, {}
    for cfg in GRID:
        w = EP.build(d["earn"], d["cal"], d["elig"], d["beta"], cfg, "hedged")
        r = bt(w, d, *DEV)
        res[cfg.name] = r
        s = summ(r, bench, rf)
        for nm, (a, b) in SUB.items():
            s[f"夏普 {nm}"] = M.sharpe(r.returns.loc[a:b], rf)
            s[f"t {nm}"] = tstat(r.returns.loc[a:b])
        rows[cfg.name] = s
        print(cfg.name, {k: round(s[k], 3) for k in ["年化收益", "夏普", "t值(日均)", "最大回撤"]}, flush=True)
    tbl = pd.DataFrame(rows).T
    cols = SHOW + [c for c in tbl.columns if c.startswith(("夏普 ", "t "))]
    print(tbl[cols].astype(float).round(3).to_string())
    lines = [f"# 开发期候选（{DEV[0]} – {DEV[1]}，SPY β 对冲，5bp/边，融券 0.3%）\n",
             f"配置数 k = {len(GRID)}，进入留出期门槛：开发期 t > {2 + 0.1 * len(GRID):.1f}\n",
             tbl[cols].astype(float).round(3).to_markdown()]
    (OUT / "dev_grid.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ 定稿配置的完整报告（开发期 / 留出期共用）
def full_report(cfg: EP.EPConfig, d: dict, start, end, tag: str, periods: dict) -> dict:
    bench = d["mkt"].rename("SPY")
    rf = d["rf"]
    runs = {}
    for mode in ("hedged", "long", "names"):
        w = EP.build(d["earn"], d["cal"], d["elig"], d["beta"], cfg, mode)
        runs[mode] = bt(w, d, start, end)
    # 对照组：全体成分股等权，同样 β 对冲（衡量幸存者偏差/等权效应，不可交易的"基线"）
    allw = EP.target_weights(d["elig"], d["elig"], d["beta"], "hedged")
    ctrl = run_backtest(allw, d["open"], d["close"], rf_annual_pct=d["rf_pct"], costs=CostModel.zero(),
                        start=start, end=end)          # 不可交易的基线：零成本、每日精确再平衡
    wh = EP.build(d["earn"], d["cal"], d["elig"], d["beta"], cfg, "hedged")
    sens = {f"{b:g}bp": bt(wh, d, start, end, b) for b in (0.0, 10.0)}
    # SPY 腿按 2bp/边（指数 ETF 允许）：把 SPY 成交量 × 3bp 加回（近似：SPY 成交 ≈ 执行后 SPY 权重的日变动）
    spy2 = {}
    for k in ("hedged", "long"):
        r0 = runs[k]
        adj = r0.returns + 0.0003 * r0.weights["SPY"].diff().abs().fillna(0.0)
        spy2[k] = dataclasses.replace(r0, returns=adj, equity=(1 + adj).cumprod())
    oth = other_returns(d["etf"], start, end)
    out = {"配置": cfg.name, "区间": {}}
    lines = [f"# {tag}：{cfg.name}（{start} – {end}）\n"]
    for pn, (a, b) in periods.items():
        tb = {}
        for k, r in {**runs, "对照:全体成分等权β对冲(零成本)": ctrl, **{f"hedged {k}": v for k, v in sens.items()},
                     **{f"{k}（SPY 2bp，近似）": v for k, v in spy2.items()}}.items():
            part = report.slice_result(r, a, b)
            s = summ(part, bench, rf)
            rr = part.returns
            s["corr_SPY"] = rr.corr(bench.reindex(rr.index))
            s["corr_C"] = rr.corr(oth["C"].reindex(rr.index))
            s["corr_core_hedge"] = rr.corr(oth["core_hedge"].reindex(rr.index))
            tb[k] = s
        # 公告股 − 对照（同一股票池内的溢价）
        sp = (sens["0bp"].returns - ctrl.returns).loc[a:b]
        tb["hedged 0bp − 对照（差，均零成本）"] = {"年化收益": sp.mean() * 252, "t值(日均)": tstat(sp),
                                   "夏普": sp.mean() / sp.std() * np.sqrt(252)}
        # 80/20 组合：core_hedge 80% + 本策略 20%（每日再平衡，近似）
        ch = oth["core_hedge"].loc[a:b]
        for k in ("hedged", "long"):
            mix = 0.8 * ch + 0.2 * runs[k].returns.reindex(ch.index).fillna(0)
            tb[f"80% core_hedge + 20% {k}"] = {"年化收益": M.cagr(mix), "年化波动": M.ann_vol(mix),
                                               "夏普": M.sharpe(mix, rf), "最大回撤": M.max_drawdown(mix)}
        tb["core_hedge 单独"] = {"年化收益": M.cagr(ch), "年化波动": M.ann_vol(ch), "夏普": M.sharpe(ch, rf),
                               "最大回撤": M.max_drawdown(ch)}
        spy = bench.loc[a:b].dropna()
        tb["SPY"] = {"年化收益": M.cagr(spy), "年化波动": M.ann_vol(spy), "夏普": M.sharpe(spy, rf),
                     "最大回撤": M.max_drawdown(spy), "t值(日均)": tstat(spy)}
        t = pd.DataFrame(tb).T
        cols = [c for c in SHOW + ["corr_SPY", "corr_C", "corr_core_hedge"] if c in t.columns]
        lines += [f"\n## {pn}（{a} – {b}）\n", t[cols].astype(float).round(3).to_markdown()]
        out["区间"][pn] = t[cols].astype(float).round(4).where(t[cols].notna(), None).to_dict(orient="index")
    for k in ("hedged", "long"):
        cr = M.crisis_table(runs[k].returns, bench)
        lines += [f"\n## 危机窗口：{k}\n", cr.to_markdown(index=False)]
        out[f"危机_{k}"] = cr.to_dict(orient="records")
    yr = pd.DataFrame({k: M.yearly(v.returns) for k, v in runs.items()})
    yr["SPY"] = M.yearly(bench.loc[start:end].dropna())
    lines += ["\n## 分年收益\n", yr.map(lambda x: f"{x:+.1%}").to_markdown()]
    (OUT / f"{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    report.save(f"research_earn_premium/{tag}", {f"{k}": v for k, v in runs.items()}, bench, rf)
    print("\n".join(lines))
    return out


FROZEN: EP.EPConfig | None = EP.EPConfig(5, 1, "fixed")   # 开发期 t 最高的配置（见 earn_premium_prereg.md）


def dev_final() -> None:
    assert FROZEN is not None
    d = load(DEV_END)
    full_report(FROZEN, d, *DEV, "dev_final", {"开发期 2008-07–2019": DEV, **SUB})


def holdout() -> None:
    lock = OUT / "HOLDOUT_DONE.json"
    if lock.exists():
        raise SystemExit(f"留出期已经跑过（{lock}），按规范拒绝再次运行。")
    assert FROZEN is not None
    OUT.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"started": str(pd.Timestamp.now()), "config": FROZEN.name}), encoding="utf-8")
    d = load(HOLD[1])
    out = full_report(FROZEN, d, *HOLD, "holdout",
                      {"留出期 2020–2026-11-20": HOLD, "2020–22": ("2020-01-01", "2022-12-31"),
                       "2023–26": ("2023-01-01", HOLD[1]), "2020 闪崩": ("2020-02-19", "2020-03-23"),
                       "2022 熊市": ("2022-01-03", "2022-10-12")})
    out["finished"] = str(pd.Timestamp.now())
    lock.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"diag": diag, "dev": dev, "dev_final": dev_final, "holdout": holdout}[sys.argv[1]]()
