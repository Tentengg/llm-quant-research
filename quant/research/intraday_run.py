"""指数 ETF 日内/隔夜研究流程。

    uv run python -m quant.research.intraday_run dev1      # 假设 1 日内动量：开发期 2016–2019
    uv run python -m quant.research.intraday_run dev2      # 假设 2 隔夜效应：开发期 2005–2019
    uv run python -m quant.research.intraday_run holdout   # 定稿配置留出期 2020-01-01 – 2026-11-20，只能跑一次（锁文件）

开发期函数把日线截断到 2019-12-31、分钟线只读 2016–2019 年的缓存文件。
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest.data import load_panel
from quant.config import ROOT
from quant.research import intraday as I
from quant.research import intraday_data as D

OUT = ROOT / "reports" / "research_intraday"
DEV_END = "2019-12-31"
HOLD = ("2020-01-01", "2026-11-20")
HOLD_SUB = {"2020–22": ("2020-01-01", "2022-12-31"), "2023–26": ("2023-01-01", "2026-11-20")}
SYMS = ["SPY", "QQQ", "IWM"]
COSTS = [2.0, 5.0, 1.0]           # 主口径 2bp/边；同时报告 5bp、1bp

# ---------------------------------------------------------------- 开发期候选（全部计入配置数）
H1_CANDS = {
    "M1 SPY r1 全部日 多空": I.MomConfig(("SPY",), "all", "ls"),
    "M2 SPY r1 全部日 只做多": I.MomConfig(("SPY",), "all", "long"),
    "M3 3ETF r1 全部日 多空": I.MomConfig(tuple(SYMS), "all", "ls"),
    "M4 SPY r1 高波动日 多空": I.MomConfig(("SPY",), "highvol", "ls"),
    "M5 SPY r1 高成交量日 多空": I.MomConfig(("SPY",), "highvolume", "ls"),
    "M6 SPY r1 宏观日 多空": I.MomConfig(("SPY",), "macro", "ls"),
    "M7 SPY r1&r12 同号 多空": I.MomConfig(("SPY",), "agree12", "ls"),
    "M8 SPY |r1|大 多空": I.MomConfig(("SPY",), "big", "ls"),
}
H2_CANDS = {
    "O1 SPY 只持隔夜": I.OnConfig({"SPY": 1.0}, "overnight"),
    "O2 QQQ 只持隔夜": I.OnConfig({"QQQ": 1.0}, "overnight"),
    "O3 IWM 只持隔夜": I.OnConfig({"IWM": 1.0}, "overnight"),
    "O4 3ETF 等权 只持隔夜": I.OnConfig({s: 1 / 3 for s in SYMS}, "overnight"),
    "O5 SPY 高VIX时只持隔夜": I.OnConfig({"SPY": 1.0}, "vix_switch", 0.8),
    "O6 SPY 跌破200日线时只持隔夜": I.OnConfig({"SPY": 1.0}, "trend"),
    "O7 SPY 日内跌才持隔夜": I.OnConfig({"SPY": 1.0}, "reversal"),
}


def panel(cut: str):
    p = load_panel(SYMS + ["^VIX"], kind="etf")
    for k in ["open", "close", "close_raw", "dollar_volume"]:
        setattr(p, k, getattr(p, k).loc[:cut])
    p.rf_annual_pct = p.rf_annual_pct.loc[:cut]
    return p


def stats(net: pd.Series, gross: pd.Series, turn: pd.Series, rf: pd.Series, bench: pd.Series) -> dict:
    net = net.dropna()
    ex = net - rf.reindex(net.index).fillna(0)
    b, c = M.beta_corr(net, bench)
    return {"年化": M.cagr(net), "波动": M.ann_vol(net), "夏普": M.sharpe(net, rf), "回撤": M.max_drawdown(net),
            "Beta": b, "corrSPY": c, "t(超额)": I.tstat(ex), "NW_t": I.nw_tstat(ex),
            "年化换手": float(turn.reindex(net.index).fillna(0).mean() * 252),
            "成本拖累": M.cagr(gross.reindex(net.index)) - M.cagr(net), "天数": len(net)}


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    pct = ["年化", "波动", "回撤", "成本拖累"]
    out = df.copy()
    for k in out.columns:
        if k in pct:
            out[k] = out[k].map(lambda v: f"{v:+.2%}")
        elif out[k].dtype.kind == "f":
            out[k] = out[k].map(lambda v: f"{v:.2f}")
    return out


def strategy_c(p_full_cut) -> pd.Series:
    from quant.research.calendar_run import strategy_c_returns
    return strategy_c_returns(p_full_cut, "2005-01-01", p_full_cut.close.index.max())


def etf_panel_all(cut: str):
    p = load_panel(None, kind="etf")
    p.open, p.close = p.open.loc[:cut], p.close.loc[:cut]
    p.rf_annual_pct = p.rf_annual_pct.loc[:cut]
    return p


def core_hedge_returns(cut: str) -> pd.Series:
    from quant.backtest.engine import CostModel, run_backtest
    from quant.portfolio.core_hedge import weights
    p = etf_panel_all(cut)
    r = run_backtest(weights(p.close), p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                     costs=CostModel.from_settings(), start="2006-01-01", end=cut)
    return r.returns


# ---------------------------------------------------------------- 假设 1
def h1_features(p, y0: int, y1: int) -> pd.DataFrame:
    bars = D.load(y0, y1)
    return I.intraday_features(bars, p.close_raw[SYMS], p.close[SYMS])


def h1_eval(feat, p, cfg, cost, s, e):
    pos = I.mom_positions(feat, cfg).loc[s:e]
    r = I.mom_returns(feat, pos, p.rf_daily, cost)
    bench = p.close["SPY"].pct_change(fill_method=None)
    st = stats(r["net"], r["gross"], r["turnover"], p.rf_daily, bench)
    st["交易天数"] = int((pos.abs().sum(axis=1) > 0).sum())
    return st, r


def dev1() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = panel(DEV_END)
    feat = h1_features(p, 2016, 2019)
    feat.to_parquet(OUT / "dev1_features.parquet")
    lines = ["# 假设 1 日内动量：开发期 2016–2019\n"]
    # 预测回归：r_last ~ r1（每个代码；含 r12；分条件）
    rows = []
    for sym in SYMS:
        x = feat.xs(sym, level="symbol").dropna(subset=["r1", "r_last"])
        for name, m in {"全部": slice(None), "r1>0": x["r1"] > 0, "r1<0": x["r1"] < 0}.items():
            xx = x.loc[m]
            beta = np.polyfit(xx["r1"], xx["r_last"], 1)[0]
            rho = xx["r1"].corr(xx["r_last"])
            hit = (np.sign(xx["r1"]) == np.sign(xx["r_last"])).mean()
            rows.append({"代码": sym, "样本": name, "n": len(xx), "beta": beta, "corr": rho,
                         "R2%": rho ** 2 * 100, "同号率": hit,
                         "sign(r1)·r_last bp": (np.sign(xx["r1"]) * xx["r_last"]).mean() * 1e4,
                         "t": I.tstat(np.sign(xx["r1"]) * xx["r_last"])})
        x12 = x.dropna(subset=["r12"])
        rows.append({"代码": sym, "样本": "r12 单独", "n": len(x12), "beta": np.polyfit(x12["r12"], x12["r_last"], 1)[0],
                     "corr": x12["r12"].corr(x12["r_last"]), "R2%": x12["r12"].corr(x12["r_last"]) ** 2 * 100,
                     "同号率": (np.sign(x12["r12"]) == np.sign(x12["r_last"])).mean(),
                     "sign(r1)·r_last bp": (np.sign(x12["r12"]) * x12["r_last"]).mean() * 1e4,
                     "t": I.tstat(np.sign(x12["r12"]) * x12["r_last"])})
    reg = pd.DataFrame(rows)
    print(reg.round(4).to_string(index=False))
    lines += ["## 预测关系（r_last = 15:31 → 官方收盘）\n", reg.round(4).to_markdown(index=False)]
    # 年度稳定性（SPY）
    x = feat.xs("SPY", level="symbol")
    yr = (np.sign(x["r1"]) * x["r_last"]).groupby(x.index.year).agg(["mean", "count", I.tstat])
    yr["mean"] *= 1e4
    print(yr.round(2))
    lines += ["\n## SPY sign(r1)·r_last 按年（bp）\n", yr.round(2).to_markdown()]
    # 候选策略
    tbl = {}
    for k, cfg in H1_CANDS.items():
        for cost in COSTS:
            st, _ = h1_eval(feat, p, cfg, cost, "2016-01-01", DEV_END)
            tbl[(k, f"{cost:g}bp")] = st
    tbl = pd.DataFrame(tbl).T
    print(fmt(tbl).to_string())
    lines += [f"\n## 候选策略（2016–2019；k={len(H1_CANDS)}，门槛 t > {2 + 0.1 * len(H1_CANDS):.1f}）\n",
              fmt(tbl).to_markdown()]
    # 数据检查：最后一根分钟线收盘 vs 官方收盘
    (OUT / "dev1_stats.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- 假设 2
def h2_eval(p, cfg, cost, s, e):
    ron, rid = I.on_id_returns(p.open[SYMS], p.close[SYMS])
    on, idp = I.on_positions(p.close[SYMS], p.open[SYMS], cfg, p.close["^VIX"])
    r = I.on_strategy_returns(on, idp, ron, rid, p.rf_daily, cost)
    r = {k: v.loc[s:e] for k, v in r.items()}
    bench = p.close["SPY"].pct_change(fill_method=None)
    return stats(r["net"], r["gross"], r["turnover"], p.rf_daily, bench), r


def dev2() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = panel(DEV_END)
    bench = p.close["SPY"].pct_change(fill_method=None)
    lines = ["# 假设 2 隔夜效应：开发期 2005–2019\n"]
    ron, rid = I.on_id_returns(p.open[SYMS], p.close[SYMS])
    rows = []
    for sym in SYMS:
        for nm, (s, e) in {"2005–11": ("2005", "2011"), "2012–19": ("2012", "2019"), "2005–19": ("2005", "2019")}.items():
            a, b = ron[sym].loc[s:e], rid[sym].loc[s:e]
            rows.append({"代码": sym, "区间": nm, "隔夜bp": a.mean() * 1e4, "隔夜t": I.tstat(a),
                         "日内bp": b.mean() * 1e4, "日内t": I.tstat(b), "隔夜波动": a.std() * np.sqrt(252),
                         "日内波动": b.std() * np.sqrt(252)})
    desc = pd.DataFrame(rows)
    print(desc.round(3).to_string(index=False))
    lines += ["## 隔夜 vs 日内（复权，扣费前）\n", desc.round(3).to_markdown(index=False)]
    tbl = {}
    for k, cfg in H2_CANDS.items():
        for cost in COSTS:
            st, _ = h2_eval(p, cfg, cost, "2005-01-01", DEV_END)
            tbl[(k, f"{cost:g}bp")] = st
    # 基准：买入持有
    for sym in SYMS:
        r = p.close[sym].pct_change(fill_method=None).loc["2005-01-01":DEV_END]
        tbl[(f"买入持有 {sym}", "-")] = stats(r, r, r * 0, p.rf_daily, bench)
    tbl = pd.DataFrame(tbl).T
    print(fmt(tbl).to_string())
    lines += [f"\n## 候选策略（2005–2019；k={len(H2_CANDS)}，门槛 t > {2 + 0.1 * len(H2_CANDS):.1f}）\n",
              fmt(tbl).to_markdown()]
    (OUT / "dev2_stats.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- 开发期汇总 + 门槛判定
GATE = {"H1": len(H1_CANDS), "H2": len(H2_CANDS)}
REPORT_CFGS = {"H1": ["M1 SPY r1 全部日 多空", "M2 SPY r1 全部日 只做多", "M6 SPY r1 宏观日 多空"],
               "H2": ["O1 SPY 只持隔夜", "O2 QQQ 只持隔夜", "O5 SPY 高VIX时只持隔夜"]}


def combo(core: pd.Series, x: pd.Series, rf: pd.Series) -> dict:
    """core_hedge 80% + 本策略 20%（每日再平衡）vs core_hedge 单独。"""
    idx = core.index.intersection(x.index)
    c, s = core.loc[idx], x.loc[idx]
    mix = 0.8 * c + 0.2 * s
    return {"corr_core": float(c.corr(s)), "core夏普": M.sharpe(c, rf), "core回撤": M.max_drawdown(c),
            "80/20夏普": M.sharpe(mix, rf), "80/20回撤": M.max_drawdown(mix), "core年化": M.cagr(c), "80/20年化": M.cagr(mix)}


def devsummary() -> None:
    p = panel(DEV_END)
    bench = p.close["SPY"].pct_change(fill_method=None)
    rc = strategy_c(etf_panel_all(DEV_END))
    core = core_hedge_returns(DEV_END)
    feat = pd.read_parquet(OUT / "dev1_features.parquet")
    lines = ["# 开发期汇总与留出期门槛\n"]
    gate = {}
    for h, names in REPORT_CFGS.items():
        k = GATE[h]
        thr = 2 + 0.1 * k
        rows, best = {}, -np.inf
        cands = H1_CANDS if h == "H1" else H2_CANDS
        s0 = "2016-01-01" if h == "H1" else "2005-01-01"
        for name, cfg in cands.items():
            st, r = (h1_eval(feat, p, cfg, 2.0, s0, DEV_END) if h == "H1" else h2_eval(p, cfg, 2.0, s0, DEV_END))
            best = max(best, st["t(超额)"])
            if name in names:
                st["corrC"] = r["net"].corr(rc.reindex(r["net"].index))
                st.update(combo(core, r["net"], p.rf_daily))
                rows[name] = st
                cr = M.crisis_table(r["net"], bench)
                if len(cr):
                    lines += [f"\n### {name} 危机窗口（2bp）\n", cr.to_markdown(index=False)]
        gate[h] = {"k": k, "threshold_t": thr, "best_dev_t_2bp": best, "pass": bool(best > thr)}
        lines += [f"\n## {h}（2bp/边）k={k}，门槛 t>{thr:.1f}，开发期最佳 t={best:.2f} → "
                  f"{'通过' if best > thr else '未通过，不进入留出期'}\n", fmt(pd.DataFrame(rows).T).to_markdown()]
    print("\n".join(lines))
    (OUT / "dev_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "dev_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")


def holdout() -> None:
    """留出期：只对通过开发期门槛的假设运行一次。门槛未通过的假设按 RESEARCH.md 第 5 节不得进入留出期。"""
    lock = OUT / "HOLDOUT_DONE.json"
    if lock.exists():
        raise SystemExit(f"留出期已经跑过（{lock}），拒绝再次运行。")
    gate = json.loads((OUT / "dev_gate.json").read_text(encoding="utf-8"))
    passed = [h for h, g in gate.items() if g["pass"]]
    if not passed:
        raise SystemExit("两个假设都没有通过开发期门槛（t > 2 + 0.1·k），按 RESEARCH.md 第 5 节不进入留出期。")
    raise SystemExit(f"通过门槛的假设 {passed}：需先在 intraday_prereg.md 登记定稿配置后再实现留出期运行。")


if __name__ == "__main__":
    {"dev1": dev1, "dev2": dev2, "devsummary": devsummary, "holdout": holdout}[sys.argv[1]]()
