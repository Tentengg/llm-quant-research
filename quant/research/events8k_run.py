"""events8k 研究脚本。

    uv run python -m quant.research.events8k_run --stage study   # 事件研究（只用 ≤2019 的事件）
    uv run python -m quant.research.events8k_run --stage dev     # 预先登记的事件组合，开发期 2010–2019 回测
    uv run python -m quant.research.events8k_run --stage valid   # 验证期 2020–2022（定稿后只跑一次）

所有输入在构建信号前截断到 research_end()（2022-12-31）；sec_filings 本身只含 ≤2022 的申报。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.research import events8k as E
from quant.strategies.common import research_end, train_end

OUT = ROOT / "reports" / "research_events8k"
DEV = ("2010-01-01", "2019-12-31")
VALID = ("2020-01-01", "2022-12-31")
SUB = {"2010–14": ("2010-01-01", "2014-12-31"), "2015–19": ("2015-01-01", "2019-12-31")}


# ------------------------------------------------------------------ 数据
def load_all():
    from quant.strategies.run_p4 import trading_panel

    end = research_end()
    p = trading_panel()
    ds = storage.load("p4_dataset")[["date", "ticker", "sector", "beta"]]
    ds = ds[ds["date"] <= end]
    cal = p.close.index
    elig = (ds.assign(v=True).pivot(index="date", columns="ticker", values="v")
            .reindex(index=cal, columns=p.close.columns).fillna(False).astype(bool))
    beta = ds.pivot(index="date", columns="ticker", values="beta").reindex(index=cal)
    sectors = ds.drop_duplicates("ticker", keep="last").set_index("ticker")["sector"]
    fil = storage.load("sec_filings")
    fil = fil[fil["filing_date"] <= end]
    ev = E.build_events(fil, cal)
    return p, elig, beta, sectors, ev


# ------------------------------------------------------------------ 第 1 步：事件研究
def stage_study() -> None:
    p, elig, beta, sectors, ev = load_all()
    te = train_end()
    # 标签只在 ≤2019 的价格上计算：先截断，标签窗口超出 2019 的事件自然为 NaN（不偷看验证期）
    o, c, el = p.open.loc[:te], p.close.loc[:te], elig.loc[:te]
    ars = E.forward_abnormal(o, c, el, sectors)
    e = E.attach_returns(ev[ev["signal_date"] <= te], ars, el)
    OUT.mkdir(parents=True, exist_ok=True)
    full = E.event_study(e, "2009-06-01", te)
    a = E.event_study(e, *SUB["2010–14"])
    b = E.event_study(e, *SUB["2015–19"])
    tbl = full.join(a[["n", "ar_5_bp", "ar_20_bp", "ar_20_t"]].add_prefix("A_"), how="left") \
              .join(b[["n", "ar_5_bp", "ar_20_bp", "ar_20_t"]].add_prefix("B_"), how="left")
    tbl.round(2).to_csv(OUT / "event_study_dev.csv")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    show = ["n", "react_bp", "react_t", "ar_1_bp", "ar_1_t", "ar_5_bp", "ar_5_t", "ar_20_bp", "ar_20_t",
            "ar_60_bp", "ar_60_t", "A_n", "A_ar_20_bp", "A_ar_20_t", "B_n", "B_ar_20_bp", "B_ar_20_t"]
    print(tbl[show].round(1).to_string())
    print(f"\n事件数（股票池内、≤2019）：{len(e):,}；申报 {e['accession'].nunique():,} 份")


# ------------------------------------------------------------------ 第 2 步：预先登记的事件组合
# 在运行任何组合回测之前写定（依据 ≤2019 的事件研究，见 reports/research_events8k/preregistration.md）。
# 入选规则（事先写定）：股票池内事件数 n ≥ 100；全开发期在该持有期 |t| ≥ 2（按月聚类 Newey-West）；
# 2010–14 与 2015–19 两段符号相同且每段均值绝对值 ≥ 20bp。持有期默认 20 天，只有效应集中在 1–5 天时用 5 天。
# 通过：1.02（20 天 +39bp）、2.01（20 天 +68bp）、2.05 不含业绩（5 天 −31bp）。
# 另加一个文献先验的对照组合：困境做空（NT 10-K/10-Q、4.02 重述）——开发期事件只有 49 个、未通过规则，
# 保留它是为了如实检验"教科书信号"在标普 500 里是否存在；融券费按 5%/年计。
# 统一构建：单只 5% 净值，事件股一侧总敞口上限 100%，用 SPY 按 Beta 对冲（Beta 截断到 [0.3, 2.5]）。
SLEEVES: list[E.SleeveSpec] = [
    E.SleeveSpec("L_1.02_终止协议_20d", ("item_1.02",), +1, 20, 0.05, 1.0, "spy_beta", 0.003),
    E.SleeveSpec("L_2.01_完成收购_20d", ("item_2.01",), +1, 20, 0.05, 1.0, "spy_beta", 0.003),
    E.SleeveSpec("S_2.05_重组_5d", ("item_2.05_ex202",), -1, 5, 0.05, 1.0, "spy_beta", 0.01),
    E.SleeveSpec("S_困境_NT_4.02_20d", ("nt_any", "item_4.02"), -1, 20, 0.05, 1.0, "spy_beta", 0.05),
]
# 定稿规则（事先写定，看完开发期回测后机械执行）：开发期扣费夏普 ≥ 0.3 的组合等权（各 1.0）相加；
# 没有组合达标则结论为否决，验证期仍按冻结配置跑一次全部 4 个组合作记录。
# 开发期结果（2010–19 扣费夏普）：1.02 0.08、2.01 0.42、2.05 0.27、困境 −0.03 → 按规则只有 2.01 入选（2026-11-21 冻结）。
FINAL: dict[str, float] = {"L_2.01_完成收购_20d": 1.0}


def costs_for(spec: E.SleeveSpec) -> CostModel:
    base = CostModel.from_settings()
    base.borrow_annual = spec.borrow_annual
    base.borrow_overrides = {"SPY": 0.003}
    return base


def run_sleeves(stage: str) -> None:
    s, e = {"dev": DEV, "valid": VALID}[stage]
    p, elig, beta, sectors, ev = load_all()
    rf = p.rf_daily
    bench = benchmark_returns("SPY").loc[:research_end()]
    results, weights = {}, {}
    for spec in SLEEVES:
        w = E.sleeve_weights(ev, spec, elig, beta, start="2009-06-01")
        w = w.loc[:e]
        weights[spec.name] = w
        results[spec.name] = run_backtest(w, p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                                          costs=costs_for(spec), start=s, end=e)
    if FINAL:
        names = list(FINAL)
        w = E.combine_sleeves([weights[n] for n in names], [FINAL[n] for n in names])
        cm = CostModel.from_settings()
        shorts = [x for x in SLEEVES if x.name in names and x.side < 0]
        cm.borrow_annual = max([x.borrow_annual for x in shorts], default=cm.borrow_annual)
        cm.borrow_overrides = {"SPY": 0.003}
        results["组合"] = run_backtest(w, p.open, p.close, rf_annual_pct=p.rf_annual_pct, costs=cm, start=s, end=e)
    d = OUT / stage
    d.mkdir(parents=True, exist_ok=True)
    report.print_report(f"events8k {stage}", results, bench, rf)
    report.save(f"research_events8k/{stage}", results, bench, rf)
    # 相关系数：SPY、策略 C
    c_ret = strategy_c_returns().loc[s:e]
    rows = {}
    for k, r in results.items():
        rr = r.returns
        rows[k] = {"corr_SPY": rr.corr(bench.reindex(rr.index)), "corr_C": rr.corr(c_ret.reindex(rr.index)),
                   "avg_names": float((weights.get(k, r.weights).drop(columns="SPY", errors="ignore") != 0)
                                      .sum(axis=1).loc[s:e].mean()),
                   "avg_gross_ex_spy": float(r.weights.drop(columns="SPY", errors="ignore").abs().sum(axis=1).mean())}
    corr = pd.DataFrame(rows).T
    corr.round(3).to_csv(d / "correlations.csv")
    print(corr.round(3).to_string())
    for k, r in results.items():
        print(k, "分年：", {y: f"{v:+.1%}" for y, v in M.yearly(r.returns).items()})


def strategy_c_returns() -> pd.Series:
    from quant.strategies.run_p3 import build_sleeves

    etf = load_panel(None, kind="etf")
    cut = research_end()
    o, c = etf.open.loc[:cut], etf.close.loc[:cut]
    wc = build_sleeves(c)["C 趋势"]
    r = run_backtest(wc[wc.index >= "2004-06-01"], o, c, rf_annual_pct=etf.rf_annual_pct.loc[:cut],
                     costs=CostModel.from_settings(), start="2005-01-01", end=cut)
    return r.returns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["study", "dev", "valid"], default="study")
    a = ap.parse_args()
    if a.stage == "study":
        stage_study()
    elif a.stage == "dev":
        run_sleeves("dev")
    else:
        flag = OUT / "VALID_ALREADY_RUN.txt"
        if flag.exists():
            raise SystemExit(f"验证期已经跑过一次（{flag.read_text().strip()}），不允许再跑。")
        OUT.mkdir(parents=True, exist_ok=True)
        flag.write_text(f"validation run at {pd.Timestamp.now()}\nFINAL={json.dumps(FINAL, ensure_ascii=False)}\n")
        run_sleeves("valid")


if __name__ == "__main__":
    main()
