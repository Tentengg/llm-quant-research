"""GDELT 危机关注度研究：开发期评估 + 定稿 + 一次性验证。

    uv run python -m quant.research.gdelt_data        # 下载/缓存 GDELT（2017-01-01 – 2022-12-31）
    uv run python -m quant.research.gdelt_run dev     # 开发期：所有输入截断到 2019-12-31
    uv run python -m quant.research.gdelt_run valid   # 验证期：只允许运行一次（需先有 frozen_config.json）

事先登记的决策规则（在看任何行情结果之前写定）：
开发期评估窗口 W = GDELT 特征进入压力分之后的开发期（约 2017-10 – 2019-12）。配置通过当且仅当
  (a) W 内 夏普[波动管理SPY × risk_scale(增强)] − 夏普[同上 × risk_scale(纯价格)] ≥ −0.05；
  (b) W 内 最大回撤(增强) ≥ 最大回撤(纯价格) − 1 个百分点；
  (c) 开发期 4 个回撤区间里，增强分首次 ≥ 0.65 的日期都不晚于纯价格分（纯价格分没触发的区间不算晚），
      且至少一个区间更早。
优先 A3（主配置），A3 不过才看 B1；都不过 → 开发期结论"不采用"，验证期仍对 A3 只跑一次，仅作报告。
验证期确认（2020–2022，跑一次）：采用当且仅当 开发期通过 且
  夏普(增强叠加) ≥ 夏普(纯价格叠加)、最大回撤(增强) ≥ 最大回撤(纯价格) − 1pp、
  夏普(C + 0.5×D 增强) ≥ 夏普(C + 0.5×D 纯价格) − 0.02。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from quant.backtest import metrics as M, report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import settings
from quant.data import storage
from quant.research import gdelt as G
from quant.research import gdelt_data as GD
from quant.strategies import regime, trend
from quant.strategies.common import guard_period, research_end, train_end
from quant.strategies.run_p3 import combine

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "research_gdelt"
DEV_EPISODES = G.EPISODES


def build(cut: pd.Timestamp):
    """所有输入截断到 cut 后再计算信号。返回 (panel, 各压力分, GDELT 特征, 仓位字典)。"""
    p = load_panel(None, kind="etf")
    p.open, p.close = p.open.loc[:cut], p.close.loc[:cut]
    br = storage.load("breadth_sp500_ma50").set_index("date")["breadth"].loc[:cut]   # 只读
    daily = GD.load_daily(end=cut)
    pf = G.price_features(p.close, br)
    gf = G.gdelt_features(daily, p.close.index)
    scores = {"价格": regime.stress_score(pf)}
    for k, cfg in G.CONFIGS.items():
        scores[k] = G.augmented_stress(pf, gf, cfg)
    scores["仅GDELT"] = G.gdelt_only_score(gf, G.CONFIGS["A3"])
    vm = regime.vol_managed(p.close["SPY"]).dropna().to_frame()
    wc, _ = trend.target_weights(p.close)
    sleeves = {"C 趋势": wc, "D 波动管理SPY": vm}
    for k in ["价格"] + list(G.CONFIGS):
        d = vm.mul(regime.risk_scale(scores[k]).reindex(vm.index).fillna(1.0), axis=0)
        sleeves[f"D×缩放[{k}]"] = d
        sleeves[f"C+0.5D[{k}]"] = combine((wc, 1.0), (d, 0.5))
    return p, scores, gf, daily, sleeves


def backtest_all(p, sleeves, end):
    cm = CostModel.from_settings()
    return {k: run_backtest(w[w.index >= "2004-06-01"], p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                            costs=cm, start="2005-01-01", end=end) for k, w in sleeves.items()}


def stats(res, bench, rf, s, e) -> dict:
    r = report.slice_result(res, s, e)
    m = M.summary(r.returns, bench, rf, r.turnover, r.gross_returns)
    return {"年化": m["年化收益"], "波动": m["年化波动"], "夏普": m["夏普"], "回撤": m["最大回撤"],
            "Beta": m.get("Beta"), "换手": m.get("年化换手(单边)"),
            "成本拖累": float((r.gross_returns - r.returns).mean() * 252)}


def table(full, bench, rf, s, e) -> pd.DataFrame:
    return pd.DataFrame({k: stats(v, bench, rf, s, e) for k, v in full.items()}).T


def fmt_table(t: pd.DataFrame) -> str:
    f = t.copy()
    for c in ["年化", "波动", "回撤", "成本拖累"]:
        f[c] = f[c].map(lambda x: f"{x:+.2%}")
    for c in ["夏普", "Beta", "换手"]:
        f[c] = f[c].map(lambda x: f"{x:.2f}")
    return f.to_markdown()


def coverage(daily: pd.DataFrame) -> pd.DataFrame:
    g = daily.groupby("topic")
    return pd.DataFrame({"起": g["date"].min().dt.date, "止": g["date"].max().dt.date, "天数": g["date"].count(),
                         "零文章天数": g["count"].apply(lambda x: int((x == 0).sum())),
                         "日均文章": g["count"].mean().round(0), "tone缺失": g["tone"].apply(lambda x: int(x.isna().sum()))})


def predictive_diag(scores, spy, s, e) -> pd.DataFrame:
    """诊断（不用于选参）：各分数与未来 20 日 SPY 实际波动 / 最大回撤的 Spearman 相关。"""
    r = spy.pct_change(fill_method=None)
    fwd_vol = r[::-1].rolling(20).std()[::-1].shift(-1)
    px = spy
    fwd_min = px[::-1].rolling(20).min()[::-1].shift(-1) / px - 1
    rows = {}
    for k, sc in scores.items():
        x = sc.loc[s:e]
        rows[k] = {"与未来20日波动": x.corr(fwd_vol.loc[s:e], method="spearman"),
                   "与未来20日最低跌幅": x.corr(fwd_min.loc[s:e], method="spearman")}
    return pd.DataFrame(rows).T


def decide(tW: pd.DataFrame, ew: pd.DataFrame) -> tuple[str | None, dict]:
    reasons = {}
    for k in ["A3", "B1"]:
        a, b = tW.loc[f"D×缩放[{k}]"], tW.loc["D×缩放[价格]"]
        ca = a["夏普"] - b["夏普"] >= -0.05
        cb = a["回撤"] >= b["回撤"] - 0.01
        leads = []
        for _, row in ew.iterrows():
            dp, da = row["价格 首次≥0.65"], row[f"{k} 首次≥0.65"]
            if da is None and dp is None:
                leads.append(0)
            elif da is None:
                leads.append(-999)
            elif dp is None:
                leads.append(999)
            else:
                leads.append((pd.Timestamp(dp) - pd.Timestamp(da)).days)
        cc = all(x >= 0 for x in leads) and any(x > 0 for x in leads)
        reasons[k] = {"夏普差": float(a["夏普"] - b["夏普"]), "回撤差": float(a["回撤"] - b["回撤"]),
                      "预警提前(自然日)": leads, "a": bool(ca), "b": bool(cb), "c": bool(cc)}
        if ca and cb and cc:
            return k, reasons
    return None, reasons


def run_dev() -> None:
    cut = train_end()                                   # 2019-12-31
    p, scores, gf, daily, sleeves = build(cut)
    bench, rf = benchmark_returns("SPY").loc[:cut], p.rf_daily.loc[:cut]
    full = backtest_all(p, sleeves, cut)
    live = (scores["A3"] - scores["价格"]).abs()
    w_start = live[live > 1e-12].index.min()
    d = OUT / "dev"
    d.mkdir(parents=True, exist_ok=True)
    t_all = table(full, bench, rf, "2005-01-01", cut)
    tW = table(full, bench, rf, w_start, cut)
    ew = G.early_warning({k: scores[k] for k in ["价格", "A3", "B1", "仅GDELT"]}, DEV_EPISODES)
    chosen, reasons = decide(tW, ew)
    rets = pd.DataFrame({k: v.returns for k, v in full.items()})
    corr = pd.DataFrame({"SPY": rets.loc[w_start:cut].corrwith(bench.loc[w_start:cut]),
                         "C 趋势": rets.loc[w_start:cut].corrwith(rets.loc[w_start:cut, "C 趋势"])})
    diag = predictive_diag(scores, p.close["SPY"], w_start, cut)
    cr = report.crisis_compare({k: report.slice_result(v, "2005-01-01", cut) for k, v in full.items()}, bench)
    cov = coverage(daily)
    md = ["# gdelt 开发期（≤2019-12-31）\n", f"GDELT 特征进入压力分起：{w_start.date()}\n",
          "## GDELT 数据覆盖\n", cov.to_markdown(),
          f"\n## 评估窗口 {w_start.date()} – {cut.date()}\n", fmt_table(tW),
          "\n## 全开发期 2005 – 2019（2017 前增强分 = 价格分）\n", fmt_table(t_all),
          "\n## 危机窗口\n", cr.to_markdown(),
          "\n## 预警：首次 ≥ 0.65（相对 SPY 高点的交易日，负 = 高点之前）\n", ew.to_markdown(index=False),
          "\n## 诊断：与未来 20 日 SPY 风险的 Spearman 相关（评估窗口）\n", diag.round(3).to_markdown(),
          "\n## 与 SPY / C 的日收益相关（评估窗口）\n", corr.round(3).to_markdown(),
          "\n## 决策规则结果\n", f"定稿：{chosen or '无（开发期不采用；验证期对 A3 只跑一次作报告）'}\n",
          "```\n" + json.dumps(reasons, ensure_ascii=False, indent=1) + "\n```\n"]
    report.save("research_gdelt/dev", {k: report.slice_result(v, w_start, cut) for k, v in full.items()}, bench, rf)
    (d / "gdelt_dev.md").write_text("\n".join(md), encoding="utf-8")
    pd.concat({"W": tW, "all": t_all}).to_csv(OUT / "dev_grid.csv")
    pd.concat([scores[k].rename(k) for k in scores], axis=1).loc[:cut].to_csv(d / "stress_scores_dev.csv")
    gf.loc[:cut].to_csv(d / "gdelt_features_dev.csv")
    frozen = {"chosen_by_dev_rule": chosen, "validate_config": chosen or G.PRIMARY,
              "config": G.CONFIGS[chosen or G.PRIMARY].__dict__ | {"features": list(G.CONFIGS[chosen or G.PRIMARY].features)},
              "queries": GD.QUERIES, "warn_level": G.WARN_LEVEL, "dev_window": [str(w_start.date()), str(cut.date())],
              "configs_tried": list(G.CONFIGS), "reasons": reasons}
    (OUT / "frozen_config.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=1, default=str),
                                            encoding="utf-8")
    print("\n".join(md))


def run_valid() -> None:
    fz = OUT / "frozen_config.json"
    vdir = OUT / "valid"
    if not fz.exists():
        raise SystemExit("先运行 dev 定稿")
    if (vdir / "gdelt_valid.md").exists():
        raise SystemExit("验证期已经跑过一次，不允许再跑")
    frozen = json.loads(fz.read_text())
    k = frozen["validate_config"]
    s, e = settings()["dates"]["valid"]
    cut = guard_period(e)
    assert cut == research_end()
    p, scores, gf, daily, sleeves = build(cut)
    bench, rf = benchmark_returns("SPY").loc[:cut], p.rf_daily.loc[:cut]
    keep = ["C 趋势", "D 波动管理SPY", "D×缩放[价格]", f"D×缩放[{k}]", "C+0.5D[价格]", f"C+0.5D[{k}]"]
    full = backtest_all(p, {n: sleeves[n] for n in keep}, cut)
    tV = table(full, bench, rf, s, e)
    ew = G.early_warning({n: scores[n] for n in ["价格", k, "仅GDELT"]}, G.EPISODES_VALID)
    rets = pd.DataFrame({n: v.returns for n, v in full.items()}).loc[s:e]
    corr = pd.DataFrame({"SPY": rets.corrwith(bench.loc[s:e]), "C 趋势": rets.corrwith(rets["C 趋势"])})
    a, b = tV.loc[f"D×缩放[{k}]"], tV.loc["D×缩放[价格]"]
    ca, cb = tV.loc[f"C+0.5D[{k}]"], tV.loc["C+0.5D[价格]"]
    confirm = bool(frozen["chosen_by_dev_rule"]) and a["夏普"] >= b["夏普"] and a["回撤"] >= b["回撤"] - 0.01 \
        and ca["夏普"] >= cb["夏普"] - 0.02
    cr = report.crisis_compare({n: report.slice_result(v, s, e) for n, v in full.items()}, bench)
    yearly = pd.DataFrame({n: M.yearly(v.returns.loc[s:e]) for n, v in full.items()})
    feb = pd.concat([scores[n].rename(n) for n in ["价格", k, "仅GDELT"]] + [gf[["gd_surge", "gd_breadth", "gd_tone"]]],
                    axis=1).loc["2020-01-02":"2020-03-31"]
    vdir.mkdir(parents=True, exist_ok=True)
    report.save("research_gdelt/valid", {n: report.slice_result(v, s, e) for n, v in full.items()}, bench, rf)
    md = [f"# gdelt 验证期 2020–2022（只跑一次，配置 {k}）\n", fmt_table(tV), "\n## 危机窗口\n", cr.to_markdown(),
          "\n## 分年\n", yearly.map(lambda x: f"{x:+.1%}").to_markdown(),
          "\n## 预警：2020-02 闪崩\n", ew.to_markdown(index=False),
          "\n## 与 SPY / C 的日收益相关\n", corr.round(3).to_markdown(),
          f"\n## 验证确认规则：{'通过 → 采用' if confirm else '不通过 → 不采用'}\n",
          "\n## 2020-01 – 03 每日分数\n", feb.round(3).to_markdown()]
    (vdir / "gdelt_valid.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:-2]))


if __name__ == "__main__":
    {"dev": run_dev, "valid": run_valid}[sys.argv[1]]()
