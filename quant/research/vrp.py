"""研究方向 vrp：波动率风险溢价（做空 VIX 期货 ETP）+ 尾部保护。

经济学依据：VIX（隐含波动）大多数时候高于随后的实际波动——投资者为"崩盘保险"付溢价；
VIX 期货通常处于升水（contango），做空 VIX 期货的 ETP（这里用"做多 SVXY"，避免融券）赚展期收益。
代价是灾难性尾部：2018-02-05 "Volmageddon"（XIV 一天 −96%，SVXY 次日开盘 −84%），2020 年 3 月。

信号（全部只用第 t 天收盘及以前的数据，第 t+1 天开盘成交）：
- 期限结构：^VIX / ^VIX3M < term_max（升水才持有）
- 隐含减实际：^VIX − SPY 过去 rv_window 日实际波动（年化，×100）> vrp_min
- 可选：^VIX9D / ^VIX < v9_max；项目压力分 < stress_max；^VIX / MA(vix_ma) < vix_ma_max
仓位：min(目标波动 / SVXY 近期波动, 尾部预算 / (SVXY 杠杆 × 冲击), max_weight)
- SVXY 杠杆按产品条款：2018-02-28 之前 −1×，之后 −0.5×（公开信息，不是未来函数）
- 冲击 = VIX 期货隔夜 +100%（2018-02-05 收盘后的实际幅度）
可选做多波动（危机对冲）：^VIX / ^VIX3M > long_vol_term 时持有 VIXY long_vol_weight。

    uv run python -m quant.research.vrp dev     # 开发期（≤2019）网格，输入截断到 2019-12-31
    uv run python -m quant.research.vrp valid   # 验证期（2020–2022）只允许跑一次（定稿配置）
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import BacktestResult, CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.research.vrp_data import load_extra
from quant.strategies import regime
from quant.strategies.common import ANN, guard_period, research_end, train_end

OUT = ROOT / "reports" / "research_vrp"
LEVERAGE_CUT = pd.Timestamp("2018-02-28")   # ProShares 把 SVXY 从 −1× 改为 −0.5× 的生效日
DEV_START, DEV_END = "2012-01-01", "2019-12-31"
VAL_START, VAL_END = "2020-01-01", "2022-12-31"
ETF_NEEDED = ["SPY", "^VIX", "^VIX3M", "^VIX9D", "HYG", "IEF"]


@dataclass(frozen=True)
class VRPParams:
    term_max: float | None = 1.0        # VIX/VIX3M 上限（None = 不用）
    vrp_min: float | None = None        # VIX − RV 下限
    rv_window: int = 21
    v9_max: float | None = None         # VIX9D/VIX 上限
    stress_max: float | None = None     # 压力分上限
    vix_ma: int = 10
    vix_ma_max: float | None = None     # VIX / MA 上限
    target_vol: float = 0.15
    vol_span: int = 20
    vol_floor: float = 0.20
    tail_loss: float | None = 0.15      # 隔夜冲击下允许的最大亏损（None = 不设尾部预算）
    shock: float = 1.0
    max_weight: float = 1.0
    long_vol_weight: float = 0.0        # 期限倒挂时做多 VIXY 的仓位
    long_vol_term: float = 1.0
    short_vol: bool = True              # False = 只保留做多波动腿


def svxy_leverage(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(np.where(index < LEVERAGE_CUT, 1.0, 0.5), index=index)


def features(close: pd.DataFrame, p: VRPParams, breadth: pd.Series | None = None) -> pd.DataFrame:
    """所有信号特征；第 t 行只依赖 ≤t 的数据。"""
    f = pd.DataFrame(index=close.index)
    vix = close["^VIX"]
    f["term"] = vix / close["^VIX3M"]
    rv = close["SPY"].pct_change(fill_method=None).rolling(p.rv_window).std() * ANN * 100
    f["vrp"] = vix - rv
    if "^VIX9D" in close:
        f["v9"] = close["^VIX9D"] / vix
    f["vix_ma"] = vix / vix.rolling(p.vix_ma).mean()
    if p.stress_max is not None:
        f["stress"] = regime.stress_score(regime.stress_features(close, breadth))
    if "SVXY" in close:
        r = close["SVXY"].pct_change(fill_method=None)
        f["svxy_vol"] = (r.ewm(span=p.vol_span, min_periods=10).std() * ANN).clip(lower=p.vol_floor)
    return f


def target_weights(close: pd.DataFrame, p: VRPParams, breadth: pd.Series | None = None) -> pd.DataFrame:
    """close：日期 × 代码（至少含 SVXY、VIXY、SPY、^VIX、^VIX3M）。返回 SVXY / VIXY 目标权重。"""
    f = features(close, p, breadth)
    on = pd.Series(True, index=close.index)

    def cond(col, thr, below=True):
        x = f[col]
        return (x < thr) if below else (x > thr)  # NaN 比较为 False → 不持仓

    if p.term_max is not None:
        on &= cond("term", p.term_max)
    if p.vrp_min is not None:
        on &= cond("vrp", p.vrp_min, below=False)
    if p.v9_max is not None:
        on &= cond("v9", p.v9_max)
    if p.stress_max is not None:
        on &= cond("stress", p.stress_max)
    if p.vix_ma_max is not None:
        on &= cond("vix_ma", p.vix_ma_max)
    w = (p.target_vol / f["svxy_vol"]).clip(upper=p.max_weight)
    if p.tail_loss is not None:
        w = np.minimum(w, p.tail_loss / (svxy_leverage(close.index) * p.shock))
    w = (w.where(on & close["SVXY"].notna(), 0.0).fillna(0.0)) if p.short_vol else pd.Series(0.0, index=close.index)
    out = pd.DataFrame({"SVXY": w, "VIXY": 0.0}, index=close.index)
    if p.long_vol_weight > 0:
        lv = (f["term"] > p.long_vol_term) & close["VIXY"].notna()
        out["VIXY"] = np.where(lv, p.long_vol_weight, 0.0)
    return out


# ---------------------------------------------------------------- 数据与回测

def load_inputs(end) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series | None]:
    """返回 (open, close, rf_annual_pct, breadth)，全部截断到 end（≤ research_end）。"""
    end = guard_period(end)
    p = load_panel(ETF_NEEDED, kind="etf")
    ex = load_extra()
    ex = ex[ex["ticker"].isin(["SVXY", "VIXY"])]
    cal = p.close.index
    piv = lambda col: ex.pivot(index="date", columns="ticker", values=col).reindex(cal)
    close = pd.concat([p.close, piv("close")], axis=1).loc[:end]
    open_ = pd.concat([p.open, piv("open")], axis=1).loc[:end]
    br = None
    if storage.exists("breadth_sp500_ma50"):
        br = storage.load("breadth_sp500_ma50").set_index("date")["breadth"].loc[:end]
    return open_, close, p.rf_annual_pct.loc[:end], br


def costs() -> CostModel:
    # VIX ETP：保守滑点 15bp；若出现空头按 5%/年融券（本方向只做多 SVXY/VIXY，不融券）
    return CostModel(slippage_bps=15.0, borrow_annual=0.05)


def run(p: VRPParams, open_, close, rf, breadth, start, end) -> BacktestResult:
    w = target_weights(close, p, breadth)
    w = w[w.index >= "2011-11-01"]
    return run_backtest(w, open_[w.columns], close[w.columns], rf_annual_pct=rf, costs=costs(),
                        rebalance_threshold=0.01, start=start, end=end)


def tail_stats(r: pd.Series) -> dict:
    wk = (1 + r).resample("W-FRI").prod() - 1
    roll5 = (1 + r).rolling(5).apply(np.prod, raw=True) - 1
    out = {"最差单日": float(r.min()), "最差单日日期": str(r.idxmin().date()),
           "最差自然周": float(wk.min()), "最差自然周(周五)": str(wk.idxmin().date()),
           "最差滚动5日": float(roll5.min())}
    for name, (s, e) in {"2018-02-02~02-09": ("2018-02-02", "2018-02-09"),
                         "2015-08-20~08-26": ("2015-08-20", "2015-08-26"),
                         "2020-02-01~03-31": ("2020-02-01", "2020-03-31"),
                         "2020-02-19~03-23": ("2020-02-19", "2020-03-23")}.items():
        seg = r.loc[s:e]
        if len(seg) and seg.index.min() <= pd.Timestamp(s) + pd.Timedelta(days=4):
            out[name] = float((1 + seg).prod() - 1)
    for d in ["2018-02-05", "2018-02-06"]:
        if pd.Timestamp(d) in r.index:
            out[d] = float(r.loc[d])
    return out


def strategy_c_returns() -> pd.Series:
    """策略 C 的扣费日收益（输入截断到 research_end，与 run_p3 完全相同的口径）。"""
    from quant.strategies.run_p3 import build_sleeves
    p = load_panel(None, kind="etf")
    cut = research_end()
    p.open, p.close = p.open.loc[:cut], p.close.loc[:cut]
    wc = build_sleeves(p.close)["C 趋势"]
    res = run_backtest(wc[wc.index >= "2004-06-01"], p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                       costs=CostModel.from_settings(), start="2005-01-01", end=cut)
    return res.returns


def correlations(r: pd.Series, spy: pd.Series, c: pd.Series) -> dict:
    df = pd.concat([r.rename("s"), spy.rename("spy"), c.rename("c")], axis=1, join="inner").dropna()
    return {"corr_SPY": float(df["s"].corr(df["spy"])), "corr_C": float(df["s"].corr(df["c"]))}


# ---------------------------------------------------------------- 开发期网格（事先列好，按顺序全部记录）

BASE = VRPParams(term_max=None)
GRID: dict[str, VRPParams] = {
    "g00 无过滤 持有SVXY": BASE,
    "g01 term<1.00": replace(BASE, term_max=1.00),
    "g02 term<0.95": replace(BASE, term_max=0.95),
    "g03 term<0.90": replace(BASE, term_max=0.90),
    "g04 vrp>0": replace(BASE, vrp_min=0.0),
    "g05 term<0.95 & vrp>0": replace(BASE, term_max=0.95, vrp_min=0.0),
    "g06 g05 & VIX9D/VIX<1": replace(BASE, term_max=0.95, vrp_min=0.0, v9_max=1.0),
    "g07 g05 & 压力<0.7": replace(BASE, term_max=0.95, vrp_min=0.0, stress_max=0.7),
    "g08 g05 & VIX/MA10<1.1": replace(BASE, term_max=0.95, vrp_min=0.0, vix_ma_max=1.1),
    "g09 g05 无尾部预算": replace(BASE, term_max=0.95, vrp_min=0.0, tail_loss=None),
    "g10 只做多VIXY(term>1) 0.2": replace(BASE, short_vol=False, long_vol_weight=0.2, long_vol_term=1.0),
    "g11 g05 + 倒挂做多VIXY 0.1": replace(BASE, term_max=0.95, vrp_min=0.0, long_vol_weight=0.1),
    "g12 g01 + 倒挂做多VIXY 0.1": replace(BASE, term_max=1.00, long_vol_weight=0.1),
}


def dev() -> None:
    end = pd.Timestamp(DEV_END)
    assert end <= train_end()
    open_, close, rf, br = load_inputs(end)          # 开发期：输入只到 2019-12-31
    spy = benchmark_returns("SPY").loc[:end]
    rf_d = (1 + rf / 100) ** (1 / 252) - 1
    c_ret = strategy_c_returns().loc[:end]
    rows, results = {}, {}
    for name, p in GRID.items():
        res = run(p, open_, close, rf, br, DEV_START, DEV_END)
        results[name] = res
        s = report.summarize(res, spy, rf_d)
        s.update(tail_stats(res.returns))
        s.update(correlations(res.returns, spy, c_ret))
        s["持仓天数占比"] = float((res.weights["SVXY"].abs() > 1e-6).mean())
        rows[name] = s
    tbl = pd.DataFrame(rows).T
    OUT.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(OUT / "dev_grid.csv")
    cols = ["年化收益", "年化波动", "夏普", "最大回撤", "Beta", "年化换手(单边)", "成本拖累(年化)", "最差单日",
            "最差自然周", "2018-02-06", "2018-02-02~02-09", "2015-08-20~08-26", "corr_SPY", "corr_C", "持仓天数占比"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(tbl[cols].map(lambda x: f"{x:.3f}" if isinstance(x, float) else x).to_string())
    report.save("research_vrp/dev", results, spy, rf_d)


# ---------------------------------------------------------------- 定稿配置与验证（只跑一次）

# 选择规则（看结果前定好）：开发期夏普最高、且最差单日 > −10%；夏普相差 < 0.1 时选更简单的。
# 13 个配置中 g01 夏普 0.91 最高、最简单 → 定稿。g10 / g12（做多波动对冲）作为事先声明的
# 次要对照，在同一次验证中一并报告，但不根据验证结果做任何选择。
FROZEN_NAME = "g01 term<1.00"
FROZEN = GRID[FROZEN_NAME]
SECONDARY = ["g10 只做多VIXY(term>1) 0.2", "g12 g01 + 倒挂做多VIXY 0.1"]


def valid(force: bool = False) -> None:
    marker = OUT / "valid" / "frozen_config.json"
    if marker.exists() and not force:
        raise RuntimeError("验证期已经跑过一次，按研究规范不允许再跑（结果见 reports/research_vrp/valid/）")
    end = guard_period(VAL_END)
    open_, close, rf, br = load_inputs(end)
    spy = benchmark_returns("SPY").loc[:end]
    rf_d = (1 + rf / 100) ** (1 / 252) - 1
    c_ret = strategy_c_returns()
    parts = {}
    for name in [FROZEN_NAME, *SECONDARY]:
        res = run(GRID[name], open_, close, rf, br, DEV_START, VAL_END)   # 仓位连续，再切片
        parts[f"{name} | dev"] = report.slice_result(res, DEV_START, DEV_END)
        parts[f"{name} | valid"] = report.slice_result(res, VAL_START, VAL_END)
    out = {}
    for tag, r in parts.items():
        s = report.summarize(r, spy, rf_d)
        s.update(tail_stats(r.returns))
        s.update(correlations(r.returns, spy, c_ret))
        out[tag] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in s.items()}
        out[tag]["crisis"] = M.crisis_table(r.returns, spy).to_dict("records")
    marker.parent.mkdir(parents=True, exist_ok=True)
    report.save("research_vrp/valid", {k: v for k, v in parts.items() if k.endswith("valid")}, spy, rf_d)
    marker.write_text(json.dumps({"name": FROZEN_NAME, "params": asdict(FROZEN), "results": out},
                                 ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    {"dev": dev, "valid": valid}[mode]()
