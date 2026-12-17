"""P4：策略 A 多空选股。

    uv run python -m quant.strategies.run_p4 --stage dev     # 开发期 2012–2019（滚动训练，全部为样本外预测）
    uv run python -m quant.strategies.run_p4 --stage valid   # 验证期 2020–2022（只在设计定稿后运行）

所有输入在构建特征前截断到研究期末（2022-12-31），测试期数据不进入任何计算。
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import Panel, benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import settings
from quant.data import storage, universe
from quant.features.stock_features import build_dataset
from quant.strategies import regime
from quant.strategies import stock_selection as S
from quant.strategies.common import research_end

STAGES = {"dev": list(range(2012, 2020)), "valid": [2020, 2021, 2022]}


def _cut(p: Panel, end) -> Panel:
    return Panel(open=p.open.loc[:end], close=p.close.loc[:end], close_raw=p.close_raw.loc[:end],
                 dollar_volume=p.dollar_volume.loc[:end], rf_annual_pct=p.rf_annual_pct.loc[:end])


def sectors() -> pd.Series:
    if storage.exists("sp500_sectors"):
        s = storage.load("sp500_sectors")
        return s.set_index("ticker")["sector"]
    return storage.load("sp500_current_info").set_index("ticker")["sector"]


def load_inputs():
    end = research_end()
    sp = _cut(load_panel(None, kind="stock"), end)
    etf = _cut(load_panel(None, kind="etf"), end)
    member = universe.membership_mask(storage.load("sp500_intervals"), sp.close.index)
    br = regime.breadth_above_ma(sp.close, member)
    stress = regime.stress_score(regime.stress_features(etf.close, br))
    return sp, etf, member, stress


def dataset(rebuild: bool = False) -> pd.DataFrame:
    name = "p4_dataset"
    if storage.exists(name) and not rebuild:
        return storage.load(name).set_index(["date", "ticker"])
    sp, etf, member, stress = load_inputs()
    u = settings()["universe"]
    earn = storage.load("earnings") if storage.exists("earnings") else None
    fund = storage.load("fundamentals_raw") if storage.exists("fundamentals_raw") else None
    ds = build_dataset(sp, etf.close, member, sectors(), stress, u["min_price"], u["min_dollar_volume"],
                       earnings=earn, fundamentals=fund)
    storage.save(ds.reset_index(), name)
    return ds


def trading_panel() -> Panel:
    """个股 + SPY 合并的价格面板（SPY 用于 Beta 对冲）。"""
    end = research_end()
    sp = _cut(load_panel(None, kind="stock"), end)
    etf = _cut(load_panel(["SPY"], kind="etf"), end)
    j = lambda a, b: a.join(b, how="left")
    return Panel(open=j(sp.open, etf.open), close=j(sp.close, etf.close), close_raw=j(sp.close_raw, etf.close_raw),
                 dollar_volume=j(sp.dollar_volume, etf.dollar_volume), rf_annual_pct=sp.rf_annual_pct)


def evaluate(ds: pd.DataFrame, years: list[int], tag: str, mp: S.ModelParams | None = None,
             pp: S.PortfolioParams | None = None) -> dict:
    print(f"\n== 滚动训练（{tag}）==")
    mp = mp or S.ModelParams()
    score, imp = S.walk_forward(ds, years, mp)
    y = ds[f"y_sec_{mp.horizon}"]
    ic = S.rank_ic(score, y)
    qr = S.quantile_returns(score, y)
    print(f"Rank IC 均值 {ic.mean():.4f}，IC 信息比率 {ic.mean() / ic.std() * np.sqrt(252):.2f}，"
          f"IC>0 天数占比 {(ic > 0).mean():.1%}")
    print("分年 IC：", ic.groupby(ic.index.year).mean().round(4).to_dict())
    print(f"十分组平均 {mp.horizon} 日行业中性收益（bp）：", (qr.mean() * 1e4).round(1).to_dict())
    top = pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False)
    print("特征重要性前 10：", list(top.index[:10]))

    w = S.long_short_weights(ds, score, pp)
    p = trading_panel()
    res = run_backtest(w, p.open, p.close, rf_annual_pct=p.rf_annual_pct, costs=CostModel.from_settings(),
                       start=f"{years[0]}-01-01", end=f"{years[-1]}-12-31")
    bench = benchmark_returns("SPY")
    name = f"A 多空选股（{tag}）"
    report.print_report(name, {name: res}, bench, p.rf_daily)
    report.save(f"p4_{tag}", {name: res}, bench, p.rf_daily)
    print(f"平均持仓：多 {(w.drop(columns='SPY') > 0).sum(axis=1).mean():.0f} 只 / "
          f"空 {(w.drop(columns='SPY') < 0).sum(axis=1).mean():.0f} 只")
    return {"score": score, "ic": ic, "result": res, "weights": w}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), default="dev")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    ds = dataset(a.rebuild)
    print(f"数据集 {len(ds):,} 行，{ds.index.get_level_values('date').min().date()} – "
          f"{ds.index.get_level_values('date').max().date()}，每日平均 {ds.groupby(level='date').size().mean():.0f} 只")
    evaluate(ds, STAGES[a.stage], a.stage)


if __name__ == "__main__":
    main()
