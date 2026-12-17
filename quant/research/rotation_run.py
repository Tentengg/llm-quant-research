"""rotation 方向的回测脚本。

    uv run python -m quant.research.rotation_run dev            # 开发期：全部登记配置，只看 2005–2019
    uv run python -m quant.research.rotation_run final NAME     # 定稿配置：开发期报告 + 验证期（只跑一次）

开发期模式下信号输入截断到 2019-12-31；final 模式截断到 research_end()（2022-12-31），测试期数据不进入计算。
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from quant.backtest import metrics as M, report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT, settings
from quant.research import rotation as R
from quant.strategies.common import guard_period, research_end, train_end
from quant.strategies.run_p3 import build_sleeves

OUT = ROOT / "reports" / "research_rotation"
DEV = ("2005-01-01", "2019-12-31")
VALID = tuple(settings()["dates"]["valid"])
TARGET = 0.10


def load(cut) -> tuple:
    guard_period(cut)
    p = load_panel(None, kind="etf")
    p.open, p.close = p.open.loc[:cut], p.close.loc[:cut]
    p.rf_annual_pct = p.rf_annual_pct.loc[:cut]
    bench = benchmark_returns("SPY").loc[:cut]
    return p, bench


def bt(w: pd.DataFrame, p, end):
    return run_backtest(w[w.index >= "2004-06-01"], p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                        costs=CostModel.from_settings(), start=DEV[0], end=end)


def strategy_c():
    """策略 C：build_sleeves 用截断到研究期末的 ETF 收盘价（C 的仓位本身是因果的，与截断点无关）。"""
    p, _ = load(research_end())
    return build_sleeves(p.close)["C 趋势"]


def scale_excess(r: pd.Series, rf: pd.Series, k: float) -> pd.Series:
    rf = rf.reindex(r.index).fillna(0.0)
    return k * (r - rf) + rf


def stats(r, bench, rf, res=None, c=None) -> dict:
    s = M.summary(r, bench, rf, res.turnover if res else None, res.gross_returns if res else None)
    keep = ["年化收益", "年化波动", "夏普", "最大回撤", "Beta", "相关系数", "年化换手(单边)", "成本拖累(年化)"]
    out = {k: s.get(k) for k in keep}
    out["corrSPY"] = out.pop("相关系数")
    if c is not None:
        out["corrC"] = float(pd.concat([r, c], axis=1, join="inner").dropna().corr().iloc[0, 1])
    return out


def dev() -> None:
    p, bench = load(train_end())
    rf = p.rf_daily
    wc = strategy_c().loc[:train_end()]
    rc = bt(wc, p, DEV[1]).returns
    kc = TARGET / M.ann_vol(rc - rf.reindex(rc.index))
    rc10 = scale_excess(rc, rf, kc)
    rows = {"C 趋势": stats(rc, bench, rf) | {"combo夏普": M.sharpe(rc10, rf)}}
    for name, (kind, prm) in R.config_grid().items():
        w = R.build(p.close, kind, prm)
        res = bt(w, p, DEV[1])
        r = res.returns
        k = TARGET / M.ann_vol(r - rf.reindex(r.index))
        rfa = rf.reindex(r.index).fillna(0)
        combo = 0.5 * (scale_excess(r, rf, k) - rfa) + 0.5 * (rc10.reindex(r.index) - rfa) + rfa
        st = stats(r, bench, rf, res, rc)
        cr = M.crisis_table(r, bench).set_index("窗口")["策略"]
        rows[name] = st | {"combo夏普": M.sharpe(combo, rf), "combo回撤": M.max_drawdown(combo),
                           "夏普05-12": M.sharpe(r.loc[:"2012"], rf), "夏普13-19": M.sharpe(r.loc["2013":], rf),
                           "2008": cr.get("2008 金融危机"), "2018Q4": cr.get("2018 Q4 加息恐慌")}
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in rows[name].items()}, flush=True)
    df = pd.DataFrame(rows).T
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dev_grid.csv")
    print(df.round(3).to_string())


def final(name: str) -> None:
    kind, prm = R.config_grid()[name]
    p, bench = load(research_end())
    rf = p.rf_daily
    end = guard_period(VALID[1])
    w = R.build(p.close, kind, prm)
    wc = strategy_c()
    res, resc = bt(w, p, end), bt(wc, p, end)
    r_all, c_all = res.returns, resc.returns
    # 缩放系数只用开发期估计
    dv = lambda x: M.ann_vol((x - rf.reindex(x.index)).loc[DEV[0]:DEV[1]])
    k, kc = TARGET / dv(r_all), TARGET / dv(c_all)
    rfa = rf.reindex(r_all.index).fillna(0)
    combo = 0.5 * (scale_excess(r_all, rf, k) - rfa) + 0.5 * (scale_excess(c_all, rf, kc) - rfa) + rfa
    out = {"config": name, "params": str(prm), "k_sleeve": k, "k_C": kc}
    for tag, (s, e) in {"dev": DEV, "valid": VALID}.items():
        rs, cs = report.slice_result(res, s, e), report.slice_result(resc, s, e)
        cb = combo.loc[s:e]
        out[tag] = {"sleeve": stats(rs.returns, bench, rf, rs, cs.returns),
                    "C": stats(cs.returns, bench, rf, cs),
                    "combo_10vol": stats(cb, bench, rf, None, cs.returns),
                    "crisis_sleeve": M.crisis_table(rs.returns, bench).set_index("窗口")["策略"].to_dict(),
                    "crisis_combo": M.crisis_table(cb, bench).set_index("窗口")["策略"].to_dict(),
                    "yearly_sleeve": {int(y): v for y, v in M.yearly(rs.returns).items()}}
        report.save(f"research_rotation/{tag}", {f"rotation {name}": rs, "C 趋势": cs}, bench.loc[s:e], rf)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev()
    elif sys.argv[1] == "final":
        final(sys.argv[2])
