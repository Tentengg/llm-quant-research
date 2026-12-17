"""日历效应研究流程。

    uv run python -m quant.research.calendar_run dev     # 开发期（≤2019）：逐效应统计 + 候选组合回测
    uv run python -m quant.research.calendar_run valid   # 验证期（2020–2022）：定稿配置只跑一次

开发期函数把所有行情截断到 2019-12-31；验证期把行情截断到 research_end()（2022-12-31）。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.research import calendar_effects as ce
from quant.strategies import regime, trend
from quant.strategies.common import guard_period, research_end, train_end

OUT = ROOT / "reports" / "research_calendar"
DEV = ("2005-01-01", "2019-12-31")
SUB = {"2005–2011": ("2005-01-01", "2011-12-31"), "2012–2019": ("2012-01-01", "2019-12-31"), "2005–2019": DEV}
VALID = ("2020-01-01", "2022-12-31")

# 定稿配置（开发期决定后冻结；见 dev 输出与报告）
FROZEN = ce.CalendarConfig(effects=("fomc", "tom", "preholiday"), weights={"SPY": 1.0}, stress_max=0.6)  # = 开发期配置 N


def _panel(cut):
    p = load_panel(None, kind="etf")
    cut = guard_period(cut)
    p.open, p.close = p.open.loc[:cut], p.close.loc[:cut]
    p.rf_annual_pct = p.rf_annual_pct.loc[:cut]
    return p


def stress(etf_close: pd.DataFrame) -> pd.Series:
    """压力分（只读已有的宽度数据，不写共享存储）；宽度截断到行情终点。"""
    br = storage.load("breadth_sp500_ma50").set_index("date")["breadth"].loc[:etf_close.index.max()]
    return regime.stress_score(regime.stress_features(etf_close, br))


def bt(w, p, start, end, cm=None):
    return run_backtest(ce.change_rows(w), p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                        costs=cm or CostModel.from_settings(), execution="close", start=start, end=end)


def strategy_c_returns(p, start, end) -> pd.Series:
    """策略 C 的日收益（与 run_p3.build_sleeves 中 "C 趋势" 相同：trend.target_weights(etf_close)）。"""
    wc, _ = trend.target_weights(p.close)
    r = run_backtest(wc[wc.index >= "2004-06-01"], p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                     costs=CostModel.from_settings(), start="2005-01-01", end=end)
    return r.returns.loc[start:end]


def summ(res, bench, rf):
    s = M.summary(res.returns, bench, rf, res.turnover, res.gross_returns)
    s["在场时间"] = float((res.exposure["gross"].shift(1).fillna(0) > 0).mean())
    return s


def dev() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = _panel(train_end())
    c, o = p.close, p.open
    cal = ce.trading_calendar("2004-01-01", "2020-02-28")
    flags = ce.effect_flags(cal)
    lines = ["# 开发期（≤2019）逐效应统计\n"]
    # ---- 1) 逐效应：收盘到收盘
    for tk in ["SPY", "QQQ"]:
        r = c[tk].pct_change(fill_method=None)
        st = ce.effect_stats(r, flags, SUB)
        lines += [f"\n## {tk} 收盘到收盘：效应日 vs 其他日\n", st.round(3).to_markdown(index=False)]
        print(f"\n== {tk} CC ==\n", st.round(3).to_string(index=False))
    # ---- 2) 隔夜 vs 日内
    rows = []
    for tk in ["SPY", "QQQ"]:
        on = o[tk] / c[tk].shift(1) - 1
        intra = c[tk] / o[tk] - 1
        for pname, (s, e) in SUB.items():
            a, b = on.loc[s:e].dropna(), intra.loc[s:e].dropna()
            tt = lambda x: x.mean() / x.std() * np.sqrt(len(x))
            rows.append({"代码": tk, "区间": pname, "隔夜bp/日": a.mean() * 1e4, "隔夜t": tt(a),
                         "日内bp/日": b.mean() * 1e4, "日内t": tt(b),
                         "隔夜年化(无成本)": (1 + a).prod() ** (252 / len(a)) - 1,
                         "隔夜年化(往返10bp)": (1 + a - 0.001).prod() ** (252 / len(a)) - 1,
                         "日内年化": (1 + b).prod() ** (252 / len(b)) - 1})
    onid = pd.DataFrame(rows)
    lines += ["\n## 隔夜（前收→今开） vs 日内（今开→今收）\n", onid.round(4).to_markdown(index=False)]
    print("\n== overnight vs intraday ==\n", onid.round(4).to_string(index=False))

    # ---- 2b) 按前一日压力分分组的效应日收益（决定是否用压力过滤）
    stv = stress(c)
    st_prev = stv.shift(1)
    r = c["SPY"].pct_change(fill_method=None)
    f = flags.reindex(r.index).fillna(False).astype(bool)
    rows = []
    for eff in ["fomc", "preholiday", "tom", "fomc_pre"]:
        for pname, (s0, e0) in SUB.items():
            for lab, m_st in {"压力≤0.6": st_prev <= 0.6, "压力>0.6": st_prev > 0.6}.items():
                m = f[eff] & m_st
                x = r.loc[s0:e0][m.loc[s0:e0]]
                rows.append({"效应": eff, "区间": pname, "压力": lab, "n": len(x), "bp": x.mean() * 1e4,
                             "t": x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan})
    bys = pd.DataFrame(rows)
    print("\n== SPY effect days by lagged stress ==\n", bys.round(2).to_string(index=False))
    lines += ["\n## SPY 效应日收益按前一日压力分分组\n", bys.round(2).to_markdown(index=False)]

    # ---- 3) 候选组合回测（execution=close，MOC 成交）
    bench = c["SPY"].pct_change(fill_method=None).rename("SPY")
    rf = p.rf_daily
    cands = {
        "A fomc+tom+preh SPY1.0": ce.CalendarConfig(("fomc", "tom", "preholiday"), {"SPY": 1.0}),
        "B fomc+tom+preh SPY1.5": ce.CalendarConfig(("fomc", "tom", "preholiday"), {"SPY": 1.5}),
        "C fomc+tom+preh SPY2.0": ce.CalendarConfig(("fomc", "tom", "preholiday"), {"SPY": 2.0}),
        "D fomc+tom+preh QQQ1.5": ce.CalendarConfig(("fomc", "tom", "preholiday"), {"QQQ": 1.5}),
        "E fomc+fomc_pre+tom+preh SPY1.5": ce.CalendarConfig(("fomc", "fomc_pre", "tom", "preholiday"), {"SPY": 1.5}),
        "F tom only SPY1.5": ce.CalendarConfig(("tom",), {"SPY": 1.5}),
        "G fomc+tom+preh SPY1.5 stress<0.8": ce.CalendarConfig(("fomc", "tom", "preholiday"), {"SPY": 1.5}, 0.8),
        "H fomc+tom+preh SPY1.5 stress<0.6": ce.CalendarConfig(("fomc", "tom", "preholiday"), {"SPY": 1.5}, 0.6),
        # 第二轮：去掉分段不稳健的 TOM
        "I fomc+preh SPY1.0": ce.CalendarConfig(("fomc", "preholiday"), {"SPY": 1.0}),
        "J fomc+preh SPY2.0": ce.CalendarConfig(("fomc", "preholiday"), {"SPY": 2.0}),
        "K fomc+preh SPY2.0 stress<0.6": ce.CalendarConfig(("fomc", "preholiday"), {"SPY": 2.0}, 0.6),
        "L fomc+preh SPY1+QQQ1": ce.CalendarConfig(("fomc", "preholiday"), {"SPY": 1.0, "QQQ": 1.0}),
        "M fomc only SPY2.0": ce.CalendarConfig(("fomc",), {"SPY": 2.0}),
        # 第三轮：H 的 1 倍版本（只改规模，回撤控制在 15% 以内）
        "N fomc+tom+preh SPY1.0 stress<0.6": ce.CalendarConfig(("fomc", "tom", "preholiday"), {"SPY": 1.0}, 0.6),
    }
    res = {k: bt(ce.target_weights(c, v, stv), p, *DEV) for k, v in cands.items()}
    tbl = pd.DataFrame({k: summ(v, bench, rf) for k, v in res.items()})
    show = ["年化收益", "年化波动", "夏普", "最大回撤", "Beta", "相关系数", "年化换手(单边)", "成本拖累(年化)", "在场时间"]
    print("\n== candidates 2005–2019 ==\n", tbl.loc[show].T.to_string())
    sub = pd.DataFrame({k: {pn: M.sharpe(v.returns.loc[s:e], rf) for pn, (s, e) in SUB.items()}
                        for k, v in res.items()}).T
    print("\n== sub-period Sharpe ==\n", sub.round(2).to_string())
    lines += ["\n## 候选组合（2005–2019，收盘竞价成交，滑点 5bp）\n", tbl.loc[show].T.to_markdown(),
              "\n### 分段夏普\n", sub.round(2).to_markdown()]
    # 成本敏感性（只报告，不用于选择）：SPY 收盘竞价的真实点差通常 <1bp
    sens = {}
    for bps in [0.0, 2.0, 5.0, 10.0]:
        cm = CostModel.from_settings()
        cm.slippage_bps = bps
        rr = bt(ce.target_weights(c, cands["N fomc+tom+preh SPY1.0 stress<0.6"], stv), p, *DEV, cm=cm)
        sens[f"{bps:g}bp"] = {"年化": M.cagr(rr.returns), "夏普": M.sharpe(rr.returns, rf),
                              **{pn: M.sharpe(rr.returns.loc[s0:e0], rf) for pn, (s0, e0) in SUB.items()}}
    sens = pd.DataFrame(sens).T
    print("\n== cost sensitivity (N) ==\n", sens.round(3).to_string())
    lines += ["\n## 成本敏感性（配置 N，单边滑点）\n", sens.round(3).to_markdown()]
    # ---- 4) 相关性（开发期）：与 SPY、与策略 C
    rc = strategy_c_returns(p, *DEV)
    corr = {k: {"corr_SPY": v.returns.corr(bench.reindex(v.returns.index)),
                "corr_C": v.returns.corr(rc.reindex(v.returns.index))} for k, v in res.items()}
    corr = pd.DataFrame(corr).T
    print("\n== correlations (dev) ==\n", corr.round(3).to_string())
    lines += ["\n## 开发期日收益相关系数\n", corr.round(3).to_markdown()]
    (OUT / "dev_stats.md").write_text("\n".join(lines), encoding="utf-8")
    report.save("research_calendar/dev", {k: res[k] for k in ["A fomc+tom+preh SPY1.0", "B fomc+tom+preh SPY1.5"]},
                bench, rf)


def valid() -> None:
    """定稿配置：2005–2022 连续回测，切出开发期 / 验证期分别报告。只允许运行一次。"""
    marker = OUT / "VALID_ALREADY_RUN.txt"
    if marker.exists() and "--force" not in sys.argv:
        raise SystemExit(f"验证期已经跑过一次（{marker}），按规范不允许再跑。")
    p = _panel(research_end())
    c = p.close
    bench = c["SPY"].pct_change(fill_method=None).rename("SPY")
    rf = p.rf_daily
    stv = stress(c) if FROZEN.stress_max is not None else None
    full = bt(ce.target_weights(c, FROZEN, stv), p, "2005-01-01", research_end())
    rc = strategy_c_returns(p, "2005-01-01", research_end())
    lines = [f"# 定稿配置：{FROZEN}\n"]
    for tag, (s, e) in {"dev": DEV, "valid": VALID}.items():
        part = report.slice_result(full, s, e)
        sm = summ(part, bench, rf)
        sm["corr_SPY"] = part.returns.corr(bench.reindex(part.returns.index))
        sm["corr_C"] = part.returns.corr(rc.reindex(part.returns.index))
        cr = M.crisis_table(part.returns, bench)
        print(f"\n== {tag} ==\n", pd.Series(sm).to_string(), "\n", cr.to_string(index=False))
        lines += [f"\n## {tag} {s} – {e}\n", pd.Series(sm).to_frame("值").to_markdown(), "\n",
                  cr.to_markdown(index=False), "\n", M.yearly(part.returns).map(lambda x: f"{x:+.1%}").to_markdown()]
        report.save(f"research_calendar/frozen_{tag}", {"日历 sleeve": part}, bench, rf)
    (OUT / "frozen.md").write_text("\n".join(lines), encoding="utf-8")
    marker.write_text(f"validation run at {pd.Timestamp.now()} with {FROZEN}\n", encoding="utf-8")


if __name__ == "__main__":
    {"dev": dev, "valid": valid}[sys.argv[1]]()
