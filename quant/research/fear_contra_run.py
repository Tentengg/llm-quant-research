"""fear_contra 运行脚本。

    uv run python -m quant.research.fear_contra_run check      # 合成杠杆序列 vs 真实 SSO/UPRO/QLD/TQQQ（只用 ≤ 2019 的重叠期）
    uv run python -m quant.research.fear_contra_run dev        # 开发期网格（输入截断到 2019-12-31）+ 事先定好的选择规则 + 开发期门槛
    uv run python -m quant.research.fear_contra_run decomp     # 诊断：各来源 N/R/F 状态下的 SPY 收益（开发期）
    uv run python -m quant.research.fear_contra_run holdout    # 留出期 2020-01-01 – 2026-11-20，只允许一次（锁文件）
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.config import ROOT
from quant.research import fear_contra as FC
from quant.research import fear_contra_data as D

OUT = ROOT / "reports" / "research_fear_contra"
LOCK = OUT / "HOLDOUT_DONE.json"
PREREG = ROOT / "quant" / "research" / "fear_contra_prereg.md"
DEV_END = "2019-12-31"
HO_START, HO_END = "2020-01-01", "2026-11-20"
CRYPTO = ROOT / "reports" / "research_crypto_trend" / "holdout_returns.csv"
CRYPTO_COL = "定稿 tsmom|vt|BTC+ETH @30bp"
K_ROBUST = 3            # 定稿配置的稳健性变体（lag 1、lag 10、SPY 5bp），也计入 k
DEV_WIN = {"1987 股灾": ("1987-08-25", "1987-12-04"), "1990 海湾战争": ("1990-07-16", "1990-10-11"),
           "1998 LTCM/俄罗斯": ("1998-07-17", "1998-10-08"), "2000–02 科网熊市": ("2000-03-24", "2002-10-09"),
           "2001 9·11": ("2001-09-10", "2001-10-31"), "2003 伊拉克战争": ("2003-01-14", "2003-04-30"),
           "2008 金融危机": ("2007-10-09", "2009-03-09"), "2010 闪崩/欧债": ("2010-04-23", "2010-07-02"),
           "2011 美债降级": ("2011-07-22", "2011-10-03"), "2015-16 人民币/油价": ("2015-08-10", "2016-02-11"),
           "2018-02 波动率崩盘": ("2018-01-26", "2018-02-08"), "2018 Q4": ("2018-10-01", "2018-12-24")}
HO_SEG = {"留出期全段": (HO_START, HO_END), "2020–22": ("2020-01-01", "2022-12-31"), "2023–26": ("2023-01-01", HO_END),
          "2020 闪崩": ("2020-02-19", "2020-03-23"), "2022 全年": ("2022-01-01", "2022-12-31"),
          "2022-02–03 俄乌": ("2022-02-01", "2022-03-31"), "2025 关税暴跌": ("2025-02-19", "2025-04-08")}


def gate(k: int) -> float:
    return 2 + 0.1 * k


def _fmt(x):
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return str(x)


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")


def _month_start_after(ts: pd.Timestamp, cal: pd.DatetimeIndex) -> pd.Timestamp:
    nxt = (ts + pd.offsets.MonthBegin(1)).normalize()
    return cal[cal.searchsorted(nxt)]


def rf_daily(rets: pd.DataFrame) -> pd.Series:
    return rets["CASH"].fillna(0.0)


def period(r: pd.Series, s, e) -> float:
    x = r.loc[pd.Timestamp(s):pd.Timestamp(e)]
    return float((1 + x).prod() - 1) if len(x) else np.nan


# ----------------------------------------------------------------------------- 合成序列核对
def check() -> dict:
    d = D.load(DEV_END)
    syn = FC.asset_returns(d, real=False)
    ret = d["close"].pct_change(fill_method=None)
    cal = d["close"].index
    days = pd.Series(cal, index=cal).diff().dt.days
    tb = syn["CASH"] * 365 / days                                        # 年化（小数）
    ndx_tr = ret["QQQ"] + 0.002 * days / 365                             # QQQ 复权收益 + 费率加回 ≈ 纳指 100 全收益
    out = {}
    pairs = {"SPY": ("SPY1", None, 1), "SSO": ("SPX2", None, 2), "UPRO": ("SPX3", None, 3),
             "QLD": (None, ndx_tr, 2), "TQQQ": (None, ndx_tr, 3)}
    for tk, (col, under, L) in pairs.items():
        s = syn[col] if col else L * under - (L - 1) * (tb + FC.LEV_SPREAD) * days / 365 - FC.LEV_ER * days / 365
        both = pd.concat([ret[tk].rename("real"), s.rename("syn")], axis=1).dropna()
        both = both.iloc[1:]                                              # 去掉上市第一天
        diff = both["real"] - both["syn"]
        yr = (1 + both).groupby(both.index.year).prod() - 1
        out[tk] = {"区间": f"{both.index.min().date()} – {both.index.max().date()}", "天数": len(both),
                   "真实年化": M.cagr(both["real"]), "合成年化": M.cagr(both["syn"]),
                   "年化差(真实−合成)": M.cagr(both["real"]) - M.cagr(both["syn"]),
                   "日跟踪误差(年化)": float(diff.std() * np.sqrt(252)), "日相关": float(both.corr().iloc[0, 1]),
                   "逐年差最大绝对值": float((yr["real"] - yr["syn"]).abs().max())}
    out["说明"] = ("合成：L×标普全收益 − (L−1)×(3 个月国债+0.5%)×Δ天/365 − 0.95%×Δ天/365；SPY 合成 = 全收益 − 0.0945%。"
                 "QLD/TQQQ 的标的用 QQQ 复权收益 + 0.20% 费率加回。只用 ≤ 2019-12-31 的重叠期。"
                 "日跟踪误差主要来自 Yahoo 杠杆 ETF 收盘价与指数收盘的时点差（相邻日互相抵消），看年化差更有意义。")
    _dump(out, "synthetic_check.json")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


# ----------------------------------------------------------------------------- 开发期
def evaluate(d: dict, cfg: FC.Config, start, end, cost_spy=2.0) -> dict:
    res = FC.run(d, cfg, start=start, end=end, cost_spy_bps=cost_spy)
    rets = res["rets"]
    r = res["returns"]
    spy = rets["SPY1"].reindex(r.index)
    st = FC.stats(r, rf_daily(rets), spy, res["turnover"], res["gross"])
    stt = res["states"]
    st["N/R/F 天数占比"] = {k: float((stt == k).mean()) for k in ("N", "R", "F")}
    st["平均敞口"] = float(res["exposure"].mean())
    res["stats"] = st
    return res


def bench_stats(rets: pd.DataFrame, col: str, start, end) -> dict:
    r = rets[col].loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
    return FC.stats(r, rf_daily(rets))


def passes(st: dict, spy: dict) -> dict:
    return {"滚动36月全为正": bool(st["滚动36月为负的窗口数"] == 0), "最大回撤好于−70%": bool(st["最大回撤"] > -0.70),
            "年化≥SPY+3pp": bool(st["年化"] >= spy["年化"] + 0.03)}


def dev() -> dict:
    d = D.load(DEV_END)
    cal = d["close"].index
    cfgs = FC.grid()
    starts = {c.name: _month_start_after(FC.first_valid(d, c), cal) for c in cfgs}
    news_start = max(v for c, v in zip(cfgs, starts.values()) if c.source != "VIX")
    vix_start = max(v for c, v in zip(cfgs, starts.values()) if c.source == "VIX")
    common = max(news_start, vix_start)
    rets = FC.asset_returns(d)
    rows, results = [], {}
    spy_news = bench_stats(rets, "SPY1", news_start, DEV_END)
    spy_vix = bench_stats(rets, "SPY1", vix_start, DEV_END)
    for c in cfgs:
        s0 = vix_start if c.source == "VIX" else news_start
        res = evaluate(d, c, s0, DEV_END)
        st = res["stats"]
        spy = spy_vix if c.source == "VIX" else spy_news
        ok = passes(st, spy)
        rc = res["returns"].loc[common:]
        row = {"配置": c.name, "来源": c.source, "F杠杆": c.lev, "起": st["起"], "年化": st["年化"], "SPY年化": spy["年化"],
               "波动": st["波动"], "夏普": st["夏普"], "最大回撤": st["最大回撤"], "t值(日均)": st["t值(日均)"],
               "t值(减SPY)": st["t值(减基准日收益)"], "最差滚动36月": st["最差滚动36月"],
               "最差窗口结束": st["最差滚动36月结束于"], "负窗口数": st["滚动36月为负的窗口数"],
               "年换手": st["年换手(单边)"],
               "成本拖累": st["成本拖累(年化)"], "R占比": st["N/R/F 天数占比"]["R"], "F占比": st["N/R/F 天数占比"]["F"],
               "平均敞口": st["平均敞口"], f"共同区间年化({common.date()}起)": M.cagr(rc),
               **ok, "可入选(新闻类且三项全满足)": bool(c.source != "VIX" and all(ok.values()))}
        rows.append(row)
        results[c.name] = res
    grid_df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(OUT / "dev_grid.csv", index=False)
    k = len(cfgs) + K_ROBUST
    cand = grid_df[grid_df["可入选(新闻类且三项全满足)"]]
    out = {"k(网格+稳健性变体)": k, "门槛 2+0.1k": gate(k), "新闻类开发期起点": str(news_start.date()),
           "VIX 对照起点": str(vix_start.date()), "SPY 同期(新闻类区间)": spy_news, "SPY 同期(VIX 区间)": spy_vix,
           "QQQ 同期(新闻类区间)": bench_stats(rets, "QQQ", news_start, DEV_END),
           "选择规则": "新闻类（EPU/GPR/NEWS/COMBO）配置中，开发期同时满足 ①滚动36月全为正 ②最大回撤好于−70% ③年化≥SPY+3pp 的，取年化最高；"
                     "再要求日收益 t > 2+0.1k。VIX 只作对照，不可入选。",
           "网格": rows}
    if cand.empty:
        out["开发期门槛"] = {"通过": False, "原因": "没有新闻类配置同时满足三项开发期条件（滚动36月全正、回撤>−70%、年化≥SPY+3pp）→ 不进入留出期"}
        best = grid_df[grid_df["来源"] != "VIX"].sort_values("年化", ascending=False).iloc[0]["配置"]
        out["诊断配置(新闻类年化最高，未入选)"] = best
        final = next(c for c in cfgs if c.name == best)
    else:
        best = cand.sort_values("年化", ascending=False).iloc[0]["配置"]
        final = next(c for c in cfgs if c.name == best)
        st = results[best]["stats"]
        out["开发期门槛"] = {"定稿配置": best, "定稿t值": st["t值(日均)"], "门槛 2+0.1k": gate(k),
                         "通过": bool(st["t值(日均)"] > gate(k))}
    out["定稿配置"] = FC.cfg_dict(final)
    out.update(detail(d, final, results[final.name], news_start, rets))
    _dump(out, "dev_final.json")
    print(grid_df.drop(columns=[c for c in grid_df.columns if c.startswith("共同")]).to_string(
        float_format=lambda x: f"{x:.3f}"))
    print(json.dumps({k_: v for k_, v in out.items() if k_ not in ("网格",)}, ensure_ascii=False, indent=1, default=_fmt))
    return out


def detail(d: dict, cfg: FC.Config, res: dict, start, rets: pd.DataFrame, end=DEV_END) -> dict:
    """定稿（或诊断）配置的开发期详表：危机窗口、逐年、事件、状态分解、稳健性变体。"""
    r = res["returns"]
    spy = rets["SPY1"].reindex(r.index).fillna(0)
    qqq = rets["QQQ"].reindex(r.index).fillna(0)
    out = {"定稿开发期": res["stats"]}
    out["危机窗口"] = {k: {"策略": period(r, s, e), "SPY": period(spy, s, e)} for k, (s, e) in DEV_WIN.items()}
    yr = pd.DataFrame({"策略": M.yearly(r), "SPY": M.yearly(spy), "QQQ": M.yearly(qqq)})
    out["逐年"] = {int(y): row.to_dict() for y, row in yr.iterrows()}
    out["最差滚动36月"] = {"策略": float(FC.rolling_36m(r).min()), "SPY": float(FC.rolling_36m(spy).min()),
                        "QQQ": float(FC.rolling_36m(qqq).min())}
    roll = FC.rolling_36m(r)
    out["为负的滚动36月窗口(结束月)"] = [str(x.date()) for x in roll[roll <= 0].index]
    ep = FC.episode_table(res, spy)
    ep = ep.sort_values("对数超额", ascending=False)
    ep.to_csv(OUT / f"episodes_dev.csv", index=False)
    tot = float(np.log1p(r).sum() - np.log1p(spy).sum())
    best = ep.iloc[0] if len(ep) else None
    out["恐慌事件"] = {"事件数": int(len(ep)), "超额为正的事件数": int((ep["对数超额"] > 0).sum()),
                   "总对数超额(相对SPY)": tot, "事件内对数超额合计": float(ep["对数超额"].sum()),
                   "前3个事件占事件内超额": float(ep["对数超额"].head(3).sum() / ep["对数超额"].sum()) if ep["对数超额"].sum() != 0 else None,
                   "最好的5个事件": ep.head(5).to_dict("records"), "最差的5个事件": ep.tail(5).to_dict("records")}
    if best is not None:
        r2 = FC.without_episode(res, spy, best["开始"], best["结束"])
        out["去掉最好的一个事件"] = {"事件": f"{best['开始']} – {best['结束']}", "年化": M.cagr(r2),
                             "相对SPY年化": M.cagr(r2) - M.cagr(spy), "t值(日均)": FC.tstat(r2),
                             "最差滚动36月": float(FC.rolling_36m(r2).min())}
    stt = res["states"]
    held = stt.shift(2)                                                  # d 日收益对应的是 d−2 的状态（t+1 收盘成交）
    out["状态分解(SPY 日收益按持仓状态)"] = {k: {"天数": int((held == k).sum()),
                                         "SPY年化(算术)": float(spy[held == k].mean() * 252) if (held == k).any() else None,
                                         "SPY年化波动": float(spy[held == k].std() * np.sqrt(252)) if (held == k).sum() > 2 else None}
                                     for k in ("N", "R", "F")}
    # 稳健性变体（计入 k）：发布滞后 1 / 10 个交易日；SPY 成本 5bp
    rob = {}
    if cfg.source != "VIX":
        for lag in (1, 10):
            c2 = replace(cfg, lag=lag)
            rob[f"发布滞后 {lag} 天"] = evaluate(d, c2, start, end)["stats"]
    rob["SPY 成本 5bp/边"] = evaluate(d, cfg, start, end, cost_spy=5.0)["stats"]
    out["稳健性"] = rob
    return out


# ----------------------------------------------------------------------------- 留出期
def holdout() -> dict:
    if LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{LOCK}），禁止再次运行")
    dev_file = OUT / "dev_final.json"
    if not dev_file.exists() or not PREREG.exists():
        raise PermissionError("没有开发期定稿结果或 prereg（先运行 dev 并写 prereg）")
    dv = json.loads(dev_file.read_text(encoding="utf-8"))
    g = dv["开发期门槛"]
    if not g.get("通过"):
        raise PermissionError(f"开发期门槛未通过，不得进入留出期：{g}")
    c = {k: v for k, v in dv["定稿配置"].items() if k != "name"}
    cfg = FC.Config(**c)
    LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "配置": cfg.name},
                               ensure_ascii=False), encoding="utf-8")
    d = D.load(HO_END)
    start = pd.Timestamp(dv["新闻类开发期起点"])
    res = FC.run(d, cfg, start=start, end=HO_END)
    res5 = FC.run(d, cfg, start=start, end=HO_END, cost_spy_bps=5.0)
    rets = res["rets"]
    rf = rf_daily(rets)
    r_all = res["returns"]
    spy_all = rets["SPY1"].reindex(r_all.index).fillna(0)
    qqq_all = rets["QQQ"].reindex(r_all.index).fillna(0)
    ho = slice(pd.Timestamp(HO_START), pd.Timestamp(HO_END))
    r, spy, qqq = r_all.loc[ho], spy_all.loc[ho], qqq_all.loc[ho]
    out = {"配置": cfg.name, "运行时间": datetime.now().isoformat(timespec="seconds")}
    seg = {}
    for name, (s, e) in HO_SEG.items():
        sl = slice(pd.Timestamp(s), pd.Timestamp(e))
        if name in ("留出期全段", "2020–22", "2023–26"):
            seg[name] = {"策略": FC.stats(r.loc[sl], rf, spy.loc[sl], res["turnover"], res["gross"]),
                         "策略(SPY 5bp)": FC.stats(res5["returns"].loc[sl], rf),
                         "SPY": FC.stats(spy.loc[sl], rf), "QQQ": FC.stats(qqq.loc[sl], rf)}
        else:
            seg[name] = {"策略": period(r, s, e), "SPY": period(spy, s, e), "QQQ": period(qqq, s, e)}
    out["分段"] = seg
    yr = pd.DataFrame({"策略": M.yearly(r_all), "SPY": M.yearly(spy_all), "QQQ": M.yearly(qqq_all)})
    out["逐年(开发期+留出期)"] = {int(y): row.to_dict() for y, row in yr.iterrows()}
    roll = FC.rolling_36m(r_all)
    out["滚动36月(开发期+留出期)"] = {"策略最差": float(roll.min()), "最差结束于": str(roll.idxmin().date()),
                                "为负窗口": [str(x.date()) for x in roll[roll <= 0].index],
                                "SPY最差": float(FC.rolling_36m(spy_all).min()), "QQQ最差": float(FC.rolling_36m(qqq_all).min())}
    stt = res["states"].loc[ho]
    out["留出期状态占比"] = {k: float((stt == k).mean()) for k in ("N", "R", "F")}
    resh = {"returns": r, "states": res["states"].loc[ho]}
    ep = FC.episode_table(resh, spy).sort_values("对数超额", ascending=False)
    ep.to_csv(OUT / "episodes_holdout.csv", index=False)
    out["留出期恐慌事件"] = {"事件数": int(len(ep)), "超额为正的事件数": int((ep["对数超额"] > 0).sum()),
                       "全部事件": ep.to_dict("records")}
    if len(ep):
        b = ep.iloc[0]
        r2 = FC.without_episode(resh, spy, b["开始"], b["结束"])
        out["去掉最好的一个事件"] = {"事件": f"{b['开始']} – {b['结束']}", "年化": M.cagr(r2), "SPY年化": M.cagr(spy),
                             "t值(日均)": FC.tstat(r2), "夏普": M.sharpe(r2, rf)}
    # 与加密趋势定稿的相关性、80/20 组合
    cr = pd.read_csv(CRYPTO, index_col=0, parse_dates=True)[CRYPTO_COL]
    crt = FC.to_trading_days(cr, r.index)
    combo = 0.8 * r + 0.2 * crt
    out["加密趋势定稿"] = {"日收益相关": float(pd.concat([r, crt], axis=1).corr().iloc[0, 1]),
                      "80%本策略+20%加密": FC.stats(combo, rf, spy), "加密单独": FC.stats(crt, rf),
                      "80/20 2022 年": period(combo, "2022-01-01", "2022-12-31"),
                      "80/20 2020 闪崩": period(combo, "2020-02-19", "2020-03-23"),
                      "说明": "加密收益按交易日历复利（周末并入下一交易日），每日再平衡、忽略再平衡成本。"}
    m = seg["留出期全段"]["策略"]
    s_ = seg["留出期全段"]["SPY"]
    dev_mdd = float(dv["定稿开发期"]["最大回撤"])
    yrs_ho = yr.loc[2020:2026, "策略"]
    out["采用标准"] = {"年化≥SPY+3pp": bool(m["年化"] >= s_["年化"] + 0.03), "t>2": bool(m["t值(日均)"] > 2),
                     "夏普>0.5": bool(m["夏普"] > 0.5), "(a)滚动36月全为正(开发+留出)": bool((roll > 0).all()),
                     "(b)留出期日历年≥5/7为正": bool((yrs_ho > 0).sum() >= 5),
                     "(c)回撤好于−70%(开发与留出)": bool(m["最大回撤"] > -0.70 and dev_mdd > -0.70)}
    out["采用标准"]["结论"] = "通过" if all(out["采用标准"].values()) else "未通过"
    _dump(out, "holdout.json")
    pd.DataFrame({"策略": r, "策略(SPY 5bp)": res5["returns"].loc[ho], "SPY": spy, "QQQ": qqq, "状态(持仓)": res["states"].shift(2).loc[ho],
                  "敞口": res["exposure"].loc[ho]}).to_csv(OUT / "holdout_returns.csv")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


# ----------------------------------------------------------------------------- 诊断：各来源的状态分解（只用开发期，不是新配置）
def decomp() -> dict:
    """网格里每个来源：按"持仓状态"（d 日收益对应 d−2 日收盘的状态）分组的 SPY 日收益，看恐慌信号本身有没有区分度。"""
    d = D.load(DEV_END)
    rets = FC.asset_returns(d)
    dv = json.loads((OUT / "dev_final.json").read_text(encoding="utf-8"))
    out = {}
    for c in FC.grid():
        if c.lev != 2:
            continue                                                     # 状态与杠杆无关，每个来源算一次
        s0 = pd.Timestamp(dv["VIX 对照起点"] if c.source == "VIX" else dv["新闻类开发期起点"])
        held = FC.states(d, c).shift(2).loc[s0:DEV_END]
        spy = rets["SPY1"].reindex(held.index)
        row = {}
        for k in ("N", "R", "F"):
            x = spy[held == k]
            row[k] = {"天数占比": float((held == k).mean()), "SPY年化(算术)": float(x.mean() * 252),
                      "SPY年化波动": float(x.std() * np.sqrt(252)), "t值(相对全样本均值)": float((x.mean() - spy.mean()) / (x.std() / np.sqrt(len(x))))}
        out[c.source] = row
    _dump(out, "dev_state_decomp.json")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


if __name__ == "__main__":
    {"check": check, "dev": dev, "decomp": decomp, "holdout": holdout}[sys.argv[1] if len(sys.argv) > 1 else "dev"]()
