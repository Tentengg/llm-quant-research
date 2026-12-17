"""macro_lev 运行脚本。

    uv run python -m quant.research.macro_lev_run design      # 1987 崩盘压力测试 → 定杠杆倍数（不涉及策略回测）
    uv run python -m quant.research.macro_lev_run validate    # 合成序列 vs 真实 SSO/UPRO/QLD/TQQQ/SPY/IEF/BIL
    uv run python -m quant.research.macro_lev_run dev         # 开发期 10 个配置（输入截断到 2019-12-31）+ 事先定好的选择规则
    uv run python -m quant.research.macro_lev_run final_dev   # 定稿配置开发期详表 + 门槛
    uv run python -m quant.research.macro_lev_run holdout     # 留出期 2020-01-01 – 2026-11-20，只允许一次（锁文件）

选择规则（写在跑网格之前）：开发期（1960-04 – 2019-12，主口径成本）同时满足
  (a) 所有滚动 36 个月（自然月）收益 > 0、(c) 最大回撤好于 −70% 的配置里，取年化收益最高者；
  一个都没有 → 停止，不跑留出期。之后再检查门槛 t(日均) > 2 + 0.1k。

第一轮（10 个配置）结果：全部不满足 (a)（每个配置 24–100 个滚动 36 月为负），按规则不能进入留出期。
第二轮（2026-12-04，看过第一轮开发期诊断之后、运行之前写定）：4 个配置（见 macro_lev.grid_round2），
k 累计 14（门槛 3.4），选择规则不变，在全部 14 个配置里选。第一轮结果另存 dev_grid_round1.csv。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from quant.config import ROOT
from quant.research import macro_lev as ML

OUT = ROOT / "reports" / "research_macro_lev"
LOCK = OUT / "HOLDOUT_DONE.json"
PREREG = ROOT / "quant" / "research" / "macro_lev_prereg.md"
RELAXED_PREREG = ROOT / "quant" / "research" / "relaxed_a_prereg.md"   # 2026-12-14 用户同意把 (a) 放宽为 (a′)
SPX_BENCH = "基准 标普 1× 买入持有(SPY 合成)"
CRYPTO = ROOT / "reports" / "research_crypto_trend" / "holdout_returns.csv"
CRYPTO_COL = "定稿 tsmom|vt|BTC+ETH @30bp"

DEV_WIN = {"1962 肯尼迪暴跌": ("1961-12-12", "1962-06-26"), "1966 信贷紧缩": ("1966-02-09", "1966-10-07"),
           "1968–70 熊市": ("1968-11-29", "1970-05-26"), "1973–74 熊市": ("1973-01-11", "1974-10-03"),
           "1980 年初": ("1980-02-13", "1980-03-27"), "1980–82 熊市": ("1980-11-28", "1982-08-12"),
           "1987 股灾(8/25–12/4)": ("1987-08-25", "1987-12-04"), "1990 海湾战争": ("1990-07-16", "1990-10-11"),
           "1998 LTCM": ("1998-07-17", "1998-10-08"), "2000–02 科网": ("2000-03-24", "2002-10-09"),
           "2007–09 金融危机": ("2007-10-09", "2009-03-09"), "2011 美债降级": ("2011-04-29", "2011-10-03"),
           "2015–16 油价/人民币": ("2015-05-21", "2016-02-11"), "2018-02 波动率爆炸": ("2018-01-26", "2018-02-08"),
           "2018Q4": ("2018-09-20", "2018-12-24")}
HO_SEG = {"留出期全段": (ML.HO_START, ML.HO_END), "2020–22": ("2020-01-01", "2022-12-31"),
          "2023–26": ("2023-01-01", ML.HO_END), "2020 闪崩(2/19–3/23)": ("2020-02-19", "2020-03-23"),
          "2022 全年": ("2022-01-01", "2022-12-31"), "2022 熊市(1/3–10/12)": ("2022-01-03", "2022-10-12"),
          "2025 关税暴跌(2/19–4/8)": ("2025-02-19", "2025-04-08")}


def gate(k: int) -> float:
    return 2 + 0.1 * k


def _fmt(x):
    if isinstance(x, (np.floating, float)):
        return round(float(x), 5)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")


def period_ret(r: pd.Series, s, e) -> float:
    x = r.loc[s:e]
    return float((1 + x).prod() - 1) if len(x) else np.nan


def window_ret(r: pd.Series, s, e) -> float:
    """窗口收益：从 s 当天收盘到 e 当天收盘（不含 s 当天的收益）。"""
    x = r.loc[pd.Timestamp(s) + pd.Timedelta(days=1):e]
    return float((1 + x).prod() - 1) if len(x) else np.nan


# ---------------------------------------------------------------- design：杠杆倍数
def design() -> dict:
    inp = ML.build_inputs(ML.DEV_END)
    tr = inp["sptr"]
    a = inp["assets"]
    rf_prev = a["RF"]
    out = {}
    for L in (1.0, 2.0, 2.5, 3.0):
        acc = inp["cal"].to_series().diff().dt.days.fillna(1) / 365.0
        rl = L * tr.reindex(inp["cal"]) - ((L - 1) * (rf_prev / acc.replace(0, np.nan) + ML.LEV_SPREAD) + ML.LEV_EXP) * acc
        rl = rl.fillna(0.0)
        out[f"{L:g}x"] = {"8/25→10/19 收盘": window_ret(rl, "1987-08-25", "1987-10-19"),
                          "8/25→12/4 收盘": window_ret(rl, "1987-08-25", "1987-12-04"),
                          "10/19 单日": float(rl.loc["1987-10-19"]),
                          "1961-12-12→1962-06-26": window_ret(rl, "1961-12-12", "1962-06-26")}
    rule = "取单只 ETF 可实现的最大整数杠杆（1×SPY / 2×SSO / 3×UPRO），要求不靠任何信号、满仓扛过开发期最坏的崩盘（1987-08-25 高点到 12-04 低点）亏损好于 −70%"
    ok = [L for L in ("1x", "2x", "3x") if out[L]["8/25→12/4 收盘"] > -0.70]
    out["规则"] = rule
    out["选定杠杆"] = ok[-1]
    _dump(out, "design_leverage.json")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


# ---------------------------------------------------------------- validate：合成 vs 真实
def validate() -> dict:
    inp = ML.build_inputs(ML.HO_END)
    a, px, cal = inp["assets"], inp["px"], inp["cal"]
    acc = cal.to_series().diff().dt.days.fillna(1) / 365.0
    rf = a["RF"] / acc.replace(0, np.nan)
    qqq = px["QQQ"].pct_change(fill_method=None)
    ndx_tr = qqq + 0.0020 * acc                    # QQQ 加回 0.20% 费率 ≈ 纳指 100 全收益
    syn = {"SSO": a["LEV"], "UPRO": a["LEV3"], "SPY": a["SPX"], "IEF": a["BOND"], "BIL": a["CASH"],
           "QLD": 2 * ndx_tr - ((rf + ML.LEV_SPREAD) + ML.LEV_EXP) * acc,
           "TQQQ": 3 * ndx_tr - (2 * (rf + ML.LEV_SPREAD) + ML.LEV_EXP) * acc}
    out = {}
    for tk, s in syn.items():
        real = px[tk].pct_change(fill_method=None)
        df = pd.concat([s.rename("syn"), real.rename("real")], axis=1).dropna()
        df = df.iloc[1:]
        blk = {}
        for lab, (s0, e0) in {"全部重叠": (None, ML.HO_END), "≤2019": (None, "2019-12-31"),
                              "2020–2026-11": ("2020-01-01", ML.HO_END)}.items():
            x = df.loc[s0:e0]
            if len(x) < 100:
                continue
            yrs = ML.years_between(x.index)
            cg = lambda v: float((1 + v).prod() ** (1 / yrs) - 1)
            d = x["syn"] - x["real"]
            yd = ML.yearly(x["syn"]) - ML.yearly(x["real"])
            blk[lab] = {"区间": f"{x.index[0].date()}–{x.index[-1].date()}", "日收益相关": float(x.corr().iloc[0, 1]),
                        "跟踪误差(年化)": float(d.std() * np.sqrt(252)), "合成年化": cg(x["syn"]), "真实年化": cg(x["real"]),
                        "年化差(合成−真实)": cg(x["syn"]) - cg(x["real"]), "日历年差 均值": float(yd.mean()),
                        "日历年差 最大绝对": float(yd.abs().max()),
                        "合成最大回撤": ML.max_dd(x["syn"]), "真实最大回撤": ML.max_dd(x["real"])}
        out[tk] = blk
    _dump(out, "synthetic_validation.json")
    for tk, b in out.items():
        for lab, v in b.items():
            print(tk, lab, {k: (round(v[k], 4) if isinstance(v[k], float) else v[k]) for k in
                            ["区间", "日收益相关", "跟踪误差(年化)", "年化差(合成−真实)", "日历年差 最大绝对", "合成最大回撤", "真实最大回撤"]})
    return out


# ---------------------------------------------------------------- dev
def run_config(inp: dict, cfg: ML.Config, dates=None, costs=ML.COSTS_MAIN, assets=None) -> tuple[dict, pd.DataFrame]:
    dates = ML.decision_dates(inp["cal"]) if dates is None else dates
    st = ML.macro_state(inp, dates)
    tgt = ML.targets(st, cfg)
    res = ML.simulate(inp["assets"] if assets is None else assets, tgt, costs)
    res["targets"] = tgt
    return res, st


def bench_returns(inp: dict) -> dict:
    a, px = inp["assets"], inp["px"]
    ndx = px["^NDX"].pct_change(fill_method=None)
    qqq = px["QQQ"].pct_change(fill_method=None)
    nq = ndx.where(ndx.index < pd.Timestamp("1999-03-11"), qqq).reindex(inp["cal"])
    return {"标普 1× 买入持有(SPY 合成)": a["SPX"], "2× 买入持有(合成)": a["LEV"], "3× 买入持有(合成)": a["LEV3"],
            "纳指100 买入持有(1985-10 起价格指数 / 1999-03 起 QQQ)": nq}


def dev() -> pd.DataFrame:
    inp = ML.build_inputs(ML.DEV_END)
    rf = inp["assets"]["RF"]
    spx = inp["assets"]["SPX"]
    rows = []
    for cfg in ML.grid():
        res, _ = run_config(inp, cfg)
        r = res["returns"].loc[ML.DEV_START:ML.DEV_END]
        st = ML.stats(r, rf, spx, {k: v for k, v in res.items() if k != "targets"})
        rows.append({"配置": cfg.name, **st})
        print(cfg.name, {k: round(st[k], 3) for k in ["年化收益", "夏普", "t值(日均)", "最大回撤", "最差滚动36月",
                                                       "滚动36月为负个数", "平均杠杆"]}, st["最差36月结束于"], flush=True)
    for name, r in bench_returns(inp).items():
        r = r.loc[ML.DEV_START:ML.DEV_END].dropna()
        st = ML.stats(r, rf, spx)
        rows.append({"配置": "基准 " + name, **st})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dev_grid.csv", index=False)
    cand = df[~df["配置"].str.startswith("基准")].copy()
    cand["(a)滚动36月全正"] = cand["滚动36月为负个数"] == 0
    cand["(c)回撤好于-70%"] = cand["最大回撤"] > -0.70
    ok = cand[cand["(a)滚动36月全正"] & cand["(c)回撤好于-70%"]]
    k = len(ML.grid())
    sel = {"配置数k": k, "门槛 2+0.1k": gate(k), "合格配置": ok["配置"].tolist()}
    if len(ok):
        best = ok.loc[ok["年化收益"].idxmax()]
        sel.update({"定稿": best["配置"], "定稿年化": best["年化收益"], "定稿t值": best["t值(日均)"],
                    "通过门槛": bool(best["t值(日均)"] > gate(k))})
    else:
        sel.update({"定稿": None, "通过门槛": False, "说明": "没有配置同时满足 (a)(c)，停止，不跑留出期"})
    _dump(sel, "dev_selection.json")
    show = ["配置", "年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差滚动36月", "最差36月结束于",
            "滚动36月为负个数", "平均杠杆", "换仓次数/年"]
    print(df[show].round(3).to_string())
    print(json.dumps(sel, ensure_ascii=False, indent=1, default=_fmt))
    return df


def dev_relaxed() -> dict:
    """relaxed_a_prereg.md：只把 (a) 换成 (a′)——最差滚动 36 月 ≥ 标普 1× 同窗口最差。
    读 2026-12-04 的开发期网格（输入截断到 2019-12-31），不读 2020 年以后的数据，不改原 dev_selection.json。"""
    df = pd.read_csv(OUT / "dev_grid.csv")
    bench = float(df.loc[df["配置"] == SPX_BENCH, "最差滚动36月"].iloc[0])
    cand = df[~df["配置"].str.startswith("基准")].copy()
    k = len(ML.grid())
    if len(cand) != k:
        raise SystemExit(f"网格配置数 {len(cand)} ≠ k={k}")
    cand["(a′)最差36月≥标普"] = cand["最差滚动36月"] >= bench
    cand["(c)回撤好于-70%"] = cand["最大回撤"] > -0.70
    ok = cand[cand["(a′)最差36月≥标普"] & cand["(c)回撤好于-70%"]]
    sel = {"版本": "relaxed-a v1", "prereg": str(RELAXED_PREREG.relative_to(ROOT)), "配置数k": k, "门槛 2+0.1k": gate(k),
           "标普1×最差滚动36月": bench, "合格配置": ok["配置"].tolist()}
    if len(ok):
        best = ok.loc[ok["年化收益"].idxmax()]
        sel.update({"定稿": best["配置"], "定稿年化": best["年化收益"], "定稿最差36月": best["最差滚动36月"],
                    "定稿t值": best["t值(日均)"], "通过门槛": bool(best["t值(日均)"] > gate(k))})
    else:
        sel.update({"定稿": None, "通过门槛": False, "说明": "没有配置同时满足 (a′)(c)"})
    _dump(sel, "dev_selection_relaxed_a.json")
    print(cand[["配置", "年化收益", "最差滚动36月", "最大回撤", "t值(日均)", "(a′)最差36月≥标普", "(c)回撤好于-70%"]]
          .round(3).to_string())
    print(json.dumps(sel, ensure_ascii=False, indent=1, default=_fmt))
    return sel


def _cfg_from_name(name: str) -> ML.Config:
    return next(c for c in ML.grid() if c.name == name)


def detail_block(inp: dict, res: dict, s, e, windows: dict, benches: dict) -> dict:
    rf = inp["assets"]["RF"]
    spx = inp["assets"]["SPX"]
    r = res["returns"].loc[s:e]
    out = {"全段": ML.stats(r, rf, spx, {k: v.loc[s:e] for k, v in res.items() if k != "targets"})}
    win = {}
    for w, (ws, we) in windows.items():
        if pd.Timestamp(ws) >= r.index[0] - pd.Timedelta(days=1) and pd.Timestamp(we) <= r.index[-1]:
            row = {"策略": window_ret(res["returns"], ws, we), "策略回撤": ML.max_dd(res["returns"].loc[ws:we])}
            for bn, br in benches.items():
                row[bn] = window_ret(br, ws, we)
            win[w] = row
    out["危机窗口"] = win
    return out


def final_dev(relaxed: bool = False) -> dict:
    sfx = "_relaxed_a" if relaxed else ""
    sel = json.loads((OUT / f"dev_selection{sfx}.json").read_text(encoding="utf-8"))
    if not sel.get("定稿"):
        raise SystemExit("开发期没有合格配置")
    cfg = _cfg_from_name(sel["定稿"])
    inp = ML.build_inputs(ML.DEV_END)
    res, st = run_config(inp, cfg)
    res5, _ = run_config(inp, cfg, costs=ML.COSTS_ALL5)
    b = bench_returns(inp)
    benches = {"标普1×": b["标普 1× 买入持有(SPY 合成)"], "2×买入持有": b["2× 买入持有(合成)"], "3×买入持有": b["3× 买入持有(合成)"]}
    out = {"定稿配置": cfg.name, "版本": "relaxed-a v1" if relaxed else "原版",
           "主口径(杠杆5bp/其余2bp)": detail_block(inp, res, ML.DEV_START, ML.DEV_END, DEV_WIN, benches)}
    out["全部5bp"] = ML.stats(res5["returns"].loc[ML.DEV_START:ML.DEV_END], inp["assets"]["RF"], inp["assets"]["SPX"])
    r = res["returns"].loc[ML.DEV_START:ML.DEV_END]
    rows = {"策略": ML.yearly(r)}
    for bn, br in {**benches, "纳指100": b["纳指100 买入持有(1985-10 起价格指数 / 1999-03 起 QQQ)"]}.items():
        rows[bn] = ML.yearly(br.loc[ML.DEV_START:ML.DEV_END].dropna())
    yt = pd.DataFrame(rows)
    yt.to_csv(OUT / f"dev_calendar_years{sfx}.csv")
    worst = {"策略": ML.rolling_36m(r).min()}
    for bn, br in {**benches, "纳指100(1985-10 起)": b["纳指100 买入持有(1985-10 起价格指数 / 1999-03 起 QQQ)"]}.items():
        x = br.loc[ML.DEV_START:ML.DEV_END].dropna()
        rr = ML.rolling_36m(x)
        worst[bn] = {"最差滚动36月": float(rr.min()), "结束于": str(rr.idxmin()), "为负窗口占比": float((rr <= 0).mean())}
    out["最差滚动36月对比"] = worst
    out["日滚动756日最差"] = float(ML.rolling_days(r).min())
    k = len(ML.grid())
    t = out["主口径(杠杆5bp/其余2bp)"]["全段"]["t值(日均)"]
    out["开发期门槛"] = {"配置数k": k, "门槛 2+0.1k": gate(k), "定稿t值": t, "通过": bool(t > gate(k))}
    tg = res["targets"]
    chg = tg[tg != tg.shift(1)]
    pd.DataFrame({"目标": chg}).join(st[["u_last", "u_ma12", "c_last", "c_ma12", "t_last", "t_ma12", "px", "sma", "U", "C", "T", "P"]]) \
        .to_csv(OUT / f"dev_switches{sfx}.csv")
    st.join(tg.rename("目标")).to_csv(OUT / f"dev_state_monthly{sfx}.csv")
    _dump(out, f"dev_final{sfx}.json")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    print(yt.round(3).to_string())
    return out


# ---------------------------------------------------------------- holdout
def to_trading_days(r_cal: pd.Series, td: pd.DatetimeIndex) -> pd.Series:
    """日历日收益（加密 7×24）→ 交易日：非交易日的收益复利并入下一个交易日。"""
    pos = td.searchsorted(r_cal.index, side="left")
    ok = pos < len(td)
    g = pd.Series(np.log1p(r_cal.to_numpy()[ok]), index=td[pos[ok]])
    return np.expm1(g.groupby(level=0).sum()).reindex(td).fillna(0.0)


def real_assets(inp: dict, start: str) -> pd.DataFrame:
    """2020 起换成真实 ETF 收益（SSO / SPY / IEF / BIL 复权收盘），之前仍是合成。"""
    a = inp["assets"].copy()
    px = inp["px"]
    for col, tk in {"LEV": "SSO", "SPX": "SPY", "BOND": "IEF", "CASH": "BIL", "LEV3": "UPRO"}.items():
        r = px[tk].pct_change(fill_method=None).reindex(a.index)
        m = a.index >= pd.Timestamp(start)
        if r[m].isna().any():
            raise ValueError(f"{tk} 留出期有缺失")
        a.loc[m, col] = r[m]
    return a


def holdout(relaxed: bool = False) -> dict:
    if LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{LOCK}），禁止再次运行")
    sfx = "_relaxed_a" if relaxed else ""
    prereg = RELAXED_PREREG if relaxed else PREREG
    if not prereg.exists() or not (OUT / f"dev_final{sfx}.json").exists():
        raise PermissionError("没有 prereg 或开发期定稿结果")
    dv = json.loads((OUT / f"dev_final{sfx}.json").read_text(encoding="utf-8"))
    if not dv["开发期门槛"]["通过"]:
        raise PermissionError("开发期门槛未通过，不得进入留出期")
    version = "relaxed-a v1" if relaxed else "原版"
    cfg = _cfg_from_name(dv["定稿配置"])
    OUT.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "配置": cfg.name, "版本": version},
                               ensure_ascii=False), encoding="utf-8")
    inp = ML.build_inputs(ML.HO_END)
    rf = inp["assets"]["RF"]
    px = inp["px"]
    real = real_assets(inp, ML.HO_START)
    res_syn, st = run_config(inp, cfg)
    res_real, _ = run_config(inp, cfg, assets=real)
    res_real5, _ = run_config(inp, cfg, assets=real, costs=ML.COSTS_ALL5)
    spy = px["SPY"].pct_change(fill_method=None).reindex(inp["cal"])
    qqq = px["QQQ"].pct_change(fill_method=None).reindex(inp["cal"])
    benches = {"SPY": spy, "QQQ": qqq, "SSO买入持有": real["LEV"], "UPRO买入持有": real["LEV3"],
               "3×合成买入持有": inp["assets"]["LEV3"]}
    s, e = ML.HO_START, ML.HO_END
    out = {"配置": cfg.name, "说明": "主口径 = 留出期用真实 ETF（SSO/SPY/IEF/BIL）收益；合成版本并列报告"}
    seg = {}
    for nm, res in {"真实ETF 主口径": res_real, "真实ETF 全部5bp": res_real5, "合成 主口径": res_syn}.items():
        blk = {}
        for w, (ws, we) in HO_SEG.items():
            r = res["returns"].loc[ws:we]
            if w in ("2020 闪崩(2/19–3/23)", "2022 熊市(1/3–10/12)", "2025 关税暴跌(2/19–4/8)"):
                blk[w] = {"收益": window_ret(res["returns"], ws, we), "回撤": ML.max_dd(res["returns"].loc[ws:we])}
            else:
                blk[w] = ML.stats(r, rf, spy, {k: v.loc[ws:we] for k, v in res.items() if k != "targets"})
        seg[nm] = blk
    for nm, br in benches.items():
        blk = {}
        for w, (ws, we) in HO_SEG.items():
            r = br.loc[ws:we].dropna()
            if w in ("2020 闪崩(2/19–3/23)", "2022 熊市(1/3–10/12)", "2025 关税暴跌(2/19–4/8)"):
                blk[w] = {"收益": window_ret(br, ws, we), "回撤": ML.max_dd(br.loc[ws:we])}
            else:
                blk[w] = ML.stats(r, rf, spy)
        seg[nm] = blk
    out["分段"] = seg
    main = res_real["returns"]
    rh = main.loc[s:e]
    m = seg["真实ETF 主口径"]["留出期全段"]
    spy_cagr = seg["SPY"]["留出期全段"]["年化收益"]
    full = main.loc[ML.DEV_START:e]
    roll = ML.rolling_36m(full)
    yrs = ML.yearly(rh)
    dev_mdd = dv["主口径(杠杆5bp/其余2bp)"]["全段"]["最大回撤"]
    crit = {"年化 ≥ SPY+3pp": bool(m["年化收益"] >= spy_cagr + 0.03), "t>2": bool(m["t值(日均)"] > 2),
            "夏普>0.5": bool(m["夏普"] > 0.5), "(a) 开发+留出所有滚动36月>0": bool((roll > 0).all()),
            "(b) 留出期日历年≥5/7为正": bool((yrs > 0).sum() >= 5),
            "(c) 开发期与留出期回撤都好于−70%": bool(dev_mdd > -0.70 and m["最大回撤"] > -0.70)}
    spx_roll = ML.rolling_36m(real["SPX"].loc[ML.DEV_START:e].dropna())
    strict_a = None
    if relaxed:     # relaxed_a_prereg.md：原 (a) 只报告，采用条件换成 (a′)
        strict_a = crit.pop("(a) 开发+留出所有滚动36月>0")
        crit["(a′) 最差滚动36月 ≥ 标普1×同窗口最差"] = bool(roll.min() >= spx_roll.min())
    crit["结论"] = "通过" if all(crit.values()) else "未通过"
    out["版本"] = version
    out["原(a)全部为正(只报告)"] = strict_a
    out["标普1×最差滚动36月(开发+留出)"] = float(spx_roll.min())
    out["采用标准"] = crit
    out["采用标准明细"] = {"SPY 年化": spy_cagr, "策略年化": m["年化收益"], "滚动36月最差(开发+留出)": float(roll.min()),
                       "最差窗口结束于": str(roll.idxmin()), "为负窗口数": int((roll <= 0).sum()),
                       "跨入留出期的窗口最差": float(roll[[i >= "2020-01" for i in roll.index]].min()),
                       "留出期日历年": {int(k): float(v) for k, v in yrs.items()}, "开发期回撤": dev_mdd}
    # 日历年表
    ytab = pd.DataFrame({"策略(真实ETF)": ML.yearly(main.loc[ML.DEV_START:e]), "策略(合成)": ML.yearly(res_syn["returns"].loc[ML.DEV_START:e]),
                         "标普1×(合成/2020起SPY)": ML.yearly(real["SPX"].loc[ML.DEV_START:e]),
                         "3×合成": ML.yearly(inp["assets"]["LEV3"].loc[ML.DEV_START:e]),
                         "QQQ": ML.yearly(qqq.loc["1999-03-11":e].dropna())})
    ytab.to_csv(OUT / "calendar_years_dev_holdout.csv")
    # 最差滚动 36 月（开发+留出）对比
    worst = {"策略(真实ETF)": float(roll.min())}
    for nm, br in {"标普1×(合成→SPY)": real["SPX"], "3×合成": inp["assets"]["LEV3"], "QQQ(1999-03 起)": qqq.loc["1999-03-11":]}.items():
        rr = ML.rolling_36m(br.loc[ML.DEV_START:e].dropna())
        worst[nm] = {"最差": float(rr.min()), "结束于": str(rr.idxmin())}
    out["最差滚动36月(开发+留出)"] = worst
    # 与加密趋势的相关、80/20 组合
    td = rh.index
    if CRYPTO.exists():
        cr = pd.read_csv(CRYPTO, index_col=0, parse_dates=True)[CRYPTO_COL]
        ct = to_trading_days(cr.loc[s:e], td)
        combo = 0.8 * rh + 0.2 * ct
        out["与加密趋势FINAL"] = {"日收益相关(交易日)": float(rh.corr(ct)),
                                "80%本策略+20%加密(每日再平衡)": ML.stats(combo, rf, spy),
                                "本策略单独": ML.stats(rh, rf, spy), "加密单独(交易日)": ML.stats(ct, rf, spy),
                                "80/20 日历年": {int(k): float(v) for k, v in ML.yearly(combo).items()}}
    pd.DataFrame({"策略(真实ETF)": rh, "策略(合成)": res_syn["returns"].loc[s:e], "持有": res_real["held"].loc[s:e],
                  "SPY": spy.loc[s:e], "QQQ": qqq.loc[s:e]}).to_csv(OUT / "holdout_returns.csv")
    tg = res_real["targets"].loc["2019-06-01":e]
    tg[tg != tg.shift(1)].to_frame("目标").join(st[["u_last", "u_ma12", "c_last", "c_ma12", "t_last", "t_ma12", "px", "sma",
                                                    "U", "C", "T", "P"]]).to_csv(OUT / "holdout_switches.csv")
    st.loc["2019-06-01":e].join(res_real["targets"].rename("目标")).to_csv(OUT / "holdout_state_monthly.csv")
    _dump(out, "holdout.json")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    print(ytab.loc[2015:].round(3).to_string())
    return out




# ---------------------------------------------------------------- 开发期诊断（没有配置合格时用，不涉及留出期）
DIAG = ["gtt|maj|bond", "gtt|UC|bond|s3|tcap", "ladder|UC|bond|s3|tcap"]


def diagnose() -> dict:
    """开发期（≤2019）诊断：年化最高的第一轮配置 + 两个第二轮配置的危机窗口、日历年、为负的滚动 36 月窗口。"""
    inp = ML.build_inputs(ML.DEV_END)
    dates = ML.decision_dates(inp["cal"])
    b = bench_returns(inp)
    benches = {"标普1×": b["标普 1× 买入持有(SPY 合成)"], "2×买入持有": b["2× 买入持有(合成)"], "3×买入持有": b["3× 买入持有(合成)"]}
    nq = b["纳指100 买入持有(1985-10 起价格指数 / 1999-03 起 QQQ)"]
    out, years = {}, {}
    for nm in DIAG:
        cfg = _cfg_from_name(nm)
        res, st = run_config(inp, cfg, dates=dates)
        res5, _ = run_config(inp, cfg, dates=dates, costs=ML.COSTS_ALL5)
        blk = detail_block(inp, res, ML.DEV_START, ML.DEV_END, DEV_WIN, benches)
        r = res["returns"].loc[ML.DEV_START:ML.DEV_END]
        roll = ML.rolling_36m(r)
        blk["为负的滚动36月(结束月: 收益)"] = {k: float(v) for k, v in roll[roll <= 0].items()}
        blk["日滚动756日最差"] = float(ML.rolling_days(r).min())
        blk["全部5bp 年化"] = ML.stats(res5["returns"].loc[ML.DEV_START:ML.DEV_END], inp["assets"]["RF"])["年化收益"]
        out[nm] = blk
        years[nm] = ML.yearly(r)
        tg = res["targets"]
        tg[tg != tg.shift(1)].to_frame("目标").join(st[["u_last", "u_avg3", "u_ma12", "c_last", "c_avg3", "c_ma12", "t_last",
                                                         "t_avg3", "t_ma12", "px", "sma", "U", "C", "T", "U3", "C3", "T3", "P"]]) \
            .to_csv(OUT / f"dev_switches_{nm.replace('|', '_')}.csv")
    worst = {}
    for bn, br in {**benches, "纳指100(1985-10 起)": nq}.items():
        x = br.loc[ML.DEV_START:ML.DEV_END].dropna()
        rr = ML.rolling_36m(x)
        worst[bn] = {"最差滚动36月": float(rr.min()), "结束于": str(rr.idxmin()), "为负窗口数": int((rr <= 0).sum()),
                     "窗口数": int(len(rr))}
        years[bn] = ML.yearly(x)
    out["基准 最差滚动36月"] = worst
    yt = pd.DataFrame(years)
    yt.to_csv(OUT / "dev_calendar_years.csv")
    _dump(out, "dev_diagnostics.json")
    print(json.dumps({k: (v.get("为负的滚动36月(结束月: 收益)"), v.get("危机窗口")) if k in DIAG else v for k, v in out.items()},
                     ensure_ascii=False, indent=1, default=_fmt))
    print(yt.round(3).to_string())
    return out


if __name__ == "__main__":
    {"design": design, "validate": validate, "dev": dev, "final_dev": final_dev, "holdout": holdout,
     "diagnose": diagnose, "dev_relaxed": dev_relaxed, "final_dev_relaxed": lambda: final_dev(relaxed=True),
     "holdout_relaxed": lambda: holdout(relaxed=True)}[sys.argv[1]]()
