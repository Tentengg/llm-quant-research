"""crypto_plus 运行脚本。

    uv run python -m quant.research.crypto_plus_run dev         # 开发期 12 个配置（输入全部截断到 2019-12-31）
    uv run python -m quant.research.crypto_plus_run final_dev   # 按事先写定的规则选出定稿 + 开发期详表
    uv run python -m quant.research.crypto_plus_run holdout     # 留出期 2020-01-01 – 2026-11-20，只允许一次（锁文件）
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd

from quant.backtest.data import load_panel
from quant.config import ROOT
from quant.data import storage
from quant.research import crypto_plus as CP
from quant.research import crypto_plus_data as PD
from quant.research import crypto_trend as CT
from quant.research import crypto_trend_data as D

OUT = ROOT / "reports" / "research_crypto_plus"
LOCK = OUT / "HOLDOUT_DONE.json"
PREREG = ROOT / "quant" / "research" / "crypto_plus_prereg.md"
DEV_START, DEV_END = "2015-01-01", "2019-12-31"
HO_START, HO_END = "2020-01-01", "2026-11-20"
COSTS = (15.0, 30.0, 50.0)
MAIN_COST = 30.0
K = len(CP.grid())
FINAL_HO = {"夏普": 1.223377748883441, "年化收益": 0.38524524593279663}   # crypto_trend 留出期 30bp（reports/research_crypto_trend/holdout.json）
DEV_WIN = {"2017 牛市": ("2017-01-01", "2017-12-31"), "2018 熊市(BTC 顶→底)": ("2017-12-17", "2018-12-15"),
           "2019H2 回落": ("2019-06-26", "2019-12-17")}
HO_SEG = {"留出期全段": (HO_START, HO_END), "2020–21 牛市": ("2020-01-01", "2021-12-31"),
          "2022 熊市(日历年)": ("2022-01-01", "2022-12-31"), "2023–26": ("2023-01-01", HO_END),
          "2020 闪崩": ("2020-02-19", "2020-03-23"), "2021-05 崩盘": ("2021-05-12", "2021-07-20"),
          "2021-11→2022-11 熊市": ("2021-11-10", "2022-11-21"), "LUNA": ("2022-05-05", "2022-05-18"),
          "FTX": ("2022-11-06", "2022-11-21"), "2025 关税暴跌": ("2025-02-19", "2025-04-08")}


def _fmt(x):
    if isinstance(x, (np.floating, float)):
        return round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")


def load_inputs(end: str) -> dict:
    close = D.load(end=end)
    spy = load_panel(["SPY"], kind="etf")
    rf_pct = spy.rf_annual_pct.loc[:end]
    cal = close.index
    rf = rf_pct.reindex(cal.union(rf_pct.index)).ffill().reindex(cal).fillna(0.0)
    rf_c = (1 + rf / 100.0) ** (1 / CT.ANN_C) - 1
    ext = PD.load(end=end)
    xs = storage.load("prices_crypto_xs").pivot(index="date", columns="slug", values="close").sort_index()
    xs = xs.reindex(pd.date_range(xs.index.min(), xs.index.max(), freq="D")).loc[:pd.Timestamp(end)]
    xs = xs.loc[:, xs.notna().any()]
    rank = storage.load("crypto_xs_rank").pivot(index="date", columns="slug", values="rank").sort_index()
    rank = rank.loc[:pd.Timestamp(end)]
    return {"close": close, "xs": xs, "rank": rank, "ext": ext, "rf_pct": rf_pct, "rf_c": rf_c,
            "btc_r": close["BTC"].pct_change(fill_method=None)}


def run_cfg(d: dict, cfg: CP.Config, cost: float = MAIN_COST, lag: int = 0, start=None, end=None) -> dict:
    close = d["xs"] if cfg.top_n else d["close"]
    return CP.simulate(close, cfg, cost, d["rf_pct"], ext=d["ext"], rank=d["rank"], lag=lag, start=start, end=end)


def run_final(d: dict, cost: float = MAIN_COST, lag: int = 0, start=None, end=None) -> dict:
    cfg = CT.Config(signal="tsmom", sizing="vt", coins=("BTC", "ETH"))
    return CT.simulate(d["close"], cfg, cost, d["rf_pct"], lag=lag, start=start, end=end)


def dev() -> pd.DataFrame:
    d = load_inputs(DEV_END)
    rows = []
    refs = {"FINAL(参考)": run_final(d, start=DEV_START, end=DEV_END),
            "BTC 买入持有(参考)": CT.buy_hold(d["close"], ["BTC"], start=DEV_START, end=DEV_END)}
    for cfg in CP.grid():
        res = run_cfg(d, cfg, start=DEV_START, end=DEV_END)
        st = CT.stats(res, d["rf_c"], d["btc_r"])
        ck = CP.dev_checks(res["returns"], K)
        rows.append({"配置": cfg.name, "key": cfg.key, **st, **ck})
        print(cfg.name, {k: round(v, 3) if isinstance(v, float) else v for k, v in
                         {**{m: st[m] for m in ["年化收益", "夏普", "t值(日均)", "最大回撤", "平均仓位", "年化换手(单边)"]},
                          "最差24月": ck["最差24月"]}.items()}, flush=True)
    for name, res in refs.items():
        st = CT.stats(res, d["rf_c"], d["btc_r"])
        ck = CP.dev_checks(res["returns"], K)
        rows.append({"配置": name, "key": name, **st, **ck})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dev_grid.csv", index=False)
    cols = ["配置", "年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差24月", "最差24月终点", "平均仓位",
            "年化换手(单边)", "成本拖累(年化)"]
    print(df[cols].round(3).to_string())
    return df


def select_final(df: pd.DataFrame | None = None) -> tuple[CP.Config, pd.DataFrame]:
    """事先写定的选择规则：满足 t > 2+0.1k（k=19 → 3.9）、37 个 24 月窗口全正、回撤好于 −70%
    （C 族研究版也要满足），选开发期年化最高。"""
    df = pd.read_csv(OUT / "dev_grid.csv") if df is None else df
    by = df.set_index("key")
    rows = []
    for cfg in CP.grid():
        if (cfg.top_n and not cfg.tradable_only) or cfg.key in CP.INVALID:
            continue                      # 研究版不作为候选；第一轮实现错误的 C2 无效
        r = by.loc[cfg.key]
        ok = bool(r["过t门槛"]) and bool(r["24月全为正"]) and bool(r["回撤好于-70%"])
        cagr = float(r["年化收益"])
        tw = CP.research_twin(cfg)
        if tw is not None:
            rt = by.loc[tw.key]
            ok = ok and bool(rt["过t门槛"]) and bool(rt["24月全为正"]) and bool(rt["回撤好于-70%"])
            cagr = min(cagr, float(rt["年化收益"]))
        rows.append({"key": cfg.key, "配置": cfg.name, "合格": ok, "选择用CAGR": cagr})
    sel = pd.DataFrame(rows)
    ok = sel[sel["合格"]]
    if ok.empty:
        raise RuntimeError("没有候选通过开发期门槛")
    best = ok.loc[ok["选择用CAGR"].idxmax(), "key"]
    return next(c for c in CP.grid() if c.key == best), sel


def block(d: dict, res: dict, s, e, windows: dict) -> dict:
    out = {"全段": CT.stats(res, d["rf_c"], d["btc_r"], s, e)}
    for w, (ws, we) in windows.items():
        if pd.Timestamp(ws) >= pd.Timestamp(s) and pd.Timestamp(we) <= pd.Timestamp(e):
            out[w] = CT.stats(res, d["rf_c"], d["btc_r"], ws, we)
    return out


def final_dev() -> dict:
    cfg, sel = select_final()
    d = load_inputs(DEV_END)
    out = {"选择表": sel.to_dict(orient="records"), "定稿配置": asdict(cfg), "定稿名称": cfg.name}
    rets = {}
    for c in COSTS:
        res = run_cfg(d, cfg, c, start=DEV_START, end=DEV_END)
        rets[f"定稿 @{int(c)}bp"] = res["returns"]
        out[f"定稿 @{int(c)}bp"] = block(d, res, DEV_START, DEV_END, DEV_WIN)
    res = run_cfg(d, cfg, MAIN_COST, lag=1, start=DEV_START, end=DEV_END)
    out["定稿 @30bp 晚一天成交"] = block(d, res, DEV_START, DEV_END, DEV_WIN)
    fin = run_final(d, start=DEV_START, end=DEV_END)
    rets["FINAL @30bp"] = fin["returns"]
    out["FINAL @30bp"] = block(d, fin, DEV_START, DEV_END, DEV_WIN)
    bh = CT.buy_hold(d["close"], ["BTC"], start=DEV_START, end=DEV_END)
    rets["BTC 买入持有"] = bh["returns"]
    out["BTC 买入持有"] = {"全段": CT.stats(bh, d["rf_c"], d["btc_r"])}
    out["日历年收益"] = {k: CP.calendar_years(v).to_dict() for k, v in rets.items()}
    out["最差24月"] = {k: float(CP.rolling_windows(v).min()) for k, v in rets.items()}
    out["与FINAL日收益相关"] = float(rets["定稿 @30bp"].corr(rets["FINAL @30bp"]))
    t = out["定稿 @30bp"]["全段"]["t值(日均)"]
    out["开发期门槛"] = {"配置数k": K, "门槛 2+0.1k": 2 + 0.1 * K, "定稿t值": t, "通过": bool(t > 2 + 0.1 * K),
                     "累计k(含crypto_trend的14个)": K + 14, "累计门槛": 2 + 0.1 * (K + 14),
                     "按累计k是否通过": bool(t > 2 + 0.1 * (K + 14))}
    _dump(out, "dev_final.json")
    print(json.dumps({k: v for k, v in out.items() if k != "选择表"}, ensure_ascii=False, indent=1, default=_fmt)[:6000])
    print(sel.to_string())
    return out


def _perf(r: pd.Series, rf_c: pd.Series, s, e) -> dict:
    x = r.loc[s:e]
    res = {"returns": x, "gross": x, "turnover": pd.Series(0.0, index=x.index)}
    st = CT.stats(res, rf_c)
    return {m: st[m] for m in ["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "区间收益"]}


def holdout() -> dict:
    if LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{LOCK}），禁止再次运行")
    dev_file = OUT / "dev_final.json"
    if not dev_file.exists() or not PREREG.exists():
        raise PermissionError("没有开发期定稿结果或 prereg（先运行 final_dev 并写 crypto_plus_prereg.md）")
    dv = json.loads(dev_file.read_text(encoding="utf-8"))
    g = dv["开发期门槛"]
    if not g["通过"]:
        raise PermissionError(f"开发期门槛未通过（t={g['定稿t值']:.2f} ≤ {g['门槛 2+0.1k']:.2f}），不得进入留出期")
    c = dv["定稿配置"]
    cfg = CP.Config(**{**c, "coins": tuple(c["coins"]), "tsmom_lb": tuple(c["tsmom_lb"])})
    assert cfg.name == dv["定稿名称"] and cfg.name in PREREG.read_text(encoding="utf-8"), "prereg 与定稿配置不一致"
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "配置": cfg.name},
                               ensure_ascii=False), encoding="utf-8")
    d = load_inputs(HO_END)
    # 同一次模拟覆盖 开发期 + 留出期（连续序列，用于跨段 24 个月窗口）；先核对开发期部分与开发期运行一致（截断性质）
    full = {}
    for cost in COSTS:
        full[f"定稿 @{int(cost)}bp"] = run_cfg(d, cfg, cost, start=DEV_START, end=HO_END)
        full[f"FINAL @{int(cost)}bp"] = run_final(d, cost, start=DEV_START, end=HO_END)
    full["定稿 @30bp 晚一天成交"] = run_cfg(d, cfg, MAIN_COST, lag=1, start=DEV_START, end=HO_END)
    diag_cfg = next(x for x in CP.grid() if x.key == "A1")          # 诊断：去掉稳定币叠加
    full["诊断 A1(定稿去掉稳定币叠加) @30bp"] = run_cfg(d, diag_cfg, MAIN_COST, start=DEV_START, end=HO_END)
    dd = load_inputs(DEV_END)
    chk = run_cfg(dd, cfg, MAIN_COST, start=DEV_START, end=DEV_END)["returns"]
    dev_diff = float((full["定稿 @30bp"]["returns"].loc[:DEV_END] - chk).abs().max())
    bh = {"BTC 买入持有": CT.buy_hold(d["close"], ["BTC"], start=DEV_START, end=HO_END),
          "BTC+ETH 等权买入持有": CT.buy_hold(d["close"], ["BTC", "ETH"], start="2016-01-01", end=HO_END)}
    rets = {k: v["returns"] for k, v in full.items()}
    rets.update({k: v["returns"] for k, v in bh.items()})
    # 留出期内的买入持有：从 2020-01-01 重新买入（与 FINAL 留出期报告口径一致）
    bh_ho = {"BTC 买入持有": CT.buy_hold(d["close"], ["BTC"], start=HO_START, end=HO_END),
             "BTC+ETH 等权买入持有": CT.buy_hold(d["close"], ["BTC", "ETH"], start=HO_START, end=HO_END)}
    main, fin = "定稿 @30bp", "FINAL @30bp"
    rb = 0.5 * rets[main] + 0.5 * rets[fin]       # 50/50 与 FINAL（每日再平衡，忽略再平衡成本）
    rets["50/50 定稿+FINAL @30bp"] = rb
    out = {"定稿": cfg.name, "开发期部分与开发期运行最大差异": dev_diff}
    # 分段指标
    seg = {}
    for name, res in full.items():
        seg[name] = block(d, res, HO_START, HO_END, HO_SEG)
    for name, res in bh_ho.items():
        seg[name] = block(d, res, HO_START, HO_END, HO_SEG)
    seg["50/50 定稿+FINAL @30bp"] = {w: _perf(rb, d["rf_c"], ws, we) for w, (ws, we) in HO_SEG.items()}
    out["留出期分段"] = seg
    # 日历年（开发 + 留出）与 24 个月滚动窗口（连续序列，月末步进 + 最后一天）
    cal = {k: CP.calendar_years(v.loc[DEV_START:HO_END]) for k, v in rets.items()}
    cal["BTC 买入持有(2020 起重新买入)"] = CP.calendar_years(bh_ho["BTC 买入持有"]["returns"])
    out["日历年收益"] = {k: v.to_dict() for k, v in cal.items()}
    roll = {k: CP.rolling_windows(v.loc[DEV_START:HO_END], 24, final_partial=True) for k, v in rets.items()
            if v.index[0] <= pd.Timestamp("2015-01-02")}
    out["24个月滚动窗口"] = {k: {"窗口数": int(len(v)), "最差": float(v.min()), "最差终点": str(v.idxmin().date()),
                              "负窗口数": int((v <= 0).sum()),
                              "负窗口终点": [str(x.date()) for x in v.index[v <= 0]]} for k, v in roll.items()}
    pd.DataFrame(roll).to_csv(OUT / "rolling24.csv")
    # 相关性
    ho = slice(HO_START, HO_END)
    out["日收益相关(留出期)"] = {"定稿 vs FINAL": float(rets[main].loc[ho].corr(rets[fin].loc[ho])),
                           "定稿 vs BTC": float(rets[main].loc[ho].corr(d["btc_r"].loc[ho]))}
    # 组合层面（RESEARCH §6）：core_hedge 90% + 本策略 10%
    from quant.research.crypto_trend_run import portfolio_block, reference_returns
    refs = reference_returns(HO_END, HO_START)
    out["组合层面"] = portfolio_block(rets[main].loc[ho], refs, HO_START, HO_END,
                                  extra={"FINAL": rets[fin].loc[ho], "BTC 买入持有": bh_ho["BTC 买入持有"]["returns"]})
    # 采用标准（prereg）
    m = seg[main]["全段"]
    f = seg[fin]["全段"]
    m_dev = CT.max_dd(rets[main].loc[DEV_START:DEV_END])
    yrs = cal[main].loc[2020:2026]
    crit = {
        "表现①夏普>1.2234(FINAL)": bool(m["夏普"] > FINAL_HO["夏普"]),
        "表现②年化>FINAL+10pp(0.4852)": bool(m["年化收益"] > FINAL_HO["年化收益"] + 0.10),
        "一致性(a)所有24月窗口>0(开发+留出)": bool((roll[main] > 0).all()),
        "一致性(b)2020–2026至少5年为正": bool(int((yrs > 0).sum()) >= 5),
        "一致性(c)开发与留出回撤都好于-70%": bool(m_dev > -0.70 and m["最大回撤"] > -0.70),
        "t>2.5": bool(m["t值(日均)"] > 2.5),
        "开发期门槛t>3.9": bool(g["通过"]),
    }
    crit["表现(二选一)"] = crit["表现①夏普>1.2234(FINAL)"] or crit["表现②年化>FINAL+10pp(0.4852)"]
    keys = ["表现(二选一)", "一致性(a)所有24月窗口>0(开发+留出)", "一致性(b)2020–2026至少5年为正",
            "一致性(c)开发与留出回撤都好于-70%", "t>2.5", "开发期门槛t>3.9"]
    crit["结论"] = "通过" if all(crit[k] for k in keys) else "未通过"
    crit["留出期正收益年数"] = int((yrs > 0).sum())
    crit["本次重算 FINAL 留出期 夏普/年化"] = [f["夏普"], f["年化收益"]]
    out["采用标准"] = crit
    _dump(out, "holdout.json")
    pd.DataFrame(rets).to_csv(OUT / "holdout_returns.csv")
    print(json.dumps({"采用标准": crit, "日收益相关(留出期)": out["日收益相关(留出期)"],
                      "开发期部分与开发期运行最大差异": dev_diff}, ensure_ascii=False, indent=1, default=_fmt))
    return out


def summary() -> None:
    """只读已保存的 holdout.json，导出日历年表与分段指标表（不重新运行任何回测）。"""
    h = json.loads((OUT / "holdout.json").read_text(encoding="utf-8"))
    names = ["定稿 @30bp", "FINAL @30bp", "50/50 定稿+FINAL @30bp", "诊断 A1(定稿去掉稳定币叠加) @30bp", "BTC 买入持有",
             "BTC 买入持有(2020 起重新买入)", "定稿 @15bp", "FINAL @15bp", "定稿 @50bp", "FINAL @50bp"]
    cal = pd.DataFrame({k: h["日历年收益"][k] for k in names}).T
    roll = {k: v["最差"] for k, v in h["24个月滚动窗口"].items()}
    cal["最差24个月(开发+留出)"] = pd.Series(roll)
    cal.to_csv(OUT / "calendar_years.csv", encoding="utf-8-sig")
    rows = []
    for k in ["定稿 @30bp", "FINAL @30bp", "定稿 @15bp", "FINAL @15bp", "定稿 @50bp", "FINAL @50bp",
              "定稿 @30bp 晚一天成交", "诊断 A1(定稿去掉稳定币叠加) @30bp", "50/50 定稿+FINAL @30bp", "BTC 买入持有",
              "BTC+ETH 等权买入持有"]:
        s = h["留出期分段"][k]
        for w in ["留出期全段", "2020–21 牛市", "2022 熊市(日历年)", "2023–26"]:
            if w in s:
                rows.append({"配置": k, "区间": w, **{m: s[w].get(m) for m in
                                                    ["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "区间收益"]}})
    pd.DataFrame(rows).to_csv(OUT / "holdout_summary.csv", index=False, encoding="utf-8-sig")
    print(cal.round(3).to_string())


if __name__ == "__main__":
    {"dev": dev, "final_dev": final_dev, "holdout": holdout, "summary": summary}[
        sys.argv[1] if len(sys.argv) > 1 else "dev"]()
