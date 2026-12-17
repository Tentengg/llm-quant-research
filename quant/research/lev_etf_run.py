"""lev_etf 运行脚本。

    uv run python -m quant.research.lev_etf_run dev         # 开发期 18 个配置（输入截断到 2019-12-31）
    uv run python -m quant.research.lev_etf_run final_dev   # 按事先规则选定稿 + 开发期门槛 + 详表与稳健性
    uv run python -m quant.research.lev_etf_run holdout     # 留出期 2020-01-01 – 2026-11-20，只允许一次（锁文件）
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from datetime import datetime

import numpy as np
import pandas as pd

from quant.config import ROOT
from quant.research import lev_etf as LE
from quant.research import lev_etf_data as LD

OUT = ROOT / "reports" / "research_lev_etf"
LOCK = OUT / "HOLDOUT_DONE.json"
PREREG = ROOT / "quant" / "research" / "lev_etf_prereg.md"
DEV_START, DEV_END = "1987-01-01", "2019-12-31"
HO_START, HO_END = "2020-01-01", "2026-11-20"
MAIN_COST, ALT_COST = 5.0, 10.0
MAX_DD_RUIN = -0.70
CRYPTO_COL = "定稿 tsmom|vt|BTC+ETH @30bp"
DEV_WIN = {"1987 股灾": ("1987-08-25", "1987-12-04"), "1990 熊市": ("1990-07-16", "1990-10-11"),
           "1998 LTCM": ("1998-07-17", "1998-10-08"), "2000–02 科网熊市": ("2000-03-24", "2002-10-09"),
           "2007–09 金融危机": ("2007-10-09", "2009-03-09"), "2011 美债降级": ("2011-07-22", "2011-10-03"),
           "2015–16 人民币/油价": ("2015-08-10", "2016-02-11"), "2018 Q4": ("2018-10-01", "2018-12-24")}
HO_WIN = {"2020 新冠闪崩": ("2020-02-19", "2020-03-23"), "2022 熊市(峰→谷)": ("2022-01-03", "2022-10-12"),
          "2022 日历年": ("2022-01-01", "2022-12-31"), "2025 关税暴跌": ("2025-02-19", "2025-04-08")}
HO_SEG = {"留出期全段 2020-01–2026-11-20": (HO_START, HO_END), "2020–22": ("2020-01-01", "2022-12-31"),
          "2023–26": ("2023-01-01", HO_END)}


def guard_dev(end) -> pd.Timestamp:
    e = pd.Timestamp(end)
    if e > pd.Timestamp(DEV_END):
        raise PermissionError(f"开发阶段禁止使用 {DEV_END} 之后的数据")
    return e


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


def load(end, real: bool = True) -> dict:
    d = LD.panel(end, real=real)
    d["rf_daily"] = (1 + d["rf_pct"].fillna(0) / 100) ** (1 / 252) - 1
    raw = d["raw"]
    spy = raw["SPY"].pct_change(fill_method=None)
    qqq = raw["QQQ"].pct_change(fill_method=None)
    # 买入持有基准：真实 ETF 上市后用 ETF，之前用指数（SPY ← ^SP500TR/^GSPC，QQQ ← ^NDX 价格）
    d["bench"] = {"SPY 买入持有": spy.where(spy.notna(), d["rets"]["SPX1"]),
                  "QQQ 买入持有": qqq.where(qqq.notna(), d["rets"]["NDX1"]),
                  "3×标普 买入持有(UPRO/合成)": d["rets"]["SPX3"],
                  "3×纳指 买入持有(TQQQ/合成)": d["rets"]["NDX3"]}
    return d


def run_cfg(d: dict, cfg: LE.Config, s, e, cost=MAIN_COST, lag=1):
    return LE.run(d["close"], d["rets"], d["rf_pct"], cfg, s, e, cost_bps=cost, lag=lag)


def eligible(st: dict) -> bool:
    return bool(st["最差36个月"] > 0 and st["最大回撤"] > MAX_DD_RUIN)


def reference_returns(end: str, start: str) -> dict:
    """策略 C、core_hedge v1（项目 ETF 面板，次日开盘成交，5bp）的扣费后日收益；输入截断到 end。"""
    from quant.backtest.data import load_panel
    from quant.backtest.engine import CostModel, run_backtest
    from quant.portfolio import core_hedge
    from quant.strategies import trend
    etf = load_panel(None, kind="etf")
    o, c = etf.open.loc[:end], etf.close.loc[:end]
    cm = CostModel.from_settings()
    run = lambda w: run_backtest(w, o, c, rf_annual_pct=etf.rf_annual_pct, costs=cm, start=start, end=end).returns
    wc, _ = trend.target_weights(c)
    return {"策略C": run(wc), "core_hedge": run(core_hedge.weights(c))}


def blk(r: pd.Series, rf: pd.Series) -> dict:
    st = LE.stats(r, rf)
    keep = ["年化收益", "年化波动", "夏普", "最大回撤", "t值(日均)", "最差36个月", "正收益年份", "区间收益"]
    return {k: st[k] for k in keep}


# ----------------------------------------------------------------------------- 开发期
def dev() -> pd.DataFrame:
    guard_dev(DEV_END)
    d = load(DEV_END)
    spy = d["bench"]["SPY 买入持有"]
    rows = []
    for cfg in LE.grid():
        res = run_cfg(d, cfg, DEV_START, DEV_END)
        st = LE.stats(res, d["rf_daily"], spy, px=d["close"])
        st["满足(a)(c)"] = eligible(st)
        rows.append({"配置": cfg.name, "候选": True, **st})
        print(cfg.name, {k: (round(st[k], 3) if isinstance(st[k], float) else st[k])
                         for k in ["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差36个月", "下单笔数/年"]},
              st["满足(a)(c)"], flush=True)
    for name, r in d["bench"].items():
        st = LE.stats(r.loc[DEV_START:DEV_END], d["rf_daily"], spy)
        st["满足(a)(c)"] = eligible(st)
        rows.append({"配置": name, "候选": False, **st})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dev_grid.csv", index=False)
    cols = ["配置", "年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差36个月", "36个月为正比例",
            "正收益年份", "平均股票暴露(倍)", "下单笔数/年", "满足(a)(c)"]
    print(df[[c for c in cols if c in df]].round(3).to_string())
    return df


def select_final() -> LE.Config | None:
    df = pd.read_csv(OUT / "dev_grid.csv")
    df = df[df["候选"] & df["满足(a)(c)"]]
    if df.empty:
        return None
    df = df.sort_values(["年化收益", "t值(日均)"], ascending=False)
    best = df.iloc[0]["配置"]
    return next(c for c in LE.grid() if c.name == best)


def sensitivity(d: dict, cfg: LE.Config, s, e, d_syn: dict | None = None) -> dict:
    """定稿配置的稳健性 / 消融（不参与选择）。"""
    spy = d["bench"]["SPY 买入持有"]
    runs = {f"定稿 @{int(ALT_COST)}bp": (cfg, ALT_COST, 1, d),
            "定稿 当天收盘成交(T+0，偏乐观，接近实盘 15:45 调仓)": (cfg, MAIN_COST, 0, d),
            "消融：不要趋势过滤（只做波动率目标）": (replace(cfg, trend=False), MAIN_COST, 1, d),
            "消融：不要波动率目标（趋势开就满 3 倍）": (replace(cfg, vol_target=False), MAIN_COST, 1, d),
            "调仓频率：每月": (replace(cfg, freq="M"), MAIN_COST, 1, d),
            "调仓频率：每天（5% 不交易带）": (replace(cfg, freq="D"), MAIN_COST, 1, d)}
    for wd in range(1, 5):
        runs[f"择时运气：每周第 {wd + 1} 个交易日出信号"] = (replace(cfg, weekday=wd), MAIN_COST, 1, d)
    if d_syn is not None:
        runs["全程合成杠杆 ETF（不拼真实 ETF）"] = (cfg, MAIN_COST, 1, d_syn)
    out, rets = {}, {}
    for k, (c, cost, lag, dd) in runs.items():
        res = run_cfg(dd, c, s, e, cost, lag)
        st = LE.stats(res, dd["rf_daily"], spy, px=dd["close"])
        st["满足(a)(c)"] = eligible(st)
        out[k] = st
        rets[k] = res.returns
    return out, rets


def detail_block(d: dict, cfg: LE.Config, s, e, windows: dict) -> tuple[dict, dict]:
    spy = d["bench"]["SPY 买入持有"]
    res = run_cfg(d, cfg, s, e)
    main = f"定稿 {cfg.name} @5bp"
    out = {main: LE.stats(res, d["rf_daily"], spy, px=d["close"])}
    rets = {main: res.returns}
    for name, r in d["bench"].items():
        rr = r.loc[s:e]
        out[name] = LE.stats(rr, d["rf_daily"], spy)
        rets[name] = rr
    out["危机窗口"] = {k: LE.window_returns(v, windows) for k, v in rets.items()}
    yrs = pd.DataFrame({k: LE.calendar_years(v.loc[s:e]) for k, v in rets.items()})
    out["分年收益"] = {int(y): {k: float(v) for k, v in row.items()} for y, row in yrs.iterrows()}
    roll = pd.DataFrame({k: LE.rolling_36m(v.loc[s:e]) for k, v in rets.items()})
    out["最差36个月窗口"] = {k: {"收益": float(roll[k].min()), "结束月": str(roll[k].idxmin())} for k in roll}
    return out, {"res": res, "rets": rets, "years": yrs, "roll": roll}


def negative_episodes(r: pd.Series) -> list[dict]:
    """亏钱的滚动 36 个月窗口，按结束月连续段归并成"事件"。"""
    roll = LE.rolling_36m(r)
    neg = roll[roll <= 0]
    eps, cur = [], []
    for p in neg.index:
        if cur and (p - cur[-1]).n > 2:
            eps.append(cur)
            cur = []
        cur.append(p)
    if cur:
        eps.append(cur)
    return [{"窗口起始月": f"{e[0] - 35}–{e[-1] - 35}", "窗口结束月": f"{e[0]}–{e[-1]}",
             "最差": float(roll.loc[e[0]:e[-1]].min())} for e in eps]


def diag_stats(res, d) -> dict:
    st = LE.stats(res, d["rf_daily"], px=d["close"])
    roll = LE.rolling_36m(res.returns)
    start = (roll.index - 35)
    late = roll[start >= pd.Period("1988-01", freq="M")]
    early = roll[start < pd.Period("1988-01", freq="M")]
    keep = ["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差36个月", "下单笔数/年"]
    return {**{k: st[k] for k in keep}, "亏钱窗口数": int((roll <= 0).sum()),
            "1987 年起始窗口最差": float(early.min()) if len(early) else np.nan,
            "1988 年后起始窗口最差": float(late.min()) if len(late) else np.nan,
            "满足(a)": bool((roll > 0).all())}


def dev_failed(k: int) -> dict:
    """没有配置满足 (a)(c)：按事先规则停止，不跑留出期。另外记录诊断（不参与选择、不进入留出期）。"""
    grid_df = pd.read_csv(OUT / "dev_grid.csv")
    cand = grid_df[grid_df["候选"]]
    reps = {"最接近满足(a)：最差36个月最高": cand.loc[cand["最差36个月"].idxmax(), "配置"],
            "开发期年化最高": cand.loc[cand["年化收益"].idxmax(), "配置"],
            "开发期 t 值最高": cand.loc[cand["t值(日均)"].idxmax(), "配置"]}
    byname = {c.name: c for c in LE.grid()}
    d = load(DEV_END)
    out = {"结论": "18 个配置没有一个同时满足 (a) 开发期全部滚动 36 个月净收益 > 0 与 (c) 最大回撤 > −70%："
                 "按事先规则停止，不写 prereg 定稿、不跑留出期（留出期对本方向仍未打开）",
           "开发期门槛": {"配置数k": k, "门槛 2+0.1k": gate(k), "通过": False,
                     "说明": "t 值门槛本身有 7 个配置超过 3.8，但选择规则要求先满足 (a)(c)，无候选"},
           "代表配置(按客观规则从网格表选出)": reps,
           "各配置亏钱的36个月窗口": {}}
    for c in LE.grid():
        res = run_cfg(d, c, DEV_START, DEV_END)
        out["各配置亏钱的36个月窗口"][c.name] = negative_episodes(res.returns)
    for name in ["SPY 买入持有", "QQQ 买入持有"]:
        out["各配置亏钱的36个月窗口"][name] = negative_episodes(d["bench"][name].loc[DEV_START:DEV_END])
    years, rolls, rets_all = {}, {}, {}
    detail, diag = {}, {}
    refs = reference_returns(DEV_END, "2006-01-01")
    for label, nm in reps.items():
        cfg = byname[nm]
        blk_, aux = detail_block(d, cfg, DEV_START, DEV_END, DEV_WIN)
        main = f"定稿 {cfg.name} @5bp"
        detail[nm] = {"指标": blk_[main], "危机窗口": blk_["危机窗口"][main], "最差36个月窗口": blk_["最差36个月窗口"][main]}
        years[nm] = aux["years"][main]
        rolls[nm] = aux["roll"][main]
        rets_all[nm] = aux["rets"][main]
        r = aux["rets"][main].loc["2006-01-01":DEV_END]
        detail[nm]["日收益相关(2006–2019)"] = {
            "SPY": float(r.corr(d["bench"]["SPY 买入持有"].reindex(r.index))),
            "QQQ": float(r.corr(d["bench"]["QQQ 买入持有"].reindex(r.index))),
            **{kk: float(r.corr(v.reindex(r.index))) for kk, v in refs.items()}}
        ch = refs["core_hedge"].reindex(r.index).fillna(0.0)
        detail[nm]["core_hedge 80% + 本配置 20%(2006–2019)"] = {"core_hedge 单独": blk(ch, d["rf_daily"]),
                                                            "80/20": blk(0.8 * ch + 0.2 * r, d["rf_daily"])}
        # 事后诊断：更快的反应能否救回 (a)？（不参与选择）
        variants = {"原设定(每周, T+1 收盘)": (cfg, 1), "每天评估(5% 不交易带), T+1": (replace(cfg, freq="D"), 1),
                    "每周, T+0 收盘(偏乐观)": (cfg, 0), "每天评估, T+0 收盘(偏乐观)": (replace(cfg, freq="D"), 0)}
        for wd in range(1, 5):
            variants[f"每周第 {wd + 1} 个交易日出信号, T+1"] = (replace(cfg, weekday=wd), 1)
        diag[nm] = {k_: diag_stats(run_cfg(d, c_, DEV_START, DEV_END, MAIN_COST, lag), d)
                    for k_, (c_, lag) in variants.items()}
    for name in d["bench"]:
        rr = d["bench"][name].loc[DEV_START:DEV_END]
        years[name] = LE.calendar_years(rr)
        rolls[name] = LE.rolling_36m(rr)
        rets_all[name] = rr
        detail[name] = {"指标": LE.stats(rr, d["rf_daily"], d["bench"]["SPY 买入持有"]),
                        "危机窗口": LE.window_returns(rr, DEV_WIN)}
    out["代表配置详情(开发期 1987–2019, 5bp, 每周, T+1 收盘)"] = detail
    out["事后诊断(不参与选择、不进入留出期)"] = diag
    out["诊断运行数"] = int(sum(len(v) for v in diag.values()))
    yrs = pd.DataFrame(years)
    out["分年收益"] = {int(y): {kk: float(v) for kk, v in row.items()} for y, row in yrs.iterrows()}
    _dump(out, "dev_final.json")
    yrs.to_csv(OUT / "dev_years.csv")
    pd.DataFrame(rolls).to_csv(OUT / "dev_rolling36.csv")
    pd.DataFrame(rets_all).to_csv(OUT / "dev_returns.csv")
    _chart(rets_all)
    print(json.dumps({kk: out[kk] for kk in ["结论", "开发期门槛", "代表配置(按客观规则从网格表选出)"]},
                     ensure_ascii=False, indent=1, default=_fmt))
    show = {kk: {m: v["指标"][m] for m in ["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差36个月", "正收益年份"]}
            for kk, v in detail.items()}
    print(pd.DataFrame(show).T.to_string())
    for nm, v in diag.items():
        print("\n诊断:", nm)
        print(pd.DataFrame(v).T.round(3).to_string())
    print(yrs.map(lambda x: f"{x:+.1%}").to_string())
    for nm in reps.values():
        print(nm, json.dumps(detail[nm]["危机窗口"], ensure_ascii=False, default=_fmt))
        print(nm, json.dumps(detail[nm]["日收益相关(2006–2019)"], ensure_ascii=False, default=_fmt))
        print(nm, json.dumps(detail[nm]["core_hedge 80% + 本配置 20%(2006–2019)"], ensure_ascii=False, default=_fmt))
    return out


def _chart(rets: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    keys = [k for k in rets if "3×" not in k]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for k in keys:
        r = rets[k].fillna(0)
        a1.plot((1 + r).cumprod(), lw=1.2, label=k)
        a2.plot(LE.rolling_36m(rets[k]).to_timestamp(how="end"), lw=1, label=k)
    a1.set_yscale("log")
    a1.set_title("lev_etf 开发期（1987–2019，5bp，每周调仓，T+1 收盘成交）：净值（对数）")
    a1.legend(loc="upper left", fontsize=8)
    a2.axhline(0, color="k", lw=0.8)
    a2.set_title("滚动 36 个月累计收益（用户的风险定义：必须始终 > 0）")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "dev_equity.png", dpi=110)
    plt.close(fig)


def final_dev() -> dict:
    guard_dev(DEV_END)
    k = len(LE.grid())
    cfg = select_final()
    if cfg is None:
        return dev_failed(k)
    d = load(DEV_END)
    d_syn = load(DEV_END, real=False)
    out, aux = detail_block(d, cfg, DEV_START, DEV_END, DEV_WIN)
    main = f"定稿 {cfg.name} @5bp"
    t = out[main]["t值(日均)"]
    out["稳健性与消融(不参与选择)"], srets = sensitivity(d, cfg, DEV_START, DEV_END, d_syn)
    # 相关性：SPY、策略 C、core_hedge（项目 ETF 面板 2006 起）
    refs = reference_returns(DEV_END, "2006-01-01")
    r = aux["rets"][main].loc["2006-01-01":DEV_END]
    out["日收益相关(2006–2019)"] = {"SPY": float(r.corr(d["bench"]["SPY 买入持有"].reindex(r.index))),
                                "QQQ": float(r.corr(d["bench"]["QQQ 买入持有"].reindex(r.index))),
                                **{kk: float(r.corr(v.reindex(r.index))) for kk, v in refs.items()}}
    ch = refs["core_hedge"].reindex(r.index).fillna(0.0)
    out["core_hedge 80% + 本策略 20%(2006–2019)"] = {"core_hedge 单独": blk(ch, d["rf_daily"]),
                                                  "80/20": blk(0.8 * ch + 0.2 * r, d["rf_daily"])}
    out["定稿配置"] = asdict(cfg)
    out["选择规则"] = "开发期满足 (a) 全部滚动 36 个月 > 0 且 (c) 最大回撤 > −70% 的配置中年化收益最高（5bp，T+1 收盘成交）"
    out["开发期门槛"] = {"配置数k": k, "门槛 2+0.1k": gate(k), "定稿t值": t, "通过": bool(t > gate(k))}
    _dump(out, "dev_final.json")
    aux["years"].to_csv(OUT / "dev_years.csv")
    pd.DataFrame(aux["rets"]).to_csv(OUT / "dev_returns.csv")
    pd.DataFrame(srets).to_csv(OUT / "dev_sensitivity_returns.csv")
    print(json.dumps({kk: out[kk] for kk in ["定稿配置", "开发期门槛"]}, ensure_ascii=False, indent=1, default=_fmt))
    show = {kk: {m: out[kk][m] for m in ["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差36个月", "正收益年份"]}
            for kk in [main] + list(d["bench"])}
    print(pd.DataFrame(show).T.round(3).to_string())
    sens = pd.DataFrame(out["稳健性与消融(不参与选择)"]).T
    print(sens[["年化收益", "年化波动", "夏普", "t值(日均)", "最大回撤", "最差36个月", "下单笔数/年", "满足(a)(c)"]].to_string())
    print(json.dumps(out["危机窗口"], ensure_ascii=False, indent=0, default=_fmt)[:3000])
    print(aux["years"].map(lambda x: f"{x:+.1%}").to_string())
    print(json.dumps(out["日收益相关(2006–2019)"], ensure_ascii=False, default=_fmt))
    print(json.dumps(out["core_hedge 80% + 本策略 20%(2006–2019)"], ensure_ascii=False, default=_fmt))
    return out


# ----------------------------------------------------------------------------- 留出期（只允许一次）
def _cfg_from(dct: dict) -> LE.Config:
    return LE.Config(**{**dct, "vol_spans": tuple(dct["vol_spans"])})


def holdout() -> dict:
    if LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{LOCK}），禁止再次运行")
    dev_file = OUT / "dev_final.json"
    if not dev_file.exists() or not PREREG.exists():
        raise PermissionError("没有开发期定稿结果或 prereg（先运行 final_dev 并写 prereg）")
    dv = json.loads(dev_file.read_text(encoding="utf-8"))
    g = dv["开发期门槛"]
    if not g.get("通过"):
        raise PermissionError("开发期门槛未通过，不得进入留出期")
    cfg = _cfg_from(dv["定稿配置"])
    LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "配置": cfg.name},
                               ensure_ascii=False), encoding="utf-8")
    d = load(HO_END)
    spy = d["bench"]["SPY 买入持有"]
    rf = d["rf_daily"]
    main = f"定稿 {cfg.name} @5bp"
    # 连续回测（1987 → 2026-11-20），留出期仓位承接 2019 年底的状态
    full = run_cfg(d, cfg, DEV_START, HO_END)
    r_full = full.returns
    dev_r = pd.read_csv(OUT / "dev_returns.csv", index_col=0, parse_dates=True)[main]
    same = float((r_full.loc[:DEV_END] - dev_r).abs().max())
    out = {"定稿配置": cfg.name, "开发期部分与开发期回测的最大差异": same}
    seg = {}
    for name, (s, e) in HO_SEG.items():
        seg[name] = {main: LE.stats(full, rf, spy, s, e, px=d["close"])}
        for bname, br in d["bench"].items():
            seg[name][bname] = LE.stats(br.loc[s:e], rf, spy)
    out["分段"] = seg
    rets = {main: r_full.loc[HO_START:HO_END]}
    for bname, br in d["bench"].items():
        rets[bname] = br.loc[HO_START:HO_END]
    # 稳健性（同一次运行内完成，不再改动）
    sens = {}
    for k, (c, cost, lag) in {f"定稿 @{int(ALT_COST)}bp": (cfg, ALT_COST, 1),
                              "定稿 T+0 收盘成交": (cfg, MAIN_COST, 0)}.items():
        res = run_cfg(d, c, DEV_START, HO_END, cost, lag)
        sens[k] = LE.stats(res, rf, spy, HO_START, HO_END, px=d["close"])
        rets[k] = res.returns.loc[HO_START:HO_END]
    d_syn = load(HO_END, real=False)
    res = run_cfg(d_syn, cfg, DEV_START, HO_END)
    sens["全程合成杠杆 ETF"] = LE.stats(res, rf, spy, HO_START, HO_END, px=d_syn["close"])
    other = {"SPX": "NDX", "NDX": "SPX", "MIX": "SPX"}[cfg.index]
    c2 = replace(cfg, index=other)
    res = run_cfg(d, c2, DEV_START, HO_END)
    sens[f"同规则换指数 {c2.name}"] = LE.stats(res, rf, spy, HO_START, HO_END, px=d["close"])
    rets[f"同规则换指数 {c2.name}"] = res.returns.loc[HO_START:HO_END]
    out["稳健性(不影响结论)"] = sens
    out["危机窗口"] = {k: LE.window_returns(v, HO_WIN) for k, v in rets.items()}
    yrs = pd.DataFrame({k: LE.calendar_years(v) for k, v in rets.items()})
    out["分年收益"] = {int(y): {k: float(v) for k, v in row.items()} for y, row in yrs.iterrows()}
    # 滚动 36 个月：连续序列（开发期 + 留出期）、只在留出期内的窗口
    roll_all = LE.rolling_36m(r_full)
    roll_ho = LE.rolling_36m(rets[main])
    out["滚动36个月"] = {"连续序列 窗口数": int(len(roll_all)), "连续序列 最差": float(roll_all.min()),
                      "连续序列 最差结束月": str(roll_all.idxmin()), "连续序列 全部为正": bool((roll_all > 0).all()),
                      "留出期内 窗口数": int(len(roll_ho)), "留出期内 最差": float(roll_ho.min()),
                      "留出期内 全部为正": bool((roll_ho > 0).all()),
                      "基准 留出期内最差": {k: float(LE.rolling_36m(rets[k]).min()) for k in d["bench"]}}
    # 相关性与组合
    refs = reference_returns(HO_END, HO_START)
    from quant.research import crypto_trend as CT
    cr = pd.read_csv(ROOT / "reports" / "research_crypto_trend" / "holdout_returns.csv", index_col=0,
                     parse_dates=True)[CRYPTO_COL]
    r = rets[main]
    crypto_td = CT.to_trading_days(cr.loc[HO_START:HO_END], r.index).reindex(r.index).fillna(0.0)
    out["日收益相关(留出期)"] = {"SPY": float(r.corr(spy.reindex(r.index))),
                           "QQQ": float(r.corr(d["bench"]["QQQ 买入持有"].reindex(r.index))),
                           "加密趋势 FINAL(交易日)": float(r.corr(crypto_td)),
                           **{k: float(r.corr(v.reindex(r.index))) for k, v in refs.items()}}
    combo = 0.8 * r + 0.2 * crypto_td
    ch = refs["core_hedge"].reindex(r.index).fillna(0.0)
    out["组合"] = {"本策略 80% + 加密趋势 FINAL 20%": blk(combo, rf), "本策略单独": blk(r, rf),
                 "加密趋势 FINAL 单独(交易日)": blk(crypto_td, rf), "SPY 买入持有": blk(spy.loc[HO_START:HO_END], rf),
                 "core_hedge 单独": blk(ch, rf), "core_hedge 80% + 本策略 20%": blk(0.8 * ch + 0.2 * r, rf)}
    combo_y = pd.DataFrame({"80/20 组合": LE.calendar_years(combo), "SPY": LE.calendar_years(spy.loc[HO_START:HO_END])})
    out["组合 分年收益"] = {int(y): {k: float(v) for k, v in row.items()} for y, row in combo_y.iterrows()}
    # 采用标准（prereg）
    m = seg["留出期全段 2020-01–2026-11-20"][main]
    b = seg["留出期全段 2020-01–2026-11-20"]["SPY 买入持有"]
    y = yrs[main]
    dev_st = LE.stats(r_full, rf, spy, DEV_START, DEV_END)
    crit = {"年化 > SPY 年化 + 3pp": bool(m["年化收益"] > b["年化收益"] + 0.03),
            "日收益 t > 2": bool(m["t值(日均)"] > 2),
            "夏普 > 0.5（RESEARCH.md §5）": bool(m["夏普"] > 0.5),
            "(a) 连续序列全部滚动 36 个月 > 0": bool((roll_all > 0).all()),
            "(b) 2020–2026 至少 5 年为正": bool((y > 0).sum() >= 5),
            "(c) 开发期与留出期最大回撤都 > −70%": bool(m["最大回撤"] > MAX_DD_RUIN and dev_st["最大回撤"] > MAX_DD_RUIN)}
    crit.update(_prereg_extra(m, b))
    crit["结论"] = "通过" if all(crit.values()) else "未通过"
    out["采用标准"] = crit
    _dump(out, "holdout.json")
    pd.DataFrame(rets).to_csv(OUT / "holdout_returns.csv")
    yrs.to_csv(OUT / "holdout_years.csv")
    trk = LD.validate(HO_END, label="全重叠期(含 2020 以后)")
    _dump(trk, "tracking_full.json")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


def _prereg_extra(m: dict, b: dict) -> dict:
    """prereg 里登记的附加条件（夏普是否须高于 SPY）。读 prereg 中的开关行，避免事后改动。"""
    txt = PREREG.read_text(encoding="utf-8") if PREREG.exists() else ""
    if "SHARPE_VS_SPY: required" in txt:
        return {"夏普 > SPY 夏普": bool(m["夏普"] > b["夏普"])}
    return {}


if __name__ == "__main__":
    {"dev": dev, "final_dev": final_dev, "holdout": holdout}[sys.argv[1] if len(sys.argv) > 1 else "dev"]()
