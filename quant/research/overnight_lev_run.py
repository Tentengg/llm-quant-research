"""overnight_lev 研究流程。

    uv run python -m quant.research.overnight_lev_run synth     # 合成杠杆序列 vs 真实 SSO/UPRO/QLD/TQQQ（只用 ≤ 2019 重叠期）
    uv run python -m quant.research.overnight_lev_run dev       # 开发期 7 个候选 × 成本 0.5/1/2/5bp，选配置 + 门槛判定
    uv run python -m quant.research.overnight_lev_run holdout   # 留出期 2020-01-01 – 2026-11-20，只能跑一次（锁文件）

开发期函数只读截断到 2019-12-31 的数据（load_wide(DEV_END)）。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from quant.config import ROOT
from quant.research import overnight_lev as O
from quant.research.overnight_lev_data import DEV_END, HO_END, HO_START, OUT, load_wide

COSTS = [0.5, 1.0, 2.0, 5.0]
DECISION_COST = 1.0             # 执行成本证据（auction_check.json + Alpaca 费率）决定，开发期结果运行之前确定（见 prereg）
PREREG = ROOT / "quant" / "research" / "overnight_lev_prereg.md"
RELAXED_PREREG = ROOT / "quant" / "research" / "relaxed_a_prereg.md"   # 2026-12-14 用户同意把 (a) 放宽为 (a′)
RELAXED_GATE = OUT / "dev_gate_relaxed_a.json"
CRYPTO = ROOT / "reports" / "research_crypto_trend" / "holdout_returns.csv"
CRYPTO_COL = "定稿 tsmom|vt|BTC+ETH @30bp"
HO_SUB = {"2020–22": ("2020-01-01", "2022-12-31"), "2023–26": ("2023-01-01", "2026-11-20"),
          "2020 新冠闪崩": ("2020-02-19", "2020-03-23"), "2022 全年": ("2022-01-01", "2022-12-31")}


def gate(k: int) -> float:
    return 2 + 0.1 * k


def pct(df: pd.DataFrame, cols=("年化", "波动", "最大回撤", "最差36月", "成本拖累")) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c in cols:
            out[c] = out[c].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")
        elif out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "")
    return out


def bh(w: dict, tk: str) -> dict:
    r = w["close"][tk].pct_change(fill_method=None)
    days, _, _ = O.calendar_hours(r.index)
    rf = (w["rf_pct"] / 100 * days / 365).fillna(0.0)
    return {"net": r, "gross": r, "turnover": r * 0, "rf": rf, "lev": r * 0 + 1}


def cut(res: dict, s, e) -> dict:
    return {k: (v.loc[s:e] if hasattr(v, "loc") else v) for k, v in res.items()}


# ============================================================== 合成序列核对
def synth() -> None:
    w = load_wide(DEV_END)
    rows, split = {}, {}
    for (under, L), tk in O.REAL.items():
        if L == 1:
            continue
        syn = O.asset_returns(w, under, L, real_from="never")
        real = O.seg_returns(w["open"][tk], w["close"][tk])
        u = O.seg_returns(w["open"][O.UNDER[under]], w["close"][O.UNDER[under]])
        ok = real["on"].notna() & real["cc"].notna()
        idx = real["on"][ok].index[1:]
        for seg in ["on", "cc"]:
            d = (real[seg] - syn[seg]).loc[idx]
            rows[f"{tk} {seg}"] = {"起": str(idx[0].date()), "天数": len(idx),
                                   "真实年化": O.cagr(real[seg].loc[idx]), "合成年化": O.cagr(syn[seg].loc[idx]),
                                   "日差均值bp": d.mean() * 1e4, "年化偏差": d.mean() * 252,
                                   "跟踪误差(年化)": d.std() * np.sqrt(252), "相关": real[seg].loc[idx].corr(syn[seg].loc[idx])}
        # 拖累实际落在哪一段：残差 = 真实 − L × 标的（不扣任何拖累），与模型的日历时间分配比较
        days, h_on, _ = O.calendar_hours(w["close"].index)
        a = (L - 1) * (w["rf_pct"] / 100 + O.SPREAD) + O.ER
        res_on = (real["on"] - L * u["on"]).loc[idx]
        res_cc = (real["cc"] - L * u["cc"]).loc[idx]
        wkend = days.loc[idx] > 1
        split[tk] = {"隔夜残差 年化": res_on.mean() * 252, "全日残差 年化": res_cc.mean() * 252,
                     "模型隔夜拖累 年化": -(a * h_on / 8760).loc[idx].mean() * 252,
                     "模型全日拖累 年化": -(a * days / 365).loc[idx].mean() * 252,
                     "隔夜残差 平日bp": res_on[~wkend].mean() * 1e4, "隔夜残差 周末/假日bp": res_on[wkend].mean() * 1e4,
                     "模型隔夜 平日bp": -(a * h_on / 8760).loc[idx][~wkend].mean() * 1e4,
                     "模型隔夜 周末bp": -(a * h_on / 8760).loc[idx][wkend].mean() * 1e4}
    t1, t2 = pd.DataFrame(rows).T, pd.DataFrame(split).T
    print(pct(t1, ("真实年化", "合成年化", "年化偏差", "跟踪误差(年化)")).to_string())
    print(t2.round(4).to_string())
    md = ["# 合成杠杆序列 vs 真实 ETF（开发期重叠段，≤ 2019-12-31）\n",
          "合成：r = L×标的 − (L−1)×(rf+0.5%) − 0.95%，按日历时间计提；隔夜段承担 隔夜小时/8760 × 年化拖累。\n",
          pct(t1, ("真实年化", "合成年化", "年化偏差", "跟踪误差(年化)")).to_markdown(),
          "\n\n## 拖累落在哪一段（残差 = 真实 − L×标的；负数 = 拖累）\n", t2.round(4).to_markdown()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synth_check.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "synth_check.json").write_text(json.dumps({"rows": rows, "split": split}, ensure_ascii=False, indent=1,
                                                     default=float), encoding="utf-8")


# ============================================================== 开发期
def dev() -> None:
    if DECISION_COST is None:
        raise SystemExit("先根据执行成本证据确定 DECISION_COST")
    w = load_wide(DEV_END)
    spy, qqq = bh(w, "SPY"), bh(w, "QQQ")
    bench = spy["net"]
    rows, res_dc = {}, {}
    for cfg in O.CANDIDATES:
        for c in COSTS:
            res = O.run(w, cfg, c, end=DEV_END)
            st = O.summary(res, bench)
            st["配置"], st["成本bp"] = cfg.name, c
            rows[(cfg.name, c)] = st
            if c == DECISION_COST:
                res_dc[cfg.name] = res
    # 参考：1× 只持隔夜（即 intraday_prereg 的 O1/O2，已计入 k）与买入持有
    for nm, cfg in {"(参考) SPY 1× 只持隔夜": O.Config("S1", (("S", 1.0),), 1, "on"),
                    "(参考) QQQ 1× 只持隔夜": O.Config("N1", (("N", 1.0),), 1, "on")}.items():
        for c in COSTS:
            st = O.summary(O.run(w, cfg, c, end=DEV_END), bench)
            st["配置"], st["成本bp"] = nm, c
            rows[(nm, c)] = st
    for nm, b, s0 in [("SPY 买入持有", spy, O.S_START), ("QQQ 买入持有", qqq, O.N_START),
                      ("SPY 买入持有(2000起)", spy, O.N_START)]:
        st = O.summary(cut(b, s0, DEV_END), bench)
        st["配置"], st["成本bp"] = nm, 0.0
        rows[(nm, 0.0)] = st
    grid = pd.DataFrame(rows).T.reset_index(drop=True)
    grid.to_csv(OUT / "dev_grid.csv", index=False)

    # 选配置（事先定好的规则）：决策成本下，满足 (a) 开发期全部滚动 36 月为正、(c) 最大回撤 > −70% 的配置里年化最高
    dc = grid[(grid["成本bp"] == DECISION_COST) & grid["配置"].isin([c.name for c in O.CANDIDATES])].set_index("配置")
    ok = dc[(dc["36月为正%"] >= 100.0) & (dc["最大回撤"] > -0.70)]
    k, thr = O.K, gate(O.K)
    if len(ok):
        best = ok["年化"].astype(float).idxmax()
        t_best = float(ok.loc[best, "t(超额)"])
        passed = bool(t_best > thr)
        reason = f"满足 (a)(c) 的 {len(ok)} 个配置中年化最高：{best}，t(超额)={t_best:.2f}，门槛 {thr:.1f}"
    else:
        best, t_best, passed = None, float("nan"), False
        reason = "没有任何配置在开发期同时满足 (a) 全部滚动 36 月为正 与 (c) 最大回撤 > −70%：采用条件不可能满足"
    gate_info = {"k": k, "k_prior": O.PRIOR_K, "k_new": len(O.CANDIDATES), "threshold_t": thr,
                 "decision_cost_bps": DECISION_COST, "selected": best, "selected_t_excess": t_best,
                 "pass": passed, "reason": reason,
                 "best_t_any": float(dc["t(超额)"].astype(float).max()),
                 "configs_passing_a_c": list(ok.index)}
    (OUT / "dev_gate.json").write_text(json.dumps(gate_info, ensure_ascii=False, indent=1), encoding="utf-8")

    # 报告：候选表、年度表、滚动 36 月、危机窗口
    show = ["配置", "成本bp", "起", "年化", "波动", "夏普", "最大回撤", "t(超额)", "t(日收益)", "最差36月", "36月为正%",
            "Beta", "corrSPY", "年化换手", "成本拖累", "平均杠杆"]
    md = [f"# overnight_lev 开发期（≤ 2019-12-31）\n",
          f"决策成本 {DECISION_COST}bp/边；k = {O.PRIOR_K}（intraday_prereg O1–O7）+ {len(O.CANDIDATES)}（本轮）= {k}，"
          f"门槛 t(超额) > {thr:.1f}\n", f"**判定：{'通过' if passed else '未通过'}** —— {reason}\n",
          "## 全部候选（含 0.5/1/2/5bp）\n", pct(grid[show]).to_markdown(index=False)]
    yr = pd.DataFrame({nm: O.yearly(r["net"]) for nm, r in res_dc.items()})
    yr["SPY 买入持有"] = O.yearly(spy["net"].loc[O.S_START:DEV_END])
    yr["QQQ 买入持有"] = O.yearly(qqq["net"].loc[O.N_START:DEV_END])
    md += [f"\n## 日历年收益（{DECISION_COST}bp）\n", yr.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "").to_markdown()]
    r36 = {nm: O.rolling36(r["net"]) for nm, r in res_dc.items()}
    r36["SPY 买入持有"] = O.rolling36(spy["net"].loc[O.S_START:DEV_END])
    r36["QQQ 买入持有"] = O.rolling36(qqq["net"].loc[O.N_START:DEV_END])
    worst = pd.DataFrame({nm: {"最差36月": float(s.min()), "最差窗口止于": str(s.idxmin()), "为负窗口数": int((s <= 0).sum()),
                               "窗口数": len(s), "为负窗口(止于)": ", ".join(str(p) for p in s[s <= 0].index[:6]) +
                               (" …" if (s <= 0).sum() > 6 else "")} for nm, s in r36.items()}).T
    md += ["\n## 滚动 36 个月（决策成本）\n", worst.to_markdown()]
    refs = {"SPY": spy["net"], "QQQ": qqq["net"]}
    for nm, r in res_dc.items():
        md += [f"\n### {nm} 危机窗口\n", O.crisis_table(r["net"], refs).map(lambda v: f"{v:+.1%}").to_markdown()]
    (OUT / "dev_summary.md").write_text("\n".join(md), encoding="utf-8")
    yr.to_csv(OUT / "dev_yearly.csv")
    print("\n".join(md[:4]))
    print(pct(dc[[c for c in show if c not in ("配置",)]]).to_string())
    print(worst.to_string())


# ============================================================== 留出期（只跑一次）
def dev_relaxed() -> None:
    """relaxed_a_prereg.md：只把 (a) 换成 (a′)——最差滚动 36 月 ≥ 同起点 SPY 买入持有的最差滚动 36 月。
    直接读 2026-12-04 的开发期网格（输入截断到 2019-12-31），不读 2020 年以后的数据，不改原 dev_gate.json。"""
    grid = pd.read_csv(OUT / "dev_grid.csv")
    names = [c.name for c in O.CANDIDATES]
    dc = grid[(grid["成本bp"] == DECISION_COST) & grid["配置"].isin(names)].set_index("配置")
    if len(dc) != len(names):
        raise SystemExit(f"决策成本下的配置数 {len(dc)} ≠ {len(names)}")
    spy = grid[grid["配置"].isin(["SPY 买入持有", "SPY 买入持有(2000起)"])].set_index("起")["最差36月"].astype(float)
    bench = dc["起"].map(spy)
    if bench.isna().any():
        raise SystemExit(f"找不到同起点的 SPY 对照：{list(dc.index[bench.isna()])}")
    worst = dc["最差36月"].astype(float)
    a_rel = worst >= bench
    c_ok = dc["最大回撤"].astype(float) > -0.70
    ok = dc[a_rel & c_ok]
    k, thr = O.K, gate(O.K)
    if len(ok):
        best = ok["年化"].astype(float).idxmax()
        t_best = float(ok.loc[best, "t(超额)"])
        passed = bool(t_best > thr)
        reason = f"满足 (a′)(c) 的 {len(ok)} 个配置中年化最高：{best}，t(超额)={t_best:.2f}，门槛 {thr:.1f}"
    else:
        best, t_best, passed = None, float("nan"), False
        reason = "没有配置同时满足 (a′)(c)"
    info = {"版本": "relaxed-a v1", "prereg": str(RELAXED_PREREG.relative_to(ROOT)), "k": k, "threshold_t": thr,
            "decision_cost_bps": DECISION_COST, "selected": best, "selected_t_excess": t_best, "pass": passed,
            "reason": reason,
            "明细": {n: {"起": str(dc.loc[n, "起"]), "年化": float(dc.loc[n, "年化"]), "最差36月": float(worst[n]),
                       "SPY同起点最差36月": float(bench[n]), "(a′)": bool(a_rel[n]),
                       "最大回撤": float(dc.loc[n, "最大回撤"]), "(c)": bool(c_ok[n]),
                       "t(超额)": float(dc.loc[n, "t(超额)"])} for n in dc.index}}
    RELAXED_GATE.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "明细"}, ensure_ascii=False, indent=1))
    print(pd.DataFrame(info["明细"]).T.to_string())


def to_trading_days(r_cal: pd.Series, td: pd.DatetimeIndex) -> pd.Series:
    from quant.research.crypto_trend import to_trading_days as f
    return f(r_cal, td)


def whole_share_sim(w: dict, cfg: O.Config, start, end, nav0: float = 500.0) -> dict:
    """$500 实盘近似：整数股（opg/cls 不支持碎股），收盘按原始收盘价买 floor(NAV×w/价格) 股，次日开盘全部卖出；
    费用按 Alpaca 当前费率逐日加总后向上取整到分：SEC $0.0000206×卖出金额，CAT $0.000003×成交股数（买卖都收）。"""
    w_on, _ = O.positions(w, cfg)
    idx = w["close"].loc[start:end].index
    assets = {c: O.asset_returns(w, c[0], int(c[1:])) for c in w_on.columns}
    tk = {c: O.REAL[(c[0], int(c[1:]))] for c in w_on.columns}
    nav, out, fees = nav0, [], []
    prev = None
    for t in idx:
        if prev is not None:
            sh_prev, val_prev = prev
            pnl = sum(sh_prev[c] * w["close_raw"].at[prev_t, tk[c]] * assets[c]["on"].at[t] for c in sh_prev)
            sell_val = sum(sh_prev[c] * w["open_raw"].at[t, tk[c]] for c in sh_prev)
            n_sold = sum(sh_prev.values())
        else:
            pnl, sell_val, n_sold = 0.0, 0.0, 0
        nav_open = nav + pnl
        # 收盘买入（目标 = 明天那一行的隔夜仓位）
        nxt = w_on.index[w_on.index.get_indexer([t])[0] + 1] if t != w_on.index[-1] else None
        sh = {}
        if nxt is not None and t != idx[-1]:
            for c in w_on.columns:
                px = w["close_raw"].at[t, tk[c]]
                tgt = w_on.at[nxt, c]
                sh[c] = int(np.floor(nav_open * tgt / px)) if tgt > 0 and px > 0 else 0
        n_bought = sum(sh.values())
        fee = np.ceil(0.0000206 * sell_val * 100 - 1e-9) / 100 + np.ceil(0.000003 * (n_sold + n_bought) * 100 - 1e-9) / 100
        fee = fee if (n_sold + n_bought) > 0 else 0.0
        r = (nav_open - fee) / nav - 1 if nav > 0 else 0.0
        nav = nav_open - fee
        out.append((t, r))
        fees.append(fee)
        prev, prev_t = (sh, None), t
    r = pd.Series(dict(out))
    return {"net": r, "fees_total": float(sum(fees)), "nav_end": nav}


def holdout(relaxed: bool = False) -> None:
    lock = OUT / "HOLDOUT_DONE.json"
    if lock.exists():
        raise SystemExit(f"留出期已经跑过（{lock}），拒绝再次运行。")
    gate_file = RELAXED_GATE if relaxed else OUT / "dev_gate.json"
    if not gate_file.exists():
        raise SystemExit(f"缺少 {gate_file.name}，先运行对应的开发期选择。")
    g = json.loads(gate_file.read_text(encoding="utf-8"))
    if not g["pass"]:
        raise SystemExit(f"开发期门槛未通过（{g['reason']}），按 RESEARCH.md 不进入留出期。")
    prereg = RELAXED_PREREG if relaxed else PREREG
    if not prereg.exists():
        raise SystemExit(f"缺少 {prereg.name}，先登记再运行留出期。")
    version = "relaxed-a v1" if relaxed else "原版"
    cfg = {c.name: c for c in O.CANDIDATES}[g["selected"]]
    lock.write_text(json.dumps({"运行时间": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "配置": cfg.name, "决策成本bp": DECISION_COST, "版本": version},
                               ensure_ascii=False), encoding="utf-8")
    w = load_wide(HO_END)
    spy, qqq = bh(w, "SPY"), bh(w, "QQQ")
    s0 = O.start_of(cfg)
    full = {c: O.run(w, cfg, c, start=s0, end=HO_END) for c in COSTS}
    res = full[DECISION_COST]
    ho = cut(res, HO_START, HO_END)
    st = {f"本策略 @{c}bp": O.summary(cut(full[c], HO_START, HO_END), spy["net"]) for c in COSTS}
    st["SPY 买入持有"] = O.summary(cut(spy, HO_START, HO_END), spy["net"])
    st["QQQ 买入持有"] = O.summary(cut(qqq, HO_START, HO_END), spy["net"])
    sub = {}
    for nm, (s, e) in HO_SUB.items():
        for lab, r in [("本策略", res["net"]), ("SPY", spy["net"]), ("QQQ", qqq["net"])]:
            x = r.loc[s:e]
            sub[(nm, lab)] = {"区间收益": float((1 + x).prod() - 1), "年化": O.cagr(x), "最大回撤": O.max_dd(x)}
    # 一致性：dev + holdout 全部滚动 36 月；留出期日历年
    r36 = O.rolling36(res["net"].loc[s0:HO_END])
    yr_all = pd.DataFrame({"本策略": O.yearly(res["net"].loc[s0:HO_END]),
                           "SPY": O.yearly(spy["net"].loc[s0:HO_END]), "QQQ": O.yearly(qqq["net"].loc[O.N_START:HO_END])})
    yr_ho = yr_all.loc[2020:2026, "本策略"]
    dd_dev = O.max_dd(res["net"].loc[s0:DEV_END])
    dd_ho = O.max_dd(ho["net"])
    m = st[f"本策略 @{DECISION_COST}bp"]
    crit = {"年化 ≥ SPY + 3pp": bool(m["年化"] >= st["SPY 买入持有"]["年化"] + 0.03),
            "t(超额) > 2": bool(m["t(超额)"] > 2), "夏普 > 0.5": bool(m["夏普"] > 0.5),
            "(a) 全部滚动36月为正": bool((r36 > 0).all()), "(b) 留出期 ≥5/7 年为正": bool((yr_ho > 0).sum() >= 5),
            "(c) 开发期与留出期回撤 > −70%": bool(dd_dev > -0.70 and dd_ho > -0.70)}
    spy36 = O.rolling36(spy["net"].loc[s0:HO_END])
    strict_a = None
    if relaxed:     # relaxed_a_prereg.md：原 (a) 只报告，采用条件换成 (a′)
        strict_a = crit.pop("(a) 全部滚动36月为正")
        crit["(a′) 最差36月 ≥ SPY 同窗口最差"] = bool(r36.min() >= spy36.min())
    adopted = all(crit.values())
    # 与加密趋势 FINAL 的相关与 80/20 组合（交易日日历；周末加密收益复利并入下一交易日）
    cr = pd.read_csv(CRYPTO, index_col=0, parse_dates=True)[CRYPTO_COL]
    td = ho["net"].index
    crt = to_trading_days(cr, td).reindex(td).fillna(0.0)
    mix = 0.8 * ho["net"] + 0.2 * crt
    mix_res = {"net": mix, "gross": mix, "turnover": mix * 0, "rf": ho["rf"], "lev": mix * 0}
    cr_res = {"net": crt, "gross": crt, "turnover": crt * 0, "rf": ho["rf"], "lev": crt * 0}
    st["80% 本策略 + 20% 加密 FINAL"] = O.summary(mix_res, spy["net"])
    st["加密 FINAL（交易日口径）"] = O.summary(cr_res, spy["net"])
    corr = {"与加密 FINAL 日相关": float(ho["net"].corr(crt)), "与 SPY 日相关": float(ho["net"].corr(spy["net"].reindex(td)))}
    ws = whole_share_sim(w, cfg, HO_START, HO_END)
    ws_res = {"net": ws["net"], "gross": ws["net"], "turnover": ws["net"] * 0, "rf": ho["rf"], "lev": ws["net"] * 0}
    st["$500 整数股 + 实际费率（无滑点）"] = O.summary(ws_res, spy["net"])
    worst36 = {"本策略": float(r36.min()), "本策略最差窗口止于": str(r36.idxmin()),
               "SPY": float(O.rolling36(spy["net"].loc[s0:HO_END]).min()),
               "QQQ": float(O.rolling36(qqq["net"].loc[O.N_START:HO_END]).min())}
    out = {"配置": cfg.name, "版本": version, "决策成本bp": DECISION_COST, "采用标准": crit, "通过": adopted,
           "原(a)全部为正(只报告)": strict_a, "指标": st,
           "分段": {f"{a} | {b}": v for (a, b), v in sub.items()}, "相关": corr, "最差滚动36月": worst36,
           "为负36月窗口": [str(p) for p in r36[r36 <= 0].index], "留出期日历年": {int(k): float(v) for k, v in yr_ho.items()},
           "开发期回撤": dd_dev, "留出期回撤": dd_ho, "$500整数股": {"费用合计$": ws["fees_total"], "期末净值$": ws["nav_end"]}}
    (OUT / "holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.DataFrame({"本策略": ho["net"], "SPY": spy["net"].reindex(td), "QQQ": qqq["net"].reindex(td),
                  "加密FINAL": crt, "80/20": mix}).to_csv(OUT / "holdout_returns.csv")
    yr_all.to_csv(OUT / "yearly_dev_holdout.csv")
    tbl = pd.DataFrame(st).T
    show = ["年化", "波动", "夏普", "最大回撤", "t(超额)", "t(日收益)", "最差36月", "Beta", "corrSPY", "成本拖累", "平均杠杆"]
    md = [f"# overnight_lev 留出期（{HO_START.date()} – {HO_END.date()}，只跑一次）\n",
          f"配置 {cfg.name}（{version}），决策成本 {DECISION_COST}bp/边。**结论：{'通过' if adopted else '未通过'}**\n",
          "## 采用标准\n", pd.Series(crit).to_markdown(), "\n## 指标\n", pct(tbl[show]).to_markdown(),
          "\n## 分段\n", pd.DataFrame(sub).T.map(lambda v: f"{v:+.1%}").to_markdown(),
          "\n## 日历年（开发期 + 留出期）\n", yr_all.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "").to_markdown(),
          "\n## 最差滚动 36 月\n", pd.Series(worst36).to_markdown(), "\n## 相关\n", pd.Series(corr).round(3).to_markdown()]
    (OUT / "holdout.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    {"synth": synth, "dev": dev, "holdout": holdout, "dev_relaxed": dev_relaxed,
     "holdout_relaxed": lambda: holdout(relaxed=True)}[sys.argv[1]]()
