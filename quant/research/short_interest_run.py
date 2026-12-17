"""空头仓位方向：开发期探索 / 定稿 / 留出期一次性检验。

    uv run python -m quant.research.short_interest_run dev          # 开发期（≤2019），输入先截断到 2019-12-31
    uv run python -m quant.research.short_interest_run final_dev
    uv run python -m quant.research.short_interest_run holdout      # 2020-01-01 – 2026-11-20，只允许一次，且需开发期门槛通过

三个独立假设，分别计数、分别过门槛（t > 2 + 0.1·k）：
  H1 截面空头仓位（FINRA 半月数据，免费历史 2017-12-29 起 → 开发期只有 2018-01 – 2019-12 两年）
  H2 加总空头仓位择时 SPY（同一数据，两年 ≈ 48 个半月观测）
  H3 每日卖空成交量占比（FINRA Reg SHO 场外口径，2009-08 起；这不是空头仓位，单独计数）
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.data.universe import membership_mask
from quant.research import residual_reversal_run as RRR     # 只复用其统计/组合函数（只读）
from quant.research import short_interest as S

DEV_END = "2019-12-31"
DEV_START = {"H1": "2018-01-01", "H2": "2018-01-01", "H3": "2010-10-01"}
HO_START, HO_END = "2020-01-01", "2026-11-20"
OUT = ROOT / "reports" / "research_short_interest"
LOCK = OUT / "HOLDOUT_DONE.json"
COSTS_LONG = CostModel(slippage_bps=5.0, sec_fee_rate=0.0000278, borrow_annual=0.003, financing_spread_annual=0.01)
# 做空个股按 2%/年，做空 SPY 按 0.3%/年
COSTS_LS = CostModel(slippage_bps=5.0, sec_fee_rate=0.0000278, borrow_annual=0.02, financing_spread_annual=0.01,
                     borrow_overrides={"SPY": 0.003})

B = S.Config()
# 开发期试过的全部配置（含被否决的），按轮次追加，不删除。
DEV_CONFIGS: dict[str, tuple[str, S.Config]] = {
    # H1：文献主设定（Hong et al. 2015 空头天数；Asquith et al. 2005 空头比例；Boehmer et al. 2010 空头变化）
    "A DTC q20 半月": ("H1", B),
    "B SIR q20 半月": ("H1", S.with_cfg(B, signal="sir")),
    "C dSI q20 半月": ("H1", S.with_cfg(B, signal="dsi")),
    "D DTC q20 月调": ("H1", S.with_cfg(B, freq="monthly")),
    # H3：卖空成交量占比（月调）
    "E SVR q20 月调": ("H3", S.with_cfg(B, signal="svr")),
    "F aSVR q20 月调": ("H3", S.with_cfg(B, signal="asvr")),
    # 第 2 轮（H3）：E 扣费前 t 3.51 但扣费后 1.03，成本 1.69%/年中约 1%/年来自做空侧 2% 融券；
    # 只做多诊断里"最低 20%"相对等权 t 2.1 → 检验只买低卖空占比股票 + 做空 SPY（ETF 融券 0.3%）对冲
    "H SVR 最低q20+空SPY 月调": ("H3", S.with_cfg(B, signal="svr", mode="low_hedged")),
}
H2_CONFIGS = ["G 加总DTC上升→空仓"]
# 各假设内开发期扣费后 t 值最高的配置（2026-11-21 定稿）
FINAL: dict[str, str] = {"H1": "D DTC q20 月调", "H2": "G 加总DTC上升→空仓", "H3": "H SVR 最低q20+空SPY 月调"}


def gate(k: int) -> float:
    return 2 + 0.1 * k


def k_of(h: str) -> int:
    return len(H2_CONFIGS) if h == "H2" else sum(1 for v in DEV_CONFIGS.values() if v[0] == h)


def load_inputs(end: str | None, need_sv: bool = True):
    p = load_panel(None, kind="stock")
    etf = load_panel(["SPY"], kind="etf")
    iv = storage.load("sp500_intervals")
    sec = storage.load("sp500_sectors").set_index("ticker")["sector"]
    cut = (lambda df: df.loc[:end]) if end else (lambda df: df)
    close_raw = cut(p.close_raw)
    member = membership_mask(iv, close_raw.index).reindex(columns=close_raw.columns).fillna(False)
    si = storage.load("short_interest_finra")
    if end:
        si = si[si["settle"] <= pd.Timestamp(end)]
    sv = None
    if need_sv:
        sv = storage.load("short_interest_shvol")
        if end:
            sv = sv[sv["date"] <= pd.Timestamp(end)]
    fund = pd.read_parquet(ROOT / "data" / "fundamentals_raw.parquet")
    fund = fund[fund["concept"] == "shares"]
    if end:
        fund = fund[pd.to_datetime(fund["filed"]) <= pd.Timestamp(end)]
    o = cut(p.open.join(etf.open[["SPY"]]))
    c = cut(p.close.join(etf.close[["SPY"]]))
    return dict(close_raw=close_raw, dv=cut(p.dollar_volume), member=member, sector=sec, si=si, sv=sv, fund=fund,
                open_bt=o, close_bt=c, rf=p.rf_annual_pct, rf_daily=p.rf_daily)


def weights_for(d, cfg: S.Config) -> pd.DataFrame:
    return S.target_weights(d["close_raw"], d["dv"], d["member"], d["sector"], cfg, si=d["si"], sv=d["sv"], fund=d["fund"])


def timing_w(d) -> pd.DataFrame:
    vol = S.share_volume(d["dv"], d["close_raw"])
    return S.timing_weights(S.aggregate_dtc(d["si"], d["close_raw"], vol, d["member"]))


def backtest(d, w, start, end, costs):
    return run_backtest(w, d["open_bt"], d["close_bt"], rf_annual_pct=d["rf"], costs=costs, start=start, end=end)


def stats(bt, d, s, e, bench) -> dict:
    o = RRR.stats(bt, d, s, e, bench)
    return o


def active_block(bt_a, bt_b, s, e) -> dict:
    """只做多版本相对全体等权的超额：均值、t 值、年化。"""
    x = (bt_a.returns - bt_b.returns).loc[s:e].dropna()
    return {"超额年化(算术)": float(x.mean() * 252), "超额t值": RRR.tstat(x), "跟踪误差": float(x.std() * np.sqrt(252))}


def _line(name, o):
    return (f"{name}: 夏普 {o['夏普']:.2f} (费前 {o['扣费前夏普']:.2f})  t {o['t值(日均)']:.2f} (费前 {o['扣费前t值']:.2f})"
            f"  年化 {o['年化收益']:.2%}  波动 {o['年化波动']:.2%}  回撤 {o['最大回撤']:.2%}  Beta {o['Beta']:.2f}"
            f"  换手 {o['年化换手(单边)']:.1f}  成本 {o['成本拖累(年化)']:.2%}")


def dev() -> dict:
    d = load_inputs(DEV_END)
    bench = benchmark_returns("SPY")
    out = {}
    for name, (h, cfg) in DEV_CONFIGS.items():
        s0 = DEV_START[h]
        bt = backtest(d, weights_for(d, cfg), s0, DEV_END, COSTS_LS)
        o = stats(bt, d, s0, DEV_END, bench)
        # 只做多诊断（不计入配置数，同一信号的两种持仓方式）
        ex = backtest(d, weights_for(d, S.with_cfg(cfg, mode="exclude")), s0, DEV_END, COSTS_LONG)
        ew = backtest(d, weights_for(d, S.with_cfg(cfg, mode="ew")), s0, DEV_END, COSTS_LONG)
        lo = backtest(d, weights_for(d, S.with_cfg(cfg, mode="low")), s0, DEV_END, COSTS_LONG)
        o["只做多 剔除最高20% vs 全体等权"] = active_block(ex, ew, s0, DEV_END)
        o["只做多 最低20% vs 全体等权"] = active_block(lo, ew, s0, DEV_END)
        o["假设"], o["区间"] = h, f"{s0} – {DEV_END}"
        out[name] = o
        print(_line(name, o), "| 剔除:", {k: round(v, 3) for k, v in o["只做多 剔除最高20% vs 全体等权"].items()},
              "| 最低:", {k: round(v, 3) for k, v in o["只做多 最低20% vs 全体等权"].items()}, flush=True)
    # H2
    s0 = DEV_START["H2"]
    bt = backtest(d, timing_w(d), s0, DEV_END, COSTS_LONG)
    spy = backtest(d, pd.DataFrame({"SPY": [1.0]}, index=[d["close_raw"].index[d["close_raw"].index >= s0][0]]),
                   s0, DEV_END, COSTS_LONG)
    o = stats(bt, d, s0, DEV_END, bench)
    o["相对SPY买入持有"] = active_block(bt, spy, s0, DEV_END)
    o["假设"], o["区间"] = "H2", f"{s0} – {DEV_END}"
    out[H2_CONFIGS[0]] = o
    print(_line(H2_CONFIGS[0], o), o["相对SPY买入持有"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    k = {h: k_of(h) for h in ("H1", "H2", "H3")}
    (OUT / "dev_all.json").write_text(json.dumps({"配置数": k, "门槛": {h: gate(v) for h, v in k.items()}, "结果": out},
                                                 ensure_ascii=False, indent=1, default=RRR._fmt), encoding="utf-8")
    return out


def variants(cfg: S.Config) -> dict[str, tuple[S.Config, CostModel]]:
    return {"多空(5bp,融券2%)": (cfg, COSTS_LS),
            "多空(零成本,参考)": (cfg, CostModel.zero()),
            "只做多 剔除最高20%": (S.with_cfg(cfg, mode="exclude"), COSTS_LONG),
            "只做多 最低20%": (S.with_cfg(cfg, mode="low"), COSTS_LONG),
            "全体等权(参考)": (S.with_cfg(cfg, mode="ew"), COSTS_LONG)}


def final_dev() -> dict:
    if not FINAL:
        raise RuntimeError("先在 FINAL 里登记各假设的定稿配置")
    d = load_inputs(DEV_END)
    bench = benchmark_returns("SPY")
    out = {}
    for h, name in FINAL.items():
        s0 = DEV_START[h]
        refs = RRR.reference_returns(DEV_END, s0)
        res, blk = {}, {}
        if h == "H2":
            res["择时"] = backtest(d, timing_w(d), s0, DEV_END, COSTS_LONG)
        else:
            for vn, (cfg, cm) in variants(DEV_CONFIGS[name][1]).items():
                res[vn] = backtest(d, weights_for(d, cfg), s0, DEV_END, cm)
        for vn, bt in res.items():
            blk[vn] = stats(bt, d, s0, DEV_END, bench)
            blk[vn]["组合"] = RRR.portfolio_block(bt.returns, refs, d["rf_daily"], s0, DEV_END)
        if h != "H2":
            blk["剔除 vs 等权"] = active_block(res["只做多 剔除最高20%"], res["全体等权(参考)"], s0, DEV_END)
        main = blk["择时" if h == "H2" else "多空(5bp,融券2%)"]
        k = k_of(h)
        blk["开发期门槛"] = {"配置数k": k, "门槛 2+0.1k": gate(k), "定稿t值": main["t值(日均)"],
                         "通过": bool(main["t值(日均)"] > gate(k))}
        out[f"{h}: {name}"] = blk
        report.save(f"research_short_interest/dev_final_{h}", res, bench, d["rf_daily"])
    (OUT / "dev_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=RRR._fmt), encoding="utf-8")
    print(json.dumps({k: v["开发期门槛"] for k, v in out.items()}, ensure_ascii=False, default=RRR._fmt))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if cmd == "dev":
        dev()
    elif cmd == "final_dev":
        final_dev()
    elif cmd == "holdout":
        from quant.research.short_interest_holdout import holdout
        holdout()
