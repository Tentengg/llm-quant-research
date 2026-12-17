"""加密货币截面因子：留出期（2020-01-01 – 2026-11-20）只跑一次。

    uv run python -m quant.research.crypto_xs_holdout

读取 quant/research/crypto_xs_prereg.md 里的 `FINAL:` 行（配置名，来自 crypto_xs_run.dev_grid()），
跑完写锁文件 reports/research_crypto_xs/HOLDOUT_DONE.json，再次运行直接拒绝。
"""
from __future__ import annotations

import json
import re
from datetime import datetime

import numpy as np
import pandas as pd

from quant.config import ROOT
from quant.research import crypto_xs as X
from quant.research import crypto_xs_run as RUN

LOCK = RUN.OUT / "HOLDOUT_DONE.json"
PREREG = ROOT / "quant" / "research" / "crypto_xs_prereg.md"
SEGS = {"全期 2020–26": ("2020-01-01", "2026-11-20"), "2020–21 牛市": ("2020-01-01", "2021-12-31"),
        "2022 熊市": ("2022-01-01", "2022-12-31"), "2023–26": ("2023-01-01", "2026-11-20"),
        "2020 闪崩": ("2020-02-19", "2020-03-23")}


def core_hedge_returns() -> pd.Series:
    from quant.backtest.data import load_panel
    from quant.backtest.engine import CostModel, run_backtest
    from quant.portfolio.core_hedge import weights
    p = load_panel(None, kind="etf")
    bt = run_backtest(weights(p.close), p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                      costs=CostModel.from_settings(), start="2019-06-01")
    return bt.returns.loc["2020-01-01":"2026-11-20"]


def to_bdays(r: pd.Series, bidx: pd.DatetimeIndex) -> pd.Series:
    """把 7×24 日收益复利折算到美股交易日（周末/假日的收益计入下一个交易日）。"""
    g = np.log1p(r)
    pos = bidx.searchsorted(g.index, side="left")
    ok = pos < len(bidx)
    s = pd.Series(g.values[ok], index=bidx[pos[ok]]).groupby(level=0).sum()
    return np.expm1(s).reindex(bidx).fillna(0.0)


def bstats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    return {"夏普": round(float(r.mean() / r.std() * np.sqrt(252)), 2),
            "年化": round(float(eq.iloc[-1] ** (252 / len(r)) - 1), 4),
            "回撤": round(float((eq / eq.cummax().clip(lower=1) - 1).min()), 4)}


def main() -> None:
    if LOCK.exists():
        raise SystemExit(f"留出期已经跑过（{LOCK}），拒绝再次运行。")
    text = PREREG.read_text(encoding="utf-8")
    m = re.search(r"^FINAL:\s*(.+)$", text, re.M)
    if not m:
        raise SystemExit("prereg 里没有 FINAL 行")
    finals = [x.strip() for x in m.group(1).split(",") if x.strip()]
    if not finals or any(f not in {**RUN.BENCH, **RUN.dev_grid()} for f in finals):
        raise SystemExit(f"prereg 的 FINAL 不是有效配置（{finals}）：开发期未通过门槛，不运行留出期。")
    grid = {**RUN.BENCH, **RUN.dev_grid()}
    px, rank = RUN.load(RUN.HOLD_END)
    s, e = RUN.HOLD_START, RUN.HOLD_END
    btc = RUN.btc_bh(px).loc[s:e]
    be = RUN.btc_eth(px, s).loc[:e]
    out = {"run_at": datetime.now().isoformat(timespec="seconds"), "finals": finals, "results": {}}
    rets = {"BTC_BH": btc, "BTC_ETH_EW": be}
    for name in finals + ["EW_N20"]:
        base = grid[name]
        for var, extra in {"pit": {}, "alpaca": {"tradable": RUN.ALPACA}}.items():
            cfg = {**base, **extra}
            tw, res = RUN.run_cfg(px, rank, cfg, s, e)
            key = f"{name}|{var}"
            rets[key] = res["ret"]
            st = {seg: X.stats(res["ret"].loc[a:b], btc.loc[a:b], res) for seg, (a, b) in SEGS.items()}
            st["毛夏普"] = X.stats(res["gross"])["夏普"]
            for c in (15, 30, 50):
                st[f"全期_{c}bp"] = X.stats(RUN.run_cfg(px, rank, cfg, s, e, cost=c)[1]["ret"])
            st["全期_lag1"] = X.stats(RUN.run_cfg(px, rank, cfg, s, e, lag=1)[1]["ret"])
            st["全期_退市持仓扣50%"] = X.stats(RUN.run_cfg(px, rank, cfg, s, e, dead_haircut=0.5)[1]["ret"])
            st["平均持仓数"] = round(float((tw.loc[s:e] > 0).sum(axis=1).mean()), 2)
            st["空仓周占比"] = round(float((tw.loc[s:e].sum(axis=1) == 0).mean()), 3)
            out["results"][key] = st
    for k in ("BTC_BH", "BTC_ETH_EW"):
        out["results"][k] = {seg: X.stats(rets[k].loc[a:b], btc.loc[a:b]) for seg, (a, b) in SEGS.items()}
    for name in finals:
        for var in ("pit", "alpaca"):
            key = f"{name}|{var}"
            out["results"][key]["超额t_vs_EW_N20"] = round(X.excess_t(rets[key], rets[f"EW_N20|{var}"]), 2)
    # 组合层面：core_hedge 90% + 本策略 10%（按美股交易日折算，每日再平衡到 90/10）
    ch = core_hedge_returns()
    bidx = ch.index
    port = {"core_hedge": bstats(ch), "core_hedge_2022": bstats(ch.loc["2022"])}
    for key in [f"{n}|{v}" for n in finals for v in ("pit", "alpaca")] + ["BTC_BH"]:
        rb = to_bdays(rets[key], bidx)
        mix = 0.9 * ch + 0.1 * rb
        port[key] = {"corr_with_core_hedge": round(float(np.corrcoef(ch, rb)[0, 1]), 3),
                     "mix90_10": bstats(mix), "mix90_10_2022": bstats(mix.loc["2022"])}
    out["portfolio"] = port
    RUN.OUT.mkdir(parents=True, exist_ok=True)
    (RUN.OUT / "holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    LOCK.write_text(json.dumps({"run_at": out["run_at"], "finals": finals}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
