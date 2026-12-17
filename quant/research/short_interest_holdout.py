"""留出期一次性检验（2020-01-01 – 2026-11-20），按 quant/research/short_interest_prereg.md 执行。

- 只对开发期门槛（定稿 t > 2 + 0.1·k）通过的假设运行；一个都没通过则拒绝，且不写锁文件。
- 运行前写锁文件 reports/research_short_interest/HOLDOUT_DONE.json；锁文件存在则拒绝再次运行。
"""
from __future__ import annotations

import json
from datetime import datetime

from quant.backtest import report
from quant.backtest.data import benchmark_returns
from quant.research import residual_reversal_run as RRR
from quant.research import short_interest_run as R

SEGMENTS = {"留出期全段": (R.HO_START, R.HO_END), "2020–22": (R.HO_START, "2022-12-31"),
            "2023–26": ("2023-01-01", R.HO_END), "2020 闪崩": ("2020-02-19", "2020-03-23"),
            "2022 熊市": ("2022-01-03", "2022-10-12")}


def holdout() -> dict:
    if R.LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{R.LOCK}），禁止再次运行")
    dev_file = R.OUT / "dev_final.json"
    if not dev_file.exists():
        raise PermissionError("没有开发期定稿结果（先运行 final_dev）")
    dev = json.loads(dev_file.read_text(encoding="utf-8"))
    passed = [k for k, v in dev.items() if v["开发期门槛"]["通过"]]
    if not passed:
        raise PermissionError("所有假设都未通过开发期门槛，不得进入留出期：" +
                              "; ".join(f"{k} t={v['开发期门槛']['定稿t值']:.2f}≤{v['开发期门槛']['门槛 2+0.1k']:.2f}"
                                        for k, v in dev.items()))
    R.LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "假设": passed},
                                 ensure_ascii=False), encoding="utf-8")
    d = R.load_inputs(R.HO_END)
    bench = benchmark_returns("SPY")
    refs = RRR.reference_returns(R.HO_END, R.HO_START)
    out = {}
    for key in passed:
        h, name = key.split(": ", 1)
        res, blk = {}, {}
        if h == "H2":
            res["择时"] = R.backtest(d, R.timing_w(d), R.HO_START, R.HO_END, R.COSTS_LONG)
        else:
            for vn, (cfg, cm) in R.variants(R.DEV_CONFIGS[name][1]).items():
                res[vn] = R.backtest(d, R.weights_for(d, cfg), R.HO_START, R.HO_END, cm)
        for vn, bt in res.items():
            blk[vn] = {seg: R.stats(bt, d, s, e, bench) for seg, (s, e) in SEGMENTS.items()}
            blk[vn]["组合"] = RRR.portfolio_block(bt.returns, refs, d["rf_daily"], R.HO_START, R.HO_END)
        m = blk["择时" if h == "H2" else "多空(5bp,融券2%)"]["留出期全段"]
        blk["采用标准"] = {"夏普>0.5": bool(m["夏普"] > 0.5), "t>2": bool(m["t值(日均)"] > 2)}
        blk["采用标准"]["结论"] = "通过" if all(blk["采用标准"].values()) else "未通过"
        out[key] = blk
        report.save(f"research_short_interest/holdout_{h}", res, bench, d["rf_daily"])
    (R.OUT / "holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=RRR._fmt), encoding="utf-8")
    return out
