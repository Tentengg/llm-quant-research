"""留出期一次性检验（2020-01-01 – 2026-11-20），按 quant/research/residual_reversal_prereg.md 执行。

规则：
- 只有开发期门槛（定稿 t 值 > 2 + 0.1·k）通过才允许运行；否则拒绝（RESEARCH.md 第 5 节）。
- 运行前写锁文件 reports/research_residual_reversal/HOLDOUT_DONE.json；锁文件存在则拒绝再次运行。
"""
from __future__ import annotations

import json
from datetime import datetime

from quant.backtest import report
from quant.backtest.data import benchmark_returns
from quant.research import residual_reversal_run as R

SEGMENTS = {"留出期全段": (R.HO_START, R.HO_END), "2020–22": (R.HO_START, "2022-12-31"),
            "2023–26": ("2023-01-01", R.HO_END), "2020 闪崩": ("2020-02-19", "2020-03-23"),
            "2022 熊市": ("2022-01-03", "2022-10-12")}


def holdout() -> dict:
    if R.LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{R.LOCK}），禁止再次运行")
    dev_file = R.OUT / "dev_final.json"
    if not dev_file.exists():
        raise PermissionError("没有开发期定稿结果（先运行 final_dev）")
    g = json.loads(dev_file.read_text(encoding="utf-8"))["开发期门槛"]
    if not g["通过"]:
        raise PermissionError(f"开发期门槛未通过（t={g['定稿t值']:.2f} ≤ {g['门槛 2+0.1k']:.2f}），不得进入留出期")
    R.LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "配置": R.FINAL},
                                 ensure_ascii=False), encoding="utf-8")
    d = R.load_inputs(R.HO_END)
    bench = benchmark_returns("SPY")
    refs = R.reference_returns(R.HO_END, R.HO_START)
    res, out = {}, {}
    for name, (cfg, cm) in R.variants(R.DEV_CONFIGS[R.FINAL]).items():
        bt = R.backtest(d, R.weights_for(d, cfg), R.HO_START, R.HO_END, costs=cm)
        res[name] = bt
        out[name] = {seg: R.stats(bt, d, s, e, bench) for seg, (s, e) in SEGMENTS.items()}
        out[name]["组合"] = R.portfolio_block(bt.returns, refs, d["rf_daily"], R.HO_START, R.HO_END)
    m = out["多空(5bp)"]["留出期全段"]
    out["采用标准"] = {"夏普>0.5": bool(m["夏普"] > 0.5), "t>2": bool(m["t值(日均)"] > 2)}
    out["采用标准"]["结论"] = "通过" if all(out["采用标准"].values()) else "未通过"
    report.save("research_residual_reversal/holdout", res, bench, d["rf_daily"])
    (R.OUT / "holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=R._fmt), encoding="utf-8")
    print(json.dumps(out["采用标准"], ensure_ascii=False))
    return out
