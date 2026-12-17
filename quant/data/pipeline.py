"""数据管道入口。

用法：
    uv run python -m quant.data.pipeline            # 全部
    uv run python -m quant.data.pipeline --only etfs macro
    uv run python -m quant.data.pipeline --only repair sectors quality   # 只修复已有行情 + 行业标签

步骤：universe（成分区间，含旧代码->新代码映射）→ etfs → stocks（批量下载，结束后自动 repair）
      → repair（逐只补下、剔除复用代码/残桩，可对已有文件单独重跑）→ sectors → macro → quality
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from quant.config import all_etfs, settings
from quant.data import macro, prices, quality, repair, sectors, storage, universe

log = logging.getLogger("pipeline")
STEPS = ["universe", "etfs", "stocks", "repair", "sectors", "macro", "quality"]


def calendar() -> pd.DatetimeIndex:
    """交易日历：以 SPY 的交易日为准。"""
    etf = storage.load("prices_etfs")
    return pd.DatetimeIndex(sorted(etf.loc[etf["ticker"] == "SPY", "date"].unique()))


def run(steps: list[str]) -> None:
    cfg = settings()["dates"]
    if "universe" in steps:
        universe.build()
    if "etfs" in steps:
        prices.build_etfs(all_etfs(), cfg["etf_history_start"])
    if "stocks" in steps:
        iv = storage.load("sp500_intervals")
        tickers = universe.tickers_since(iv, cfg["stock_history_start"])
        log.info("需要下载 %d 只（%s 以来所有曾经的标普 500 成分）", len(tickers), cfg["stock_history_start"])
        prices.build_stocks(tickers, cfg["stock_history_start"])  # 内部已调用 repair.run
    elif "repair" in steps:
        repair.run()
    if "sectors" in steps:
        sectors.build()
    if "macro" in steps:
        macro.build(calendar())
    if "quality" in steps:
        cal = calendar()
        for name in ["prices_etfs", "prices_stocks"]:
            quality.print_report(quality.check_prices(storage.load(name), cal, name))
        iv = storage.load("sp500_intervals")
        px = storage.load("prices_stocks")
        have = set(px["ticker"].unique())
        cov = quality.coverage(iv, have, cal, cfg["stock_history_start"], prices=px)
        storage.save(cov, "coverage_by_year")
        print("\n== 成分股行情覆盖率（年初成分中有数据的比例；coverage_pit = 当天确有价格）==")
        print(cov.to_string(index=False, formatters={"coverage": "{:.1%}".format, "coverage_pit": "{:.1%}".format}))
        miss = storage.load("prices_stocks_missing")
        print(f"\n缺失 {len(miss)} 只：", miss["reason"].value_counts().to_dict() if "reason" in miss else "")
        low = quality.low_liquidity_members(px, iv)
        print(f"成员期成交额中位数 < $5M 的可疑 (代码, 成员期)：{len(low)}")
        if len(low):
            print(low.to_string(index=False))
        if storage.exists("sp500_sectors"):
            sec = storage.load("sp500_sectors")
            print(f"行业标签 {len(sec)}/{len(have)} 只：", sec["source"].value_counts().to_dict())
        pit = storage.load("macro_pit").set_index("date")
        print("\n== 宏观数据（按发布滞后对齐后）最新一行 ==")
        print(pit.tail(1).T.to_string())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=STEPS, help="只运行指定步骤")
    a = ap.parse_args()
    run(a.only or STEPS)


if __name__ == "__main__":
    main()
