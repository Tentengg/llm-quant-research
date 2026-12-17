"""SEC EDGAR 公司财务数据（XBRL companyfacts，免费，2009 年起较完整）。

请求头必须注明联系方式：在项目 .env 里设置 SEC_USER_AGENT="名称 邮箱"（由用户本人填写）。

时点规则（防未来函数）：
- 每个数值都带"申报日期"（filed）；只从申报日之后的第一个交易日起使用。
- 同一期间被多次申报（修订/重述）时，只保留**最早**申报的那次数值——当时市场看到的就是它。

    uv run python -m quant.data.fundamentals
"""
from __future__ import annotations

import logging
import time

import pandas as pd
import requests

from quant.config import env
from quant.data import storage

log = logging.getLogger(__name__)
NAME = "fundamentals_raw"
TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# 需要的 XBRL 标签。同一概念有多个标签（不同年份/公司用法不同），按顺序取第一个有值的
FLOW_TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "op_income": ["OperatingIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
}
INSTANT_TAGS = {
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
}
SHARE_TAGS = {
    "shares": [("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding")],
}
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "40-F"}


def user_agent() -> str:
    ua = env("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError('未设置 SEC_USER_AGENT。请在项目 .env 里加一行：SEC_USER_AGENT="名称 你的邮箱"')
    return ua


def _get(url: str) -> requests.Response:
    for attempt in range(4):
        r = requests.get(url, headers={"User-Agent": user_agent(), "Accept-Encoding": "gzip"}, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        return r
    return r


def cik_map() -> dict[str, int]:
    r = _get(TICKER_URL)
    r.raise_for_status()
    out = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in r.json().values()}
    if storage.exists("sp500_current_info"):  # 维基百科的 CIK 作为补充
        cur = storage.load("sp500_current_info")
        for t, c in zip(cur["ticker"], cur["cik"]):
            if pd.notna(c):
                out.setdefault(t, int(c))
    return out


def extract(facts: dict, ticker: str, cik: int) -> pd.DataFrame:
    """从 companyfacts JSON 抽出需要的标签，统一成长表。"""
    rows = []
    tax = facts.get("facts", {})

    def take(ns: str, tag: str, concept: str, kind: str):
        units = tax.get(ns, {}).get(tag, {}).get("units", {})
        for unit, items in units.items():
            if unit not in ("USD", "shares"):
                continue
            for it in items:
                if it.get("form") not in FORMS or it.get("filed") is None:
                    continue
                rows.append((ticker, cik, concept, kind, tag, it.get("start"), it["end"], float(it["val"]),
                             it["filed"], it["form"]))

    for concept, tags in FLOW_TAGS.items():
        for tag in tags:
            take("us-gaap", tag, concept, "flow")
    for concept, tags in INSTANT_TAGS.items():
        for tag in tags:
            take("us-gaap", tag, concept, "instant")
    for concept, pairs in SHARE_TAGS.items():
        for ns, tag in pairs:
            take(ns, tag, concept, "instant")
    df = pd.DataFrame(rows, columns=["ticker", "cik", "concept", "kind", "tag", "start", "end", "val", "filed", "form"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


def build(tickers: list[str], pause: float = 0.15) -> pd.DataFrame:
    have = storage.load(NAME) if storage.exists(NAME) else pd.DataFrame(columns=["ticker"])
    done = set(have["ticker"].unique())
    cmap = cik_map()
    frames, no_cik, failed = [have], [], []
    todo = [t for t in tickers if t not in done]
    for i, t in enumerate(todo, 1):
        cik = cmap.get(t)
        if cik is None:
            no_cik.append(t)
            continue
        try:
            r = _get(FACTS_URL.format(cik=cik))
            if r.status_code == 200:
                frames.append(extract(r.json(), t, cik))
            else:
                failed.append((t, r.status_code))
        except Exception as e:
            failed.append((t, str(e)[:80]))
        time.sleep(pause)
        if i % 100 == 0:
            storage.save(pd.concat(frames, ignore_index=True), NAME)
            log.info("SEC 进度 %d/%d", i, len(todo))
    out = pd.concat(frames, ignore_index=True)
    storage.save(out, NAME)
    log.info("SEC 财务数据：%d 只，%d 条；无 CIK %d 只（多为已退市），失败 %d 只",
             out["ticker"].nunique(), len(out), len(no_cik), len(failed))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    tickers = sorted(storage.load("prices_stocks")["ticker"].unique())
    build(tickers)


if __name__ == "__main__":
    main()
