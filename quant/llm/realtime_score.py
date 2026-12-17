"""用实时接口（原价，快）给历史新闻打分；与批处理写入同一张 news_scores 表，结果格式完全相同。

    uv run python -m quant.llm.realtime_score              # 先打 2026-06-01 以后（干净检验期），再打之前
    uv run python -m quant.llm.realtime_score --limit 500  # 试跑

- 只打"和我们股票池有关"的新闻（symbols 里至少有一只在个股行情库/标普成分里）。
- 每 chunk 篇保存一次、记一次花费，可随时中断后接着跑（已打过的自动跳过）。
- 每个 chunk 提交前检查预算：已花 + 本 chunk 预计 > 上限（默认 $8）就停止。
"""
from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from quant.data import news, storage
from quant.llm import news_scorer as ns
from quant.llm import openai_scorer as oa

log = logging.getLogger("realtime_score")
CLEAN_START = pd.Timestamp("2026-06-01", tz="UTC")


def relevant_articles(which: str = "sp500") -> pd.DataFrame:
    """sp500：和个股行情库/标普成分有关的新闻；smallcap：流动性合格的中小盘（data/smallcap_eligible.parquet）。"""
    arts = news.load()
    if which == "smallcap":
        universe = set(storage.load("smallcap_eligible")["ticker"])
        arts = arts[arts["created_at"] >= pd.Timestamp("2026-04-29", tz="UTC")]
    else:
        universe = set(storage.load("prices_stocks")["ticker"].unique()) | set(storage.load("sp500_current_info")["ticker"])
    has = arts["symbols"].apply(lambda s: s is not None and any(str(t).upper().replace(".", "-") in universe for t in s))
    return arts[has]


def call(client, req: dict) -> dict:
    """一条实时请求 → 批处理输出文件同格式的一行（交给 openai_scorer.collect_results 统一解析）。"""
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(**req["body"])
            return {"custom_id": req["custom_id"], "response": {"status_code": 200, "body": resp.model_dump()}}
        except Exception as e:  # SDK 已对 429/5xx 自动重试；这里再兜底退避
            code = getattr(e, "status_code", None)
            if code in (400, 401, 403, 404, 422) or attempt == 4:
                return {"custom_id": req["custom_id"],
                        "response": {"status_code": code or 0, "body": {"error": {"code": type(e).__name__,
                                                                                    "message": str(e)[:200]}}}}
            time.sleep(2 * (attempt + 1))


def score(universe: str = "sp500", limit: int | None = None, workers: int = 12, chunk: int = 1000,
          since: pd.Timestamp | None = None) -> int:
    """给还没打分的相关新闻打分（干净期优先、由近及远），受 NEWS_BUDGET_USD 上限约束。返回成功篇数。"""
    arts = relevant_articles(universe)
    if since is not None:
        arts = arts[arts["created_at"] >= since]
    todo = ns.articles_to_score(arts, ns.OPENAI_MODEL)
    todo = todo.assign(_clean=todo["created_at"] >= CLEAN_START).sort_values(["_clean", "created_at"],
                                                                            ascending=[False, False])
    if limit:
        todo = todo.head(limit)
    log.info("待打分 %d 篇（其中干净检验期 %d 篇，优先处理）", len(todo), int(todo["_clean"].sum()))
    if todo.empty:
        return 0
    client = oa.make_client()
    cap = ns.budget_usd()
    per = ns.cost_per_article(ns.OPENAI_MODEL) or 0.00006
    per_sync = per * 2 if per < 0.00004 else per   # 台账里若是批处理单价，实时价按 2 倍估
    done = 0
    for i in range(0, len(todo), chunk):
        part = todo.iloc[i:i + chunk]
        est = per_sync * len(part) * 1.3
        spent = ns.spent_usd()
        if spent + est > cap:
            log.warning("预算即将超限：已花 $%.4f + 本批预计 $%.4f > 上限 $%.2f，停止", spent, est, cap)
            break
        reqs, meta = oa.prepare(part)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            lines = list(ex.map(lambda r: call(client, r), reqs))
        scores, fails, usage = oa.collect_results(lines, meta, batch_id=f"rt-{part['id'].iloc[0]}")
        ns.save_scores(scores)
        ns.save_failures(fails)
        cost = ns.usage_cost(usage, ns.OPENAI_MODEL, batch=False)
        n_ok = int(scores["id"].nunique()) if len(scores) else 0
        ns.record_spend(f"rt-{part['id'].iloc[0]}", ns.OPENAI_MODEL, usage, cost, n_articles=n_ok)
        done += n_ok
        if n_ok:
            per_sync = cost / n_ok
        log.info("进度 %d/%d：本批成功 %d、失败 %d，本批 $%.4f，累计已花 $%.4f（缓存命中 %.0f%%）",
                 i + len(part), len(todo), n_ok, len(fails), cost, ns.spent_usd(),
                 100 * usage.get("cached_tokens", 0) / max(1, usage.get("prompt_tokens", 1)))
    log.info("完成：本次成功打分 %d 篇；累计已花 $%.4f", done, ns.spent_usd())
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--universe", choices=["sp500", "smallcap"], default="sp500")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    score(a.universe, a.limit, a.workers, a.chunk)


if __name__ == "__main__":
    main()
