"""新闻 + 大模型信号流水线（P5）命令行入口。

    uv run python -m quant.llm.run_news --download --score --features
    uv run python -m quant.llm.run_news --estimate             # 只打印费用估算（不需要密钥）
    uv run python -m quant.llm.run_news --score --limit 200    # 先小批量试跑（建议第一次这样做）
    uv run python -m quant.llm.run_news --score --deep         # 再用 Opus 5.5 深度分析重要事件（仅 anthropic 后端）

步骤：
  --download  Alpaca 历史新闻 → data/news_raw.parquet（可断点续传；需要 ALPACA_API_KEY / ALPACA_SECRET_KEY）
  --score     先收回上次没收完的批次，再把没打分的新闻批处理打分 → data/news_scores.parquet。
              后端由环境变量 NEWS_LLM_PROVIDER 决定：openai（默认，gpt-6-luna，需要 OPENAI_API_KEY）
              或 anthropic（Haiku 5.5，需要 ANTHROPIC_API_KEY）。--no-wait 只提交不等待，下次运行时再收回。
              提交前做预算检查：台账已花 + 已提交未收回 + 本次预计 > NEWS_BUDGET_USD（默认 8 美元）则拒绝。
  --features  打分 → 按时点对齐的日度特征 → data/news_features_stock.parquet / news_features_market.parquet
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

log = logging.getLogger("run_news")


def missing_keys(args) -> list[str]:
    from quant.config import env

    need = []
    if args.download:
        need += ["ALPACA_API_KEY", "ALPACA_SECRET_KEY"]
    if args.score:
        from quant.llm import news_scorer as ns

        need += [ns.PROVIDER_KEYS[ns.provider()]]
    return [k for k in need if not env(k)]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="新闻 + LLM 信号流水线（P5）")
    p.add_argument("--download", action="store_true", help="下载 Alpaca 历史新闻")
    p.add_argument("--score", action="store_true", help="用大模型批处理给新闻打分（NEWS_LLM_PROVIDER 选后端）")
    p.add_argument("--features", action="store_true", help="生成日度新闻特征")
    p.add_argument("--estimate", action="store_true", help="打印全量打分的费用估算")
    p.add_argument("--start", default="2015-01-01", help="新闻起始日期")
    p.add_argument("--end", default=None, help="新闻结束日期（默认现在）")
    p.add_argument("--all-news", action="store_true", help="另外下载不按代码过滤的全部新闻（量很大）")
    p.add_argument("--limit", type=int, default=None, help="本次最多打分多少篇（试跑用）")
    p.add_argument("--deep", action="store_true", help="对 Haiku 选出的重要事件再用 Opus 5.5 打分")
    p.add_argument("--no-wait", action="store_true", help="提交批次后不等待结果")
    p.add_argument("--poll", type=float, default=60.0, help="查询批次状态的间隔（秒）")
    p.add_argument("--yes", action="store_true", help="跳过费用确认")
    return p.parse_args(argv)


def step_download(args) -> None:
    from quant.data import news

    df = news.download(start=args.start, end=args.end)
    log.info("news_raw：%d 篇，%s – %s", len(df), df["created_at"].min(), df["created_at"].max())
    if args.all_news:
        df = news.download_all(start=args.start, end=args.end)
        log.info("含全量新闻后：%d 篇", len(df))


def _confirm(todo, model: str, yes: bool) -> bool:
    """预算硬上限检查 + 人工确认。todo 可以是待打分文章表（按实际标题/摘要长度估算）或篇数。"""
    from quant.llm import news_scorer as ns

    n = len(todo) if isinstance(todo, pd.DataFrame) else int(todo)
    est, src = ns.estimate_submit_cost(todo, model)
    ok, msg = ns.budget_check(est, ns.model_provider(model))
    print(f"即将用 {model} 批处理打分 {n:,} 篇，预计 ${est:,.4f}（{src}）。{msg}")
    if not ok:
        print("⛔ 超出预算上限，已拒绝。请用 --limit 减少篇数，或设置 NEWS_BUDGET_USD。")
        return False
    if yes:
        return True
    try:
        return input("继续？[y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def collect_pending(args, clients: dict) -> None:
    """先收回上次中断时没收完的批次（两个后端都收；缺对应密钥的跳过）。"""
    from quant.llm import news_scorer as ns
    from quant.llm import openai_scorer as oa

    for bid in ns.pending_batches():
        prov = ns.batch_provider(bid)
        if prov not in clients:
            if not ns.have_key(prov):
                log.warning("批次 %s 属于 %s，但缺少 %s，暂不收回", bid, prov, ns.PROVIDER_KEYS[prov])
                continue
            clients[prov] = oa.make_client() if prov == "openai" else ns.make_client()
        client = clients[prov]
        if args.no_wait:
            done = oa.is_done(bid, client) if prov == "openai" else \
                client.messages.batches.retrieve(bid).processing_status == "ended"
            if not done:
                log.info("批次 %s 仍在处理中，跳过", bid)
                continue
        if prov == "openai":
            oa.poll_and_collect(bid, client, poll_interval=args.poll)
        else:
            ns.poll_and_collect(bid, client, poll_interval=args.poll)


def _score_openai(todo: pd.DataFrame, client, args) -> None:
    """OpenAI：按 50,000 条 / 200 MB / 排队 token 上限切成多个批次，逐个提交（等上一个结束再交下一个，
    避免同时排队超过账户上限）。--no-wait 时只在没有排队中的 OpenAI 批次时提交一个。"""
    from quant.llm import news_scorer as ns
    from quant.llm import openai_scorer as oa

    est, _ = ns.estimate_submit_cost(todo, oa.MODEL)
    per_article = est / max(len(todo), 1)
    reqs, meta = oa.prepare(todo)
    chunks = oa.chunk_requests(reqs)
    log.info("%s：%d 篇，分 %d 个批次", oa.MODEL, len(reqs), len(chunks))
    for chunk in chunks:
        if ns.pending_batches("openai"):
            log.info("还有排队中的 OpenAI 批次，剩下的下次运行再提交")
            break
        bid = oa.submit_chunk(chunk, meta, client, est_cost_per_article=per_article)
        if args.no_wait:
            continue
        oa.poll_and_collect(bid, client, poll_interval=args.poll)


def step_score(args) -> None:
    from quant.data import news
    from quant.llm import news_scorer as ns
    from quant.llm import openai_scorer as oa

    prov = ns.provider()
    clients = {prov: oa.make_client() if prov == "openai" else ns.make_client()}
    collect_pending(args, clients)
    client = clients[prov]

    arts = news.load()
    arts = arts[arts["created_at"] >= pd.Timestamp(args.start, tz="UTC")]
    screen = ns.SCREEN_MODELS[prov]
    jobs = [(screen, ns.articles_to_score(arts, screen))]
    if args.deep:
        if prov == "anthropic":
            deep_ids = ns.select_for_deep(ns.load_scores())
            jobs.append((ns.OPUS_MODEL, ns.articles_to_score(arts[arts["id"].isin(deep_ids)], ns.OPUS_MODEL)))
        else:
            log.warning("--deep（Opus 深度分析）只在 NEWS_LLM_PROVIDER=anthropic 时可用，已跳过")
    for model, todo in jobs:
        if args.limit:
            todo = todo.head(args.limit)
        if todo.empty:
            log.info("%s：没有需要打分的新闻", model)
            continue
        if not _confirm(todo, model, args.yes):
            log.info("已取消")
            continue
        if prov == "openai":
            _score_openai(todo, client, args)
            continue
        ids = ns.submit_batch(todo, client, model)
        if not args.no_wait:
            for bid in ids:
                ns.poll_and_collect(bid, client, poll_interval=args.poll)


def step_features() -> None:
    from quant.features import news_features

    stock, market = news_features.build()
    log.info("news_features_stock：%d 行；news_features_market：%d 行", len(stock), len(market))


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not (args.download or args.score or args.features or args.estimate):
        print("请至少指定一个步骤：--download / --score / --features / --estimate（见 --help）")
        return 2
    try:
        miss = missing_keys(args)
        if args.estimate:
            from quant.llm import news_scorer as ns

            ns.provider()
    except ValueError as e:   # NEWS_LLM_PROVIDER 写错
        print(f"无法运行：{e}")
        return 1
    if miss:
        print("无法运行：缺少以下密钥 —— " + ", ".join(miss) + "\n"
              "请把它们写入项目根目录的 .env（参考 .env.example；OpenAI 密钥可运行 scripts/set_openai_key.sh），"
              "然后重新运行。\n"
              "（--features 和 --estimate 不需要密钥。）")
        return 1
    if args.estimate:
        from quant.data import storage
        from quant.llm import news_scorer as ns

        n = len(storage.load("news_raw")) if storage.exists("news_raw") else 1_500_000
        src = "news_raw.parquet 实际篇数" if storage.exists("news_raw") else "假设篇数（还没下载新闻）"
        print(f"按 {src} {n:,} 篇估算：")
        ns.print_estimate(n)
    if args.download:
        step_download(args)
    if args.score:
        step_score(args)
    if args.features:
        step_features()
    return 0


if __name__ == "__main__":
    sys.exit(main())
