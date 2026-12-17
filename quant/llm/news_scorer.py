"""Claude 新闻结构化抽取（只抽事实，不预测股价）。

- 全量初筛：Claude Haiku 5.5（claude-haiku-5-5），历史新闻走 Message Batches API（五折），effort=low。
- 深度分析：Claude Opus 5.5（claude-opus-5-5），只用于重要事件（select_for_deep 选出），同一个输出结构。
- 结构化输出：output_config.format = json_schema（由 Pydantic 模型 NewsScore 经 anthropic.transform_schema 生成）；
  实时单条用 client.messages.parse(output_format=NewsScore)，两条路径的 schema 完全相同。
- 提示缓存：固定不变的长系统提示放在 system 里并打 cache_control 断点（不含任何时间戳/随机值）；
  每条新闻只出现在 user 消息里（断点之后）。批处理里的缓存命中是尽力而为。
- 历史新闻在送入模型之前先匿名化（quant.llm.anonymize），减少模型认出事件、回忆结局的未来函数。
- 结果（批处理结果顺序任意）一律按 custom_id 对回文章；存到 data/news_scores.parquet，
  每行 = (文章 id, 模型, 代码)。代码 "__MARKET__" 那一行是该新闻对美国整体经济/市场的影响。
- 后端选择：环境变量 NEWS_LLM_PROVIDER = openai（默认，gpt-6-luna，见 quant.llm.openai_scorer）或 anthropic（本文件）。
  两个后端共用 SYSTEM_PROMPT、NewsScore 字段、custom_id 规则、存储、待处理批次标记、花费台账与预算上限。
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from quant.config import data_dir, env
from quant.llm.anonymize import Anonymizer, default_anonymizer

log = logging.getLogger(__name__)

HAIKU_MODEL = "claude-haiku-5-5"
OPUS_MODEL = "claude-opus-5-5"
OPENAI_MODEL = "gpt-6-luna"
PROVIDERS = ("openai", "anthropic")
PROVIDER_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
SCREEN_MODELS = {"openai": OPENAI_MODEL, "anthropic": HAIKU_MODEL}   # 每个后端的全量初筛模型
# 同一篇文章有多个模型的打分时，特征只用排名最靠前的那个（Opus 深度分析 > gpt-6-luna > Haiku）
MODEL_RANK = {OPUS_MODEL: 0, OPENAI_MODEL: 1, HAIKU_MODEL: 2}
MARKET = "__MARKET__"
SCORES_NAME = "news_scores"
FAILURES_NAME = "news_score_failures"

EVENT_TYPES = ("earnings", "guidance", "m_and_a", "analyst_rating", "regulatory_legal", "product",
               "management_change", "capital_return", "macro_policy", "geopolitical", "other")
HORIZONS = ("intraday", "days", "weeks", "months")

# 每个模型的请求参数。不能传 temperature/top_p/budget_tokens/prefill。
# Haiku 5.5：按技能文档，effort 为 high 及以下时允许关闭思考。这里是带 JSON schema 约束的纯事实抽取，
# 不需要推理链，关闭思考可把输出 token（主要成本）降到约 1/4。预算只有约 10 美元，所以这样设置。
# Opus 5.5：思考始终开启，不能关闭，用 effort 控制深度（默认 medium）。
MODEL_PARAMS: dict[str, dict[str, Any]] = {
    HAIKU_MODEL: {"max_tokens": 700, "effort": "low", "thinking": {"type": "disabled"}},
    OPUS_MODEL: {"max_tokens": 8000, "effort": "medium"},
}

# 价格（美元 / 百万 token），来自 claude-api 技能文档的价格表。批处理再打五折（含缓存读写）。
# 缓存写入 = 1.25×输入价（5 分钟 TTL）；缓存读取 Haiku 5.5 = 0.1×，Opus 5.5 = 0.05×。
# OpenAI gpt-6-luna：官方模型页/价格页（短上下文 ≤272K），标准价与批处理价分别列出（批处理 = 标准价五折）。
# cached_input = 命中缓存的输入；cache_write = 写入缓存的输入（30 分钟，1.25×）。
PRICING = {
    HAIKU_MODEL: {"provider": "anthropic", "input": 0.10, "output": 0.50, "cache_read_mult": 0.10},
    OPUS_MODEL: {"provider": "anthropic", "input": 4.00, "output": 20.00, "cache_read_mult": 0.05},
    OPENAI_MODEL: {"provider": "openai",
                   "standard": {"input": 0.10, "cached_input": 0.01, "cache_write": 0.125, "output": 0.50},
                   "batch": {"input": 0.05, "cached_input": 0.005, "cache_write": 0.0625, "output": 0.25}},
}
CACHE_WRITE_MULT = 1.25
BATCH_DISCOUNT = 0.5
MAX_BATCH_REQUESTS = 100_000
MAX_BATCH_BYTES = 200 * 1024 * 1024   # API 上限 256 MB，留余量


def provider() -> str:
    """当前打分后端：环境变量 NEWS_LLM_PROVIDER（openai 默认 / anthropic）。"""
    p = (env("NEWS_LLM_PROVIDER") or "openai").strip().lower()
    if p not in PROVIDERS:
        raise ValueError(f"NEWS_LLM_PROVIDER={p!r} 无效，只能是 openai 或 anthropic")
    return p


def model_provider(model: str) -> str:
    return PRICING[model]["provider"] if model in PRICING else "anthropic"


# ---------------------------------------------------------------------------
# 输出结构
# ---------------------------------------------------------------------------
class CompanyImpact(BaseModel):
    label: str = Field(description='Placeholder of the company exactly as written in the text, e.g. "Company A".')
    direction: Literal[-2, -1, 0, 1, 2] = Field(
        description="Fundamental impact of the reported facts on this company: -2 clearly negative ... +2 clearly positive.")
    magnitude: Literal[0, 1, 2, 3] = Field(description="Size of the event for this company: 0 none, 1 minor, 2 material, 3 major.")
    surprise: Literal[0, 1, 2, 3] = Field(description="How unexpected the news is: 0 expected/scheduled routine ... 3 shock.")
    relevance: float = Field(description="0 to 1. 1 = the company is the main subject; 0.1 = passing mention.")


class NewsScore(BaseModel):
    event_type: Literal[EVENT_TYPES]  # type: ignore[valid-type]
    horizon: Literal[HORIZONS]  # type: ignore[valid-type]
    confidence: float = Field(description="0 to 1. How confident you are in this extraction given the text.")
    market_direction: Literal[-2, -1, 0, 1, 2] = Field(
        description="Implication of the reported facts for the US economy / broad US equity market; 0 if none.")
    market_magnitude: Literal[0, 1, 2, 3] = Field(description="Size of the event for the broad US market: 0 none ... 3 major.")
    market_surprise: Literal[0, 1, 2, 3] = Field(description="How unexpected the news is at the market level.")
    companies: list[CompanyImpact] = Field(description="One entry per company placeholder that the news is about (max 6).")


def output_schema() -> dict:
    """批处理里用的 json_schema（与 messages.parse(output_format=NewsScore) 生成的完全一致）。"""
    from anthropic import transform_schema

    return transform_schema(NewsScore)


SYSTEM_PROMPT = """You extract facts from one anonymized financial news item (headline + short summary) into the given JSON schema, consistently across items.

Companies are shown as placeholders ("Company A"); names, dates and years are masked. Do not guess real identities or use memory of later events; judge only what the text states at publication.

Extract facts only. Never forecast prices or market reactions. "direction" = whether the development is fundamentally good or bad for the company (or for the US economy), not where the stock goes.

event_type: earnings (results vs estimates) | guidance (outlook changes) | m_and_a | analyst_rating (about the rated company) | regulatory_legal | product (launches, contracts, trials, partnerships) | management_change | capital_return (dividends, buybacks, offerings) | macro_policy (central banks, economic data, fiscal, tariffs) | geopolitical (war, sanctions, elections, pandemics, disasters) | other (recaps, mover lists, commentary).
companies: only placeholders the item is about, most relevant first, max 6; empty for pure macro items. direction -2..+2; magnitude 0 none/recap, 1 minor, 2 material, 3 major; surprise 0 expected .. 3 shock (cues: beats, misses, unexpectedly, abruptly); relevance 1 main subject, 0.5 one of several, 0.1 passing mention.
market_*: same scales for the broad US economy/market; 0,0,0 for ordinary company news.
horizon: how long it matters for fundamentals. confidence: lower for vague, speculative ("reportedly"), or recap items.
Routine product launches, partnerships, store openings or marketing announcements with no stated financial impact: direction 0 and magnitude at most 1 (use +/-1 only when the text states a material benefit or harm).
When unsure: direction 0, lower magnitude, lower confidence.

Examples (abbreviated):
- "Company A Q3 EPS $1.42 beats $1.30 estimate; raises FY guidance" -> earnings; A: direction 2, magnitude 2, surprise 2, relevance 1; market 0,0,0; horizon weeks.
- "Analyst at Company B downgrades Company A to Sell" -> analyst_rating; A: direction -1, magnitude 1, surprise 1, relevance 1; B is the broker: omit it.
- "Fed unexpectedly raises rates 50bp, signals more hikes" -> macro_policy; companies empty; market direction -2, magnitude 3, surprise 3; horizon months.
- "Stocks moving in Tuesday's pre-market session: Company A, Company B, Company C" -> other; each company direction 0, magnitude 0, relevance 0.1; low confidence.
- "Company A to acquire Company B for $12B in cash" -> m_and_a; A: direction 0, magnitude 3, surprise 2, relevance 1; B: direction 2, magnitude 3, surprise 3, relevance 1."""


# ---------------------------------------------------------------------------
# 请求构造
# ---------------------------------------------------------------------------
def user_message(anon_headline: str, anon_summary: str, labels: Iterable[str]) -> str:
    labs = ", ".join(labels) or "none"
    summary = anon_summary or "(no summary)"
    return (f"Company placeholders in this item: {labs}\n"
            f"Headline: {anon_headline}\n"
            f"Summary: {summary}")


def request_params(user_text: str, model: str = HAIKU_MODEL) -> dict:
    """单条请求的 Messages API 参数（MessageCreateParamsNonStreaming 结构）。系统提示在前且固定 → 可缓存。"""
    mp = MODEL_PARAMS[model]
    return {
        "model": model,
        "max_tokens": mp["max_tokens"],
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user_text}],
        "output_config": {"effort": mp["effort"], "format": {"type": "json_schema", "schema": output_schema()}},
        **({"thinking": mp["thinking"]} if "thinking" in mp else {}),
    }


def custom_id_for(article_id: int) -> str:
    return f"n{int(article_id)}"   # 必须满足 ^[a-zA-Z0-9_-]{1,64}$


def article_id_from(custom_id: str) -> int:
    return int(custom_id[1:])


def prepare(articles: pd.DataFrame, model: str = HAIKU_MODEL,
            anonymizer: Anonymizer | None = None) -> tuple[list[dict], pd.DataFrame]:
    """文章 → (批处理请求列表, 元数据表 custom_id/id/created_at/label_map)。label_map 用来把 "Company A" 还原成代码。"""
    an = anonymizer or default_anonymizer()
    reqs, meta = [], []
    for row in articles.drop_duplicates("id").itertuples(index=False):
        a = an.anonymize(row.headline, row.summary, list(row.symbols) if row.symbols is not None else [])
        cid = custom_id_for(row.id)
        reqs.append({"custom_id": cid,
                     "params": request_params(user_message(a.headline, a.summary, a.label_to_ticker), model)})
        meta.append({"custom_id": cid, "id": int(row.id), "created_at": row.created_at,
                     "label_map": json.dumps(a.label_to_ticker, sort_keys=True)})
    return reqs, pd.DataFrame(meta, columns=["custom_id", "id", "created_at", "label_map"])


def build_batch_requests(articles: pd.DataFrame, model: str = HAIKU_MODEL,
                         anonymizer: Anonymizer | None = None) -> list[dict]:
    """文章 → Message Batches API 的 requests 列表（每项 {custom_id, params}）。"""
    return prepare(articles, model, anonymizer)[0]


def chunk_requests(reqs: list[dict], max_n: int = MAX_BATCH_REQUESTS, max_bytes: int = MAX_BATCH_BYTES) -> list[list[dict]]:
    """按条数和字节数切成多个批次（单个批次上限 10 万条 / 256 MB）。"""
    chunks, cur, size = [], [], 0
    for r in reqs:
        b = len(json.dumps(r).encode())
        if cur and (len(cur) >= max_n or size + b > max_bytes):
            chunks.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += b
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------------------
# 客户端与批处理
# ---------------------------------------------------------------------------
def have_key(prov: str = "anthropic") -> bool:
    return bool(env(PROVIDER_KEYS[prov]))


def make_client():
    if not have_key():
        raise RuntimeError("缺少 ANTHROPIC_API_KEY：请写入项目根目录的 .env 后再给新闻打分。")
    import anthropic

    return anthropic.Anthropic(api_key=env("ANTHROPIC_API_KEY"), max_retries=5)


def batches_dir() -> Path:
    p = data_dir() / "news_batches"
    p.mkdir(parents=True, exist_ok=True)
    return p


def submit_batch(articles: pd.DataFrame, client=None, model: str = HAIKU_MODEL,
                 anonymizer: Anonymizer | None = None) -> list[str]:
    """提交一个或多个批次，返回 batch id 列表。每个批次的元数据存 data/news_batches/<batch_id>.parquet，
    用于中断后恢复（pending_batches）和把结果对回文章。"""
    client = client or make_client()
    reqs, meta = prepare(articles, model, anonymizer)
    ids = []
    for chunk in chunk_requests(reqs):
        batch = client.messages.batches.create(requests=chunk)
        cids = {r["custom_id"] for r in chunk}
        m = meta[meta["custom_id"].isin(cids)].assign(model=model, batch_id=batch.id)
        m.to_parquet(batches_dir() / f"{batch.id}.parquet", index=False)
        log.info("已提交批次 %s：%d 条（%s）", batch.id, len(chunk), model)
        ids.append(batch.id)
    return ids


def pending_batches(prov: str | None = None) -> list[str]:
    """还没收回的批次（data/news_batches/<batch_id>.parquet）。prov 给定时只返回该后端的批次。"""
    ids = sorted(p.stem for p in batches_dir().glob("*.parquet"))
    return [b for b in ids if prov is None or batch_provider(b) == prov]


def batch_meta(batch_id: str) -> pd.DataFrame:
    return pd.read_parquet(batches_dir() / f"{batch_id}.parquet")


def batch_provider(batch_id: str) -> str:
    """待处理批次属于哪个后端（旧的 Anthropic 元数据没有 provider 列）。"""
    m = batch_meta(batch_id)
    if "provider" in m and len(m):
        return str(m["provider"].iloc[0])
    if "model" in m and len(m):
        return model_provider(str(m["model"].iloc[0]))
    return "anthropic"


def pending_cost_usd(prov: str | None = None) -> float:
    """已提交、还没收回（所以还没进台账）的批次的预计费用；提交时写在元数据的 est_cost_usd 列（每行一篇）。"""
    total = 0.0
    for bid in pending_batches(prov):
        m = batch_meta(bid)
        if "est_cost_usd" in m:
            total += float(m["est_cost_usd"].sum())
    return total


def _error_info(result) -> tuple[str, bool, str]:
    """批处理单条结果 → (状态, 是否可重试, 说明)。"""
    rtype = result.type
    if rtype == "errored":
        err = getattr(result.error, "error", None)
        etype = getattr(err, "type", None) or getattr(result.error, "type", "unknown")
        msg = getattr(err, "message", "") or ""
        retryable = etype not in ("invalid_request_error", "invalid_request", "authentication_error",
                                  "permission_error", "not_found_error")
        return f"errored:{etype}", retryable, msg
    if rtype in ("expired", "canceled"):
        return rtype, True, ""
    return rtype, True, ""


def parse_message(msg) -> tuple[NewsScore | None, str, str]:
    """成功返回的 Message → (NewsScore 或 None, 状态, 说明)。按 type 读内容块（Haiku 5.5 可能先返回 thinking 块）。"""
    if msg.stop_reason == "refusal":
        det = getattr(msg, "stop_details", None)
        return None, "refusal", str(getattr(det, "category", "") or "")
    if msg.stop_reason == "max_tokens":
        return None, "max_tokens", ""
    text = next((b.text for b in msg.content if getattr(b, "type", None) == "text"), None)
    if text is None:
        return None, "no_text", ""
    return parse_score_json(text)


def parse_score_json(text: str) -> tuple[NewsScore | None, str, str]:
    """模型输出的 JSON 文本 → (NewsScore 或 None, "ok"/"bad_json", 说明)。两个后端共用（含 0–1 截断）。"""
    try:
        data = json.loads(text)
        data["confidence"] = _clip01(data.get("confidence"))
        for c in data.get("companies") or []:
            c["relevance"] = _clip01(c.get("relevance"))
        return NewsScore.model_validate(data), "ok", ""
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        return None, "bad_json", str(e)[:300]


def _clip01(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(v) else min(1.0, max(0.0, v))


SCORE_COLUMNS = ["id", "model", "ticker", "label", "created_at", "event_type", "direction", "magnitude", "surprise",
                 "relevance", "horizon", "confidence", "batch_id"]


def score_to_rows(score: NewsScore, article_id: int, created_at, label_map: dict[str, str], model: str,
                  batch_id: str = "") -> list[dict]:
    base = {"id": int(article_id), "model": model, "created_at": created_at, "event_type": score.event_type,
            "horizon": score.horizon, "confidence": float(score.confidence), "batch_id": batch_id}
    rows = [{**base, "ticker": MARKET, "label": "market", "direction": int(score.market_direction),
             "magnitude": int(score.market_magnitude), "surprise": int(score.market_surprise), "relevance": 1.0}]
    seen = set()
    for c in score.companies:
        t = label_map.get(c.label.strip())
        if t is None or t in seen:   # 模型写出了不存在的占位符 → 丢弃
            continue
        seen.add(t)
        rows.append({**base, "ticker": t, "label": c.label.strip(), "direction": int(c.direction),
                     "magnitude": int(c.magnitude), "surprise": int(c.surprise), "relevance": float(c.relevance)})
    return rows


def collect_results(results: Iterable, meta: pd.DataFrame, model: str, batch_id: str = "") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """批处理结果（任意顺序）→ (打分行, 失败行, 用量统计)。只信 custom_id，不信顺序。"""
    by_cid = meta.set_index("custom_id")
    rows, fails = [], []
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    for res in results:
        cid = res.custom_id
        if cid not in by_cid.index:
            log.warning("未知的 custom_id：%s", cid)
            continue
        m = by_cid.loc[cid]
        aid = int(m["id"])
        r = res.result
        if r.type != "succeeded":
            status, retryable, detail = _error_info(r)
            fails.append({"id": aid, "model": model, "status": status, "retryable": retryable,
                          "detail": detail, "batch_id": batch_id})
            continue
        msg = r.message
        u = msg.usage
        for k in usage:
            usage[k] += int(getattr(u, k, 0) or 0)
        score, status, detail = parse_message(msg)
        if score is None:
            fails.append({"id": aid, "model": model, "status": status, "retryable": status in ("max_tokens", "bad_json"),
                          "detail": detail, "batch_id": batch_id})
            continue
        rows += score_to_rows(score, aid, m["created_at"], json.loads(m["label_map"]), model, batch_id)
    scores = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    failures = pd.DataFrame(fails, columns=["id", "model", "status", "retryable", "detail", "batch_id"])
    return scores, failures, usage


def poll_and_collect(batch_id: str, client=None, poll_interval: float = 60.0, timeout: float = 26 * 3600,
                     sleep: Callable[[float], None] = time.sleep, save: bool = True) -> pd.DataFrame:
    """等批次结束 → 取回结果 → 写入 news_scores / news_score_failures → 删除待处理标记。返回本批次的打分行。"""
    import anthropic

    client = client or make_client()
    meta_path = batches_dir() / f"{batch_id}.parquet"
    meta = pd.read_parquet(meta_path)
    model = str(meta["model"].iloc[0]) if "model" in meta and len(meta) else HAIKU_MODEL
    waited = 0.0
    while True:
        try:
            batch = client.messages.batches.retrieve(batch_id)
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
            log.warning("查询批次 %s 失败（%s），稍后重试", batch_id, type(e).__name__)
            batch = None
        if batch is not None and batch.processing_status == "ended":
            break
        if waited >= timeout:
            raise TimeoutError(f"批次 {batch_id} 在 {timeout/3600:.0f} 小时内没有结束")
        if batch is not None:
            c = batch.request_counts
            log.info("批次 %s：%s，处理中 %d，成功 %d，失败 %d", batch_id, batch.processing_status,
                     c.processing, c.succeeded, c.errored)
        sleep(poll_interval)
        waited += poll_interval

    scores, failures, usage = collect_results(client.messages.batches.results(batch_id), meta, model, batch_id)
    cost = usage_cost(usage, model, batch=True)
    log.info("批次 %s：成功 %d 篇，失败 %d 篇，用量 %s，实际费用约 $%.4f", batch_id, scores["id"].nunique(),
             len(failures), usage, cost)
    record_spend(batch_id, model, usage, cost, n_articles=int(scores["id"].nunique()) if len(scores) else 0)
    if save:
        save_scores(scores)
        save_failures(failures)
        meta_path.unlink(missing_ok=True)
    return scores


# ---------------------------------------------------------------------------
# 存储
# ---------------------------------------------------------------------------
def load_scores() -> pd.DataFrame:
    from quant.data import storage

    if not storage.exists(SCORES_NAME):
        return pd.DataFrame(columns=SCORE_COLUMNS)
    return storage.load(SCORES_NAME)


def save_scores(new: pd.DataFrame) -> pd.DataFrame:
    """合并进 news_scores.parquet；同一 (id, model) 以新结果为准。"""
    from quant.data import storage

    if new.empty:
        return load_scores()
    old = load_scores()
    if len(old):
        key_new = set(zip(new["id"], new["model"]))
        old = old[[k not in key_new for k in zip(old["id"], old["model"])]]
        out = pd.concat([old, new], ignore_index=True)
    else:
        out = new.copy()
    out["created_at"] = pd.to_datetime(out["created_at"], utc=True)
    out = out.sort_values(["created_at", "id", "model", "ticker"]).reset_index(drop=True)
    storage.save(out[SCORE_COLUMNS], SCORES_NAME)
    return out


def load_failures() -> pd.DataFrame:
    from quant.data import storage

    if not storage.exists(FAILURES_NAME):
        return pd.DataFrame(columns=["id", "model", "status", "retryable", "detail", "batch_id"])
    return storage.load(FAILURES_NAME)


def save_failures(new: pd.DataFrame) -> None:
    from quant.data import storage

    if new.empty:
        return
    out = pd.concat([load_failures(), new], ignore_index=True).drop_duplicates(["id", "model"], keep="last")
    storage.save(out, FAILURES_NAME)


def articles_to_score(articles: pd.DataFrame, model: str = HAIKU_MODEL, max_attempts: int = 3) -> pd.DataFrame:
    """还没打过分、不在待处理批次里、也没有不可重试错误的文章。"""
    scores = load_scores()
    done = set(scores.loc[scores["model"] == model, "id"]) if len(scores) else set()
    pending = set()
    for bid in pending_batches():
        m = pd.read_parquet(batches_dir() / f"{bid}.parquet")
        if "model" not in m or (m["model"] == model).all():
            pending |= set(m["id"])
    f = load_failures()
    bad = set(f.loc[(f["model"] == model) & (~f["retryable"].astype(bool)), "id"]) if len(f) else set()
    skip = done | pending | bad
    return articles[~articles["id"].isin(skip)]


# ---------------------------------------------------------------------------
# 实时单条
# ---------------------------------------------------------------------------
def score_one(article: dict | pd.Series, client=None, model: str = HAIKU_MODEL,
              anonymizer: Anonymizer | None = None, anonymize: bool = True) -> pd.DataFrame:
    """同步打分一条新闻（实盘用）。实盘新闻在模型训练截止之后，可以 anonymize=False 保留原文。
    返回与 news_scores 相同列的 DataFrame；失败时返回空表并记日志。"""
    import anthropic

    client = client or make_client()
    a = dict(article)
    syms = list(a.get("symbols") or [])
    if anonymize:
        an = (anonymizer or default_anonymizer()).anonymize(a.get("headline", ""), a.get("summary", ""), syms)
        text, label_map = user_message(an.headline, an.summary, an.label_to_ticker), an.label_to_ticker
    else:
        label_map = {s.upper(): s.upper() for s in syms}
        text = user_message(a.get("headline", ""), a.get("summary", ""), label_map)
    p = request_params(text, model)
    try:
        resp = client.messages.parse(
            model=p["model"], max_tokens=p["max_tokens"], system=p["system"], messages=p["messages"],
            output_config={"effort": p["output_config"]["effort"]}, output_format=NewsScore,
            **({"thinking": p["thinking"]} if "thinking" in p else {}),
        )
    except anthropic.BadRequestError as e:
        log.error("打分请求无效：%s", e.message)
        return pd.DataFrame(columns=SCORE_COLUMNS)
    except anthropic.AuthenticationError:
        raise RuntimeError("ANTHROPIC_API_KEY 无效")
    except anthropic.RateLimitError as e:
        log.warning("限流（SDK 已自动重试）：%s", e.message)
        return pd.DataFrame(columns=SCORE_COLUMNS)
    except anthropic.APIStatusError as e:
        log.warning("API 错误 %s：%s", e.status_code, e.message)
        return pd.DataFrame(columns=SCORE_COLUMNS)
    except anthropic.APIConnectionError:
        log.warning("网络错误，打分失败")
        return pd.DataFrame(columns=SCORE_COLUMNS)
    if resp.stop_reason in ("refusal", "max_tokens") or resp.parsed_output is None:
        log.warning("文章 %s 没有得到结构化结果（stop_reason=%s）", a.get("id"), resp.stop_reason)
        return pd.DataFrame(columns=SCORE_COLUMNS)
    score = resp.parsed_output
    score = score.model_copy(update={"confidence": _clip01(score.confidence), "companies": [
        c.model_copy(update={"relevance": _clip01(c.relevance)}) for c in score.companies]})
    return pd.DataFrame(score_to_rows(score, a.get("id", 0), a.get("created_at"), label_map, model, "live"),
                        columns=SCORE_COLUMNS)


# ---------------------------------------------------------------------------
# Opus 深度分析的候选
# ---------------------------------------------------------------------------
def select_for_deep(scores: pd.DataFrame, min_relevance: float = 0.5, screen_model: str = HAIKU_MODEL) -> set[int]:
    """Haiku 初筛后挑出重要事件交给 Opus：公司层面 magnitude=3，或 magnitude≥2 且 surprise≥2（且公司是主体）；
    市场层面 market magnitude=3（宏观/地缘）。"""
    s = scores[scores["model"] == screen_model]
    comp = s[(s["ticker"] != MARKET) & (s["relevance"] >= min_relevance)
             & ((s["magnitude"] >= 3) | ((s["magnitude"] >= 2) & (s["surprise"] >= 2)))]
    mkt = s[(s["ticker"] == MARKET) & (s["magnitude"] >= 3)]
    return set(comp["id"]) | set(mkt["id"])


# ---------------------------------------------------------------------------
# 费用
# ---------------------------------------------------------------------------
OPENAI_USAGE_KEYS = ("prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens", "reasoning_tokens")


def usage_cost(usage: dict, model: str = HAIKU_MODEL, batch: bool = True) -> float:
    """按实际用量算费用（美元）。用量字段随后端不同：
    - Anthropic：input_tokens / cache_creation_input_tokens / cache_read_input_tokens / output_tokens；
    - OpenAI：prompt_tokens（含缓存部分）/ cached_tokens / cache_write_tokens / completion_tokens（含推理 token）。"""
    p = PRICING[model]
    if p["provider"] == "openai":
        r = p["batch" if batch else "standard"]
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        cached = int(usage.get("cached_tokens", 0) or 0)
        write = int(usage.get("cache_write_tokens", 0) or 0)
        plain = max(prompt - cached - write, 0)          # 未命中、也没写缓存的输入
        return (plain * r["input"] + cached * r["cached_input"] + write * r["cache_write"]
                + int(usage.get("completion_tokens", 0) or 0) * r["output"]) / 1e6
    mult = BATCH_DISCOUNT if batch else 1.0
    cost = (usage.get("input_tokens", 0) * p["input"]
            + usage.get("cache_creation_input_tokens", 0) * p["input"] * CACHE_WRITE_MULT
            + usage.get("cache_read_input_tokens", 0) * p["input"] * p["cache_read_mult"]
            + usage.get("output_tokens", 0) * p["output"]) / 1e6
    return cost * mult


def system_prompt_tokens(model: str = HAIKU_MODEL) -> int:
    """每条请求固定前缀的 token 粗估。
    Anthropic：英文约 4 字符/token，Haiku 5.5 新分词器多约 30%。
    OpenAI：系统提示按 3.5 字符/token + 严格 JSON schema 按 3 字符/token（JSON 更密），偏保守。"""
    if model_provider(model) == "openai":
        from quant.llm import openai_scorer

        return int(len(SYSTEM_PROMPT) / 3.5) + openai_scorer.schema_tokens()
    return int(len(SYSTEM_PROMPT) / 4 * 1.3)


def estimate_cost(n_articles: int, avg_tokens: int = 220, output_tokens: int = 300, model: str = HAIKU_MODEL,
                  batch: bool = True, cache_hit_rate: float = 0.0, system_tokens: int | None = None) -> dict:
    """费用估算。avg_tokens = 每篇新闻（user 消息）的平均输入 token；output_tokens 含思考 token。
    cache_hit_rate = 系统提示命中缓存的比例（批处理里是尽力而为，保守取 0 = 全部按原价输入）。"""
    sys_t = system_prompt_tokens(model) if system_tokens is None else system_tokens
    hit = min(max(cache_hit_rate, 0.0), 1.0)
    if model_provider(model) == "openai":
        usage = {"prompt_tokens": n_articles * (avg_tokens + sys_t), "cached_tokens": n_articles * sys_t * hit,
                 "cache_write_tokens": 0, "completion_tokens": n_articles * output_tokens}
    else:
        usage = {
            "input_tokens": n_articles * (avg_tokens + sys_t * (1 - hit)),
            "cache_read_input_tokens": n_articles * sys_t * hit,
            "cache_creation_input_tokens": 0,
            "output_tokens": n_articles * output_tokens,
        }
    total = usage_cost(usage, model, batch)
    return {"model": model, "n_articles": n_articles, "system_tokens": sys_t, "avg_article_tokens": avg_tokens,
            "output_tokens": output_tokens, "batch": batch, "cache_hit_rate": hit,
            "total_usd": round(total, 2), "total_raw_usd": total, "per_1k_articles_usd": round(total / max(n_articles, 1) * 1000, 4)}


def article_tokens(articles: pd.DataFrame) -> int:
    """按标题+摘要长度粗估每篇 user 消息的平均 token（约 4 字符/token，另加约 25 token 的固定格式文字）。"""
    if articles is None or len(articles) == 0:
        return 60
    chars = articles["headline"].fillna("").str.len() + articles["summary"].fillna("").str.len()
    return int(math.ceil(float(chars.mean()) / 4 + 25))


ESTIMATE_MARGIN = 1.3        # 没有实测单价时，token 估算再乘的安全系数
DEFAULT_OUTPUT_TOKENS = {HAIKU_MODEL: 150, OPENAI_MODEL: 150, OPUS_MODEL: 1500}


def estimate_submit_cost(articles_or_n, model: str) -> tuple[float, str]:
    """提交前的费用估算 → (美元, 依据说明)。有实测单价就用实测单价 ×1.3；否则按 token 数估算 ×1.3。"""
    if isinstance(articles_or_n, pd.DataFrame):
        n, avg = len(articles_or_n), article_tokens(articles_or_n)
    else:
        n, avg = int(articles_or_n), 60
    actual = cost_per_article(model)
    if actual is not None:
        return actual * n * ESTIMATE_MARGIN, f"按实测单价 ${actual:.6f}/篇 ×{ESTIMATE_MARGIN} 余量"
    e = estimate_cost(n, avg_tokens=avg, output_tokens=DEFAULT_OUTPUT_TOKENS.get(model, 300), model=model)
    return (e["total_raw_usd"] * ESTIMATE_MARGIN,
            f"按 token 估算（尚无实测：每篇输入约 {avg + e['system_tokens']}、输出约 {e['output_tokens']} token，"
            f"不计缓存，×{ESTIMATE_MARGIN} 余量）")


def budget_check(est: float, prov: str) -> tuple[bool, str]:
    """硬上限检查：已花（台账） + 已提交未收回 + 本次预计 ≤ 上限，才允许提交。"""
    spent, pend, cap = spent_usd(prov), pending_cost_usd(prov), budget_usd()
    total = spent + pend + est
    msg = (f"已花 ${spent:.2f}，已提交未收回约 ${pend:.2f}，本次预计 ${est:.2f}，合计 ${total:.2f}；"
           f"预算上限 ${cap:.2f}（NEWS_BUDGET_USD）")
    return total <= cap, msg


def print_estimate(n_articles: int, deep_share: float = 0.01, prov: str | None = None) -> None:
    """打印全量历史新闻的费用估算（无缓存 / 缓存命中 90% 两种情形；Anthropic 后端另加 Opus 深度分析）。"""
    prov = prov or provider()
    if prov == "openai":
        for hit in (0.0, 0.9):
            e = estimate_cost(n_articles, avg_tokens=60, output_tokens=120, model=OPENAI_MODEL, cache_hit_rate=hit)
            print(f"OpenAI {OPENAI_MODEL} 批处理，{n_articles:,} 篇（每篇输入约 {60 + e['system_tokens']}、输出约 120 token），"
                  f"固定前缀缓存命中 {hit:.0%}：约 ${e['total_usd']:,.2f}（每千篇 ${e['per_1k_articles_usd']:.3f}）")
        print(f"预算上限 ${budget_usd():.2f}（NEWS_BUDGET_USD），已花 ${spent_usd('openai'):.2f}")
        return
    for hit in (0.0, 0.9):
        e = estimate_cost(n_articles, cache_hit_rate=hit)
        print(f"Haiku 5.5 批处理，{n_articles:,} 篇，系统提示缓存命中 {hit:.0%}：约 ${e['total_usd']:,.0f}"
              f"（每千篇 ${e['per_1k_articles_usd']:.3f}）")
    n_deep = int(n_articles * deep_share)
    e = estimate_cost(n_deep, output_tokens=1500, model=OPUS_MODEL, cache_hit_rate=0.0)
    print(f"Opus 5.5 深度分析（假设 {deep_share:.0%} = {n_deep:,} 篇，含思考约 1500 输出 token）：约 ${e['total_usd']:,.0f}")


# ---------------------------------------------------------------------------
# 花费台账与预算上限（用户 API 额度有限：默认硬上限 8 美元，可用环境变量 NEWS_BUDGET_USD 调整）
# ---------------------------------------------------------------------------
def budget_usd() -> float:
    return float(env("NEWS_BUDGET_USD", "8") or 8)


def spend_path():
    return batches_dir() / "spend_ledger.json"


def _ledger() -> list[dict]:
    p = spend_path()
    return json.loads(p.read_text()) if p.exists() else []


def record_spend(batch_id: str, model: str, usage: dict, cost: float, n_articles: int = 0) -> None:
    rows = _ledger()
    rows.append({"batch_id": batch_id, "model": model, "usage": usage, "cost_usd": round(cost, 6),
                 "n_articles": n_articles, "at": pd.Timestamp.now(tz="UTC").isoformat()})
    spend_path().write_text(json.dumps(rows, indent=1))


def spent_usd(prov: str | None = None) -> float:
    """台账里的累计实际花费；prov 给定时只算该后端（两家的额度是分开的）。"""
    return float(sum(r["cost_usd"] for r in _ledger() if prov is None or model_provider(r["model"]) == prov))


def cost_per_article(model: str = HAIKU_MODEL) -> float | None:
    """按台账里的实际用量算出的每篇平均费用（没有记录时返回 None）。"""
    rows = [r for r in _ledger() if r["model"] == model and r["n_articles"] > 0]
    n = sum(r["n_articles"] for r in rows)
    return sum(r["cost_usd"] for r in rows) / n if n else None
