"""OpenAI 后端（gpt-6-luna）的新闻结构化抽取。与 Anthropic 后端（news_scorer）共用提示、输出字段、存储和预算台账。

- 模型 gpt-6-luna（知识截止 2026-05-18），reasoning_effort="none"：纯事实抽取，不需要推理 token，输出最少。
- 结构化输出：Chat Completions 的 response_format = {"type": "json_schema", "json_schema": {"name", "strict": True,
  "schema"}}。schema 由同一个 Pydantic 模型 NewsScore 生成，并改造成严格模式要求的形式（所有属性 required、
  每个对象 additionalProperties: false；去掉 title 节省 token）。批处理和实时单条用逐字节相同的 response_format。
- 提示缓存：OpenAI 自动对相同前缀缓存（需 ≥1024 token）。固定的系统提示放在第一条消息、每篇新闻放在后面的 user 消息，
  并带固定的 prompt_cache_key，让请求尽量路由到同一缓存。
- 批处理（Batch API）：JSONL 每行 {custom_id, method: "POST", url: "/v1/chat/completions", body}；
  files.create(purpose="batch") 上传 → batches.create(endpoint="/v1/chat/completions", completion_window="24h")
  → batches.retrieve 轮询 → files.content(output_file_id / error_file_id) 下载。输出顺序任意，一律按 custom_id 对回。
  单个批次 ≤50,000 条、≤200 MB；另外按账户的批处理排队 token 上限（NEWS_OPENAI_QUEUE_TOKENS）切分。
"""
from __future__ import annotations

import copy
import json
import logging
import math
import time
from typing import Any, Callable, Iterable

import pandas as pd

from quant.config import env
from quant.llm import news_scorer as ns
from quant.llm.anonymize import Anonymizer, default_anonymizer

log = logging.getLogger(__name__)

MODEL = ns.OPENAI_MODEL
ENDPOINT = "/v1/chat/completions"
COMPLETION_WINDOW = "24h"
REASONING_EFFORT = "none"
MAX_COMPLETION_TOKENS = 1000          # 正常输出约 120 token；上限只是防失控，费用按实际 token 计
PROMPT_CACHE_KEY = "news-score-v1"
SCHEMA_NAME = "NewsScore"
MAX_BATCH_REQUESTS = 50_000           # 官方上限：每个批次 50,000 条
MAX_BATCH_BYTES = 190 * 1024 * 1024   # 官方上限：输入文件 200 MB，留余量
DEFAULT_QUEUE_TOKENS = 18_000_000     # 批处理排队 token 上限（官方最低档 20M），留余量；可用环境变量调整
TERMINAL = ("completed", "failed", "expired", "cancelled")
NON_RETRYABLE_HTTP = (400, 401, 403, 404, 422)


# ---------------------------------------------------------------------------
# 严格 JSON schema
# ---------------------------------------------------------------------------
def _strictify(node: Any) -> Any:
    """递归：对象 → 所有属性 required + additionalProperties false；去掉 title（模型用不上，省 token）。"""
    if isinstance(node, dict):
        out = {k: _strictify(v) for k, v in node.items() if k != "title"}
        if out.get("type") == "object" or "properties" in out:
            props = out.get("properties", {})
            out["required"] = list(props.keys())
            out["additionalProperties"] = False
        if "properties" in node:   # 属性名可能就叫 title，不能被上面的过滤误删
            out["properties"] = {k: _strictify(v) for k, v in node["properties"].items()}
            out["required"] = list(out["properties"].keys())
        return out
    if isinstance(node, list):
        return [_strictify(v) for v in node]
    return node


_SCHEMA_CACHE: dict | None = None


def strict_schema() -> dict:
    """NewsScore → OpenAI 严格模式可接受的 JSON schema（字段与 Anthropic 路径完全相同）。"""
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        _SCHEMA_CACHE = _strictify(ns.NewsScore.model_json_schema())
    return copy.deepcopy(_SCHEMA_CACHE)


def response_format() -> dict:
    return {"type": "json_schema", "json_schema": {"name": SCHEMA_NAME, "strict": True, "schema": strict_schema()}}


def schema_tokens() -> int:
    """response_format 里的 schema 也会占输入 token；JSON 约 3 字符/token（偏保守）。"""
    return int(len(json.dumps(strict_schema(), separators=(",", ":"))) / 3)


# ---------------------------------------------------------------------------
# 请求构造
# ---------------------------------------------------------------------------
def request_body(user_text: str) -> dict:
    """单条 Chat Completions 请求体。固定的系统提示在最前面 → 前缀可被自动缓存。不传 temperature 等采样参数。"""
    return {
        "model": MODEL,
        "messages": [{"role": "system", "content": ns.SYSTEM_PROMPT},
                     {"role": "user", "content": user_text}],
        "response_format": response_format(),
        "reasoning_effort": REASONING_EFFORT,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "prompt_cache_key": PROMPT_CACHE_KEY,
    }


def prepare(articles: pd.DataFrame, anonymizer: Anonymizer | None = None) -> tuple[list[dict], pd.DataFrame]:
    """文章 → (JSONL 请求行列表, 元数据表 custom_id/id/created_at/label_map)。custom_id 与 Anthropic 路径相同（n<id>）。"""
    an = anonymizer or default_anonymizer()
    reqs, meta = [], []
    for row in articles.drop_duplicates("id").itertuples(index=False):
        a = an.anonymize(row.headline, row.summary, list(row.symbols) if row.symbols is not None else [])
        cid = ns.custom_id_for(row.id)
        reqs.append({"custom_id": cid, "method": "POST", "url": ENDPOINT,
                     "body": request_body(ns.user_message(a.headline, a.summary, a.label_to_ticker))})
        meta.append({"custom_id": cid, "id": int(row.id), "created_at": row.created_at,
                     "label_map": json.dumps(a.label_to_ticker, sort_keys=True)})
    return reqs, pd.DataFrame(meta, columns=["custom_id", "id", "created_at", "label_map"])


def jsonl_line(req: dict) -> bytes:
    return (json.dumps(req, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def request_tokens(req: dict) -> int:
    """单条请求的输入 token 粗估（用于排队上限切分和费用估算）：消息按 3.5 字符/token，加 schema。"""
    chars = sum(len(m["content"]) for m in req["body"]["messages"])
    return int(math.ceil(chars / 3.5)) + schema_tokens()


def queue_token_limit() -> int:
    return int(float(env("NEWS_OPENAI_QUEUE_TOKENS", str(DEFAULT_QUEUE_TOKENS)) or DEFAULT_QUEUE_TOKENS))


def chunk_requests(reqs: list[dict], max_n: int = MAX_BATCH_REQUESTS, max_bytes: int = MAX_BATCH_BYTES,
                   max_tokens: int | None = None) -> list[list[dict]]:
    """按条数（≤50,000）、JSONL 字节数（≤200 MB）和排队 token 数切成多个批次。"""
    max_tokens = queue_token_limit() if max_tokens is None else max_tokens
    chunks, cur, size, toks = [], [], 0, 0
    for r in reqs:
        b, t = len(jsonl_line(r)), request_tokens(r)
        if cur and (len(cur) >= max_n or size + b > max_bytes or toks + t > max_tokens):
            chunks.append(cur)
            cur, size, toks = [], 0, 0
        cur.append(r)
        size += b
        toks += t
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------------------
# 客户端与批处理
# ---------------------------------------------------------------------------
def have_key() -> bool:
    return ns.have_key("openai")


def make_client():
    if not have_key():
        raise RuntimeError("缺少 OPENAI_API_KEY：请运行 scripts/set_openai_key.sh 写入项目根目录的 .env 后再给新闻打分。")
    import openai

    return openai.OpenAI(api_key=env("OPENAI_API_KEY"), max_retries=5)


def submit_chunk(chunk: list[dict], meta: pd.DataFrame, client, est_cost_per_article: float = 0.0) -> str:
    """一个批次：JSONL 上传（purpose="batch"）→ batches.create。元数据存 data/news_batches/<batch_id>.parquet
    （provider=openai、预计费用 est_cost_usd），用于中断后恢复、预算核算和按 custom_id 对回文章。"""
    data = b"".join(jsonl_line(r) for r in chunk)
    f = client.files.create(file=(f"news_{chunk[0]['custom_id']}_{len(chunk)}.jsonl", data, "application/jsonl"),
                            purpose="batch")
    batch = client.batches.create(input_file_id=f.id, endpoint=ENDPOINT, completion_window=COMPLETION_WINDOW,
                                  metadata={"job": "news_scores", "model": MODEL})
    cids = {r["custom_id"] for r in chunk}
    m = meta[meta["custom_id"].isin(cids)].assign(model=MODEL, provider="openai", batch_id=batch.id,
                                                  input_file_id=f.id, est_cost_usd=float(est_cost_per_article))
    m.to_parquet(ns.batches_dir() / f"{batch.id}.parquet", index=False)
    log.info("已提交 OpenAI 批次 %s：%d 条，%.1f MB（%s）", batch.id, len(chunk), len(data) / 2**20, MODEL)
    return batch.id


def submit_batch(articles: pd.DataFrame, client=None, anonymizer: Anonymizer | None = None,
                 est_cost_per_article: float = 0.0, max_batches: int | None = None) -> list[str]:
    """文章 → 一个或多个批次（按 50,000 条 / 200 MB / 排队 token 上限切分），返回 batch id 列表。
    max_batches 限制本次最多创建几个（多个批次同时排队可能超过账户的排队 token 上限）。"""
    client = client or make_client()
    reqs, meta = prepare(articles, anonymizer)
    ids = []
    for chunk in chunk_requests(reqs):
        if max_batches is not None and len(ids) >= max_batches:
            break
        ids.append(submit_chunk(chunk, meta, client, est_cost_per_article))
    return ids


def is_done(batch_id: str, client) -> bool:
    return client.batches.retrieve(batch_id).status in TERMINAL


def _read_file(client, file_id: str | None) -> list[dict]:
    if not file_id:
        return []
    text = client.files.content(file_id).text
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            log.warning("结果文件 %s 里有无法解析的一行，已跳过", file_id)
    return out


def _usage_of(body: dict) -> dict:
    u = body.get("usage") or {}
    pd_ = u.get("prompt_tokens_details") or {}
    cd = u.get("completion_tokens_details") or {}
    return {"prompt_tokens": int(u.get("prompt_tokens") or 0), "cached_tokens": int(pd_.get("cached_tokens") or 0),
            "cache_write_tokens": int(pd_.get("cache_write_tokens") or 0),
            "completion_tokens": int(u.get("completion_tokens") or 0),
            "reasoning_tokens": int(cd.get("reasoning_tokens") or 0)}


def parse_completion(body: dict) -> tuple[ns.NewsScore | None, str, str]:
    """一条 chat.completion 响应体 → (NewsScore 或 None, 状态, 说明)。"""
    choices = body.get("choices") or []
    if not choices:
        return None, "no_choice", ""
    ch = choices[0]
    msg = ch.get("message") or {}
    if msg.get("refusal"):
        return None, "refusal", str(msg["refusal"])[:300]
    fr = ch.get("finish_reason")
    if fr == "length":
        return None, "length", ""
    if fr == "content_filter":
        return None, "content_filter", ""
    text = msg.get("content")
    if not text:
        return None, "no_text", str(fr or "")
    return ns.parse_score_json(text)


RETRYABLE_STATUS = ("length", "bad_json", "no_text", "no_choice")


def _error_line_info(line: dict) -> tuple[str, bool, str]:
    """错误文件里的一行（或非 200 响应）→ (状态, 是否可重试, 说明)。"""
    err = line.get("error") or {}
    resp = line.get("response") or {}
    code = resp.get("status_code")
    if not err and isinstance(resp.get("body"), dict):
        err = resp["body"].get("error") or {}
    ecode = err.get("code") or err.get("type") or (f"http_{code}" if code else "unknown")
    msg = str(err.get("message") or "")[:300]
    if ecode == "batch_expired":
        return "expired", True, msg
    if ecode == "batch_cancelled":
        return "canceled", True, msg
    retryable = not (code in NON_RETRYABLE_HTTP and ecode not in ("rate_limit_exceeded",))
    return f"errored:{ecode}", retryable, msg


def collect_results(lines: Iterable[dict], meta: pd.DataFrame, batch_id: str = "",
                    missing_status: str = "missing") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """输出文件 + 错误文件的所有行（任意顺序）→ (打分行, 失败行, 用量合计)。只信 custom_id。
    元数据里有、但两个文件里都没有的文章记为 missing_status（可重试）。"""
    by_cid = meta.set_index("custom_id")
    rows, fails, seen = [], [], set()
    usage = {k: 0 for k in ns.OPENAI_USAGE_KEYS}

    def fail(aid, status, retryable, detail):
        fails.append({"id": aid, "model": MODEL, "status": status, "retryable": bool(retryable),
                      "detail": detail, "batch_id": batch_id})

    for ln in lines:
        cid = ln.get("custom_id")
        if cid not in by_cid.index:
            log.warning("未知的 custom_id：%s", cid)
            continue
        if cid in seen:
            continue
        seen.add(cid)
        m = by_cid.loc[cid]
        aid = int(m["id"])
        resp = ln.get("response") or {}
        body = resp.get("body") if isinstance(resp.get("body"), dict) else None
        if body is not None and "usage" in body:   # 只要有用量就计费（截断/拒答也收费）
            for k, v in _usage_of(body).items():
                usage[k] += v
        if ln.get("error") or resp.get("status_code") != 200 or body is None:
            fail(aid, *_error_line_info(ln))
            continue
        score, status, detail = parse_completion(body)
        if score is None:
            fail(aid, status, status in RETRYABLE_STATUS, detail)
            continue
        rows += ns.score_to_rows(score, aid, m["created_at"], json.loads(m["label_map"]), MODEL, batch_id)
    for cid in by_cid.index.difference(list(seen)):
        fail(int(by_cid.loc[cid, "id"]), missing_status, True, "")
    scores = pd.DataFrame(rows, columns=ns.SCORE_COLUMNS)
    failures = pd.DataFrame(fails, columns=["id", "model", "status", "retryable", "detail", "batch_id"])
    return scores, failures, usage


def poll_and_collect(batch_id: str, client=None, poll_interval: float = 60.0, timeout: float = 26 * 3600,
                     sleep: Callable[[float], None] = time.sleep, save: bool = True) -> pd.DataFrame:
    """等批次进入终态 → 下载输出/错误文件 → 写 news_scores / news_score_failures → 记台账 → 删除待处理标记。"""
    import openai

    client = client or make_client()
    meta_path = ns.batches_dir() / f"{batch_id}.parquet"
    meta = pd.read_parquet(meta_path)
    waited = 0.0
    while True:
        try:
            batch = client.batches.retrieve(batch_id)
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError) as e:
            log.warning("查询批次 %s 失败（%s），稍后重试", batch_id, type(e).__name__)
            batch = None
        if batch is not None and batch.status in TERMINAL:
            break
        if waited >= timeout:
            raise TimeoutError(f"批次 {batch_id} 在 {timeout/3600:.0f} 小时内没有结束")
        if batch is not None:
            c = batch.request_counts
            log.info("批次 %s：%s，完成 %s / %s，失败 %s", batch_id, batch.status,
                     getattr(c, "completed", "?"), getattr(c, "total", "?"), getattr(c, "failed", "?"))
        sleep(poll_interval)
        waited += poll_interval

    if batch.status == "failed":   # 整个批次没通过校验（例如超过排队 token 上限）：不收费，全部记为可重试
        errs = getattr(getattr(batch, "errors", None), "data", None) or []
        detail = "; ".join(f"{getattr(e, 'code', '')}: {getattr(e, 'message', '')}" for e in errs)[:300]
        log.error("批次 %s 失败：%s", batch_id, detail)
        lines: list[dict] = []
        missing = "batch_failed"
    else:
        lines = _read_file(client, batch.output_file_id) + _read_file(client, batch.error_file_id)
        missing = "expired" if batch.status == "expired" else ("canceled" if batch.status == "cancelled" else "missing")
        detail = ""
    scores, failures, usage = collect_results(lines, meta, batch_id, missing_status=missing)
    if detail and len(failures):
        failures["detail"] = failures["detail"].where(failures["detail"] != "", detail)
    cost = ns.usage_cost(usage, MODEL, batch=True)
    n_ok = int(scores["id"].nunique()) if len(scores) else 0
    log.info("批次 %s（%s）：成功 %d 篇，失败 %d 篇，用量 %s，实际费用约 $%.4f", batch_id, batch.status, n_ok,
             len(failures), usage, cost)
    ns.record_spend(batch_id, MODEL, usage, cost, n_articles=n_ok)
    if save:
        ns.save_scores(scores)
        ns.save_failures(failures)
        meta_path.unlink(missing_ok=True)
    return scores


# ---------------------------------------------------------------------------
# 实时单条
# ---------------------------------------------------------------------------
def score_one(article: dict | pd.Series, client=None, anonymizer: Anonymizer | None = None,
              anonymize: bool = True) -> pd.DataFrame:
    """同步打分一条新闻（实盘用），请求体与批处理逐字节相同（同一 response_format）。
    返回与 news_scores 相同列的 DataFrame；失败时返回空表并记日志。"""
    import openai

    client = client or make_client()
    a = dict(article)
    syms = list(a.get("symbols") or [])
    if anonymize:
        an = (anonymizer or default_anonymizer()).anonymize(a.get("headline", ""), a.get("summary", ""), syms)
        text, label_map = ns.user_message(an.headline, an.summary, an.label_to_ticker), an.label_to_ticker
    else:
        label_map = {s.upper(): s.upper() for s in syms}
        text = ns.user_message(a.get("headline", ""), a.get("summary", ""), label_map)
    empty = pd.DataFrame(columns=ns.SCORE_COLUMNS)
    try:
        resp = client.chat.completions.create(**request_body(text))
    except openai.AuthenticationError:
        raise RuntimeError("OPENAI_API_KEY 无效")
    except openai.BadRequestError as e:
        log.error("打分请求无效：%s", getattr(e, "message", type(e).__name__))
        return empty
    except openai.RateLimitError:
        log.warning("限流或额度不足（SDK 已自动重试）")
        return empty
    except openai.APIStatusError as e:
        log.warning("API 错误 %s", e.status_code)
        return empty
    except openai.APIConnectionError:
        log.warning("网络错误，打分失败")
        return empty
    body = resp if isinstance(resp, dict) else resp.model_dump()
    score, status, detail = parse_completion(body)
    if score is None:
        log.warning("文章 %s 没有得到结构化结果（%s %s）", a.get("id"), status, detail[:100])
        return empty
    return pd.DataFrame(ns.score_to_rows(score, a.get("id", 0), a.get("created_at"), label_map, MODEL, "live"),
                        columns=ns.SCORE_COLUMNS)
