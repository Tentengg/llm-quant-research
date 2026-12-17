"""Alpaca 历史新闻（Benzinga 新闻源）下载 + 实时新闻流接口。

实测（2026-11-21，模拟盘账户）：历史新闻最早只到 2026-04-29，不是文档里说的 2015 年。
其中 2026-07 以后的部分在大模型训练截止之后，是检验新闻信号的"干净"样本外区间。

用法（需要 .env 里的 ALPACA_API_KEY / ALPACA_SECRET_KEY）：
    uv run python -m quant.llm.run_news --download

设计：
- 客户端：alpaca-py 的 `alpaca.data.historical.news.NewsClient`（v1beta1 /news 端点，负责鉴权、基础 URL、
  429/504 的内置重试），请求参数用 `alpaca.data.requests.NewsRequest` 生成。
- 分页：SDK 的 `NewsClient.get_news()` 会在一次调用里把所有页拉完，并且把 next_page_token 丢掉
  （`_get_marketdata_entries` 对 news 只返回 {"news": ...}），没法逐页节流/续传。
  所以这里用同一个客户端的 `get("/news", params)` 逐页请求，自己处理 next_page_token。
- 切分：代码分批（每批 ≤ 50 个，Alpaca 代码用点号：BRK.B）× 按月的时间窗口。每个（批次, 窗口）
  下载完写一个分片文件 data/news_raw_parts/<批次>_<窗口>.parquet；分片存在 = 该窗口已完成（可断点续传）。
  还没结束的窗口（窗口终点晚于现在）写成 *_partial 分片，下次重新下载。
- 合并：所有分片按 news id 去重（保留 updated_at 最新的一版）→ data/news_raw.parquet。
  列：id, created_at (UTC), updated_at (UTC), headline, summary, symbols (list), source, url, author。
  注意：时点对齐一律用 created_at（首次发布时间）；updated_at 之后的修订可能含更晚的信息。
"""
from __future__ import annotations

import hashlib
import html
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

import pandas as pd

from quant.config import data_dir, env

log = logging.getLogger(__name__)

NAME = "news_raw"
COLUMNS = ["id", "created_at", "updated_at", "headline", "summary", "symbols", "source", "url", "author"]
PAGE_SIZE = 50          # Alpaca news 每页上限
BATCH_SIZE = 50         # 每次请求的代码数
DEFAULT_START = "2026-04-01"  # 账户实际可得的历史起点约为 2026-04-29
RETRY_STATUS = {429, 500, 502, 503, 504}


class NewsHTTPClient(Protocol):
    """测试时用假客户端替换；真实实现是 alpaca NewsClient（RESTClient.get）。"""

    def get(self, path: str, data: dict | None = None) -> dict: ...


# ---------------------------------------------------------------------------
# 代码与客户端
# ---------------------------------------------------------------------------
def to_alpaca_symbol(t: str) -> str:
    """项目内用 Yahoo 写法 BRK-B，Alpaca 用 BRK.B。"""
    return t.strip().upper().replace("-", ".")


def from_alpaca_symbol(s: str) -> str:
    return s.strip().upper().replace(".", "-")


def have_keys() -> bool:
    return bool(env("ALPACA_API_KEY")) and bool(env("ALPACA_SECRET_KEY"))


def make_client():
    """真实 Alpaca 新闻客户端。没有密钥时抛出明确的错误。"""
    if not have_keys():
        raise RuntimeError("缺少 ALPACA_API_KEY / ALPACA_SECRET_KEY：请写入项目根目录的 .env 后再下载新闻。")
    from alpaca.data.historical.news import NewsClient

    return NewsClient(api_key=env("ALPACA_API_KEY"), secret_key=env("ALPACA_SECRET_KEY"))


def default_symbols() -> list[str]:
    """标普 500 历史成分（含改名前的旧代码，Benzinga 当年用的是旧代码）+ 配置里的 ETF（宏观新闻常挂在 SPY 等上）。"""
    from quant.config import all_etfs
    from quant.data import storage
    from quant.data.universe import DATED_SYMBOL_MAP, SYMBOL_MAP

    iv = storage.load("sp500_intervals")
    syms = set(iv["ticker"]) | set(SYMBOL_MAP) | {old for old, _, _ in DATED_SYMBOL_MAP}
    syms |= {e for e in all_etfs() if not e.startswith("^")}
    return sorted(syms)


# ---------------------------------------------------------------------------
# 窗口与批次
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Window:
    start: pd.Timestamp  # UTC，含
    end: pd.Timestamp    # UTC，不含（请求时用 end - 1 秒，Alpaca 的 end 是闭区间）

    @property
    def key(self) -> str:
        return self.start.strftime("%Y%m%d")


def month_windows(start, end) -> list[Window]:
    s = pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert("UTC")
    e = pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC")
    out, cur = [], s
    while cur < e:
        nxt = min((cur + pd.offsets.MonthBegin(1)).normalize(), e)
        out.append(Window(cur, nxt))
        cur = nxt
    return out


def symbol_batches(symbols: Iterable[str] | None, size: int = BATCH_SIZE) -> list[list[str] | None]:
    """None = 不按代码过滤（全部新闻，含无代码的宏观新闻）。"""
    if symbols is None:
        return [None]
    syms = sorted({to_alpaca_symbol(s) for s in symbols})
    return [syms[i:i + size] for i in range(0, len(syms), size)]


def batch_key(batch: list[str] | None) -> str:
    if batch is None:
        return "all"
    return "b" + hashlib.sha1(",".join(batch).encode()).hexdigest()[:10]


def parts_dir() -> Path:
    p = data_dir() / "news_raw_parts"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# 解析与请求
# ---------------------------------------------------------------------------
def _clean(s: Any) -> str:
    return html.unescape(str(s or "")).strip()


def parse_articles(raw: list[dict]) -> pd.DataFrame:
    """Alpaca 原始新闻 JSON（字段同 alpaca.data.models.news.News）→ 标准列。不依赖 content 字段是否存在。"""
    if not raw:
        return empty_frame()
    df = pd.DataFrame({
        "id": [int(a["id"]) for a in raw],
        "created_at": pd.to_datetime([a.get("created_at") for a in raw], utc=True),
        "updated_at": pd.to_datetime([a.get("updated_at") or a.get("created_at") for a in raw], utc=True),
        "headline": [_clean(a.get("headline")) for a in raw],
        "summary": [_clean(a.get("summary")) for a in raw],
        "symbols": [[from_alpaca_symbol(s) for s in (a.get("symbols") or [])] for a in raw],
        "source": [str(a.get("source") or "") for a in raw],
        "url": [str(a.get("url") or "") for a in raw],
        "author": [str(a.get("author") or "") for a in raw],
    })
    return df[COLUMNS]


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "id": pd.Series(dtype="int64"),
        "created_at": pd.Series(dtype="datetime64[ns, UTC]"),
        "updated_at": pd.Series(dtype="datetime64[ns, UTC]"),
        "headline": pd.Series(dtype="object"), "summary": pd.Series(dtype="object"),
        "symbols": pd.Series(dtype="object"), "source": pd.Series(dtype="object"),
        "url": pd.Series(dtype="object"), "author": pd.Series(dtype="object"),
    })


def _status_of(e: Exception) -> int | None:
    code = getattr(e, "status_code", None)
    if code is None:
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None)
    return code


def get_with_retry(client: NewsHTTPClient, params: dict, max_tries: int = 6,
                   base_wait: float = 5.0, sleep: Callable[[float], None] = time.sleep) -> dict:
    """单页请求。alpaca 自己会对 429/504 重试 3 次（每次 3 秒）；用完之后抛 APIError，这里再做指数退避。"""
    import requests

    for attempt in range(max_tries):
        try:
            return client.get("/news", data=dict(params)) or {}
        except requests.exceptions.ConnectionError as e:
            err = e
        except Exception as e:  # alpaca.common.exceptions.APIError 等
            if _status_of(e) not in RETRY_STATUS:
                raise
            err = e
        wait = min(base_wait * 2 ** attempt, 300)
        log.warning("新闻请求失败（第 %d 次）：%s；%.0f 秒后重试", attempt + 1, err, wait)
        sleep(wait)
    raise RuntimeError(f"新闻请求连续 {max_tries} 次失败：{params}")


def fetch_window(client: NewsHTTPClient, batch: list[str] | None, w: Window,
                 throttle: float = 0.35, sleep: Callable[[float], None] = time.sleep,
                 max_pages: int = 100_000) -> pd.DataFrame:
    """下载一个（代码批次, 时间窗口）的全部页。throttle：每页之间的间隔（免费版 200 次/分钟）。"""
    from alpaca.data.requests import NewsRequest

    req = NewsRequest(
        start=w.start.to_pydatetime(),
        end=(w.end - pd.Timedelta(seconds=1)).to_pydatetime(),
        symbols=",".join(batch) if batch else None,
        sort="asc",
        limit=PAGE_SIZE,
        include_content=False,
    )
    base = req.to_request_fields()
    raw: list[dict] = []
    token, seen_tokens = None, set()
    for _ in range(max_pages):
        params = dict(base)
        if token:
            params["page_token"] = token
        resp = get_with_retry(client, params, sleep=sleep)
        raw.extend(resp.get("news") or [])
        token = resp.get("next_page_token")
        if not token:
            break
        if token in seen_tokens:  # 防止服务端返回重复 token 造成死循环
            log.warning("重复的 next_page_token，停止分页：%s %s", batch_key(batch), w.key)
            break
        seen_tokens.add(token)
        sleep(throttle)
    df = parse_articles(raw)
    return df.drop_duplicates("id", keep="last")


# ---------------------------------------------------------------------------
# 批量下载（可续传）
# ---------------------------------------------------------------------------
def download(symbols: Iterable[str] | None = None, start=DEFAULT_START, end=None,
             client: NewsHTTPClient | None = None, throttle: float = 0.35,
             sleep: Callable[[float], None] = time.sleep, now=None, consolidate_every: int = 200,
             batch_size: int = BATCH_SIZE) -> pd.DataFrame:
    """按代码批次 × 月窗口下载，已完成的窗口跳过。symbols=None 时用 default_symbols()。
    要下载全部新闻（含没有挂代码的新闻）用 download_all()。"""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    end = now if end is None else end
    client = client or make_client()
    syms = default_symbols() if symbols is None else list(symbols)
    return _run(client, symbol_batches(syms, batch_size), month_windows(start, end), now, throttle, sleep,
                consolidate_every)


def download_all(start=DEFAULT_START, end=None, client: NewsHTTPClient | None = None,
                 throttle: float = 0.35, sleep: Callable[[float], None] = time.sleep, now=None) -> pd.DataFrame:
    """不按代码过滤的全量下载（数据量大很多，可补上没有挂代码的宏观/地缘新闻）。"""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    end = now if end is None else end
    client = client or make_client()
    return _run(client, [None], month_windows(start, end), now, throttle, sleep, 200)


def _run(client, batches, windows, now, throttle, sleep, consolidate_every) -> pd.DataFrame:
    pdir = parts_dir()
    todo = []
    for b in batches:
        for w in windows:
            done = pdir / f"{batch_key(b)}_{w.key}.parquet"
            if not done.exists():
                todo.append((b, w))
    log.info("新闻下载：共 %d 个（批次, 窗口），待下载 %d 个", len(batches) * len(windows), len(todo))
    for i, (b, w) in enumerate(todo, 1):
        df = fetch_window(client, b, w, throttle=throttle, sleep=sleep)
        complete = w.end <= now - pd.Timedelta(hours=1)
        stem = f"{batch_key(b)}_{w.key}"
        target = pdir / (f"{stem}.parquet" if complete else f"{stem}_partial.parquet")
        tmp = target.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(target)
        if complete:
            (pdir / f"{stem}_partial.parquet").unlink(missing_ok=True)
        log.info("[%d/%d] %s %s：%d 条", i, len(todo), batch_key(b), w.key, len(df))
        sleep(throttle)
        if i % consolidate_every == 0:
            consolidate()
    return consolidate()


def consolidate() -> pd.DataFrame:
    """合并所有分片 → news_raw.parquet（按 id 去重，保留 updated_at 最新的版本）。"""
    from quant.data import storage

    frames = [pd.read_parquet(p) for p in sorted(parts_dir().glob("*.parquet"))]
    frames = [f for f in frames if len(f)]
    if not frames:
        out = empty_frame()
    else:
        out = pd.concat(frames, ignore_index=True)
        out["created_at"] = pd.to_datetime(out["created_at"], utc=True)
        out["updated_at"] = pd.to_datetime(out["updated_at"], utc=True)
        out["symbols"] = out["symbols"].map(lambda s: list(s) if s is not None else [])
        out = (out.sort_values(["id", "updated_at"]).drop_duplicates("id", keep="last")
               .sort_values(["created_at", "id"]).reset_index(drop=True))
    storage.save(out[COLUMNS], NAME)
    return out[COLUMNS]


def load() -> pd.DataFrame:
    from quant.data import storage

    return storage.load(NAME)


# ---------------------------------------------------------------------------
# 实时新闻（P8 用；这里只给接口）
# ---------------------------------------------------------------------------
def live_to_row(n: Any) -> dict:
    """alpaca News 对象或原始 dict → 和历史数据一样的列。"""
    d = n if isinstance(n, dict) else n.model_dump()
    return parse_articles([d]).iloc[0].to_dict()


def stream_live(handler: Callable[[dict], Any], symbols: Iterable[str] = ("*",)):
    """订阅 Alpaca 实时新闻（WebSocket，alpaca.data.live.news.NewsDataStream）。
    handler 收到与 news_raw 相同列的 dict；可在 handler 里调用 quant.llm.news_scorer.score_one。
    阻塞运行；返回前不会退出。调用 stream.stop() 结束。"""
    if not have_keys():
        raise RuntimeError("缺少 ALPACA_API_KEY / ALPACA_SECRET_KEY，无法连接实时新闻流。")
    from alpaca.data.live.news import NewsDataStream

    stream = NewsDataStream(env("ALPACA_API_KEY"), env("ALPACA_SECRET_KEY"))

    async def _on_news(n):
        handler(live_to_row(n))

    stream.subscribe_news(_on_news, *[to_alpaca_symbol(s) if s != "*" else s for s in symbols])
    stream.run()
    return stream
