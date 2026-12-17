"""Kalshi 公开行情接口的最小客户端（只读、无需密钥、不下单）。

只用不需要身份验证的公开接口：
  /series, /markets, /historical/markets, /historical/cutoff,
  /series/{s}/markets/{t}/candlesticks, /historical/markets/{t}/candlesticks
限速：默认每秒 ≤ 6 次请求（官方 Basic 档读取上限远高于此），遇到 429 指数退避。
"""
from __future__ import annotations

import threading
import time
from typing import Any, Iterator

import requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"


class Client:
    def __init__(self, rate_per_sec: float = 6.0, timeout: float = 30.0):
        self.min_gap = 1.0 / rate_per_sec
        self.timeout = timeout
        self._last = 0.0
        self._lock = threading.Lock()
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "research-client/0.1"
        self.n_requests = 0
        self.n_429 = 0
        self._pause_until = 0.0

    def _wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            gap = max(self._last + self.min_gap, self._pause_until) - now
            if gap > 0:
                time.sleep(gap)
            self._last = time.monotonic()

    def get(self, path: str, params: dict | None = None, retries: int = 10) -> dict[str, Any]:
        url = BASE + path
        delay = 1.0
        for attempt in range(retries):
            self._wait()
            try:
                r = self.s.get(url, params=params, timeout=self.timeout)
            except requests.RequestException:
                time.sleep(delay)
                delay *= 2
                continue
            self.n_requests += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return {}
            if r.status_code in (429, 500, 502, 503, 504):
                if r.status_code == 429:
                    # 所有线程一起暂停，避免继续撞限速
                    with self._lock:
                        self.n_429 += 1
                        self._pause_until = max(self._pause_until, time.monotonic() + delay)
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            r.raise_for_status()
        raise RuntimeError(f"GET {url} {params} failed after {retries} retries")

    def paginate(self, path: str, key: str, params: dict | None = None,
                 max_pages: int = 1000) -> Iterator[dict]:
        params = dict(params or {})
        for _ in range(max_pages):
            d = self.get(path, params)
            yield from d.get(key, []) or []
            cur = d.get("cursor")
            if not cur:
                return
            params["cursor"] = cur
