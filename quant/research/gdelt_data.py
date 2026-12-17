"""GDELT 新闻"危机关注度"数据（方向名 gdelt）：下载 + 缓存 + 解析。

数据源：GDELT DOC 2.0 API 的时间线模式（https://api.gdeltproject.org/api/v2/doc/doc），
覆盖 2017-01-01 起（DOC API 全文索引起点）；时间跨度超过一周时按 UTC 自然日给出一个点。
- timelinevolraw：每天匹配的文章数 value，以及当天 GDELT 监控的文章总数 norm
- timelinetone：每天匹配文章的平均情绪（负 = 更负面）

查询词表 QUERIES 在看任何行情结果之前写定，之后不再改动。只用一般性的危机类别，
不含任何具体事件的名称（不查 coronavirus / covid / 具体国家或人名）。
默认搜索全部语言（GDELT 对 65 种语言做机器翻译后建索引），因为本方向的假设是"全球新闻先于价格"。

礼貌下载：两次请求间隔 ≥ 6 秒（API 要求 ≥ 5 秒），429 / 错误时指数退避重试；原始响应缓存到
data/gdelt_raw/，重复运行不会重复请求。请求终点固定为 2022-12-31，不下载测试期数据。

已知局限（写进报告）：
- DOC API 返回的是"今天的索引"，不是当时实时可得的版本；GDELT 的监控源集合随时间变化（norm 会变），
  所以用"占全部文章的比例"并只看相对自身近 90 天基线的变化（surge），降低源集合漂移的影响。
- 历史只有 2017 起，开发期（≤2019）可用的有效样本约 2 年。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from quant.config import data_dir

API = "https://api.gdeltproject.org/api/v2/doc/doc"

# ---------------------------------------------------------------- 事先固定的查询词表（不要改）
QUERIES: dict[str, str] = {
    "pandemic": '(pandemic OR epidemic OR outbreak OR "infectious disease")',
    "war": '(invasion OR airstrike OR "military strike" OR "missile attack" OR "declaration of war")',
    "trade": '("trade war" OR tariffs OR sanctions OR embargo)',
    "recession": '(recession OR layoffs OR "mass layoffs" OR "unemployment surge")',
    "financial": '("bank failure" OR "bank run" OR "debt default" OR "liquidity crisis" OR "financial crisis")',
    "terror": '("terrorist attack" OR "suicide bombing" OR "mass shooting")',
    "disaster": '(earthquake OR hurricane OR tsunami OR "natural disaster")',
    "emergency": '("state of emergency" OR lockdown OR curfew OR "martial law")',
}
MODES = ("timelinevolraw", "timelinetone")
FETCH_START = pd.Timestamp("2017-01-01")
FETCH_END = pd.Timestamp("2022-12-31")          # 研究期末，绝不请求 2023 以后
MIN_INTERVAL = 10.0

_last_call = [0.0]


def raw_dir() -> Path:
    d = data_dir() / "gdelt_raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _chunks() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """整段一次请求（跨度 > 1 周，返回日度分辨率）。API 限流很严，请求越少越好。"""
    return [(FETCH_START, FETCH_END)]


def _cache_path(topic: str, mode: str, s: pd.Timestamp) -> Path:
    return raw_dir() / f"{topic}_{mode}_{s:%Y%m%d}_{FETCH_END:%Y%m%d}.json"


def _get(params: dict, max_tries: int = 400) -> dict:
    import requests

    wait = 60.0
    for i in range(max_tries):
        dt = time.time() - _last_call[0]
        if dt < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - dt)
        _last_call[0] = time.time()
        try:
            r = requests.get(API, params=params, timeout=120,
                             headers={"User-Agent": "Mozilla/5.0 (compatible; academic-research-script)"})
        except requests.RequestException as e:
            print(f"  网络错误 {e!r}，{wait:.0f}s 后重试")
            time.sleep(wait)
            wait = min(wait * 2, 900)
            continue
        if r.status_code == 200 and r.text.strip().startswith("{"):
            return r.json()
        # 实测：429 在第一次请求时就出现、且服务器处理 10–20 秒后才拒绝 → 是服务端整体限流/过载，
        # 不是针对本机的封禁。按每 90 秒一次的低频率重试。
        wait429 = 90.0 if r.status_code == 429 else wait
        print(f"  HTTP {r.status_code}: {r.text[:80]!r}，{wait429:.0f}s 后重试（第 {i + 1} 次）", flush=True)
        time.sleep(wait429)
        wait = min(wait * 2, 900)
    raise RuntimeError(f"GDELT 请求失败：{params}")


def fetch_all(verbose: bool = True) -> None:
    """下载全部 topic × mode × 年 的原始 JSON（已缓存的跳过）。"""
    for mode in MODES:
        for topic, q in QUERIES.items():
            for s, e in _chunks():
                p = _cache_path(topic, mode, s)
                if p.exists():
                    continue
                if verbose:
                    print(f"下载 {topic} {mode} {s.date()}–{e.date()}", flush=True)
                js = _get({"query": q, "mode": mode, "format": "json",
                           "startdatetime": f"{s:%Y%m%d}000000", "enddatetime": f"{e:%Y%m%d}235959"})
                n = len((js.get("timeline") or [{}])[0].get("data", []))
                print(f"  完成：{n} 个日度点", flush=True)
                p.write_text(json.dumps(js), encoding="utf-8")


def parse_timeline(js: dict, mode: str) -> pd.DataFrame:
    """把一个时间线 JSON 解析成 [date, value(, norm)]，date = UTC 自然日。"""
    tl = js.get("timeline") or []
    rows = tl[0]["data"] if tl else []
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "value", "norm"])
    df["date"] = pd.to_datetime(df["date"].str[:8], format="%Y%m%d")
    keep = ["date", "value"] + (["norm"] if mode == "timelinevolraw" and "norm" in df else [])
    return df[keep]


def load_daily(end=FETCH_END) -> pd.DataFrame:
    """长表：date, topic, count, norm, tone（UTC 自然日），只保留 ≤ end。"""
    parts = []
    for topic in QUERIES:
        vol, tone = [], []
        for s, _ in _chunks():
            pv, pt = _cache_path(topic, "timelinevolraw", s), _cache_path(topic, "timelinetone", s)
            if pv.exists():
                vol.append(parse_timeline(json.loads(pv.read_text()), "timelinevolraw"))
            if pt.exists():
                tone.append(parse_timeline(json.loads(pt.read_text()), "timelinetone"))
        if not vol:
            continue
        v = pd.concat(vol).drop_duplicates("date").rename(columns={"value": "count"})
        t = (pd.concat(tone).drop_duplicates("date").rename(columns={"value": "tone"})
             if tone else pd.DataFrame(columns=["date", "tone"]))
        df = v.merge(t, on="date", how="left")
        df["topic"] = topic
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out = out[out["date"] <= pd.Timestamp(end)]
    return out[["date", "topic", "count", "norm", "tone"]].sort_values(["topic", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    fetch_all()
    d = load_daily()
    print(d.groupby("topic")["date"].agg(["min", "max", "count"]))
