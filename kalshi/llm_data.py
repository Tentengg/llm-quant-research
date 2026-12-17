"""大模型概率检验的数据准备（按 reports/kalshi/prereg_llm.md 版本 1.2/1.3），不调用任何付费接口。

  uv run python -m kalshi.llm_data events    # 选事件、合约、决策时点 → data/kalshi/llm/events.parquet
  uv run python -m kalshi.llm_data rules     # 合约规则原文（公开接口）
  uv run python -m kalshi.llm_data quotes    # 决策时点的买一/卖一（小时 K 线）
  uv run python -m kalshi.llm_data gnews     # Google News RSS 标题（t 之前 7 天）
  uv run python -m kalshi.llm_data benzinga  # 项目新闻库 BM25（t 之前 7 天）
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.parse
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from kalshi.api import Client
from kalshi.fetch import DATA, _ts

ROOT = Path(__file__).resolve().parents[1]
LDIR = DATA / "llm"
LDIR.mkdir(parents=True, exist_ok=True)

T0 = pd.Timestamp("2026-06-01", tz="UTC")           # 模型截止 2026-05-18 之后留缓冲
MIN_VOLUME = 5000.0
MAX_PER_EVENT = 15
TUESDAYS = pd.date_range("2026-06-02 14:00", "2026-11-17 14:00", freq="7D", tz="UTC")


def cmd_events() -> pd.DataFrame:
    m = pd.read_parquet(DATA / "markets.parquet")
    s = pd.read_parquet(DATA / "series.parquet")[["series_ticker", "category", "fee_multiplier"]]
    m = m.merge(s, on="series_ticker", how="left")
    m["vol"] = pd.to_numeric(m.volume_fp, errors="coerce").fillna(0)
    m = m[(m.market_type == "binary") & m.result.isin(["yes", "no"]) & (m.vol >= MIN_VOLUME)].copy()
    m["open"] = pd.to_datetime(m.open_time, utc=True, format="ISO8601")
    m["close"] = pd.to_datetime(m.close_time, utc=True, format="ISO8601")
    m = m[m.close > T0 + pd.Timedelta(days=1)]
    ev = m.groupby("event_ticker").agg(open=("open", "min"), close=("close", "max"))

    def dec(r):
        c = [t for t in TUESDAYS if r.open < t <= r.close - pd.Timedelta(hours=24) and t >= T0]
        return c[-1] if c else pd.NaT

    ev["t"] = ev.apply(dec, axis=1)
    ev = ev.dropna(subset=["t"])
    m = m.merge(ev[["t"]], left_on="event_ticker", right_index=True)
    # 决策时合约必须已开盘、尚未关闭
    m = m[(m.open < m.t) & (m.close > m.t)]
    m = m.sort_values(["event_ticker", "vol"], ascending=[True, False]).groupby("event_ticker").head(MAX_PER_EVENT)
    cols = ["ticker", "event_ticker", "series_ticker", "category", "fee_multiplier", "title", "subtitle",
            "yes_sub_title", "open", "close", "t", "vol", "result", "source"]
    m = m[cols].reset_index(drop=True)
    m.to_parquet(LDIR / "events.parquet", index=False)
    print(f"事件 {m.event_ticker.nunique()} 个，合约 {len(m)} 个")
    print(m.groupby("category").agg(events=("event_ticker", "nunique"), markets=("ticker", "size")))
    return m


def cmd_rules(c: Client) -> None:
    m = pd.read_parquet(LDIR / "events.parquet")
    out = LDIR / "rules.parquet"
    have = set(pd.read_parquet(out).ticker) if out.exists() else set()
    rows = [pd.read_parquet(out)] if out.exists() else []
    for src, path in (("historical", "/historical/markets"), ("live", "/markets")):
        todo = [t for t in m[m.source == src].ticker if t not in have]
        for i in range(0, len(todo), 50):
            chunk = todo[i:i + 50]
            d = c.get(path, {"tickers": ",".join(chunk), "limit": 100})
            rows.append(pd.DataFrame([{"ticker": x["ticker"], "rules_primary": x.get("rules_primary", "")}
                                      for x in d.get("markets", [])]))
    df = pd.concat(rows, ignore_index=True).drop_duplicates("ticker")
    df.to_parquet(out, index=False)
    print(f"规则：{len(df)} / {len(m)}")


def cmd_quotes(c: Client) -> None:
    """决策时点 t 之前最后一根小时 K 线的收盘买一/卖一。"""
    m = pd.read_parquet(LDIR / "events.parquet")
    out = LDIR / "quotes.parquet"
    rows = pd.read_parquet(out).to_dict("records") if out.exists() else []
    have = {r["ticker"] for r in rows}
    todo = m[~m.ticker.isin(have)]
    print(f"待取报价 {len(todo)}", flush=True)
    for i, r in enumerate(todo.itertuples(index=False), 1):
        t = int(r.t.timestamp())
        path = (f"/historical/markets/{r.ticker}/candlesticks" if r.source == "historical"
                else f"/series/{r.series_ticker}/markets/{r.ticker}/candlesticks")
        d = c.get(path, {"start_ts": t - 72 * 3600, "end_ts": t, "period_interval": 60})
        best = None
        for k in d.get("candlesticks", []) or []:
            if k["end_period_ts"] > t:
                continue
            def g(side):
                x = k.get(side) or {}
                v = x.get("close", x.get("close_dollars"))
                return float(v) if v not in (None, "") else None
            best = {"ticker": r.ticker, "quote_ts": k["end_period_ts"], "bid": g("yes_bid"), "ask": g("yes_ask")}
        rows.append(best or {"ticker": r.ticker, "quote_ts": None, "bid": None, "ask": None})
        if i % 500 == 0 or i == len(todo):
            pd.DataFrame(rows).to_parquet(out, index=False)
            print(f"  {i}/{len(todo)}", flush=True)


STOP = set("""will the a an be by of in on to for at than more less above below or and is are was were it its this that
with from as before after between how many much what which who when does do did any least most over under reach
kalshi market yes no""".split())


def query_for(titles: list[str], series_title: str = "") -> str:
    def words(t):
        t = re.sub(r"(?<![A-Za-z0-9\-.])\d+(\.\d+)?%?", " ", t)
        return [w.rstrip(".") for w in re.findall(r"[A-Za-z][A-Za-z0-9\-'.]*", t) if w.lower() not in STOP]
    w = words(titles[0])
    if len(w) < 2:
        w = words(series_title) + w
    return " ".join(w[:8])


def cmd_gnews() -> None:
    m = pd.read_parquet(LDIR / "events.parquet")
    gdir = LDIR / "gnews"
    gdir.mkdir(exist_ok=True)
    st = pd.read_parquet(DATA / "series.parquet").set_index("series_ticker").title.to_dict()
    ev = m.groupby("event_ticker").agg(t=("t", "first"), titles=("title", list),
                                       series=("series_ticker", "first")).reset_index()
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (research)"
    n = 0
    for r in ev.itertuples(index=False):
        f = gdir / f"{r.event_ticker}.json"
        if f.exists():
            continue
        q = query_for(r.titles, st.get(r.series, ""))
        after = (r.t - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        before = r.t.strftime("%Y-%m-%d")
        url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(f"{q} after:{after} before:{before}")
               + "&hl=en-US&gl=US&ceid=US:en")
        items = []
        for attempt in range(4):
            try:
                resp = s.get(url, timeout=30)
                if resp.status_code == 200:
                    for it in re.findall(r"<item>(.*?)</item>", resp.text, re.S):
                        title = re.search(r"<title>(.*?)</title>", it, re.S)
                        pub = re.search(r"<pubDate>(.*?)</pubDate>", it)
                        if not title or not pub:
                            continue
                        dt = pd.Timestamp(parsedate_to_datetime(pub.group(1))).tz_convert("UTC")
                        if dt < r.t:
                            items.append({"title": html.unescape(title.group(1)).strip(), "pub": dt.isoformat()})
                    break
                time.sleep(10 * (attempt + 1))
            except requests.RequestException:
                time.sleep(10 * (attempt + 1))
        f.write_text(json.dumps({"query": q, "t": r.t.isoformat(), "items": items[:10]}, ensure_ascii=False))
        n += 1
        if n % 100 == 0:
            print(f"  gnews {n}", flush=True)
        time.sleep(2.0)
    print("gnews done", flush=True)


def _tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z\-']+", s.lower()) if w not in STOP and len(w) > 2]


def cmd_benzinga(k: int = 8) -> None:
    """BM25：每个事件用合约标题做查询，在 t 之前 7 天的项目新闻库里取前 k 条。"""
    m = pd.read_parquet(LDIR / "events.parquet")
    news = pd.read_parquet(ROOT / "data" / "news_raw.parquet", columns=["id", "created_at", "headline", "summary"])
    news["created_at"] = pd.to_datetime(news.created_at, utc=True)
    news = news[news.created_at >= T0 - pd.Timedelta(days=8)].sort_values("created_at").reset_index(drop=True)
    text = (news.headline.fillna("") + " " + news.summary.fillna("").str[:300])
    toks = [_tok(x) for x in text]
    ts = news.created_at.values
    ev = m.groupby("event_ticker").agg(t=("t", "first"), titles=("title", lambda x: " ".join(list(x)[:3]))).reset_index()
    out = {}
    for r in ev.itertuples(index=False):
        lo = np.searchsorted(ts, (r.t - pd.Timedelta(days=7)).to_datetime64())
        hi = np.searchsorted(ts, r.t.to_datetime64())          # 严格早于 t
        q = set(_tok(r.titles))
        if hi <= lo or not q:
            out[r.event_ticker] = []
            continue
        docs = toks[lo:hi]
        N = len(docs)
        avgdl = np.mean([len(d) for d in docs]) or 1.0
        df = {w: 0 for w in q}
        for d in docs:
            for w in q & set(d):
                df[w] += 1
        idf = {w: np.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) for w in q}
        scores = np.zeros(N)
        for j, d in enumerate(docs):
            if not d:
                continue
            tf = {}
            for w in d:
                if w in q:
                    tf[w] = tf.get(w, 0) + 1
            if tf:
                L = len(d)
                scores[j] = sum(idf[w] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * L / avgdl)) for w, f in tf.items())
        top = np.argsort(-scores)[:k]
        out[r.event_ticker] = [{"headline": news.headline.iloc[lo + j], "summary": str(news.summary.iloc[lo + j])[:300],
                                "pub": news.created_at.iloc[lo + j].isoformat()} for j in top if scores[j] > 0]
    (LDIR / "benzinga.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"benzinga：{len(out)} 个事件，平均 {np.mean([len(v) for v in out.values()]):.1f} 条")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["events", "rules", "quotes", "gnews", "benzinga"])
    a = p.parse_args(argv)
    if a.step == "events":
        cmd_events()
    elif a.step == "rules":
        cmd_rules(Client(rate_per_sec=4))
    elif a.step == "quotes":
        cmd_quotes(Client(rate_per_sec=5))
    elif a.step == "gnews":
        cmd_gnews()
    else:
        cmd_benzinga()


if __name__ == "__main__":
    main(sys.argv[1:])
