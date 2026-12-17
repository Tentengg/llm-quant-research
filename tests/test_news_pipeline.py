"""P5 新闻 + LLM 流水线测试。全部用假客户端，不调用任何真实 API；数据写到临时目录。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from anthropic.types.messages import MessageBatchIndividualResponse

from quant.data import news
from quant.features import news_features as nf
from quant.llm import news_scorer as ns
from quant.llm.anonymize import Anonymizer, company_label, name_variants


@pytest.fixture(autouse=True)
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


NAME_MAP = {
    "AAPL": "Apple Inc.", "MS": "Morgan Stanley", "TGT": "Target Corporation", "BALL": "Ball Corporation",
    "BRK-B": "Berkshire Hathaway", "MMM": "3M", "NWSA": "News Corp (Class A)", "LOW": "Lowe's",
    "JPM": "JPMorgan Chase", "XOM": "ExxonMobil",
}


@pytest.fixture
def anon():
    return Anonymizer(NAME_MAP, non_company={"SPY", "QQQ", "XLK"})


# ===========================================================================
# Alpaca 新闻下载
# ===========================================================================
def raw_article(i, created, symbols=("AAPL",), updated=None, headline=None):
    return {"id": i, "headline": headline or f"Headline {i}", "summary": f"Summary {i} &amp; more",
            "created_at": created, "updated_at": updated or created, "symbols": list(symbols),
            "source": "benzinga", "url": f"https://x/{i}", "author": "Benzinga Newsdesk", "content": "",
            "images": []}


class FakeNewsClient:
    """模拟 RESTClient.get("/news", params)：按 page_token 返回分页结果。"""

    def __init__(self, pages_by_key, fail_first=0):
        self.pages_by_key = pages_by_key   # (symbols, start[:7]) -> list of pages
        self.calls = []
        self.fail_first = fail_first

    def get(self, path, data=None):
        assert path == "/news"
        self.calls.append(dict(data))
        if self.fail_first > 0:
            self.fail_first -= 1
            err = Exception("rate limited")
            err.status_code = 429
            raise err
        key = (data.get("symbols"), str(data["start"])[:7])
        pages = self.pages_by_key.get(key, [[]])
        tok = data.get("page_token")
        i = int(tok[1:]) if tok else 0
        resp = {"news": pages[i]}
        if i + 1 < len(pages):
            resp["next_page_token"] = f"p{i + 1}"
        return resp


def test_fetch_window_paginates_and_parses():
    pages = [[raw_article(1, "2020-01-02T14:00:00Z", ["AAPL", "BRK.B"]), raw_article(2, "2020-01-03T14:00:00Z")],
             [raw_article(3, "2020-01-04T14:00:00Z")],
             [raw_article(3, "2020-01-04T14:00:00Z"), raw_article(4, "2020-01-05T14:00:00Z")]]
    client = FakeNewsClient({("AAPL,BRK.B", "2020-01"): pages})
    sleeps = []
    w = news.month_windows("2020-01-01", "2020-02-01")[0]
    df = news.fetch_window(client, ["AAPL", "BRK.B"], w, throttle=0.1, sleep=sleeps.append)
    assert len(client.calls) == 3
    assert [c.get("page_token") for c in client.calls] == [None, "p1", "p2"]
    c0 = client.calls[0]
    assert c0["symbols"] == "AAPL,BRK.B" and c0["sort"] == "asc" and c0["limit"] == 50
    assert c0["include_content"] is False
    assert sorted(df["id"]) == [1, 2, 3, 4]                      # 页间重复的 id 去重
    assert list(df.columns) == news.COLUMNS
    assert str(df["created_at"].dt.tz) == "UTC"
    assert df.loc[df["id"] == 1, "symbols"].iloc[0] == ["AAPL", "BRK-B"]   # 点号 → 项目写法
    assert df.loc[df["id"] == 1, "summary"].iloc[0] == "Summary 1 & more"  # HTML 实体解码
    assert sleeps == [0.1, 0.1]                                   # 每翻一页节流一次


def test_fetch_retries_on_429():
    client = FakeNewsClient({("AAPL", "2020-01"): [[raw_article(1, "2020-01-02T14:00:00Z")]]}, fail_first=2)
    sleeps = []
    w = news.month_windows("2020-01-01", "2020-02-01")[0]
    df = news.fetch_window(client, ["AAPL"], w, sleep=sleeps.append)
    assert len(df) == 1 and len(client.calls) == 3
    assert sleeps[:2] == [5.0, 10.0]   # 指数退避


def test_fetch_raises_on_non_retryable_error():
    class Bad:
        def get(self, path, data=None):
            e = Exception("forbidden")
            e.status_code = 403
            raise e

    w = news.month_windows("2020-01-01", "2020-02-01")[0]
    with pytest.raises(Exception, match="forbidden"):
        news.fetch_window(Bad(), ["AAPL"], w, sleep=lambda s: None)


def test_download_is_resumable_and_dedupes(tmp_data):
    jan = [[raw_article(1, "2020-01-02T14:00:00Z", ["AAPL", "MS"])]]
    feb = [[raw_article(2, "2020-02-03T14:00:00Z", ["MS"])]]
    pages = {("AAPL", "2020-01"): jan, ("AAPL", "2020-02"): [[]],
             # 同一篇文章也出现在 MS 批次里，且有更新版本
             ("MS", "2020-01"): [[raw_article(1, "2020-01-02T14:00:00Z", ["AAPL", "MS"],
                                              updated="2020-01-02T15:00:00Z", headline="Updated")]],
             ("MS", "2020-02"): feb}
    client = FakeNewsClient(pages)
    now = pd.Timestamp("2020-02-15T00:00:00Z")      # 2 月窗口还没结束
    df = news.download(["AAPL", "MS"], "2020-01-01", "2020-03-01", client=client, sleep=lambda s: None,
                       now=now, throttle=0, consolidate_every=10_000, batch_size=1)
    assert sorted(df["id"]) == [1, 2]
    assert df.loc[df["id"] == 1, "headline"].iloc[0] == "Updated"   # 保留 updated_at 最新的
    assert (tmp_data / "news_raw.parquet").exists()
    n_first = len(client.calls)

    # 再跑一次：1 月窗口已完成，跳过；2 月窗口是 partial，重新下载
    news.download(["AAPL", "MS"], "2020-01-01", "2020-03-01", client=client, sleep=lambda s: None,
                  now=now, throttle=0, batch_size=1)
    second = client.calls[n_first:]
    assert all(str(c["start"]).startswith("2020-02") for c in second) and len(second) >= 1

    # 2 月结束之后再跑：2 月变成完成，partial 文件被删掉
    later = pd.Timestamp("2020-04-01T00:00:00Z")
    news.download(["AAPL", "MS"], "2020-01-01", "2020-03-01", client=client, sleep=lambda s: None,
                  now=later, throttle=0, batch_size=1)
    assert not list((tmp_data / "news_raw_parts").glob("*_partial.parquet"))
    n_done = len(client.calls)
    news.download(["AAPL", "MS"], "2020-01-01", "2020-03-01", client=client, sleep=lambda s: None,
                  now=later, throttle=0, batch_size=1)
    assert len(client.calls) == n_done                               # 全部完成，不再请求


def test_symbol_batches_and_windows():
    b = news.symbol_batches([f"T{i}" for i in range(120)] + ["BRK-B"], size=50)
    assert [len(x) for x in b] == [50, 50, 21] and "BRK.B" in sum(b, [])
    w = news.month_windows("2020-01-15", "2020-03-10")
    assert [x.start.strftime("%Y-%m-%d") for x in w] == ["2020-01-15", "2020-02-01", "2020-03-01"]
    assert w[-1].end == pd.Timestamp("2020-03-10", tz="UTC")


# ===========================================================================
# 匿名化
# ===========================================================================
def test_anonymizer_companies_tickers_people_dates(anon):
    r = anon.anonymize(
        "Apple CEO Tim Cook Says iPhone Demand Strong; Morgan Stanley Raises Apple Price Target To $200",
        "Apple Inc. (NASDAQ:AAPL) reported Q3 2019 EPS of $2.18 on July 30, 2019. Analyst Katy Huberty "
        "said the quarter was strong. $AAPL rose 2% and SPY gained.",
        ["AAPL", "MS", "SPY"])
    text = r.headline + " " + r.summary
    for leak in ("Apple", "AAPL", "Morgan Stanley", "Tim Cook", "Katy Huberty", "2019", "July 30"):
        assert leak not in text, leak
    assert r.label_to_ticker == {"Company A": "AAPL", "Company B": "MS"}
    assert "Company A CEO" in r.headline and "Company B Raises Company A Price Target" in r.headline
    assert "Q3 [YEAR]" in r.summary and "[DATE]" in r.summary and "SPY" in r.summary   # ETF 不当公司
    assert "iPhone Demand Strong" in r.headline and "EPS of $2.18" in r.summary        # 事件内容保留


def test_anonymizer_ambiguous_names(anon):
    r = anon.anonymize("Target Corp. Beats Q4 Estimates; Analyst Raises Price Target",
                       "Target (NYSE: TGT) shares rose; Ball Corporation was not mentioned in the deal.", ["TGT"])
    assert r.headline.startswith("Company A Beats") and "Price Target" in r.headline
    assert "Company A (Company A)" in r.summary
    # Ball 不在 symbols 里且是普通单词 → 全局扫描不替换 "Ball"，但完整的 "Ball Corporation" 也属于模糊名
    r2 = anon.anonymize("The ball is in the Fed's court", "Rates were left unchanged.", [])
    assert r2.headline == "The ball is in the Fed's court"
    r3 = anon.anonymize("Analyst Ratings Roundup: Ball Upgraded", "Ball Corp was upgraded.", ["BALL"])
    assert r3.headline == "Analyst Ratings Roundup: Company A Upgraded" and r3.summary == "Company A was upgraded."


def test_anonymizer_other_sp500_names_and_suffixes(anon):
    r = anon.anonymize("Berkshire Hathaway Takes Stake In JPMorgan Chase",
                       "Warren Buffett, CEO of Berkshire, bought shares on March 5. Mr. Buffett declined to comment. "
                       "3M Company and Lowe's were unaffected; News Corp shares flat.",
                       ["BRK.B"])
    assert r.headline == "Company A Takes Stake In Company B"
    assert r.label_to_ticker["Company A"] == "BRK-B" and r.label_to_ticker["Company B"] == "JPM"
    assert "Buffett" not in r.summary and "the company's CEO of Company A" in r.summary
    assert "the executive declined" in r.summary and "[DATE]" in r.summary
    assert "3M" not in r.summary and "Lowe's" not in r.summary
    assert "Company A Company" not in r.summary                  # 标签后面的 "Company"/"Inc." 后缀去掉
    assert "News Corp" not in r.summary                           # 多词名字全局替换


def test_anonymizer_political_titles_keep_role(anon):
    r = anon.anonymize("President Trump Announces Tariffs; Fed Chair Jerome Powell Responds",
                       "The tariffs take effect 2018-07-06.", [])
    assert r.headline == "President Announces Tariffs; Fed Chair Responds"
    assert r.summary == "The tariffs take effect [DATE]."


def test_anonymizer_does_not_eat_common_words(anon):
    r = anon.anonymize("IT Spending Is ON The Rise, ALL Agree", "A low-cost plan; LOW rates.", ["LOW"])
    assert r.headline == "IT Spending Is ON The Rise, ALL Agree"   # 常见大写词不当代码
    assert "LOW rates" in r.summary


def test_name_variants_and_labels():
    v = name_variants("Alphabet Inc. (Class A)")
    assert "Alphabet" in v and "Alphabet Inc." in v
    assert "Texas Pacific Land" in name_variants("Texas Pacific Land Corporation")
    assert company_label(0) == "Company A" and company_label(25) == "Company Z" and company_label(26) == "Company AA"


# ===========================================================================
# Claude 打分：请求构造
# ===========================================================================
def sample_articles():
    return pd.DataFrame({
        "id": [101, 102, 103],
        "created_at": pd.to_datetime(["2020-01-06T14:00:00Z", "2020-01-06T22:00:00Z", "2020-01-07T15:00:00Z"]),
        "headline": ["Apple Beats Q1 Estimates", "Morgan Stanley Downgrades Target", "Fed Hikes Rates"],
        "summary": ["Apple Inc. reported record revenue.", "Target Corporation cut to Underweight.", "Surprise move."],
        "symbols": [["AAPL"], ["MS", "TGT"], []],
    })


def test_build_batch_requests_structure(anon):
    reqs = ns.build_batch_requests(sample_articles(), anonymizer=anon)
    assert [r["custom_id"] for r in reqs] == ["n101", "n102", "n103"]
    p = reqs[0]["params"]
    assert p["model"] == "claude-haiku-5-5"
    assert p["output_config"]["effort"] == "low"
    assert p["output_config"]["format"]["type"] == "json_schema"
    assert p["output_config"]["format"]["schema"]["properties"]["event_type"]["enum"] == list(ns.EVENT_TYPES)
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["system"][0]["text"] == ns.SYSTEM_PROMPT
    for bad in ("temperature", "top_p", "top_k"):
        assert bad not in p
    # Haiku 5.5 做纯事实抽取：显式关闭思考以节省输出 token（effort=low 时允许）
    assert p["thinking"] == {"type": "disabled"}
    assert p["messages"][-1]["role"] == "user"                      # 没有 prefill
    assert "Apple" not in p["messages"][0]["content"] and "Company A" in p["messages"][0]["content"]
    # 系统提示在所有请求之间逐字节相同（缓存前缀）
    assert len({json.dumps(r["params"]["system"]) for r in reqs}) == 1
    assert ns.system_prompt_tokens() > 600                          # 超过 Haiku 5.5 的最小可缓存长度（512）


def test_chunk_requests_by_count_and_bytes(anon):
    reqs = ns.build_batch_requests(sample_articles(), anonymizer=anon)
    assert [len(c) for c in ns.chunk_requests(reqs, max_n=2)] == [2, 1]
    one = len(json.dumps(reqs[0]).encode())
    assert [len(c) for c in ns.chunk_requests(reqs, max_bytes=one + 10)] == [1, 1, 1]


# ===========================================================================
# Claude 打分：批处理结果（乱序、失败、过期）
# ===========================================================================
def ok_message(payload, thinking_first=True, stop_reason="end_turn", usage=(500, 120, 0, 1000)):
    content = [{"type": "thinking", "thinking": "", "signature": "sig"}] if thinking_first else []
    content.append({"type": "text", "text": json.dumps(payload)})
    return {"id": "msg_x", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1],
                      "cache_creation_input_tokens": usage[2], "cache_read_input_tokens": usage[3]}}


def result(cid, kind, **kw):
    if kind == "succeeded":
        r = {"type": "succeeded", "message": kw["message"]}
    elif kind == "errored":
        r = {"type": "errored", "error": {"type": "error", "error": {"type": kw["etype"], "message": "boom"}}}
    else:
        r = {"type": kind}
    return MessageBatchIndividualResponse.model_validate({"custom_id": cid, "result": r})


def payload(companies, event="earnings", conf=0.9, mkt=(0, 0, 0)):
    return {"event_type": event, "horizon": "days", "confidence": conf, "market_direction": mkt[0],
            "market_magnitude": mkt[1], "market_surprise": mkt[2], "companies": companies}


def fake_results():
    return [
        result("n103", "succeeded", message=ok_message(payload([], "macro_policy", 0.8, (-2, 3, 3)))),
        result("n999", "succeeded", message=ok_message(payload([]))),           # 不认识的 custom_id
        result("n101", "succeeded", message=ok_message(payload(
            [{"label": "Company A", "direction": 2, "magnitude": 2, "surprise": 2, "relevance": 1.4},
             {"label": "Company Q", "direction": 1, "magnitude": 1, "surprise": 0, "relevance": 0.5}], conf=1.7))),
        result("n102", "succeeded", message=ok_message(payload(
            [{"label": "Company B", "direction": -1, "magnitude": 2, "surprise": 1, "relevance": 1.0},
             {"label": "Company A", "direction": 0, "magnitude": 0, "surprise": 0, "relevance": 0.2}],
            "analyst_rating"), thinking_first=False)),
    ]


def test_collect_results_out_of_order_with_failures(anon):
    arts = pd.concat([sample_articles(), pd.DataFrame({
        "id": [104, 105, 106, 107, 108], "created_at": pd.to_datetime(["2020-01-08T15:00:00Z"] * 5),
        "headline": ["x"] * 5, "summary": ["y"] * 5, "symbols": [[]] * 5})], ignore_index=True)
    _, meta = ns.prepare(arts, anonymizer=anon)
    res = fake_results() + [
        result("n104", "errored", etype="invalid_request_error"),
        result("n105", "errored", etype="overloaded_error"),
        result("n106", "expired"),
        result("n107", "canceled"),
        result("n108", "succeeded", message=ok_message(payload([]), stop_reason="refusal")),
    ]
    res = res[::-1]   # 再打乱一次顺序
    scores, fails, usage = ns.collect_results(res, meta, ns.HAIKU_MODEL, "batch_1")

    a = scores[scores["id"] == 101].set_index("ticker")
    assert set(a.index) == {"AAPL", ns.MARKET}                       # 虚构的 Company Q 被丢弃
    assert a.loc["AAPL", "direction"] == 2 and a.loc["AAPL", "relevance"] == 1.0   # 超范围截断
    assert a.loc["AAPL", "confidence"] == 1.0
    b = scores[scores["id"] == 102].set_index("ticker")
    assert b.loc["TGT", "direction"] == -1 and b.loc["MS", "relevance"] == 0.2      # 标签按本文映射
    assert b.loc["TGT", "event_type"] == "analyst_rating"
    m = scores[(scores["id"] == 103)].set_index("ticker")
    assert list(m.index) == [ns.MARKET] and m.loc[ns.MARKET, "direction"] == -2
    assert m.loc[ns.MARKET, "created_at"] == pd.Timestamp("2020-01-07T15:00:00Z")
    assert 999 not in set(scores["id"])

    f = fails.set_index("id")
    assert set(f.index) == {104, 105, 106, 107, 108}
    assert not f.loc[104, "retryable"] and f.loc[105, "retryable"] and f.loc[106, "retryable"]
    assert f.loc[106, "status"] == "expired" and f.loc[107, "status"] == "canceled"
    assert f.loc[108, "status"] == "refusal"
    assert usage["input_tokens"] == 500 * 4 and usage["cache_read_input_tokens"] == 1000 * 4


class FakeBatches:
    def __init__(self, results, statuses=("in_progress", "ended")):
        self._results = results
        self._statuses = list(statuses)
        self.created = []

    def create(self, requests):
        self.created.append(list(requests))
        return SimpleNamespace(id=f"msgbatch_{len(self.created)}", processing_status="in_progress")

    def retrieve(self, batch_id):
        st = self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0]
        return SimpleNamespace(id=batch_id, processing_status=st,
                               request_counts=SimpleNamespace(processing=1, succeeded=0, errored=0))

    def results(self, batch_id):
        return iter(self._results)


class FakeAnthropic:
    def __init__(self, batches=None, parse_response=None):
        self.messages = SimpleNamespace(batches=batches, parse=self._parse)
        self._parse_response = parse_response
        self.parse_calls = []

    def _parse(self, **kw):
        self.parse_calls.append(kw)
        return self._parse_response


def test_submit_poll_collect_end_to_end(anon, tmp_data):
    fb = FakeBatches(fake_results())
    client = FakeAnthropic(batches=fb)
    ids = ns.submit_batch(sample_articles(), client, anonymizer=anon)
    assert ids == ["msgbatch_1"] and len(fb.created[0]) == 3
    assert ns.pending_batches() == ["msgbatch_1"]
    # 打分前：3 篇都在待处理批次里，不应重复提交
    assert ns.articles_to_score(sample_articles()).empty
    sleeps = []
    scores = ns.poll_and_collect("msgbatch_1", client, poll_interval=5, sleep=sleeps.append)
    assert sleeps == [5]                                             # 第一次 in_progress，等一次
    assert set(scores["id"]) == {101, 102, 103}
    assert ns.pending_batches() == []
    saved = ns.load_scores()
    assert len(saved) == len(scores) and set(saved["model"]) == {"claude-haiku-5-5"}
    assert ns.articles_to_score(sample_articles()).empty             # 已打分
    # 重复收回同一批结果不会产生重复行
    ns.save_scores(scores)
    assert len(ns.load_scores()) == len(scores)


def test_score_one_uses_parse_with_same_schema(anon):
    parsed = ns.NewsScore.model_validate(payload(
        [{"label": "Company A", "direction": 1, "magnitude": 2, "surprise": 1, "relevance": 0.9}]))
    client = FakeAnthropic(parse_response=SimpleNamespace(stop_reason="end_turn", parsed_output=parsed))
    art = {"id": 7, "created_at": pd.Timestamp("2026-08-03T13:00:00Z"), "headline": "Apple raises guidance",
           "summary": "Apple Inc. lifted its outlook.", "symbols": ["AAPL"]}
    out = ns.score_one(art, client, anonymizer=anon)
    kw = client.parse_calls[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["output_format"] is ns.NewsScore
    assert kw["output_config"] == {"effort": "low"} and kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Apple" not in kw["messages"][0]["content"]
    assert set(out["ticker"]) == {"AAPL", ns.MARKET} and out.set_index("ticker").loc["AAPL", "direction"] == 1
    # 拒答 → 空表
    client2 = FakeAnthropic(parse_response=SimpleNamespace(stop_reason="refusal", parsed_output=None))
    assert ns.score_one(art, client2, anonymizer=anon).empty


def test_estimate_cost_matches_hand_calc():
    e = ns.estimate_cost(1_000_000, avg_tokens=200, output_tokens=300, system_tokens=1000, cache_hit_rate=0.0)
    # 输入 1.2B token × $0.10/M = $120；输出 0.3B × $0.50/M = $150；批处理五折 → $135
    assert e["total_usd"] == pytest.approx(135.0)
    e2 = ns.estimate_cost(1_000_000, avg_tokens=200, output_tokens=300, system_tokens=1000, cache_hit_rate=1.0)
    # 输入 0.2B × 0.10 = 20；缓存读 1B × 0.01 = 10；输出 150 → (20+10+150)/2 = 90
    assert e2["total_usd"] == pytest.approx(90.0)
    e3 = ns.estimate_cost(1000, avg_tokens=200, output_tokens=1000, system_tokens=1000, model=ns.OPUS_MODEL,
                          batch=False)
    assert e3["total_usd"] == pytest.approx((1.2e6 * 4 + 1e6 * 20) / 1e6)


def test_select_for_deep():
    s = pd.DataFrame({"id": [1, 1, 2, 3, 4], "model": [ns.HAIKU_MODEL] * 5,
                      "ticker": ["A", ns.MARKET, "B", ns.MARKET, "C"], "magnitude": [3, 0, 2, 3, 2],
                      "surprise": [0, 0, 2, 3, 2], "relevance": [1.0, 1.0, 0.9, 1.0, 0.2]})
    assert ns.select_for_deep(s) == {1, 2, 3}


# ===========================================================================
# 时点对齐
# ===========================================================================
CAL = pd.DatetimeIndex(pd.to_datetime([
    "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07",
    "2020-07-02", "2020-07-06",                         # 7/3 休市（独立日调休）
    "2020-11-25", "2020-11-27", "2020-11-30",           # 11/27 感恩节次日半日市
]), name="date")


@pytest.mark.parametrize("ts, expected", [
    ("2020-01-02T20:54:00Z", "2020-01-02"),   # 15:54 ET（冬令时 UTC-5）→ 当天收盘前 6 分钟，可用
    ("2020-01-02T20:55:00Z", "2020-01-03"),   # 15:55 ET：T+5 分钟 = 16:00，不算"晚于"→ 次日
    ("2020-01-02T20:56:00Z", "2020-01-03"),   # 15:56 ET → 次日
    ("2020-01-02T21:00:00Z", "2020-01-03"),   # 16:00 ET 收盘那一刻 → 次日
    ("2020-01-03T23:30:00Z", "2020-01-06"),   # 周五盘后 → 周一
    ("2020-01-04T15:00:00Z", "2020-01-06"),   # 周六 → 周一
    ("2020-01-05T23:59:00Z", "2020-01-06"),   # 周日晚 → 周一
    ("2020-01-06T05:00:00Z", "2020-01-06"),   # 周一凌晨（盘前）→ 周一
    ("2020-07-02T19:54:00Z", "2020-07-02"),   # 夏令时：15:54 ET = 19:54 UTC
    ("2020-07-02T19:56:00Z", "2020-07-06"),   # 15:56 ET，7/3 休市 → 7/6
    ("2020-11-27T17:54:00Z", "2020-11-27"),   # 半日市 13:00 收盘：12:54 ET 可用
    ("2020-11-27T17:56:00Z", "2020-11-30"),   # 12:56 ET → 下一个交易日
    ("2020-11-27T19:00:00Z", "2020-11-30"),   # 14:00 ET（按 16:00 算会偷看）→ 下一个交易日
])
def test_assign_trading_day(ts, expected):
    got = nf.assign_trading_day([pd.Timestamp(ts)], CAL)
    assert got.iloc[0] == pd.Timestamp(expected)


def test_assign_beyond_calendar_is_nat_and_extension_works():
    got = nf.assign_trading_day([pd.Timestamp("2020-11-30T22:00:00Z")], CAL)
    assert pd.isna(got.iloc[0])
    ext = nf.extend_calendar(CAL)
    got = nf.assign_trading_day([pd.Timestamp("2020-11-30T22:00:00Z")], ext)
    assert got.iloc[0] == pd.Timestamp("2020-12-01")


# ===========================================================================
# 特征
# ===========================================================================
def score_rows(rows):
    df = pd.DataFrame(rows, columns=["id", "model", "ticker", "created_at", "event_type", "direction",
                                     "magnitude", "surprise", "relevance", "confidence"])
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["label"], df["horizon"], df["batch_id"] = "", "days", ""
    return df


def test_stock_features_hand_values():
    cal = pd.bdate_range("2021-03-01", periods=10)   # 无节假日
    H = ns.HAIKU_MODEL
    s = score_rows([
        (1, H, "AAA", "2021-03-01T15:00:00Z", "earnings", 2, 2, 2, 1.0, 0.5),    # 当天 → s=2
        (2, H, "AAA", "2021-03-01T21:30:00Z", "guidance", -1, 3, 1, 1.0, 1.0),   # 盘后 → 3/2，s=-3
        (3, H, "BBB", "2021-03-03T14:00:00Z", "product", 1, 1, 0, 0.5, 1.0),     # s=0.5
        (3, ns.OPUS_MODEL, "BBB", "2021-03-03T14:00:00Z", "product", 2, 2, 0, 1.0, 1.0),  # Opus 优先 → s=4
        (4, H, ns.MARKET, "2021-03-03T14:00:00Z", "macro_policy", -2, 3, 3, 1.0, 0.5),
    ])
    f = nf.stock_news_features(s, cal).set_index(["date", "ticker"])
    d = lambda x: pd.Timestamp(x)  # noqa: E731
    assert f.loc[(d("2021-03-01"), "AAA"), "news_s1"] == pytest.approx(2.0)
    assert f.loc[(d("2021-03-02"), "AAA"), "news_s1"] == pytest.approx(-3.0)
    assert f.loc[(d("2021-03-02"), "AAA"), "news_s5"] == pytest.approx(-1.0)
    assert f.loc[(d("2021-03-05"), "AAA"), "news_age"] == 3
    assert f.loc[(d("2021-03-05"), "AAA"), "news_n5"] == 2
    assert f.loc[(d("2021-03-05"), "AAA"), "news_cnt5_guidance"] == 1
    assert f.loc[(d("2021-03-03"), "BBB"), "news_s1"] == pytest.approx(4.0)
    assert f.loc[(d("2021-03-03"), "BBB"), "news_n1"] == 1               # 只用了 Opus 那一行
    assert (d("2021-03-02"), "BBB") not in f.index                     # 新闻出现之前没有行
    assert ns.MARKET not in set(f.index.get_level_values("ticker"))
    m = nf.market_news_features(s, cal).set_index("date")
    assert m.loc[d("2021-03-03"), "macro_tone1"] == pytest.approx(-3.0)
    assert m.loc[d("2021-03-05"), "macro_neg5"] == pytest.approx(-3.0)
    assert m.loc[d("2021-03-03"), "macro_cnt5_macro_policy"] == 1
    assert m.loc[d("2021-03-02"), "macro_n1"] == 0


def random_scores(cal, n_articles=2500, seed=0):
    """随机新闻：每篇文章一个发布时间，挂 1–2 个代码（含 __MARKET__ 行）；部分文章另有 Opus 打分（同一时间）。"""
    rng = np.random.default_rng(seed)
    start = cal[0].tz_localize("UTC") - pd.Timedelta(days=3)
    span = (cal[-1] - cal[0]).total_seconds() + 6 * 86400
    rows = []
    for i in range(n_articles):
        ts = start + pd.Timedelta(seconds=float(rng.uniform(0, span)))
        models = [ns.HAIKU_MODEL] + ([ns.OPUS_MODEL] if rng.random() < 0.2 else [])
        macro = rng.random() < 0.3
        ev = rng.choice(["macro_policy", "geopolitical", "other"]) if macro else rng.choice(list(ns.EVENT_TYPES))
        tickers = [ns.MARKET] + list(rng.choice(["AAA", "BBB", "CCC", "DDD"], rng.integers(0, 3), replace=False))
        for m in models:
            for t in tickers:
                rows.append((i, m, t, ts, ev, int(rng.integers(-2, 3)), int(rng.integers(0, 4)),
                             int(rng.integers(0, 4)), float(rng.uniform(0, 1)), float(rng.uniform(0, 1))))
    return score_rows(rows)


def test_news_features_have_no_lookahead():
    """截断测试：只用截至第 t 天收盘（及 t 的交易日历）的数据算一遍，与用全部数据算的第 t 天特征必须完全相同。"""
    cal = pd.DatetimeIndex(pd.bdate_range("2019-01-01", periods=260).delete([15, 40, 41, 120]), name="date")
    s = random_scores(cal)
    full_st = nf.stock_news_features(s, cal).set_index(["date", "ticker"]).sort_index()
    full_mk = nf.market_news_features(s, cal).set_index("date")
    assert len(full_st) > 500 and full_st["news_s20"].abs().sum() > 0 and full_mk["macro_abn1"].notna().sum() > 100
    for t in [cal[70], cal[150], cal[200], cal[-1]]:
        close_t = nf.close_times_utc(pd.DatetimeIndex([t]))[0]
        for s_cut in (s[s["created_at"] <= close_t], s):      # 截断新闻；或者只截断日历
            cut_cal = cal[cal <= t]
            st = nf.stock_news_features(s_cut, cut_cal).set_index(["date", "ticker"]).sort_index()
            mk = nf.market_news_features(s_cut, cut_cal).set_index("date")
            a = st.xs(t, level="date").sort_index()
            b = full_st.xs(t, level="date").sort_index()
            pd.testing.assert_frame_equal(a, b[a.columns], check_exact=False, atol=1e-12)
            pd.testing.assert_series_equal(mk.loc[t], full_mk.loc[t], check_names=False, atol=1e-12)


# ===========================================================================
# 命令行
# ===========================================================================
def test_cli_refuses_without_keys(monkeypatch, capsys):
    from quant.llm import run_news

    monkeypatch.setenv("NEWS_LLM_PROVIDER", "anthropic")
    for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(k, "")
    assert run_news.main(["--download", "--score", "--features"]) == 1
    out = capsys.readouterr().out
    assert "ALPACA_API_KEY" in out and "ANTHROPIC_API_KEY" in out and ".env" in out
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    assert run_news.main(["--score"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out
    assert run_news.main([]) == 2


def test_cli_estimate_needs_no_keys(monkeypatch, capsys):
    from quant.llm import run_news

    monkeypatch.setenv("NEWS_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert run_news.main(["--estimate"]) == 0
    assert "Haiku 5.5" in capsys.readouterr().out
    monkeypatch.setenv("NEWS_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert run_news.main(["--estimate"]) == 0
    assert "gpt-6-luna" in capsys.readouterr().out


def test_map_tickers_old_codes_to_current():
    H = ns.HAIKU_MODEL
    s = score_rows([(1, H, "ABC", "2019-05-01T14:00:00Z", "earnings", 1, 1, 1, 1.0, 1.0),
                    (2, H, "IR", "2019-05-01T14:00:00Z", "earnings", 1, 1, 1, 1.0, 1.0),    # 2020-03 之前的 IR = 现在的 TT
                    (3, H, "IR", "2021-05-01T14:00:00Z", "earnings", 1, 1, 1, 1.0, 1.0),
                    (4, H, ns.MARKET, "2021-05-01T14:00:00Z", "other", 0, 0, 0, 1.0, 1.0)])
    out = nf.map_tickers(s)
    assert out["ticker"].tolist() == ["COR", "TT", "IR", ns.MARKET]


# ===========================================================================
# OpenAI 后端（gpt-6-luna）：全部用假客户端
# ===========================================================================
from openai.lib._pydantic import to_strict_json_schema  # noqa: E402
from openai.types.chat import ChatCompletion  # noqa: E402

from quant.llm import openai_scorer as oa  # noqa: E402


def _strip_titles(n):
    if isinstance(n, dict):
        return {k: _strip_titles(v) for k, v in n.items() if k != "title"}
    if isinstance(n, list):
        return [_strip_titles(v) for v in n]
    return n


def _walk_objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _walk_objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_objects(v)


def test_openai_strict_schema_is_valid_and_same_fields():
    rf = oa.response_format()
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["name"] == "NewsScore"
    sch = rf["json_schema"]["schema"]
    objs = list(_walk_objects(sch))
    assert len(objs) == 2                                            # NewsScore + CompanyImpact
    for o in objs:                                                   # 严格模式：全部 required、不允许额外属性
        assert o["additionalProperties"] is False
        assert o["required"] == list(o["properties"].keys())
    assert '"title"' not in json.dumps(sch)                          # 去掉 title 省 token
    # 与 SDK 的 chat.completions.parse(response_format=NewsScore) 生成的严格 schema 一致（除 title）
    assert sch == _strip_titles(to_strict_json_schema(ns.NewsScore))
    # 字段与 Anthropic 路径完全相同 → 下游特征不变
    anth = ns.output_schema()
    assert set(sch["properties"]) == set(anth["properties"]) == set(ns.NewsScore.model_fields)
    assert sch["properties"]["event_type"]["enum"] == list(ns.EVENT_TYPES)
    assert sch["$defs"]["CompanyImpact"]["properties"]["direction"]["enum"] == [-2, -1, 0, 1, 2]
    for bad in ("allOf", "not", "if", "default"):
        assert f'"{bad}"' not in json.dumps(sch)


def test_openai_request_lines(anon):
    reqs, meta = oa.prepare(sample_articles(), anonymizer=anon)
    assert [r["custom_id"] for r in reqs] == ["n101", "n102", "n103"] == list(meta["custom_id"])
    r = reqs[0]
    assert r["method"] == "POST" and r["url"] == "/v1/chat/completions"
    b = r["body"]
    assert b["model"] == "gpt-6-luna" and b["reasoning_effort"] == "none"
    assert b["messages"][0] == {"role": "system", "content": ns.SYSTEM_PROMPT}   # 固定前缀在最前
    assert b["messages"][1]["role"] == "user" and len(b["messages"]) == 2
    assert "Apple" not in b["messages"][1]["content"] and "Company A" in b["messages"][1]["content"]
    assert b["response_format"] == oa.response_format()
    assert b["max_completion_tokens"] >= 500
    for bad in ("temperature", "top_p", "max_tokens", "output_config", "system"):
        assert bad not in b
    # 系统提示 + schema 在所有请求之间逐字节相同（缓存前缀）
    assert len({json.dumps([x["body"]["messages"][0], x["body"]["response_format"]]) for x in reqs}) == 1
    json.loads(oa.jsonl_line(r))                                     # 每行合法 JSON
    assert oa.jsonl_line(r).endswith(b"\n") and oa.jsonl_line(r).count(b"\n") == 1


def test_openai_chunking_by_count_bytes_tokens(anon):
    reqs, _ = oa.prepare(sample_articles(), anonymizer=anon)
    assert [len(c) for c in oa.chunk_requests(reqs, max_n=2, max_tokens=10**9)] == [2, 1]
    one = len(oa.jsonl_line(reqs[0]))
    assert [len(c) for c in oa.chunk_requests(reqs, max_bytes=one + 10, max_tokens=10**9)] == [1, 1, 1]
    t = oa.request_tokens(reqs[0])
    assert t > oa.schema_tokens() + 500
    assert [len(c) for c in oa.chunk_requests(reqs, max_tokens=2 * t + 50)] == [2, 1]
    assert oa.MAX_BATCH_REQUESTS == 50_000 and oa.MAX_BATCH_BYTES <= 200 * 1024 * 1024


def completion(payload_=None, finish_reason="stop", refusal=None, content=None, usage=(1100, 1000, 0, 110)):
    if content is None and payload_ is not None:
        content = json.dumps(payload_)
    return {"id": "chatcmpl-x", "object": "chat.completion", "created": 0, "model": "gpt-6-luna",
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": content, "refusal": refusal}}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[3], "total_tokens": usage[0] + usage[3],
                      "prompt_tokens_details": {"cached_tokens": usage[1], "cache_write_tokens": usage[2]},
                      "completion_tokens_details": {"reasoning_tokens": 0}}}


def out_line(cid, body, status=200):
    return {"id": f"batch_req_{cid}", "custom_id": cid, "response": {"status_code": status, "request_id": "r",
                                                                      "body": body}, "error": None}


def err_line(cid, code, message="boom"):
    return {"id": f"batch_req_{cid}", "custom_id": cid, "response": None, "error": {"code": code, "message": message}}


def to_jsonl(lines):
    return "".join(json.dumps(x) + "\n" for x in lines)


class FakeOAFiles:
    def __init__(self):
        self.uploads, self.contents = [], {}

    def create(self, file, purpose):
        name, data, ctype = file
        assert purpose == "batch" and name.endswith(".jsonl") and isinstance(data, bytes)
        fid = f"file-in-{len(self.uploads) + 1}"
        self.uploads.append({"id": fid, "name": name, "data": data, "ctype": ctype})
        return SimpleNamespace(id=fid, purpose=purpose)

    def content(self, file_id):
        return SimpleNamespace(text=self.contents[file_id])


class FakeOABatches:
    def __init__(self, files, output=None, errors=None, statuses=("in_progress", "completed"), auto=False,
                 batch_errors=None):
        self.files, self.output, self.errors, self.auto = files, output, errors, auto
        self.statuses, self.batch_errors = list(statuses), batch_errors
        self.created, self.status_of = [], {}

    def create(self, input_file_id, endpoint, completion_window, metadata=None):
        assert endpoint == "/v1/chat/completions" and completion_window == "24h"
        bid = f"batch_{len(self.created) + 1}"
        self.created.append({"id": bid, "input_file_id": input_file_id, "metadata": metadata})
        self.status_of[bid] = list(self.statuses)
        up = next(u for u in self.files.uploads if u["id"] == input_file_id)
        lines = [json.loads(x) for x in up["data"].decode().splitlines()]
        if self.auto:      # 每条都成功，按倒序返回
            out = [out_line(x["custom_id"], completion(payload([]))) for x in lines[::-1]]
            self.files.contents[f"file-out-{bid}"] = to_jsonl(out)
        else:
            if self.output is not None:
                self.files.contents[f"file-out-{bid}"] = to_jsonl(self.output)
            if self.errors is not None:
                self.files.contents[f"file-err-{bid}"] = to_jsonl(self.errors)
        return SimpleNamespace(id=bid, status="validating")

    def retrieve(self, batch_id):
        q = self.status_of[batch_id]
        st = q.pop(0) if len(q) > 1 else q[0]
        out = f"file-out-{batch_id}" if f"file-out-{batch_id}" in self.files.contents else None
        err = f"file-err-{batch_id}" if f"file-err-{batch_id}" in self.files.contents else None
        return SimpleNamespace(id=batch_id, status=st, output_file_id=out, error_file_id=err,
                               request_counts=SimpleNamespace(total=3, completed=0, failed=0),
                               errors=SimpleNamespace(data=self.batch_errors or []))


class FakeOpenAI:
    def __init__(self, completion_response=None, **kw):
        self.files = FakeOAFiles()
        self.batches = FakeOABatches(self.files, **kw)
        self.create_calls = []
        self._resp = completion_response
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.create_calls.append(kw)
        return self._resp


def articles_101_110():
    return pd.concat([sample_articles(), pd.DataFrame({
        "id": list(range(104, 111)), "created_at": pd.to_datetime(["2020-01-08T15:00:00Z"] * 7),
        "headline": ["x"] * 7, "summary": ["y"] * 7, "symbols": [[]] * 7})], ignore_index=True)


def test_openai_batch_end_to_end_out_of_order_and_failures(anon, tmp_data):
    ok_usage = (1100, 1000, 0, 110)
    output = [
        out_line("n106", completion(content="{not json")),                                       # 无效 JSON
        out_line("n103", completion(payload([], "macro_policy", 0.8, (-2, 3, 3)))),
        out_line("n999", completion(payload([]))),                                               # 不认识的 id
        out_line("n104", completion(content=None, refusal="I can't help with that.")),          # 拒答
        out_line("n101", completion(payload(
            [{"label": "Company A", "direction": 2, "magnitude": 2, "surprise": 2, "relevance": 1.4},
             {"label": "Company Q", "direction": 1, "magnitude": 1, "surprise": 0, "relevance": 0.5}], conf=1.7))),
        out_line("n105", completion(content='{"event_type": "earn', finish_reason="length")),     # 截断
        out_line("n102", completion(payload(
            [{"label": "Company B", "direction": -1, "magnitude": 2, "surprise": 1, "relevance": 1.0},
             {"label": "Company A", "direction": 0, "magnitude": 0, "surprise": 0, "relevance": 0.2}],
            "analyst_rating"))),
    ]
    errors = [
        err_line("n107", "batch_expired"),
        out_line("n108", {"error": {"type": "invalid_request_error", "code": "invalid_value", "message": "bad"}}, 400),
        out_line("n109", {"error": {"type": "server_error", "code": None, "message": "oops"}}, 500),
    ]   # n110 两个文件里都没有
    client = FakeOpenAI(output=output, errors=errors, statuses=("validating", "in_progress", "finalizing", "completed"))
    ids = oa.submit_batch(articles_101_110(), client, anonymizer=anon, est_cost_per_article=0.0001)
    assert ids == ["batch_1"]
    up = client.files.uploads[0]
    lines = [json.loads(x) for x in up["data"].decode().splitlines()]
    assert [x["custom_id"] for x in lines] == [f"n{i}" for i in range(101, 111)]
    assert client.batches.created[0]["input_file_id"] == up["id"]
    # 待处理标记：provider=openai，--score 可恢复；打分前不会重复提交
    assert ns.pending_batches() == ["batch_1"] and ns.pending_batches("openai") == ["batch_1"]
    assert ns.pending_batches("anthropic") == []
    assert ns.batch_provider("batch_1") == "openai"
    assert ns.pending_cost_usd("openai") == pytest.approx(0.001)
    assert ns.articles_to_score(articles_101_110(), ns.OPENAI_MODEL).empty
    assert len(ns.articles_to_score(articles_101_110(), ns.HAIKU_MODEL)) == 10    # 按模型区分

    sleeps = []
    scores = oa.poll_and_collect("batch_1", client, poll_interval=5, sleep=sleeps.append)
    assert sleeps == [5, 5, 5]
    a = scores[scores["id"] == 101].set_index("ticker")
    assert set(a.index) == {"AAPL", ns.MARKET}                       # 虚构的 Company Q 丢弃
    assert a.loc["AAPL", "relevance"] == 1.0 and a.loc["AAPL", "confidence"] == 1.0
    b = scores[scores["id"] == 102].set_index("ticker")
    assert b.loc["TGT", "direction"] == -1 and b.loc["MS", "relevance"] == 0.2
    m = scores[scores["id"] == 103].set_index("ticker")
    assert list(m.index) == [ns.MARKET] and m.loc[ns.MARKET, "direction"] == -2
    assert set(scores["id"]) == {101, 102, 103} and set(scores["model"]) == {"gpt-6-luna"}
    assert list(scores.columns) == ns.SCORE_COLUMNS

    f = ns.load_failures().set_index("id")
    assert set(f.index) == set(range(104, 111))
    exp = {104: ("refusal", False), 105: ("length", True), 106: ("bad_json", True), 107: ("expired", True),
           108: ("errored:invalid_value", False), 109: (None, True), 110: ("missing", True)}
    for i, (st, rt) in exp.items():
        if st:
            assert f.loc[i, "status"] == st, i
        assert bool(f.loc[i, "retryable"]) is rt, i
    # 只有不可重试的失败被排除；其余下次可重试
    left = set(ns.articles_to_score(articles_101_110(), ns.OPENAI_MODEL)["id"])
    assert left == {105, 106, 107, 109, 110}

    # 台账：按实际用量（6 条有用量的输出：3 成功 + 拒答 + 截断 + 无效 JSON；n999 不计）
    led = json.loads(ns.spend_path().read_text())
    assert len(led) == 1 and led[0]["model"] == "gpt-6-luna" and led[0]["n_articles"] == 3
    u = led[0]["usage"]
    assert u["prompt_tokens"] == 6 * ok_usage[0] and u["cached_tokens"] == 6 * ok_usage[1]
    assert u["completion_tokens"] == 6 * ok_usage[3]
    exp_cost = (6 * 100 * 0.05 + 6 * 1000 * 0.005 + 6 * 110 * 0.25) / 1e6
    assert led[0]["cost_usd"] == pytest.approx(exp_cost, abs=1e-6)
    assert ns.spent_usd("openai") == pytest.approx(exp_cost, abs=1e-6) and ns.spent_usd("anthropic") == 0
    assert ns.pending_batches() == [] and ns.pending_cost_usd() == 0
    assert set(ns.load_scores()["model"]) == {"gpt-6-luna"}


def test_openai_failed_and_expired_batches(anon, tmp_data):
    client = FakeOpenAI(statuses=("failed",),
                        batch_errors=[SimpleNamespace(code="token_limit_exceeded", message="queue full")])
    oa.submit_batch(sample_articles(), client, anonymizer=anon)
    scores = oa.poll_and_collect("batch_1", client, sleep=lambda s: None)
    assert scores.empty
    f = ns.load_failures()
    assert set(f["status"]) == {"batch_failed"} and f["retryable"].all()
    assert "token_limit_exceeded" in f["detail"].iloc[0]
    assert ns.spent_usd() == 0 and ns.pending_batches() == []
    # 整批过期：已完成的照常入库，没做的记 expired（可重试）
    client2 = FakeOpenAI(output=[out_line("n101", completion(payload([])))], errors=[err_line("n102", "batch_expired")],
                         statuses=("expired",))
    oa.submit_batch(sample_articles(), client2, anonymizer=anon)
    scores = oa.poll_and_collect("batch_1", client2, sleep=lambda s: None)
    assert set(scores["id"]) == {101}
    f = ns.load_failures().set_index("id")
    assert f.loc[102, "status"] == "expired" and f.loc[103, "status"] == "expired" and f["retryable"].all()


def test_openai_score_one_live_same_request(anon):
    resp = ChatCompletion.model_validate(completion(payload(
        [{"label": "Company A", "direction": 1, "magnitude": 2, "surprise": 1, "relevance": 0.9}])))
    client = FakeOpenAI(completion_response=resp)
    art = {"id": 7, "created_at": pd.Timestamp("2026-08-03T13:00:00Z"), "headline": "Apple raises guidance",
           "summary": "Apple Inc. lifted its outlook.", "symbols": ["AAPL"]}
    out = oa.score_one(art, client, anonymizer=anon)
    kw = client.create_calls[0]
    reqs, _ = oa.prepare(pd.DataFrame([art]), anonymizer=anon)
    assert kw == reqs[0]["body"]                                     # 与批处理请求体完全相同
    assert kw["reasoning_effort"] == "none" and kw["response_format"]["json_schema"]["strict"] is True
    assert set(out["ticker"]) == {"AAPL", ns.MARKET} and out.set_index("ticker").loc["AAPL", "direction"] == 1
    assert set(out["model"]) == {"gpt-6-luna"} and set(out["batch_id"]) == {"live"}
    for bad in (completion(content=None, refusal="no"), completion(content='{"a', finish_reason="length"),
                completion(content="not json")):
        c = FakeOpenAI(completion_response=ChatCompletion.model_validate(bad))
        assert oa.score_one(art, c, anonymizer=anon).empty


def test_openai_usage_cost_and_estimate():
    u = {"prompt_tokens": 1_000_000, "cached_tokens": 600_000, "cache_write_tokens": 100_000,
         "completion_tokens": 200_000, "reasoning_tokens": 0}
    # 批处理：普通输入 0.3M×0.05 + 命中 0.6M×0.005 + 写缓存 0.1M×0.0625 + 输出 0.2M×0.25
    assert ns.usage_cost(u, ns.OPENAI_MODEL, batch=True) == pytest.approx(0.015 + 0.003 + 0.00625 + 0.05)
    assert ns.usage_cost(u, ns.OPENAI_MODEL, batch=False) == pytest.approx(2 * (0.015 + 0.003 + 0.00625 + 0.05))
    # Anthropic 的计价不受影响
    assert ns.usage_cost({"input_tokens": 1e6, "output_tokens": 1e6}, ns.HAIKU_MODEL) == pytest.approx(0.30)
    e = ns.estimate_cost(78_413, avg_tokens=60, output_tokens=120, system_tokens=780, model=ns.OPENAI_MODEL)
    assert e["total_usd"] == pytest.approx((78_413 * 840 * 0.05 + 78_413 * 120 * 0.25) / 1e6, abs=0.01)
    e2 = ns.estimate_cost(78_413, avg_tokens=60, output_tokens=120, system_tokens=780, model=ns.OPENAI_MODEL,
                          cache_hit_rate=1.0)
    assert e2["total_usd"] < e["total_usd"]
    assert ns.system_prompt_tokens(ns.OPENAI_MODEL) > oa.schema_tokens() + 500


def test_openai_budget_refusal(monkeypatch, capsys, tmp_data):
    from quant.llm import run_news

    monkeypatch.setenv("NEWS_BUDGET_USD", "8")
    arts = articles_101_110()
    # 没有实测：按 token 估算 ×1.3
    est, src = ns.estimate_submit_cost(arts, ns.OPENAI_MODEL)
    avg = ns.article_tokens(arts)
    raw = (10 * (avg + ns.system_prompt_tokens(ns.OPENAI_MODEL)) * 0.05 + 10 * 150 * 0.25) / 1e6
    assert est == pytest.approx(raw * 1.3) and "token" in src
    assert run_news._confirm(arts, ns.OPENAI_MODEL, yes=True)
    # Anthropic 的花费不占 OpenAI 的额度
    ns.record_spend("msgbatch_old", ns.HAIKU_MODEL, {}, 7.99, n_articles=10)
    assert run_news._confirm(arts, ns.OPENAI_MODEL, yes=True)
    # 有实测单价：按实测 ×1.3；已花 + 本次 > 上限 → 拒绝
    ns.record_spend("batch_a", ns.OPENAI_MODEL, {}, 7.90, n_articles=1000)
    assert ns.cost_per_article(ns.OPENAI_MODEL) == pytest.approx(0.0079)
    capsys.readouterr()
    assert not run_news._confirm(200, ns.OPENAI_MODEL, yes=True)
    out = capsys.readouterr().out
    assert "超出预算上限" in out and "实测单价" in out
    assert run_news._confirm(5, ns.OPENAI_MODEL, yes=True)          # 7.90 + 5×0.0079×1.3 < 8
    # 已提交未收回的批次也计入
    pd.DataFrame({"custom_id": ["n1"], "id": [1], "model": [ns.OPENAI_MODEL], "provider": ["openai"],
                  "est_cost_usd": [0.09]}).to_parquet(ns.batches_dir() / "batch_pending.parquet", index=False)
    assert not run_news._confirm(5, ns.OPENAI_MODEL, yes=True)


def test_cli_openai_refuses_without_key_and_hides_key(monkeypatch, capsys):
    from quant.llm import run_news

    monkeypatch.setenv("NEWS_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-SECRETVALUE")
    assert run_news.main(["--score", "--limit", "200"]) == 1
    out = capsys.readouterr().out
    assert "OPENAI_API_KEY" in out and "SECRETVALUE" not in out
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        oa.make_client()
    monkeypatch.setenv("NEWS_LLM_PROVIDER", "gemini")
    assert run_news.main(["--score"]) == 1
    assert "NEWS_LLM_PROVIDER" in capsys.readouterr().out
    monkeypatch.delenv("NEWS_LLM_PROVIDER")
    assert ns.provider() == "openai"                                 # 默认 openai


def test_cli_score_openai_end_to_end_and_resume(monkeypatch, capsys, anon, tmp_data):
    from quant.llm import run_news

    monkeypatch.setenv("NEWS_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-SECRETVALUE")
    monkeypatch.setenv("NEWS_BUDGET_USD", "8")
    client = FakeOpenAI(auto=True, statuses=("completed",))
    monkeypatch.setattr(oa, "make_client", lambda: client)
    monkeypatch.setattr(oa, "default_anonymizer", lambda: anon)
    monkeypatch.setattr(news, "load", lambda: articles_101_110())
    base = ["--score", "--yes", "--poll", "0", "--start", "2020-01-01"]
    assert run_news.main(base + ["--limit", "2"]) == 0
    assert set(ns.load_scores()["id"]) == {101, 102}
    assert set(ns.load_scores()["model"]) == {"gpt-6-luna"}
    # 排队 token 上限很小 → 每条一个批次；--no-wait 只交一个，剩下的下次再交
    one = oa.request_tokens(oa.prepare(articles_101_110().head(1), anonymizer=anon)[0][0])
    monkeypatch.setenv("NEWS_OPENAI_QUEUE_TOKENS", str(one + 40))
    assert run_news.main(base + ["--limit", "3", "--no-wait"]) == 0
    assert len(client.batches.created) == 2 and len(ns.pending_batches("openai")) == 1
    # 再跑一次（等待模式）：先收回上次的批次，再逐个提交剩下的
    assert run_news.main(base + ["--limit", "3"]) == 0
    assert ns.pending_batches() == []
    assert set(ns.load_scores()["id"]) >= {101, 102, 103, 104, 105, 106}
    assert len(json.loads(ns.spend_path().read_text())) == len(client.batches.created)
    assert "SECRETVALUE" not in capsys.readouterr().out


def test_prefer_best_model_with_openai():
    H, O, L = ns.HAIKU_MODEL, ns.OPUS_MODEL, ns.OPENAI_MODEL
    s = score_rows([(1, H, "AAA", "2021-03-01T15:00:00Z", "earnings", 1, 1, 1, 1.0, 1.0),
                    (1, L, "AAA", "2021-03-01T15:00:00Z", "earnings", 2, 1, 1, 1.0, 1.0),
                    (2, L, "BBB", "2021-03-01T15:00:00Z", "earnings", 2, 1, 1, 1.0, 1.0),
                    (2, O, "BBB", "2021-03-01T15:00:00Z", "earnings", -1, 1, 1, 1.0, 1.0),
                    (3, H, "CCC", "2021-03-01T15:00:00Z", "earnings", 1, 1, 1, 1.0, 1.0),
                    (4, "other-model", "DDD", "2021-03-01T15:00:00Z", "earnings", 1, 1, 1, 1.0, 1.0)])
    out = nf.prefer_best_model(s)
    assert sorted(zip(out["id"], out["model"])) == [(1, L), (2, O), (3, H)]


def test_anonymizer_skips_symbols_not_mentioned_and_etfs():
    from quant.llm.anonymize import Anonymizer
    an = Anonymizer({"AAPL": "Apple Inc.", "MS": "Morgan Stanley", "EWZ": "iShares MSCI Brazil ETF"},
                    non_company={"EWZ"})
    r = an.anonymize("Apple unveils new chip", "Shares of Apple rose; Brazil stocks fell.", ["MS", "AAPL", "EWZ"])
    assert r.label_to_ticker == {"Company A": "AAPL"}          # MS 被标记但正文没提到 → 不分配
    assert "Company A unveils" in r.headline and "Brazil" in r.summary   # 国家名不被当成公司


def test_fund_words_mark_etfs():
    from quant.llm.anonymize import FUND_WORDS, _title_case
    assert FUND_WORDS.search("ISHARES MSCI BRAZIL ETF") and FUND_WORDS.search("SPDR S&P 500 ETF TRUST")
    assert not FUND_WORDS.search("APPLE INC")
    assert _title_case("APPLE INC") == "Apple INC" or _title_case("APPLE INC") == "Apple Inc"
