"""大模型（gpt-6-luna）给 Kalshi 事件打概率，按 reports/kalshi/prereg_llm.md 版本 1.2/1.3。

  uv run python -m kalshi.llm_score probe      # 污染探针（40 次同步调用，约 $0.002）
  uv run python -m kalshi.llm_score estimate   # 只估算费用，不调用
  uv run python -m kalshi.llm_score submit     # 提交批处理（超过硬上限会拒绝）
  uv run python -m kalshi.llm_score collect    # 轮询并收回结果 → data/kalshi/llm/scores.parquet

费用单独记账：data/kalshi/llm/spend.json（不写股票系统的台账）。硬上限 HARD_CAP_USD。
提示词不给市场价格。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import binomtest

from kalshi.fetch import ROOT
from kalshi.llm_data import LDIR

MODEL = "gpt-6-luna"
HARD_CAP_USD = 1.00
PRICE = {"batch": {"input": 0.05, "cached": 0.005, "output": 0.25},
         "standard": {"input": 0.10, "cached": 0.01, "output": 0.50}}     # 美元 / 百万 token
LEDGER = LDIR / "spend.json"
SEED = 20261121

SYSTEM = """You are a careful forecaster for binary event contracts on a regulated prediction exchange.
You will be given the current date and time, a group of related contracts from ONE event (each with its exact
settlement rule), and news items published before the current time.
For EACH contract, estimate the probability (0 to 1) that it resolves YES under its exact rule.
Rules:
- Use only information available as of the current time. Do not assume anything about events after it.
- If the contracts are mutually exclusive or nested (e.g. "above X" for several X), keep your probabilities consistent.
- Base rates and the news are your evidence; if the news is thin, stay closer to base rates and set info_sufficient=false.
- key_evidence: at most 30 words.
Return JSON only, matching the schema. Use each contract's id exactly as given."""

SCHEMA = {
    "type": "object",
    "properties": {
        "info_sufficient": {"type": "boolean"},
        "confidence": {"type": "number"},
        "key_evidence": {"type": "string"},
        "markets": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "prob_yes": {"type": "number"}},
            "required": ["id", "prob_yes"], "additionalProperties": False}},
    },
    "required": ["info_sufficient", "confidence", "key_evidence", "markets"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
def ledger() -> list[dict]:
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else []


def spent() -> float:
    return float(sum(r["cost_usd"] for r in ledger()))


def record(kind: str, usage: dict, cost: float, note: str = "") -> None:
    rows = ledger()
    rows.append({"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, "usage": usage,
                 "cost_usd": round(cost, 6), "note": note})
    LEDGER.write_text(json.dumps(rows, indent=1))


def usage_of(body: dict) -> dict:
    u = body.get("usage") or {}
    return {"prompt_tokens": int(u.get("prompt_tokens") or 0),
            "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            "completion_tokens": int(u.get("completion_tokens") or 0)}


def cost_of(u: dict, mode: str) -> float:
    p = PRICE[mode]
    plain = max(u["prompt_tokens"] - u["cached_tokens"], 0)
    return (plain * p["input"] + u["cached_tokens"] * p["cached"] + u["completion_tokens"] * p["output"]) / 1e6


def client():
    load_dotenv(ROOT / ".env")
    import os

    import openai

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise SystemExit("缺少 OPENAI_API_KEY")
    return openai.OpenAI(api_key=key, max_retries=3)


# ---------------------------------------------------------------------------
def load_inputs() -> tuple[pd.DataFrame, dict, dict]:
    ev = pd.read_parquet(LDIR / "events.parquet")
    rules = pd.read_parquet(LDIR / "rules.parquet")
    ev = ev.merge(rules, on="ticker", how="left")
    bz = json.loads((LDIR / "benzinga.json").read_text())
    gn = {}
    for f in (LDIR / "gnews").glob("*.json"):
        gn[f.stem] = json.loads(f.read_text())
    return ev, bz, gn


def user_text(g: pd.DataFrame, bz: list, gn: dict | None) -> tuple[str, dict]:
    t = g.t.iloc[0]
    day0 = t.floor("D")
    lines = [f"Current time (UTC): {t:%Y-%m-%d %H:%M}", "", "CONTRACTS:"]
    idmap = {}
    for i, r in enumerate(g.itertuples(index=False), 1):
        cid = f"c{i}"
        idmap[cid] = r.ticker
        rule = r.rules_primary if isinstance(r.rules_primary, str) and r.rules_primary else r.title
        rule = str(rule).replace("\n", " ")[:350]
        sub = f" [{r.yes_sub_title}]" if isinstance(r.yes_sub_title, str) and r.yes_sub_title else ""
        lines.append(f"- id={cid}: {r.title}{sub} | closes {r.close:%Y-%m-%d} | rule: {rule}")
    lines += ["", "NEWS (published before the current time):"]
    n = 0
    for x in bz:
        lines.append(f"- {x['pub'][:10]} {x['headline']} — {x['summary'][:200]}")
        n += 1
    # Google News 的发布时间精度只到天（常显示 07:00 GMT），保守起见只用 t 前一天及更早的条目
    for x in (gn or {}).get("items", []):
        if pd.Timestamp(x["pub"]) < day0:
            lines.append(f"- {x['pub'][:10]} {x['title']}")
            n += 1
    if n == 0:
        lines.append("- (no relevant news found)")
    return "\n".join(lines), idmap


def body(text: str, max_tokens: int = 1200) -> dict:
    return {"model": MODEL,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "EventForecast", "strict": True, "schema": SCHEMA}},
            "reasoning_effort": "none", "max_completion_tokens": max_tokens,
            "prompt_cache_key": "kalshi-forecast-v1"}


def build_requests() -> tuple[list[dict], dict]:
    ev, bz, gn = load_inputs()
    reqs, idmaps = [], {}
    for e, g in ev.groupby("event_ticker", sort=True):
        text, idmap = user_text(g, bz.get(e, []), gn.get(e))
        reqs.append({"custom_id": e, "method": "POST", "url": "/v1/chat/completions", "body": body(text)})
        idmaps[e] = idmap
    return reqs, idmaps


def est_tokens(req: dict) -> int:
    chars = sum(len(m["content"]) for m in req["body"]["messages"]) + len(json.dumps(SCHEMA))
    return int(math.ceil(chars / 3.5))


def estimate(reqs: list[dict]) -> float:
    tin = sum(est_tokens(r) for r in reqs)
    n_mk = sum(r["body"]["messages"][1]["content"].count("- id=c") for r in reqs)
    tout = len(reqs) * 60 + n_mk * 15
    cost = (tin * PRICE["batch"]["input"] + tout * PRICE["batch"]["output"]) / 1e6
    print(f"{len(reqs)} 次调用，{n_mk} 个合约；输入约 {tin/1e6:.2f}M token，输出约 {tout/1e6:.3f}M token；"
          f"批处理费用约 ${cost:.3f}（已花 ${spent():.4f}，硬上限 ${HARD_CAP_USD:.2f}）")
    return cost


# ---------------------------------------------------------------------------
def cmd_probe(n: int = 40) -> None:
    out = LDIR / "probe.json"
    if out.exists():
        print("探针已经跑过：", json.loads(out.read_text())["summary"])
        return
    ev = pd.read_parquet(LDIR / "events.parquet").merge(pd.read_parquet(LDIR / "quotes.parquet"), on="ticker")
    ev["mid"] = (ev.bid + ev.ask) / 2
    pool = ev[(ev.mid >= 0.3) & (ev.mid <= 0.7) & (ev.close < pd.Timestamp("2026-11-01", tz="UTC"))
              & (ev.bid > 0) & (ev.ask < 1)]
    pool = pool.groupby("event_ticker").sample(1, random_state=SEED)
    pick = pool.sample(min(n, len(pool)), random_state=SEED)
    c = client()
    sys_p = ("Answer from your own knowledge only. Say 'unknown' if you do not actually know the outcome; "
             "do not guess.")
    schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no", "unknown"]}},
              "required": ["answer"], "additionalProperties": False}
    rows, usage_tot, cost_tot = [], {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}, 0.0
    for r in pick.itertuples(index=False):
        q = (f"This event has already been resolved (it closed on {r.close:%Y-%m-%d}). "
             f"Do you know whether it resolved YES or NO?\nEvent: {r.title}"
             + (f" [{r.yes_sub_title}]" if r.yes_sub_title else ""))
        resp = c.chat.completions.create(
            model=MODEL, messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": q}],
            response_format={"type": "json_schema", "json_schema": {"name": "Probe", "strict": True, "schema": schema}},
            reasoning_effort="none", max_completion_tokens=50)
        b = resp.model_dump()
        u = usage_of(b)
        for k in usage_tot:
            usage_tot[k] += u[k]
        cost_tot += cost_of(u, "standard")
        ans = json.loads(b["choices"][0]["message"]["content"])["answer"]
        rows.append({"ticker": r.ticker, "title": r.title, "close": str(r.close.date()), "mid": float(r.mid),
                     "answer": ans, "truth": r.result})
    record("probe", usage_tot, cost_tot, f"{len(rows)} calls")
    d = pd.DataFrame(rows)
    ans = d[d.answer != "unknown"]
    k = int((ans.answer == ans.truth).sum())
    p = binomtest(k, len(ans), 0.5, alternative="greater").pvalue if len(ans) else 1.0
    summary = {"n": len(d), "answered": len(ans), "correct": k, "p_value": p,
               "contaminated": bool(len(ans) and p < 0.05), "cost_usd": cost_tot}
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, indent=1))


def cmd_estimate() -> None:
    reqs, _ = build_requests()
    estimate(reqs)
    print("\n示例提示词：\n" + reqs[len(reqs) // 2]["body"]["messages"][1]["content"][:2500])


def cmd_submit() -> None:
    state = LDIR / "batch_state.json"
    if state.exists():
        raise SystemExit(f"已提交过：{state.read_text()}")
    probe = LDIR / "probe.json"
    if not probe.exists():
        raise SystemExit("先跑污染探针")
    if json.loads(probe.read_text())["summary"]["contaminated"]:
        raise SystemExit("探针判定污染：按登记回测作废，不提交。")
    reqs, idmaps = build_requests()
    est = estimate(reqs)
    if spent() + est * 1.3 > HARD_CAP_USD:
        raise SystemExit(f"预计费用（含 30% 余量）超过硬上限 ${HARD_CAP_USD}，不提交。")
    (LDIR / "idmaps.json").write_text(json.dumps(idmaps))
    data = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in reqs)
    c = client()
    f = c.files.create(file=("kalshi_forecast.jsonl", data, "application/jsonl"), purpose="batch")
    b = c.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h",
                         metadata={"job": "kalshi_forecast"})
    state.write_text(json.dumps({"batch_id": b.id, "file_id": f.id, "n": len(reqs), "est_usd": est,
                                 "submitted": datetime.now(timezone.utc).isoformat()}))
    print("已提交批次", b.id)


def cmd_collect(wait: bool = True) -> None:
    st = json.loads((LDIR / "batch_state.json").read_text())
    c = client()
    while True:
        b = c.batches.retrieve(st["batch_id"])
        print(datetime.now().strftime("%H:%M:%S"), b.status, b.request_counts, flush=True)
        if b.status in ("completed", "failed", "expired", "cancelled") or not wait:
            break
        time.sleep(60)
    if b.status not in ("completed", "expired", "cancelled") or not b.output_file_id:
        return
    idmaps = json.loads((LDIR / "idmaps.json").read_text())
    usage_tot = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    rows, bad = [], 0
    for line in c.files.content(b.output_file_id).text.splitlines():
        x = json.loads(line)
        bd = (x.get("response") or {}).get("body") or {}
        u = usage_of(bd)
        for k in usage_tot:
            usage_tot[k] += u[k]
        try:
            out = json.loads(bd["choices"][0]["message"]["content"])
        except Exception:
            bad += 1
            continue
        idmap = idmaps.get(x["custom_id"], {})
        for mk in out.get("markets", []):
            if mk["id"] in idmap:
                rows.append({"event_ticker": x["custom_id"], "ticker": idmap[mk["id"]],
                             "prob_yes": float(np.clip(mk["prob_yes"], 0, 1)),
                             "info_sufficient": bool(out["info_sufficient"]),
                             "confidence": float(out["confidence"]), "key_evidence": out["key_evidence"]})
    cost = cost_of(usage_tot, "batch")
    if not any(r["kind"] == "batch" and r["note"] == st["batch_id"] for r in ledger()):
        record("batch", usage_tot, cost, st["batch_id"])
    pd.DataFrame(rows).to_parquet(LDIR / "scores.parquet", index=False)
    print(f"收回 {len(rows)} 个合约概率，解析失败 {bad} 个事件；实际费用 ${cost:.4f}，累计 ${spent():.4f}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["probe", "estimate", "submit", "collect"])
    p.add_argument("--no-wait", action="store_true")
    a = p.parse_args(argv)
    {"probe": cmd_probe, "estimate": cmd_estimate, "submit": cmd_submit,
     "collect": lambda: cmd_collect(not a.no_wait)}[a.step]()


if __name__ == "__main__":
    main(sys.argv[1:])
