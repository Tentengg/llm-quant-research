"""打分质量校准：用 gpt-6-luna 给 304 篇"标准答案"样本打分（与标准答案完全相同的匿名化文本），对比一致性。

    uv run python -m quant.llm.calibrate          # 实时接口（价格为批处理的 2 倍，约 $0.06），并记入花费台账
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from quant.data import storage
from quant.llm import news_scorer as ns
from quant.llm import openai_scorer as oa

log = logging.getLogger(__name__)


def score_sample() -> tuple[pd.DataFrame, dict]:
    sample = storage.load("news_calib_sample")
    client = oa.make_client()
    usage_tot = {"prompt_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "completion_tokens": 0,
                 "reasoning_tokens": 0}   # OpenAI 用量字段（与 openai_scorer._usage_of 一致）

    def one(row):
        body = oa.request_body(row.text)
        resp = client.chat.completions.create(**body)
        d = resp.model_dump()
        score, status, note = oa.parse_completion(d)
        return row.id, score, status, oa._usage_of(d)

    with ThreadPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(one, sample.itertuples()))
    rows, bad = [], 0
    for aid, score, status, u in out:
        for k in usage_tot:
            usage_tot[k] += int(u.get(k, 0) or 0)
        if score is None:
            bad += 1
            continue
        base = {"id": aid, "event_type": score.event_type, "horizon": score.horizon, "confidence": score.confidence,
                "market_direction": score.market_direction, "market_magnitude": score.market_magnitude,
                "market_surprise": score.market_surprise}
        if score.companies:
            for c in score.companies:
                rows.append({**base, "label": c.label, "direction": c.direction, "magnitude": c.magnitude,
                             "surprise": c.surprise, "relevance": c.relevance})
        else:
            rows.append({**base, "label": None, "direction": None, "magnitude": None, "surprise": None,
                         "relevance": None})
    cost = ns.usage_cost(usage_tot, ns.OPENAI_MODEL, batch=False)
    ns.record_spend("calib-sync", ns.OPENAI_MODEL, usage_tot, cost, n_articles=len(sample) - bad)
    log.info("校准打分：%d 篇，失败 %d，用量 %s，费用 $%.4f（实时价）", len(sample), bad, usage_tot, cost)
    df = pd.DataFrame(rows)
    storage.save(df, "news_calib_luna")
    return df, {"usage": usage_tot, "cost_sync": cost, "failed": bad, "n": len(sample)}


def compare(gold: pd.DataFrame, pred: pd.DataFrame) -> dict:
    ga, pa = gold.drop_duplicates("id").set_index("id"), pred.drop_duplicates("id").set_index("id")
    common = ga.index.intersection(pa.index)
    res = {"文章数": int(len(common)),
           "事件类型一致率": float((ga.loc[common, "event_type"] == pa.loc[common, "event_type"]).mean()),
           "市场方向一致率": float((ga.loc[common, "market_direction"] == pa.loc[common, "market_direction"]).mean())}
    g = gold.dropna(subset=["label"]).set_index(["id", "label"])
    p = pred.dropna(subset=["label"]).set_index(["id", "label"])
    both = g.index.intersection(p.index)
    res["公司条目：标准答案"] = int(len(g))
    res["公司条目：luna"] = int(len(p))
    res["公司条目：两者都有"] = int(len(both))
    gd, pd_ = g.loc[both, "direction"].astype(float), p.loc[both, "direction"].astype(float)
    res["方向完全一致率"] = float((gd == pd_).mean())
    res["方向符号一致率（正/零/负）"] = float((np.sign(gd) == np.sign(pd_)).mean())
    res["方向相关系数"] = float(gd.corr(pd_))
    res["强度相关系数"] = float(g.loc[both, "magnitude"].astype(float).corr(p.loc[both, "magnitude"].astype(float)))
    res["相关度相关系数"] = float(g.loc[both, "relevance"].astype(float).corr(p.loc[both, "relevance"].astype(float)))
    # 信号层面：方向×强度×相关度 的一致性（这才是进入策略的数值）
    sg = (g.loc[both, "direction"] * g.loc[both, "magnitude"] * g.loc[both, "relevance"]).astype(float)
    sp = (p.loc[both, "direction"] * p.loc[both, "magnitude"] * p.loc[both, "relevance"]).astype(float)
    res["信号值相关系数"] = float(sg.corr(sp))
    res["信号值秩相关"] = float(sg.corr(sp, method="spearman"))
    conf = pd.crosstab(np.sign(gd).rename("标准答案"), np.sign(pd_).rename("luna"))
    res["方向符号混淆矩阵"] = conf.to_dict()
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    pred, info = score_sample()
    gold = storage.load("news_calib_gold")
    res = compare(gold, pred)
    print(json.dumps({**info, **res}, ensure_ascii=False, indent=1, default=str))
    per_article = info["cost_sync"] / max(1, info["n"] - info["failed"])
    print(f"\n实时价每篇 ${per_article:.6f} → 批处理价约 ${per_article / 2:.6f}/篇；"
          f"78,413 篇批处理约 ${per_article / 2 * 78413:.2f}")


if __name__ == "__main__":
    main()
