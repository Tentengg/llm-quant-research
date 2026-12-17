"""大模型概率检验的评估（按 reports/kalshi/prereg_llm.md 第 4–5 节及版本 1.1–1.3）。只运行一次，结果写入报告目录。

  uv run python -m kalshi.llm_eval
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from kalshi.fees import per_contract_fee
from kalshi.flb import REPORT, cluster_mean
from kalshi.llm_data import LDIR

EDGE_MIN = 0.05
STAKE = 10.0
MAX_TRADES_PER_EVENT = 3
NO_CHEAP_YES = 0.20
OUTCOME_WORDS = re.compile(r"\b(wins?|won|winner|defeats?|defeated|elected|projected|concedes?|conceded|victory|"
                           r"re-elected|ousted|results?)\b", re.I)


def logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def logistic_cluster(y: np.ndarray, X: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """带常数项的 logistic 回归，按组聚类的稳健标准误。返回 (系数, t 值)。"""
    X = np.column_stack([np.ones(len(y)), X])

    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z)

    def grad(b):
        p = 1 / (1 + np.exp(-(X @ b)))
        return X.T @ (p - y)

    b = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS").x
    p = 1 / (1 + np.exp(-(X @ b)))
    H = (X * (p * (1 - p))[:, None]).T @ X
    Hinv = np.linalg.inv(H)
    s = X * (y - p)[:, None]
    S = pd.DataFrame(s).groupby(g).sum().values
    G = S.shape[0]
    V = Hinv @ (S.T @ S) @ Hinv * G / (G - 1)
    return b, b / np.sqrt(np.diag(V))


def load() -> pd.DataFrame:
    ev = pd.read_parquet(LDIR / "events.parquet")
    q = pd.read_parquet(LDIR / "quotes.parquet")
    sc = pd.read_parquet(LDIR / "scores.parquet")
    d = ev.merge(q, on="ticker").merge(sc.drop(columns=["event_ticker"]), on="ticker")
    d = d[(d.bid >= 0.01) & (d.ask <= 0.99) & (d.bid < d.ask)].copy()
    d["y"] = (d.result == "yes").astype(float)
    d["mid"] = (d.bid + d.ask) / 2
    d["pstar"] = 0.5 * d.prob_yes + 0.5 * d.mid
    d["group"] = d.category.map({"Economics": "econ", "Elections": "elections"}).fillna("politics_world")
    # 泄露诊断：检索到的 Google 新闻标题里是否出现结果词
    flags = {}
    for f in (LDIR / "gnews").glob("*.json"):
        x = json.loads(f.read_text())
        day0 = pd.Timestamp(x["t"]).floor("D")
        flags[f.stem] = any(OUTCOME_WORDS.search(i["title"]) for i in x["items"] if pd.Timestamp(i["pub"]) < day0)
    d["outcome_words"] = d.event_ticker.map(flags).fillna(False)
    return d


def info_test(d: pd.DataFrame) -> dict:
    if len(d) < 30 or d.event_ticker.nunique() < 10:
        return {"n": len(d)}
    b, t = logistic_cluster(d.y.values, np.column_stack([logit(d.mid), logit(d.prob_yes)]), d.event_ticker.values)
    brier = {k: float(np.mean((d[k] - d.y) ** 2)) for k in ("mid", "prob_yes", "pstar")}
    return {"n": int(len(d)), "events": int(d.event_ticker.nunique()), "coef_market": float(b[1]),
            "t_market": float(t[1]), "coef_model": float(b[2]), "t_model": float(t[2]),
            "brier_market": brier["mid"], "brier_model": brier["prob_yes"], "brier_pstar": brier["pstar"]}


def trades(d: pd.DataFrame) -> pd.DataFrame:
    fm = d.fee_multiplier.fillna(1).values
    fy = per_contract_fee(d.ask.values, 10, multiplier=fm)
    fn = per_contract_fee(1 - d.bid.values, 10, multiplier=fm)
    e_yes = d.pstar - d.ask - fy
    e_no = (1 - d.pstar) - (1 - d.bid) - fn
    e_yes = np.where(d.ask < NO_CHEAP_YES, -np.inf, e_yes)
    side = np.where(e_yes >= e_no, "YES", "NO")
    edge = np.maximum(e_yes, e_no)
    price = np.where(side == "YES", d.ask, 1 - d.bid)
    fee = np.where(side == "YES", fy, fn)
    win = np.where(side == "YES", d.y, 1 - d.y)
    t = d.assign(side=side, edge=edge, price=price, fee=fee, win=win)
    t = t[(t.edge >= EDGE_MIN) & t.info_sufficient]
    t = t.sort_values("edge", ascending=False).groupby("event_ticker").head(MAX_TRADES_PER_EVENT)
    t["net_per_contract"] = t.win - t.price - t.fee
    t["ret"] = t.net_per_contract / t.price          # 每 1 美元成本的收益
    t["pnl"] = STAKE * t.ret
    return t


def trade_stats(t: pd.DataFrame) -> dict:
    if len(t) < 2:
        return {"trades": int(len(t))}
    mu, tt, n = cluster_mean(t.ret.values, t.event_ticker.values)
    return {"trades": int(n), "events": int(t.event_ticker.nunique()), "ret_per_$": mu, "t": tt,
            "win_rate": float(t.win.mean()), "avg_price": float(t.price.mean()),
            "share_yes": float((t.side == "YES").mean()),
            "invested_$": float(STAKE * n), "pnl_$": float(t.pnl.sum())}


def main():
    d = load()
    res = {"n_markets_scored_with_quote": int(len(d)), "events": int(d.event_ticker.nunique()),
           "info_test": {"all": info_test(d)}, "trade_test": {}}
    for g, x in d.groupby("group"):
        res["info_test"][g] = info_test(x)
    res["info_test"]["outcome_words"] = info_test(d[d.outcome_words])
    res["info_test"]["no_outcome_words"] = info_test(d[~d.outcome_words])
    t = trades(d)
    res["trade_test"]["all"] = trade_stats(t)
    for g, x in t.groupby("group"):
        res["trade_test"][g] = trade_stats(x)
    res["trade_test"]["outcome_words"] = trade_stats(t[t.outcome_words])
    res["trade_test"]["no_outcome_words"] = trade_stats(t[~t.outcome_words])
    a, b = res["info_test"]["all"], res["trade_test"]["all"]
    res["adopted"] = bool(a.get("coef_model", 0) > 0 and a.get("t_model", 0) > 2
                          and b.get("ret_per_$", 0) > 0 and b.get("t", 0) > 2)
    t.to_csv(REPORT / "llm_trades.csv", index=False)
    (REPORT / "llm_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
