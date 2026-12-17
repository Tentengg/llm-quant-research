"""影子记录（只记录、不交易）：模拟盘期间给新新闻实时打分，供两个事先登记的新假设日后检验。

- news_prereg.md 版本 3：新闻反转（利好做空、利空做多，N5，SPY 对冲），≥60 个交易日后检验一次。
- fast_react_prereg.md 版本 2：只做财报事件的快速反应，≥150 个财报事件后检验一次。
两者的检验都只需要"打分表 + 行情"，可以事后完整重建；这里每天另存一份"当天反转组合会持有什么"作为审计记录。

    uv run python -m quant.live.shadow     # 下载最新新闻 → 打分（受 $8 总上限约束）→ 写 logs/shadow/<日期>.json
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from quant.config import ROOT

log = logging.getLogger("shadow")
SHADOW_START = pd.Timestamp("2026-11-22", tz="UTC")
TOP_N = 30


def reversal_snapshot(day: pd.Timestamp | None = None) -> dict:
    """当天（最近一个有信号的交易日）反转组合的多空名单：s 最低的做多、最高的做空。"""
    from quant.backtest.data import load_panel
    from quant.data import storage
    from quant.research import smallcap_news as S
    cal = load_panel(["SPY"], kind="etf").close.index
    cal = cal[cal >= "2026-11-01"]
    cols = sorted(set(storage.load("sp500_current_info")["ticker"]))
    s = S.daily_signal(cal, cols)
    s = s.loc[s.index >= SHADOW_START.tz_localize(None)] if s.index.tz is None else s.loc[SHADOW_START:]
    s = s.dropna(how="all")
    if s.empty:
        return {"note": "还没有 2026-11-22 以后的信号"}
    d = s.index[-1] if day is None else day
    x = s.loc[d].dropna()
    x = x[x != 0]
    return {"signal_day": str(pd.Timestamp(d).date()), "n_names": int(len(x)),
            "reversal_long(利空股)": x[x < 0].nsmallest(TOP_N).round(3).to_dict(),
            "reversal_short(利好股)": x[x > 0].nlargest(TOP_N).round(3).to_dict()}


def run() -> dict:
    from quant.data import news
    from quant.llm import news_scorer as ns
    from quant.llm import realtime_score as R
    now = pd.Timestamp.now(tz="UTC")
    news.download_all(start=(now - pd.Timedelta(days=3)).strftime("%Y-%m-01"))
    n = R.score("sp500", since=now - pd.Timedelta(days=7))
    out = {"run_at": now.isoformat(timespec="seconds"), "scored_today": n,
           "news_spend_total_usd": round(ns.spent_usd(), 4), "budget_usd": ns.budget_usd()}
    try:
        out["reversal"] = reversal_snapshot()
    except Exception as e:  # noqa: BLE001 —— 记录失败不影响打分
        out["reversal_error"] = repr(e)[:300]
    d = ROOT / "logs" / "shadow"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{now.tz_convert('America/New_York').date()}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log.info("shadow: %s", {k: v for k, v in out.items() if k != "reversal"})
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    print(json.dumps(run(), ensure_ascii=False, indent=1, default=str)[:3000])
