"""同一事件内不同行权价之间的无风险套利检查（描述性，不需要统计检验）。

对 strike_type == "greater"（结算值 > 行权价 则 YES）的同一事件、同一天的收盘报价：
概率必须随行权价升高而不增。若 高行权价的 bid > 低行权价的 ask，则
  买 低行权价 YES（付 ask_lo）+ 买 高行权价 NO（付 1 − bid_hi）
总成本 = 1 + ask_lo − bid_hi < 1，而结算时至少拿回 1 美元 → 无风险利润 = bid_hi − ask_lo − 两腿手续费。

  uv run python -m kalshi.consistency
"""
from __future__ import annotations

import pandas as pd

from kalshi.fees import per_contract_fee
from kalshi.fetch import DATA, load_candles, select_markets
from kalshi.flb import REPORT, ORDER_SIZE


def main():
    m = select_markets(pd.read_parquet(DATA / "markets.parquet"))
    m = m[m.strike_type == "greater"].dropna(subset=["floor_strike"])
    c = load_candles().merge(m[["ticker", "event_ticker", "floor_strike", "close_time"]], on="ticker")
    c["t"] = pd.to_datetime(c.end_ts, unit="s", utc=True)
    c = c[c.t <= pd.to_datetime(c.close_time, utc=True, format="ISO8601")]
    c = c[(c.bid_close >= 0.01) & (c.ask_close <= 0.99)]
    rows = []
    # 只比较同一事件、同一关闭时间（同一标的、同一日期）且行权价严格不同的合约
    for (ev, ct, t), d in c.groupby(["event_ticker", "close_time", "end_ts"]):
        if len(d) < 2:
            continue
        d = d.sort_values("floor_strike")
        asks = d.ask_close.values
        bids = d.bid_close.values
        vols = d.volume.values
        strikes = d.floor_strike.values
        for i in range(len(d) - 1):
            for j in range(i + 1, len(d)):
                if not strikes[j] > strikes[i]:
                    continue
                edge = bids[j] - asks[i]
                if edge > 0:
                    fee = float(per_contract_fee(asks[i], ORDER_SIZE) + per_contract_fee(1 - bids[j], ORDER_SIZE))
                    rows.append({"event": ev, "end_ts": t, "lo": d.ticker.values[i], "hi": d.ticker.values[j],
                                 "gross_edge": edge, "net_edge": edge - fee,
                                 "min_day_volume": min(vols[i], vols[j])})
    v = pd.DataFrame(rows)
    n_pairs_days = c.groupby(["event_ticker", "close_time", "end_ts"]).size().pipe(lambda s: (s * (s - 1) / 2).sum())
    print(f"检查的（事件, 天, 行权价对）数：{int(n_pairs_days)}")
    if v.empty:
        print("没有发现违反单调性的报价。")
        return
    v.to_csv(REPORT / "consistency_violations.csv", index=False)
    pos = v[v.net_edge > 0]
    print(f"毛违例 {len(v)} 次；扣费后仍有利 {len(pos)} 次，涉及 {pos.event.nunique()} 个事件")
    if len(pos):
        print(pos.net_edge.describe().round(4).to_string())
        print("当天两腿成交量较小者的中位数（张）：", pos.min_day_volume.median())


if __name__ == "__main__":
    main()
