"""加密趋势仓位（模拟盘前向检验）：规则与 quant/research/crypto_trend_prereg.md 定稿完全相同。

    uv run python -m quant.live.crypto --dry-run     # 只打印
    uv run python -m quant.live.crypto --paper       # 提交到 Alpaca 模拟盘

- 定稿：tsmom|vt|BTC+ETH —— 7/14/28/56 日收益 > 0 的比例 × min(1, 50%/预测波动)，两币等分，只做多，缓冲带 0.10。
- 仓位规模：账户净值 × live.crypto_sleeve（默认 10%）；目标与缓冲都按"仓位自身净值"计算，和回测一致。
- 时点：每天 UTC 00:10 运行，用截至前一个 UTC 日的完整日线（Yahoo 日线，与研究同源），市价单成交。
- 账户处于停机状态（risk_state.halted）时清空加密仓位、不开仓。
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from quant.config import settings
from quant.research.crypto_trend import Config, raw_targets

log = logging.getLogger("crypto")
FINAL = Config(signal="tsmom", sizing="vt", coins=("BTC", "ETH"))
YF = {"BTC": "BTC-USD", "ETH": "ETH-USD"}
ALPACA = {"BTC": "BTC/USD", "ETH": "ETH/USD"}          # 下单代码
POS = {"BTC": "BTCUSD", "ETH": "ETHUSD"}               # 持仓里的代码


def daily_closes(days: int = 1000, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """截至前一个完整 UTC 日的日收盘（去掉当天未完成的一行）。"""
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    raw = yf.download(list(YF.values()), period=f"{days}d", interval="1d", auto_adjust=False, progress=False)
    close = raw["Close"].rename(columns={v: k for k, v in YF.items()})
    opens = raw["Open"].rename(columns={v: k for k, v in YF.items()})
    close.index = pd.to_datetime(close.index).tz_localize(None)
    opens.index = close.index
    return complete_days(close, opens, now)


def complete_days(close: pd.DataFrame, opens: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """去掉当天未完成的一行；昨天那行缺失时用今天的开盘价补（Yahoo 加密日线：今天开盘价 = 昨天 UTC 收盘价）。

    Yahoo 在 UTC 00:00 后会先出现"今天"这一行，"昨天"的完整日线要晚几个小时才补上；不补的话信号会比回测多滞后一天。
    """
    today = now.tz_convert(None).normalize()
    yday = today - pd.Timedelta(days=1)
    if today in opens.index:
        o = opens.loc[today]
        if yday not in close.index:
            close.loc[yday] = o
        else:
            close.loc[yday] = close.loc[yday].fillna(o)
        close = close.sort_index()
    return close[close.index < today].dropna(how="all")


def band_targets(tgt: pd.Series, cur: pd.Series, buffer: float = FINAL.buffer) -> pd.Series:
    """与回测相同的缓冲带：目标为 0 直接清仓；偏离 ≤ buffer 不动；否则只调到缓冲带边缘。"""
    out = cur.copy()
    for k in tgt.index:
        t, c = float(tgt[k]), float(cur.get(k, 0.0))
        if t <= 1e-9:
            out[k] = 0.0
        elif abs(c - t) > buffer:
            out[k] = t + buffer if c > t else t - buffer
    return out


@dataclass
class Plan:
    sleeve_nav: float
    target: dict
    current: dict
    new: dict
    orders: list


def plan(equity: float, positions_mv: dict[str, float], prices: dict[str, float], closes: pd.DataFrame,
         halted: bool = False) -> Plan:
    lv = settings().get("live", {}) or {}
    sleeve_nav = float(equity) * float(lv.get("crypto_sleeve", 0.0) or 0.0)
    min_usd = float(lv.get("crypto_min_trade_usd", 10.0))
    coins = list(FINAL.coins)
    tgt = raw_targets(closes[coins], FINAL).iloc[-1] if not halted else pd.Series(0.0, index=coins)
    cur = pd.Series({k: (positions_mv.get(k, 0.0) / sleeve_nav if sleeve_nav > 0 else 0.0) for k in coins})
    new = band_targets(tgt, cur)
    orders = []
    for k in coins:
        delta_usd = (new[k] - cur[k]) * sleeve_nav
        if new[k] <= 1e-9 and positions_mv.get(k, 0.0) > 0:
            orders.append({"coin": k, "action": "close"})
        elif abs(delta_usd) >= min_usd:
            side = "buy" if delta_usd > 0 else "sell"
            qty = round(abs(delta_usd) / prices[k], 6) if side == "sell" else None
            orders.append({"coin": k, "action": side, "notional": round(abs(delta_usd), 2), "qty": qty})
    return Plan(sleeve_nav, tgt.round(4).to_dict(), cur.round(4).to_dict(), new.round(4).to_dict(), orders)


def run(mode: str = "dry-run") -> dict:
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    from quant.execution.broker import make_broker
    from quant.live.paths import live_log_dir, write_json
    from quant.risk import limits
    broker = make_broker("alpaca")
    acct = broker.account()
    cpos = broker.crypto_positions()
    pos_mv = {k: float(cpos[POS[k]].market_value) for k in FINAL.coins if POS[k] in cpos}
    closes = daily_closes()
    prices = {k: float(closes[k].dropna().iloc[-1]) for k in FINAL.coins}
    for k in FINAL.coins:
        if POS[k] in cpos and cpos[POS[k]].current_price:
            prices[k] = float(cpos[POS[k]].current_price)
    halted = limits.load_state().halted
    p = plan(acct.equity, pos_mv, prices, closes, halted=halted)
    rec = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode, "halted": halted,
           "data_through": str(closes.index[-1].date()), "equity": acct.equity, "sleeve_nav": round(p.sleeve_nav, 2),
           "target": p.target, "current": p.current, "after_buffer": p.new, "orders": p.orders, "submitted": []}
    if mode == "paper":
        tc = broker._tc
        for o in p.orders:
            sym = ALPACA[o["coin"]]
            try:
                if o["action"] == "close":
                    r = tc.close_position(POS[o["coin"]])
                elif o["action"] == "buy":
                    r = tc.submit_order(MarketOrderRequest(symbol=sym, notional=o["notional"], side=OrderSide.BUY,
                                                           time_in_force=TimeInForce.GTC))
                else:
                    qty = min(o["qty"], float(cpos[POS[o["coin"]]].qty)) if POS[o["coin"]] in cpos else o["qty"]
                    r = tc.submit_order(MarketOrderRequest(symbol=sym, qty=qty, side=OrderSide.SELL,
                                                           time_in_force=TimeInForce.GTC))
                rec["submitted"].append({"coin": o["coin"], "action": o["action"], "id": str(getattr(r, "id", "")),
                                         "status": str(getattr(r, "status", ""))})
            except Exception as e:  # noqa: BLE001
                rec["submitted"].append({"coin": o["coin"], "action": o["action"], "error": repr(e)[:300]})
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rec["log_path"] = str(write_json(live_log_dir() / f"crypto_{ts}_{mode}.json", rec))
    return rec


def flatten() -> list:
    """停机时清空加密仓位（runner --flatten --paper 会调用）。"""
    from quant.execution.broker import make_broker
    broker = make_broker("alpaca")
    out = []
    for sym in broker.crypto_positions():
        try:
            broker._tc.close_position(sym)
            out.append({"symbol": sym, "closed": True})
        except Exception as e:  # noqa: BLE001
            out.append({"symbol": sym, "error": repr(e)[:200]})
    return out


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--paper", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(run("paper" if a.paper else "dry-run"), ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
