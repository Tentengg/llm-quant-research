"""隔夜 3 倍策略 overnight_b3 的模拟盘执行。

来源：quant/research/relaxed_a_prereg.md。2026-12-14 留出期（2020–2026）一次性检验通过，按事先写定的规则替换 core_hedge，
作为模拟盘的股票部分。规则与 quant/research/overnight_lev.py 的 B3_trend_cash 完全一致，不得另改参数：
- 股票部分 = 账户净值 × (1 − live.crypto_sleeve)；标普腿、纳指腿各占一半。
- 标普腿：SPY 上一交易日的收盘价（复权）高于含该日在内的 200 日均线 → 今天收盘竞价买入 UPRO（3× 标普 500），否则空仓。
  纳指腿同理：QQQ → TQQQ。这就是研究代码里"t−2 收盘的数据决定 t−1 收盘买入的隔夜仓位"。
- 次日开盘竞价全部卖出，白天不持有任何股票/ETF（加密仓位另由 quant.live.crypto 管理）。
- 只做多；整数股（Alpaca 的开盘/收盘竞价单不支持碎股）。

执行：
- close_job（15:40 ET；提前收盘日 12:40）：收盘竞价买入目标股数，用限价收盘单，限价 = 最新价 × (1 + CLOSE_BAND)，
  只用来防极端价格，正常都按竞价价成交。其它股票/ETF 仓位（例如 core_hedge 遗留的多空仓）用市价收盘单平掉。
  Alpaca 在收盘前 10 分钟停止接受收盘竞价单。
- exit_job：把所有股票/ETF 仓位在下一次开盘竞价卖掉（市价开盘单）。19:05 ET 提交（开盘竞价单 19:00 以后才接受），
  08:40 ET 再补查一次；盘中 9:35–15:25 如果还有仓位，立即用市价单卖出（电脑睡眠错过开盘时的兜底）。
- 熔断：停机、当日亏损熔断或系统降级时不买入；卖出永远允许。风控档位见 config 的 risk_profiles.overnight_b3。

    uv run python -m quant.live.overnight --signal              # 只看今晚的信号
    uv run python -m quant.live.overnight --close --dry-run     # 收盘任务预演（不下单）
    uv run python -m quant.live.overnight --exit --dry-run      # 开盘卖出任务预演
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import uuid
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path

import pandas as pd

from quant.config import settings
from quant.execution.broker import ET, OPEN_STATUSES, Broker, make_broker
from quant.execution.models import OrderSpec, PositionInfo
from quant.live import health
from quant.live.paths import live_log_dir, write_json
from quant.risk import limits

log = logging.getLogger("overnight")

STRATEGY = "overnight_b3"
LEGS = {"UPRO": "SPY", "TQQQ": "QQQ"}       # 3× ETF → 判断趋势用的标的
LEG_WEIGHT = 0.5
SMA_DAYS = 200
CLOSE_BAND = 0.05                           # 收盘限价单：限价 = 最新价 × 1.05
CLOSE_CUTOFF_MIN = 10                       # Alpaca：收盘前 10 分钟停止接受收盘竞价单
OPG_START = dtime(19, 0)                    # Alpaca：开盘竞价单 19:00 ET 以后才接受
OPG_CUTOFF = dtime(9, 28)                   # Alpaca：9:28 ET 以后不再接受开盘竞价单
FALLBACK_START_MIN = 5                      # 开盘 5 分钟后还有仓位 → 盘中市价卖出
FALLBACK_END_MIN = 35                       # 收盘前 35 分钟停止兜底，不干扰收盘任务


# ---------------------------------------------------------------------------------------------- 信号

def sleeve_frac() -> float:
    return 1.0 - float((settings().get("live", {}) or {}).get("crypto_sleeve", 0.0) or 0.0)


def load_closes() -> pd.DataFrame:
    """本地复权收盘价（prices_etfs，盘前任务每天更新），列 = SPY / QQQ。"""
    from quant.data import storage
    df = storage.load("prices_etfs")
    df = df[df["ticker"].isin(set(LEGS.values()))]
    return df.pivot(index="date", columns="ticker", values="close").sort_index()


def signal(asof: date, closes: pd.DataFrame | None = None) -> dict:
    """asof = 决定今晚仓位所用的最后一个收盘日，也就是今天之前的最后一个交易日。
    返回各 3× ETF 的腿权重（未乘股票部分比例）。数据没有更新到 asof 时，该腿权重为 0 并记录原因。"""
    closes = load_closes() if closes is None else closes
    c = closes.loc[: pd.Timestamp(asof)]
    weights, info = {}, {}
    for etf, under in LEGS.items():
        s = c[under].dropna() if under in c else pd.Series(dtype=float)
        last = s.index[-1].date() if len(s) else None
        if last != asof or len(s) < SMA_DAYS:
            weights[etf] = 0.0
            info[etf] = {"under": under, "error": f"本地数据最后一天 {last}，需要 {asof} 且至少 {SMA_DAYS} 天"}
            continue
        px, sma = float(s.iloc[-1]), float(s.iloc[-SMA_DAYS:].mean())
        up = px > sma
        weights[etf] = LEG_WEIGHT if up else 0.0
        info[etf] = {"under": under, "close": round(px, 4), "sma200": round(sma, 4), "above": bool(up),
                     "weight": weights[etf]}
    return {"asof": str(asof), "weights": weights, "info": info}


def previous_session(broker: Broker, d: date) -> date | None:
    days = broker.calendar(d - timedelta(days=14), d - timedelta(days=1))
    return days[-1].date if days else None


# ---------------------------------------------------------------------------------------------- 工具

def _stock_positions(broker: Broker) -> dict[str, PositionInfo]:
    return {s: p for s, p in broker.positions().items() if abs(p.qty) > 1e-9}


def _prices(broker: Broker, symbols, positions: dict[str, PositionInfo]) -> dict[str, float]:
    px = broker.latest_prices(sorted(set(symbols)))
    for s, p in positions.items():
        if s not in px and p.current_price:
            px[s] = float(p.current_price)
    return px


def _finish(rec: dict, write_log: bool, name: str) -> dict:
    rec["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if write_log:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rec["log_path"] = str(write_json(live_log_dir() / f"{name}_{ts}_{rec['mode']}.json", rec))
    return rec


def _submit(broker: Broker, orders: list[OrderSpec], mode: str) -> tuple[list[dict], list[dict]]:
    """逐笔提交；client_order_id 已存在（同一天重复运行）就跳过，保证幂等。"""
    subs, skipped = [], []
    for o in orders:
        if mode != "paper":
            continue
        if broker.get_order_by_client_id(o.client_order_id) is not None:
            skipped.append({"client_order_id": o.client_order_id, "reason": "already submitted"})
            continue
        subs.append(broker.submit_order(o).to_dict())
    return subs, skipped


# ---------------------------------------------------------------------------------------------- 收盘任务

def close_job(broker: Broker, mode: str = "dry-run", force: bool = False, refresh: bool = True,
              closes: pd.DataFrame | None = None, state_path: Path | None = None, write_log: bool = True) -> dict:
    assert mode in ("dry-run", "paper")
    rec: dict = {"job": "overnight_close", "strategy": STRATEGY, "mode": mode, "run_id": uuid.uuid4().hex[:12],
                 "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "warnings": []}
    clock = broker.clock()
    now = clock.timestamp.astimezone(ET)
    today = broker.calendar_day(now.date())
    rec["clock"] = clock.to_dict()
    if today is None:
        return {**rec, "skipped": "not a trading day"}
    mins = (today.close - now.replace(tzinfo=None)).total_seconds() / 60
    rec["minutes_to_close"] = round(mins, 1)
    if not force:
        if not (CLOSE_CUTOFF_MIN + 1 <= mins <= 30):
            return {**rec, "skipped": f"{mins:.0f} min to close (need {CLOSE_CUTOFF_MIN + 1}–30)"}
        if not clock.is_open:
            return {**rec, "skipped": "market not open"}

    asof = previous_session(broker, today.date)
    if refresh:
        try:
            fresh = health.data_freshness(broker, clock.timestamp)
            if fresh.get("lag_sessions") != 0:
                from quant.data import pipeline
                pipeline.run(["etfs"])
        except Exception as e:  # noqa: BLE001 —— 下载失败时信号会因数据不到 asof 而空仓
            rec["warnings"].append(f"data refresh failed: {type(e).__name__}")
    sig = signal(asof, closes)
    rec["signal"] = sig

    account = broker.account()
    positions = _stock_positions(broker)
    rec["account"] = account.to_dict()
    rec["positions"] = {k: v.to_dict() for k, v in positions.items()}
    state = limits.load_state(state_path)
    cfg = limits.RiskConfig.from_settings(STRATEGY)
    decision = limits.evaluate_breakers(state, account, today.date, cfg)
    rec["breaker"] = decision.to_dict()
    no_buy = list(decision.reasons) if (decision.flatten or decision.reduce_only) else []
    for etf, inf in sig["info"].items():
        if "error" in inf:
            rec["warnings"].append(f"{etf}: {inf['error']} → 该腿今晚空仓")

    frac = sleeve_frac()
    sleeve_nav = float(account.equity) * frac
    targets = {} if no_buy else {k: v for k, v in sig["weights"].items() if v > 0}
    prices = _prices(broker, set(LEGS) | set(positions), positions)
    rec.update({"sleeve_frac": frac, "sleeve_nav": round(sleeve_nav, 2), "targets": targets, "no_buy_reasons": no_buy,
                "prices": prices})

    d = today.date
    orders: list[OrderSpec] = []
    # 1) 不属于本策略的股票/ETF 仓位：收盘竞价平掉（碎股不能用竞价单 → 当天市价单）
    for sym, p in sorted(positions.items()):
        if sym in LEGS:
            continue
        qty = abs(p.qty)
        whole = float(qty).is_integer()
        orders.append(OrderSpec(symbol=sym, side="sell" if p.qty > 0 else "buy", qty=qty, limit_price=0.0,
                                ref_price=prices.get(sym, 0.0), client_order_id=f"ovc-{d:%Y%m%d}-{sym}-flat",
                                time_in_force="cls" if whole else "day", leg="flat", reduces=True,
                                current_qty=p.qty, order_type="market"))
    # 2) 本策略的 3× ETF：目标股数 − 现有股数
    for etf in LEGS:
        w = targets.get(etf, 0.0)
        cur = positions[etf].qty if etf in positions else 0.0
        px = prices.get(etf)
        if w > 0 and not px:
            rec["warnings"].append(f"{etf}: 拿不到最新价，今晚不买")
            w = 0.0
        tgt = math.floor(sleeve_nav * w / px) if w > 0 else 0
        delta = tgt - cur
        if delta > 0:
            orders.append(OrderSpec(symbol=etf, side="buy", qty=float(delta), limit_price=round(px * (1 + CLOSE_BAND), 2),
                                    ref_price=px, client_order_id=f"ovc-{d:%Y%m%d}-{etf}-buy", time_in_force="cls",
                                    leg="open", target_weight=w * frac, current_qty=cur, order_type="limit"))
        elif delta < 0:
            whole = float(-delta).is_integer()
            orders.append(OrderSpec(symbol=etf, side="sell", qty=float(-delta), limit_price=0.0, ref_price=px or 0.0,
                                    client_order_id=f"ovc-{d:%Y%m%d}-{etf}-trim", time_in_force="cls" if whole else "day",
                                    leg="close", reduces=True, target_weight=w * frac, current_qty=cur,
                                    order_type="market"))

    # 订单风控：买入总额不超过股票部分的 1.06 倍和可用购买力；单笔不超过 max_order_notional_frac
    buys = [o for o in orders if o.side == "buy" and not o.reduces]
    buy_total = sum(o.qty * o.limit_price for o in buys)
    rejected = []
    if buys and buy_total > min(sleeve_nav * 1.06, float(account.buying_power) * cfg.buying_power_buffer):
        rejected = [{"client_order_id": o.client_order_id, "rule": "buy_total",
                     "reason": f"buy total {buy_total:,.0f} > min(sleeve×1.06, buying power×{cfg.buying_power_buffer})"}
                    for o in buys]
    for o in buys:
        if o.qty * o.ref_price > cfg.max_order_notional_frac * float(account.equity) + 1e-6:
            rejected.append({"client_order_id": o.client_order_id, "rule": "max_order_notional_frac",
                             "reason": f"{o.qty * o.ref_price:,.0f} > {cfg.max_order_notional_frac:.0%} of equity"})
    bad = {r["client_order_id"] for r in rejected}
    approved = [o for o in orders if o.client_order_id not in bad]
    rec["approved"] = [o.to_dict() for o in approved]
    rec["rejected"] = rejected

    if mode == "paper":
        # 同一代码上别的挂单（不是本任务的）先撤掉，避免券商拒单或重复成交
        mine = {o.client_order_id for o in approved}
        canceled = []
        for o in broker.open_orders():
            if o.symbol in {x.symbol for x in approved} and o.client_order_id not in mine:
                broker.cancel_order(o.id)
                canceled.append(o.client_order_id)
        rec["canceled"] = canceled
        rec["submissions"], rec["skipped_existing"] = _submit(broker, approved, mode)
        limits.save_state(state, state_path)
    return _finish(rec, write_log, "overnight_close")


# ---------------------------------------------------------------------------------------------- 开盘卖出任务

def exit_job(broker: Broker, mode: str = "dry-run", force: bool = False, write_log: bool = True) -> dict:
    """把所有股票/ETF 仓位在下一次开盘竞价卖掉；盘中还有仓位时直接市价卖出。幂等：已有足量平仓挂单就不再下单。"""
    assert mode in ("dry-run", "paper")
    rec: dict = {"job": "overnight_exit", "strategy": STRATEGY, "mode": mode, "run_id": uuid.uuid4().hex[:12],
                 "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "warnings": []}
    clock = broker.clock()
    now = clock.timestamp.astimezone(ET)
    rec["clock"] = clock.to_dict()
    positions = _stock_positions(broker)
    if not positions:
        return {**rec, "skipped": "no stock/ETF positions"}

    if clock.is_open:
        today = broker.calendar_day(now.date())
        if today is not None and not force:
            since_open = (now.replace(tzinfo=None) - today.open).total_seconds() / 60
            to_close = (today.close - now.replace(tzinfo=None)).total_seconds() / 60
            if since_open < FALLBACK_START_MIN:
                return {**rec, "skipped": f"{since_open:.0f} min after open: let the opening auction orders fill"}
            if to_close < FALLBACK_END_MIN:
                return {**rec, "skipped": f"{to_close:.0f} min to close: leave it to the close job"}
        tif, tag, sess = "day", f"day{now:%H%M}", now.date()
    else:
        t = now.time()
        if not force and not (t >= OPG_START or t < OPG_CUTOFF):
            return {**rec, "skipped": "opening-auction orders are not accepted between 9:28 and 19:00 ET"}
        tif, tag, sess = "opg", "opg", clock.next_open.astimezone(ET).date()

    pending: dict[str, dict[str, float]] = {}       # 代码 → {"buy": 未成交量, "sell": 未成交量}
    for o in broker.open_orders():
        if o.status in OPEN_STATUSES:
            side = pending.setdefault(o.symbol, {"buy": 0.0, "sell": 0.0})
            side[o.side] = side.get(o.side, 0.0) + max(o.qty - (o.filled_qty or 0.0), 0.0)
    prices = _prices(broker, positions, positions)
    orders = []
    for sym, p in sorted(positions.items()):
        side = "sell" if p.qty > 0 else "buy"
        qty = abs(p.qty) - pending.get(sym, {}).get(side, 0.0)   # 只扣除同方向（平仓方向）的挂单
        if qty <= 1e-9:
            continue
        if tif == "opg" and not float(qty).is_integer():
            rec["warnings"].append(f"{sym}: 碎股 {qty} 不能用开盘竞价单，留给开盘后的盘中兜底")
            continue
        orders.append(OrderSpec(symbol=sym, side=side, qty=qty, limit_price=0.0, ref_price=prices.get(sym, 0.0),
                                client_order_id=f"ovx-{sess:%Y%m%d}-{sym}-{tag}", time_in_force=tif, leg="flat",
                                reduces=True, current_qty=p.qty, order_type="market"))
    rec.update({"positions": {k: v.to_dict() for k, v in positions.items()}, "pending": pending,
                "approved": [o.to_dict() for o in orders]})
    if not orders:
        return {**rec, "skipped": "exit orders already pending"}
    if mode == "paper":
        rec["submissions"], rec["skipped_existing"] = _submit(broker, orders, mode)
    return _finish(rec, write_log, "overnight_exit")


# ---------------------------------------------------------------------------------------------- 命令行

def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="overnight_b3（Alpaca 模拟盘）")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--signal", action="store_true")
    g.add_argument("--close", action="store_true")
    g.add_argument("--exit", action="store_true")
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--dry-run", action="store_true")
    m.add_argument("--paper", action="store_true")
    ap.add_argument("--force", action="store_true", help="跳过时间窗口检查（只建议配合 --dry-run 使用）")
    a = ap.parse_args(argv)
    mode = "paper" if a.paper else "dry-run"
    broker = make_broker("alpaca")
    if a.signal:
        now = broker.clock().timestamp.astimezone(ET)
        d = now.date()
        asof = previous_session(broker, d) if broker.calendar_day(d) else (broker.calendar(d - timedelta(days=14), d) or [None])[-1].date
        out = signal(asof)
        out["sleeve_frac"] = sleeve_frac()
    elif a.close:
        out = close_job(broker, mode, force=a.force)
    else:
        out = exit_job(broker, mode, force=a.force)
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
