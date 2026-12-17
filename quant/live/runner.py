"""一次性实盘/模拟盘运行入口。

用法：
    uv run python -m quant.live.runner --dry-run --strategy demo     # 只打印订单，不下单、不改状态
    uv run python -m quant.live.runner --paper   --strategy demo     # 提交到 Alpaca 模拟盘
    uv run python -m quant.live.runner --status                       # 账户 / 持仓 / 挂单 / 风控状态
    uv run python -m quant.live.runner --flatten --dry-run            # 一键停机预演
    uv run python -m quant.live.runner --flatten --paper              # 一键停机：撤所有单、平所有仓、置停机标志
    uv run python -m quant.live.runner --reset-halt                   # 人工解除停机

流程：账户/持仓/时钟 → 熔断判断 → 目标权重 → 风控裁剪 → 生成订单 → 订单风控 → 提交（paper）→ JSON 日志。
每次运行写 logs/live/run_*.json。
"""
from __future__ import annotations

import argparse
import logging
import time as _time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from quant.execution.broker import ET, Broker, make_broker
from quant.execution.models import OrderSpec
from quant.execution.orders import OrderConfig, build_orders, market_session, trade_date_of
from quant.live import health
from quant.live.paths import live_log_dir, write_json
from quant.live.targets import STRATEGIES, TargetContext
from quant.risk import limits
from quant.config import settings

log = logging.getLogger("runner")


def _local_raw_prices(symbols) -> dict[str, float]:
    """本地最新原始收盘价（最后的回退价格源）。"""
    from quant.data import storage
    out: dict[str, float] = {}
    for name in ("prices_etfs", "prices_stocks"):
        need = [s for s in symbols if s not in out]
        if not need or not storage.exists(name):
            continue
        df = storage.load(name)
        df = df[df["ticker"].isin(need)].sort_values("date").groupby("ticker").tail(1)
        out.update({r.ticker: float(r.close_raw) for r in df.itertuples() if pd.notna(r.close_raw)})
    return out


def get_prices(broker: Broker, symbols, positions) -> tuple[dict[str, float], dict[str, str]]:
    symbols = sorted(set(symbols))
    prices = broker.latest_prices(symbols)
    src = {s: "broker_latest_trade" for s in prices}
    for s in symbols:
        if s not in prices and s in positions and positions[s].current_price:
            prices[s], src[s] = float(positions[s].current_price), "position_current_price"
    missing = [s for s in symbols if s not in prices]
    if missing:
        try:
            loc = _local_raw_prices(missing)
        except Exception:  # noqa: BLE001
            loc = {}
        for s, p in loc.items():
            prices[s], src[s] = p, "local_close_raw"
    return prices, src


def _existing_ids(broker: Broker, orders: list[OrderSpec]) -> dict[str, str]:
    out = {}
    for o in orders:
        st = broker.get_order_by_client_id(o.client_order_id)
        if st is not None:
            out[o.client_order_id] = st.status
    return out


def _wait_fill(broker: Broker, cid: str, timeout: float, poll: float = 2.0) -> str | None:
    t_end = _time.monotonic() + timeout
    while True:
        st = broker.get_order_by_client_id(cid)
        if st is not None and st.status == "filled":
            return "filled"
        if st is not None and st.status in ("canceled", "rejected", "expired"):
            return st.status
        if _time.monotonic() >= t_end:
            return st.status if st else None
        _time.sleep(poll)


def run_rebalance(broker: Broker, strategy: str, mode: str = "dry-run", state_path: Path | None = None,
                  attempt: int = 0, allow_closed: bool = False, order_cfg: OrderConfig | None = None,
                  risk_cfg: limits.RiskConfig | None = None, sector_map: dict | None | str = "auto",
                  check_data: bool = True, write_log: bool = True, flip_timeout: float | None = None,
                  targets_override: dict[str, float] | None = None) -> dict:
    assert mode in ("dry-run", "paper")
    risk_cfg = risk_cfg or limits.RiskConfig.from_settings(strategy)
    order_cfg = order_cfg or OrderConfig.from_settings()
    flip_timeout = float((settings().get("live", {}) or {}).get("flip_fill_timeout_sec", 30)) \
        if flip_timeout is None else flip_timeout
    rec: dict = {"run_id": uuid.uuid4().hex[:12], "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "mode": mode, "strategy": strategy, "attempt": attempt, "warnings": []}

    account = broker.account()
    positions = broker.positions()
    clock = broker.clock()
    today = broker.calendar_day(clock.timestamp.astimezone(ET).date())   # 当前日期的日历（非交易日 None）
    tdate = trade_date_of(clock, today)
    session = market_session(clock, today)
    rec.update({"clock": clock.to_dict(), "session": session, "trade_date": tdate.isoformat(),
                "account": account.to_dict(), "positions": {k: v.to_dict() for k, v in positions.items()}})

    state = limits.load_state(state_path)
    rec["state_before"] = state.to_dict()
    decision = limits.evaluate_breakers(state, account, tdate, risk_cfg)
    if check_data:
        fresh = health.data_freshness(broker, clock.timestamp)
        rec["data_freshness"] = fresh
        if not fresh["ok"]:
            decision.reduce_only = True
            decision.reasons.append(f"local data stale ({fresh}): reduce-only")
    rec["breaker"] = decision.to_dict()

    ctx = TargetContext(broker=broker, clock=clock, account=account, positions=positions)
    if targets_override is not None:
        raw = dict(targets_override)
    else:
        if strategy not in STRATEGIES:
            raise SystemExit(f"未知策略 {strategy}；可选：{sorted(STRATEGIES)}")
        raw = STRATEGIES[strategy](ctx)
    rec["target_info"] = ctx.info
    rec["targets_raw"] = raw
    after_breaker = limits.apply_breaker(raw, decision)
    smap = limits.load_sector_map() if sector_map == "auto" else sector_map
    final, events = limits.apply_target_limits(after_breaker, risk_cfg, smap)
    rec["targets_final"] = final
    rec["target_risk_events"] = events
    rec["target_exposure"] = limits.exposure(final)

    symbols = set(final) | set(positions)
    assets = broker.assets(symbols)
    prices, src = get_prices(broker, symbols, positions)
    rec["assets"] = {k: v.to_dict() for k, v in assets.items()}
    rec["prices"] = prices
    rec["price_source"] = src

    plan = build_orders(final, account.equity, prices, positions, assets, clock, today, strategy, order_cfg,
                        shorting_enabled=account.shorting_enabled, attempt=attempt)
    rec["plan"] = plan.to_dict()

    existing = _existing_ids(broker, plan.orders)
    approved, rejected = limits.check_orders(plan.orders, account, prices, positions, assets, decision, risk_cfg,
                                             existing_client_ids=set(existing))
    # 同一代码已有其它挂单（不是本次生成的 id）→ 不再下新单，避免券商"疑似对敲"拒单或重复成交
    open_by_sym: dict[str, list[str]] = {}
    for o in broker.open_orders():
        open_by_sym.setdefault(o.symbol, []).append(o.client_order_id)
    keep = []
    for o in approved:
        others = [c for c in open_by_sym.get(o.symbol, []) if c != o.client_order_id]
        if others:
            rejected.append({"client_order_id": o.client_order_id, "symbol": o.symbol, "side": o.side, "qty": o.qty,
                             "rule": "open_order_conflict", "reason": f"symbol has other open orders {others}"})
        else:
            keep.append(o)
    approved = keep
    rec["approved"] = [o.to_dict() for o in approved]
    rec["rejected"] = rejected
    rec["existing_client_ids"] = existing

    submissions, deferred = [], []
    if mode == "paper":
        if session == "closed" and not allow_closed:
            rec["warnings"].append("market closed: orders NOT submitted (use --allow-closed to queue for next open)")
        else:
            results: dict[str, str] = {}
            for o in [o for o in approved if o.depends_on is None]:
                r = broker.submit_order(o)
                submissions.append(r.to_dict())
                results[o.client_order_id] = "ok" if r.ok else "fail"
            for o in [o for o in approved if o.depends_on is not None]:
                if results.get(o.depends_on) != "ok":
                    deferred.append({"client_order_id": o.client_order_id, "reason": "close leg not submitted"})
                    continue
                st = _wait_fill(broker, o.depends_on, flip_timeout)
                if st == "filled":
                    r = broker.submit_order(o)
                    submissions.append(r.to_dict())
                else:
                    deferred.append({"client_order_id": o.client_order_id,
                                     "reason": f"close leg status={st} after {flip_timeout}s; open leg left for next run"})
        limits.save_state(state, state_path)
    rec["submissions"] = submissions
    rec["deferred"] = deferred
    rec["state_after"] = state.to_dict()
    rec["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if write_log:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rec["log_path"] = str(write_json(live_log_dir() / f"run_{ts}_{strategy}_{mode}.json", rec))
    return rec


def run_flatten(broker: Broker, mode: str = "dry-run", state_path: Path | None = None, write_log: bool = True,
                reason: str = "manual kill switch") -> dict:
    """一键停机：撤销所有挂单、平掉所有仓位、置停机标志（需要 --reset-halt 才能恢复交易）。
    常规时段用券商的 close_all_positions（市价）；盘前盘后市价单不可用，改用限价 + extended_hours。"""
    positions = broker.positions()
    clock = broker.clock()
    today = broker.calendar_day(clock.timestamp.astimezone(ET).date())
    session = market_session(clock, today)
    rec: dict = {"action": "flatten", "mode": mode, "session": session, "clock": clock.to_dict(),
                 "positions": {k: v.to_dict() for k, v in positions.items()},
                 "open_orders": [o.to_dict() for o in broker.open_orders()]}
    state = limits.load_state(state_path)
    if mode == "paper":
        limits.set_halt(state, reason)
        if session in ("pre", "post"):
            n = broker.cancel_all_orders()
            prices, _ = get_prices(broker, positions, positions)
            acct = broker.account()
            plan = build_orders({}, acct.equity, prices, positions, broker.assets(positions), clock, today,
                                "flatten", OrderConfig(min_trade_weight=0, min_trade_notional=0,
                                                       limit_band=0.01, fractional_longs=False),
                                attempt=int(_time.time()) % 100000)
            rec["canceled"] = n
            rec["submissions"] = [broker.submit_order(o).to_dict() for o in plan.orders]
        else:
            rec["close_all"] = broker.close_all_positions()
        if hasattr(broker, "crypto_positions") and broker.crypto_positions():
            from quant.live import crypto
            rec["crypto_flatten"] = crypto.flatten()
        limits.save_state(state, state_path)
    else:
        rec["note"] = "dry-run: would cancel all open orders and close all positions, then set halt flag"
    rec["state_after"] = state.to_dict()
    if write_log:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rec["log_path"] = str(write_json(live_log_dir() / f"flatten_{ts}_{mode}.json", rec))
    return rec


def status(broker: Broker, state_path: Path | None = None) -> dict:
    acct = broker.account()
    clock = broker.clock()
    today = broker.calendar_day(clock.timestamp.astimezone(ET).date())
    return {"account": acct.to_dict(), "clock": clock.to_dict(), "session": market_session(clock, today),
            "positions": {k: v.to_dict() for k, v in broker.positions().items()},
            "open_orders": [o.to_dict() for o in broker.open_orders()],
            "risk_state": limits.load_state(state_path).to_dict()}


# ---------------------------------------------------------------------------------------------- 输出

def _print_run(rec: dict) -> None:
    a = rec["account"]
    print(f"\n=== {rec['mode'].upper()} | strategy={rec['strategy']} | trade_date={rec['trade_date']} | "
          f"session={rec['session']} ===")
    print(f"equity={a['equity']:,.2f}  last_equity={a['last_equity']:,.2f}  cash={a['cash']:,.2f}  "
          f"buying_power={a['buying_power']:,.2f}  shorting_enabled={a['shorting_enabled']}")
    b = rec["breaker"]
    print(f"breaker: mode={b['mode']} scale={b['scale']} reduce_only={b['reduce_only']} "
          f"dd={b['drawdown']:.2%} day={b['day_return']:.2%} {b['reasons']}")
    if rec.get("target_info"):
        print("target info:", rec["target_info"])
    rows = [(t, rec["targets_raw"].get(t, 0.0), rec["targets_final"].get(t, 0.0))
            for t in sorted(set(rec["targets_raw"]) | set(rec["targets_final"]))]
    print(tabulate(rows, headers=["ticker", "raw w", "final w"], floatfmt=".4f"))
    for e in rec["target_risk_events"]:
        print("  risk:", e)
    if rec["approved"]:
        print(tabulate([(o["symbol"], o["side"], o["qty"], o["limit_price"], o["ref_price"], o["notional"], o["leg"],
                         o["extended_hours"], o["client_order_id"]) for o in rec["approved"]],
                       headers=["sym", "side", "qty", "limit", "last", "notional", "leg", "ext", "client_order_id"]))
    else:
        print("(no approved orders)")
    for k in ("rejected", "deferred"):
        for r in rec[k]:
            print(f"  {k}:", r)
    for d in rec["plan"]["dropped"]:
        print("  dropped:", d)
    for d in rec["plan"]["skipped"]:
        print("  skipped:", d)
    for s in rec["submissions"]:
        print("  submitted:", s)
    for w in rec["warnings"]:
        print("  WARNING:", w)
    print("log:", rec.get("log_path"))


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="P8 live runner (Alpaca paper only)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="只打印，不下单（默认）")
    g.add_argument("--paper", action="store_true", help="提交到 Alpaca 模拟盘")
    ap.add_argument("--strategy", default="demo", help=f"目标权重函数：{sorted(STRATEGIES)}")
    ap.add_argument("--flatten", action="store_true", help="一键停机：撤单 + 平仓 + 停机标志")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset-halt", action="store_true", help="人工解除停机/当日熔断")
    ap.add_argument("--attempt", type=int, default=0, help="同一天有意重新下单时 +1（改变 client_order_id）")
    ap.add_argument("--allow-closed", action="store_true", help="休市时也提交（订单排队到下次开盘）")
    a = ap.parse_args(argv)
    mode = "paper" if a.paper else "dry-run"

    if a.reset_halt:
        st = limits.reset_halt(limits.load_state())
        limits.save_state(st)
        print("halt reset:", st.to_dict())
        return
    broker = make_broker("alpaca")
    if a.status:
        s = status(broker)
        acct = s["account"]
        print(tabulate([(k, v) for k, v in acct.items()], tablefmt="plain"))
        print("session:", s["session"], s["clock"])
        print(tabulate([(p["symbol"], p["qty"], p["market_value"], p["unrealized_pl"]) for p in s["positions"].values()],
                       headers=["sym", "qty", "mv", "upl"]) if s["positions"] else "(no positions)")
        print(f"open orders: {len(s['open_orders'])}")
        for o in s["open_orders"]:
            print("  ", o)
        print("risk state:", {k: v for k, v in s["risk_state"].items() if k != "history"})
        return
    if a.flatten:
        rec = run_flatten(broker, mode)
        print({k: v for k, v in rec.items() if k not in ("positions",)})
        return
    rec = run_rebalance(broker, a.strategy, mode, attempt=a.attempt, allow_closed=a.allow_closed)
    _print_run(rec)


if __name__ == "__main__":
    main()
