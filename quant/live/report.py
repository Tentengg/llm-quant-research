"""每日报告（markdown + JSON）：权益、盈亏、持仓、敞口、风控状态、当日订单、当日拒单。

    uv run python -m quant.live.report            # 生成今天（美东交易日）的报告
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, time
from pathlib import Path

from tabulate import tabulate

from quant.execution.broker import ET, Broker, make_broker
from quant.execution.orders import market_session
from quant.live.paths import live_log_dir, report_dir, write_json
from quant.risk import limits

log = logging.getLogger("report")


def _today_runs(trade_date: str, log_dir: Path | None = None) -> list[dict]:
    d = log_dir or live_log_dir()
    out = []
    for p in sorted(d.glob("run_*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if r.get("trade_date") == trade_date:
            out.append(r)
    return out


def build_report(broker: Broker, state_path: Path | None = None, log_dir: Path | None = None) -> dict:
    acct = broker.account()
    clock = broker.clock()
    tdate = clock.timestamp.astimezone(ET).date()   # 报告日期 = 当前美东日期
    positions = broker.positions()
    state = limits.load_state(state_path)
    eq = acct.equity
    weights = {s: p.market_value / eq for s, p in positions.items()} if eq > 0 else {}
    since = datetime.combine(tdate, time(0, 0), tzinfo=ET)
    orders = [o.to_dict() for o in broker.orders_since(since)]
    runs = _today_runs(tdate.isoformat(), log_dir)
    rejections = [{"run_id": r["run_id"], "mode": r["mode"], **x} for r in runs for x in r.get("rejected", [])]
    dropped = [{"run_id": r["run_id"], "mode": r["mode"], **x} for r in runs for x in r.get("plan", {}).get("dropped", [])]
    pnl = eq - acct.last_equity
    return {
        "trade_date": tdate.isoformat(),
        "generated_at": clock.timestamp.isoformat(),
        "session": market_session(clock, broker.calendar_day(tdate)),
        "account": acct.to_dict(),
        "pnl_day": pnl,
        "pnl_day_pct": pnl / acct.last_equity if acct.last_equity else 0.0,
        "peak_equity": max(state.peak_equity, eq),
        "drawdown": eq / max(state.peak_equity, eq) - 1 if eq > 0 else 0.0,
        "positions": [{**p.to_dict(), "weight": weights.get(s, 0.0)} for s, p in sorted(positions.items())],
        "exposure": limits.exposure(weights),
        "risk_state": {k: v for k, v in state.to_dict().items() if k != "history"},
        "orders": orders,
        "runs": [{"run_id": r["run_id"], "mode": r["mode"], "strategy": r["strategy"], "breaker": r["breaker"]["mode"],
                  "n_approved": len(r.get("approved", [])), "n_rejected": len(r.get("rejected", [])),
                  "n_submitted": len(r.get("submissions", []))} for r in runs],
        "rejections": rejections,
        "dropped": dropped,
    }


def to_markdown(r: dict) -> str:
    a = r["account"]
    e = r["exposure"]
    lines = [f"# 日报 {r['trade_date']}", "",
             f"- 生成时间：{r['generated_at']}（session={r['session']}）",
             f"- 权益：${a['equity']:,.2f}　上一交易日：${a['last_equity']:,.2f}　当日盈亏：${r['pnl_day']:,.2f}"
             f"（{r['pnl_day_pct']:.2%}）",
             f"- 现金：${a['cash']:,.2f}　购买力：${a['buying_power']:,.2f}　杠杆倍数：{a['multiplier']}",
             f"- 峰值权益：${r['peak_equity']:,.2f}　回撤：{r['drawdown']:.2%}",
             f"- 敞口：多 {e['long']:.2%} / 空 {e['short']:.2%} / 总 {e['gross']:.2%} / 净 {e['net']:.2%}",
             "", "## 风控状态", "",
             f"- 停机：{r['risk_state']['halted']}（{r['risk_state']['halt_reason']}）",
             f"- 当日熔断日期：{r['risk_state']['daily_halt_date']}　降级：{r['risk_state']['degraded']}"
             f"（{r['risk_state']['degraded_reason']}）", "", "## 持仓", ""]
    if r["positions"]:
        lines.append(tabulate([(p["symbol"], p["qty"], f"{p['market_value']:,.2f}", f"{p['weight']:.2%}",
                                p["unrealized_pl"], p["unrealized_intraday_pl"]) for p in r["positions"]],
                              headers=["代码", "数量", "市值", "权重", "浮盈", "当日浮盈"], tablefmt="github"))
    else:
        lines.append("（空仓）")
    lines += ["", "## 当日订单", ""]
    if r["orders"]:
        lines.append(tabulate([(o["symbol"], o["side"], o["qty"], o["filled_qty"], o["limit_price"], o["status"],
                                o["client_order_id"]) for o in r["orders"]],
                              headers=["代码", "方向", "数量", "已成交", "限价", "状态", "client_order_id"],
                              tablefmt="github"))
    else:
        lines.append("（无）")
    lines += ["", "## 运行记录", ""]
    lines.append(tabulate([(x["run_id"], x["mode"], x["strategy"], x["breaker"], x["n_approved"], x["n_rejected"],
                            x["n_submitted"]) for x in r["runs"]],
                          headers=["run", "模式", "策略", "熔断", "通过", "拒单", "提交"], tablefmt="github")
                 if r["runs"] else "（无）")
    lines += ["", "## 拒单 / 剔除", ""]
    items = [f"- [{x['mode']}] {x.get('symbol', x.get('ticker'))} {x.get('side', '')}：{x.get('rule', '')} {x['reason']}"
             for x in r["rejections"] + r["dropped"]]
    lines += items or ["（无）"]
    return "\n".join(lines) + "\n"


def write_report(broker: Broker, state_path: Path | None = None, out_dir: Path | None = None,
                 log_dir: Path | None = None) -> tuple[Path, Path, dict]:
    r = build_report(broker, state_path, log_dir)
    d = out_dir or report_dir()
    jp = write_json(d / f"daily_{r['trade_date']}.json", r)
    mp = d / f"daily_{r['trade_date']}.md"
    mp.write_text(to_markdown(r), encoding="utf-8")
    return mp, jp, r


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mp, jp, _ = write_report(make_broker("alpaca"))
    print(mp.read_text(encoding="utf-8"))
    print("written:", mp, jp)
