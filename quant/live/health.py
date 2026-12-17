"""系统健康检查：数据新鲜度、API 可达、挂单卡住、账户状态、风控状态。"""
from __future__ import annotations

import time as _time
from datetime import date, datetime, timedelta

from quant.config import settings
from quant.execution.broker import ET, Broker


def last_completed_session(broker: Broker, now: datetime) -> date | None:
    """最近一个已经收盘的交易日。"""
    now = now.astimezone(ET)
    days = broker.calendar(now.date() - timedelta(days=14), now.date())
    done = [c.date for c in days if c.close <= now.replace(tzinfo=None)]
    return done[-1] if done else None


def local_data_last_date(retries: int = 3) -> date | None:
    """本地 SPY 最新日期。读取偶尔失败（如数据文件正被写入）→ 重试几次，仍失败才返回 None。"""
    import logging
    for i in range(retries):
        try:
            from quant.data import storage
            df = storage.query("SELECT max(date) AS d FROM {prices_etfs} WHERE ticker = 'SPY'")
            d = df["d"].iloc[0]
            return None if d is None else d.date() if hasattr(d, "date") else d
        except Exception as e:  # noqa: BLE001
            logging.getLogger("health").warning("local_data_last_date attempt %d failed: %r", i + 1, e)
            _time.sleep(2)
    return None


def data_freshness(broker: Broker, now: datetime, max_lag: int | None = None) -> dict:
    max_lag = int((settings().get("live", {}) or {}).get("data_max_lag_days", 3)) if max_lag is None else max_lag
    last_local = local_data_last_date()
    last_sess = last_completed_session(broker, now)
    if last_local is None or last_sess is None:
        return {"ok": False, "local_last": str(last_local), "last_session": str(last_sess), "lag_sessions": None,
                "reason": "cannot determine data date"}
    if last_local >= last_sess:
        lag = 0
    else:
        lag = len([c for c in broker.calendar(last_local + timedelta(days=1), last_sess)])
    return {"ok": lag <= max_lag, "local_last": str(last_local), "last_session": str(last_sess),
            "lag_sessions": lag, "max_lag": max_lag}


def stuck_orders(broker: Broker, now: datetime, minutes: int | None = None) -> list[dict]:
    minutes = int((settings().get("live", {}) or {}).get("stale_order_minutes", 30)) if minutes is None else minutes
    out = []
    for o in broker.open_orders():
        if o.submitted_at is None:
            continue
        age = (now - o.submitted_at).total_seconds() / 60
        if age > minutes:
            out.append({**o.to_dict(), "age_min": round(age, 1)})
    return out


def health_check(broker: Broker) -> dict:
    res: dict = {"checks": {}, "ok": True}
    t0 = _time.perf_counter()
    try:
        acct = broker.account()
        clock = broker.clock()
        res["checks"]["api"] = {"ok": True, "latency_ms": round((_time.perf_counter() - t0) * 1000)}
    except Exception as e:  # noqa: BLE001
        res["checks"]["api"] = {"ok": False, "error": type(e).__name__}
        res["ok"] = False
        return res
    now = clock.timestamp
    res["clock"] = clock.to_dict()
    res["checks"]["account"] = {"ok": acct.status.upper() == "ACTIVE" and not acct.trading_blocked
                                and not acct.account_blocked, "status": acct.status,
                                "trading_blocked": acct.trading_blocked}
    res["checks"]["data"] = data_freshness(broker, now)
    stuck = stuck_orders(broker, now)
    res["checks"]["orders"] = {"ok": not stuck, "stuck": stuck}
    res["ok"] = all(c.get("ok", False) for c in res["checks"].values())
    return res
