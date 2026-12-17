"""目标权重 → 订单列表。

规则：
- 目标股数 = 目标权重 × 当前权益 / 最新价（原始未复权价），按"向零取整"变成整股
  （只有可碎股的多头、常规时段、并且 settings.live.fractional_longs=true 时才保留碎股）。
- 与当前持仓做差；变化小于 min_trade_weight（默认 0.2% NAV）或 min_trade_notional 的不下单，
  但目标为 0 的全部平仓永远执行（避免残留碎仓）。
- 多空翻转（多→空 / 空→多）拆成两笔：先平仓（close 腿），平仓成交后再开仓（open 腿，depends_on）。
- 只做空 Alpaca 标记为 shortable 且 easy_to_borrow 的股票；否则空头目标改为 0 并记录原因。
- 一律限价单：买 = 最新价 × (1+band)，卖 = 最新价 × (1−band)；盘前/盘后时段 extended_hours=True + DAY。
- client_order_id = 策略-日期-代码-方向-腿[-aN]，同一天重跑不会重复下单（券商要求 id 唯一）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time

from quant.config import settings
from quant.execution.broker import ET
from quant.execution.models import AssetInfo, CalendarDay, ClockInfo, OrderSpec, PositionInfo

EPS = 1e-9


@dataclass
class OrderConfig:
    min_trade_weight: float = 0.002
    min_trade_notional: float = 1.0
    limit_band: float = 0.003
    fractional_longs: bool = False

    @classmethod
    def from_settings(cls) -> "OrderConfig":
        lv = settings().get("live", {}) or {}
        return cls(min_trade_weight=float(lv.get("min_trade_weight", 0.002)),
                   min_trade_notional=float(lv.get("min_trade_notional", 1.0)),
                   limit_band=float(lv.get("limit_band", 0.003)),
                   fractional_longs=bool(lv.get("fractional_longs", False)))


@dataclass
class OrderPlan:
    orders: list[OrderSpec] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)     # 不能交易的（无价格、不可交易、不能做空…）
    skipped: list[dict] = field(default_factory=list)     # 变化太小不交易
    session: str = "regular"
    trade_date: str = ""

    def to_dict(self) -> dict:
        return {"session": self.session, "trade_date": self.trade_date,
                "orders": [o.to_dict() for o in self.orders], "dropped": self.dropped, "skipped": self.skipped}


# ---------------------------------------------------------------------------------------------- 工具

def _hhmm(s: str | None, default: time) -> time:
    if not s:
        return default
    s = s.replace(":", "")
    return time(int(s[:2]), int(s[2:4]))


def market_session(clock: ClockInfo, today: CalendarDay | None) -> str:
    """regular / pre / post / closed。盘前盘后按当天日历的 session_open/session_close（默认 04:00/20:00）。"""
    now = clock.timestamp.astimezone(ET)
    if clock.is_open:
        return "regular"
    if today is None or today.date != now.date():
        return "closed"
    t = now.time().replace(tzinfo=None)
    s_open, s_close = _hhmm(today.session_open, time(4, 0)), _hhmm(today.session_close, time(20, 0))
    if s_open <= t < today.open.time():
        return "pre"
    if today.close.time() <= t < s_close:
        return "post"
    return "closed"


def trade_date_of(clock: ClockInfo, today: CalendarDay | None = None) -> date:
    """订单归属的交易日（用于 client_order_id）。today = 当前日期的交易日历（非交易日为 None）。
    交易日 20:00（盘后结束）之前 → 当天；否则（夜间、周末、节假日）→ 下一个开盘日。"""
    now = clock.timestamp.astimezone(ET)
    if clock.is_open:
        return now.date()
    if today is not None and today.date == now.date() and now.time().replace(tzinfo=None) < _hhmm(today.session_close, time(20, 0)):
        return now.date()
    return clock.next_open.astimezone(ET).date()


_SAFE = re.compile(r"[^A-Za-z0-9._]")


def client_order_id(trade_date: date | str, strategy: str, ticker: str, side: str, leg: str = "rebal",
                    attempt: int = 0) -> str:
    """确定性的订单 id：同一 (日期, 策略, 代码, 方向, 腿) 永远得到同一个 id。"""
    d = trade_date.strftime("%Y%m%d") if isinstance(trade_date, (date, datetime)) else str(trade_date).replace("-", "")
    parts = [_SAFE.sub("_", strategy)[:24], d, _SAFE.sub("_", ticker), side, leg]
    if attempt:
        parts.append(f"a{int(attempt)}")
    return "-".join(parts)[:128]


def limit_price(ref: float, side: str, band: float) -> float:
    """买单略高于最新价、卖单略低于最新价；≥$1 按分取整，<$1 按 0.0001 取整（Alpaca 价格最小单位）。"""
    raw = ref * (1 + band) if side == "buy" else ref * (1 - band)
    dec = 2 if raw >= 1 else 4
    q = 10 ** dec
    # 买单向上、卖单向下取整，确保限价不比 band 更保守
    v = math.ceil(raw * q - 1e-9) / q if side == "buy" else math.floor(raw * q + 1e-9) / q
    return round(v, dec)


def round_qty(qty: float, fractional: bool) -> float:
    """向零取整：整股，或碎股保留 4 位小数。"""
    if fractional:
        return math.trunc(qty * 1e4) / 1e4
    return float(math.trunc(qty + (1e-9 if qty > 0 else -1e-9)))


# ---------------------------------------------------------------------------------------------- 主函数

def build_orders(targets: dict[str, float], equity: float, prices: dict[str, float],
                 positions: dict[str, PositionInfo], assets: dict[str, AssetInfo], clock: ClockInfo,
                 today: CalendarDay | None, strategy: str, cfg: OrderConfig | None = None,
                 shorting_enabled: bool = True, attempt: int = 0) -> OrderPlan:
    cfg = cfg or OrderConfig.from_settings()
    session = market_session(clock, today)
    tdate = trade_date_of(clock, today)
    extended = session in ("pre", "post")
    plan = OrderPlan(session=session, trade_date=tdate.isoformat())
    if equity <= 0:
        plan.dropped.append({"ticker": "*", "reason": f"equity <= 0 ({equity})"})
        return plan

    symbols = sorted(set(t for t, w in targets.items() if abs(w) > EPS) | set(positions))
    for t in symbols:
        w = float(targets.get(t, 0.0))
        pos = positions.get(t)
        cur = float(pos.qty) if pos else 0.0
        a = assets.get(t)
        px = prices.get(t)
        if px is None or not (px > 0) or math.isnan(px):
            plan.dropped.append({"ticker": t, "reason": "no valid latest price", "target_weight": w})
            continue
        if a is None or not a.tradable:
            plan.dropped.append({"ticker": t, "reason": "asset not tradable / unknown", "target_weight": w})
            continue
        if w < 0 and not (shorting_enabled and a.shortable and a.easy_to_borrow):
            why = ("account shorting disabled" if not shorting_enabled else
                   "not shortable" if not a.shortable else "not easy-to-borrow")
            plan.dropped.append({"ticker": t, "reason": f"short target dropped ({why}); target set to 0",
                                 "target_weight": w})
            w = 0.0

        frac = cfg.fractional_longs and a.fractionable and session == "regular" and w > 0
        tgt = 0.0 if abs(w) <= EPS else round_qty(w * equity / px, frac)
        delta = tgt - cur
        if abs(delta) <= EPS:
            continue
        full_close = abs(tgt) <= EPS and abs(cur) > EPS
        dw = abs(delta) * px / equity
        if not full_close and (dw < cfg.min_trade_weight or abs(delta) * px < cfg.min_trade_notional):
            plan.skipped.append({"ticker": t, "reason": f"change {dw:.4%} NAV below threshold",
                                 "current_qty": cur, "target_qty": tgt})
            continue

        common = dict(ref_price=px, time_in_force="day", extended_hours=extended, target_weight=w, current_qty=cur)
        flip = abs(cur) > EPS and abs(tgt) > EPS and (cur > 0) != (tgt > 0)
        if flip:
            close_side = "sell" if cur > 0 else "buy"
            open_side = "buy" if tgt > 0 else "sell"
            cid_close = client_order_id(tdate, strategy, t, close_side, "close", attempt)
            plan.orders.append(OrderSpec(symbol=t, side=close_side, qty=abs(cur), leg="close", reduces=True,
                                         limit_price=limit_price(px, close_side, cfg.limit_band),
                                         client_order_id=cid_close, **common))
            plan.orders.append(OrderSpec(symbol=t, side=open_side, qty=abs(tgt), leg="open", reduces=False,
                                         limit_price=limit_price(px, open_side, cfg.limit_band),
                                         client_order_id=client_order_id(tdate, strategy, t, open_side, "open", attempt),
                                         depends_on=cid_close, **common))
            continue
        side = "buy" if delta > 0 else "sell"
        reduces = abs(tgt) < abs(cur) and (abs(tgt) <= EPS or (tgt > 0) == (cur > 0))
        leg = "flat" if full_close else "rebal"
        plan.orders.append(OrderSpec(symbol=t, side=side, qty=round(abs(delta), 9), leg=leg, reduces=reduces,
                                     limit_price=limit_price(px, side, cfg.limit_band),
                                     client_order_id=client_order_id(tdate, strategy, t, side, leg, attempt), **common))

    # 先减仓（释放购买力），再开仓；翻转的开仓腿放最后
    plan.orders.sort(key=lambda o: (o.depends_on is not None, not o.reduces, o.symbol))
    seen = set()
    uniq = []
    for o in plan.orders:
        if o.client_order_id in seen:
            plan.dropped.append({"ticker": o.symbol, "reason": f"duplicate client_order_id {o.client_order_id}"})
            continue
        seen.add(o.client_order_id)
        uniq.append(o)
    plan.orders = uniq
    return plan
