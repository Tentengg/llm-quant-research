"""券商接口：抽象 Broker + AlpacaBroker（模拟盘）+ FakeBroker（测试用）。

AlpacaBroker 基于 alpaca-py 0.45：
  alpaca.trading.client.TradingClient(paper=True)
  alpaca.trading.requests.LimitOrderRequest / GetOrdersRequest / GetCalendarRequest
  alpaca.trading.enums.OrderSide / TimeInForce / QueryOrderStatus
  alpaca.data.historical.StockHistoricalDataClient + alpaca.data.requests.StockLatestTradeRequest（最新成交价）
  alpaca.common.exceptions.APIError
密钥只从环境变量（.env）读取，任何地方都不打印、不写日志。
"""
from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from quant.config import env
from quant.execution.models import (AccountSnapshot, AssetInfo, CalendarDay, ClockInfo, OrderSpec, OrderStatus,
                                    PositionInfo, SubmitResult)

log = logging.getLogger("broker")
ET = ZoneInfo("America/New_York")
OPEN_STATUSES = {"new", "accepted", "pending_new", "partially_filled", "accepted_for_bidding", "pending_replace",
                 "pending_cancel", "held"}


def _f(x, default: float | None = 0.0) -> float | None:
    try:
        return float(x) if x is not None else default
    except (TypeError, ValueError):
        return default


def _enum_str(x) -> str:
    return str(getattr(x, "value", x)) if x is not None else ""


class Broker(ABC):
    """所有执行代码只依赖这个接口。"""

    paper: bool = True

    @abstractmethod
    def account(self) -> AccountSnapshot: ...

    @abstractmethod
    def positions(self) -> dict[str, PositionInfo]: ...

    @abstractmethod
    def open_orders(self) -> list[OrderStatus]: ...

    @abstractmethod
    def orders_since(self, after: datetime) -> list[OrderStatus]: ...

    @abstractmethod
    def get_order_by_client_id(self, client_order_id: str) -> OrderStatus | None: ...

    @abstractmethod
    def asset(self, symbol: str) -> AssetInfo | None: ...

    def assets(self, symbols) -> dict[str, AssetInfo]:
        out = {}
        for s in symbols:
            a = self.asset(s)
            if a is not None:
                out[s] = a
        return out

    @abstractmethod
    def latest_prices(self, symbols) -> dict[str, float]: ...

    @abstractmethod
    def submit_order(self, spec: OrderSpec) -> SubmitResult: ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> None: ...

    @abstractmethod
    def cancel_all_orders(self) -> int: ...

    @abstractmethod
    def close_all_positions(self) -> list[dict]: ...

    @abstractmethod
    def clock(self) -> ClockInfo: ...

    @abstractmethod
    def calendar(self, start: date, end: date) -> list[CalendarDay]: ...

    def calendar_day(self, d: date) -> CalendarDay | None:
        days = self.calendar(d, d)
        return next((c for c in days if c.date == d), None)

    def is_trading_day(self, d: date) -> bool:
        return self.calendar_day(d) is not None


# --------------------------------------------------------------------------------------------- Alpaca

class AlpacaBroker(Broker):
    def __init__(self, paper: bool = True, data_feed: str = "iex"):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        key, secret = env("ALPACA_API_KEY"), env("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("ALPACA_API_KEY / ALPACA_SECRET_KEY 未设置（见 .env.example）")
        env_paper = (env("ALPACA_PAPER", "true") or "true").strip().lower() in ("1", "true", "yes")
        if not paper or not env_paper:
            # 本项目 P8 阶段只允许模拟盘。实盘（P9）要显式改这里，由人决定。
            raise RuntimeError("拒绝创建实盘客户端：P8 阶段只允许 paper=True 且 ALPACA_PAPER=true")
        self.paper = True
        self._tc = TradingClient(api_key=key, secret_key=secret, paper=True)
        self._dc = StockHistoricalDataClient(api_key=key, secret_key=secret)
        self._feed = data_feed
        del key, secret

    def __repr__(self) -> str:  # 防止任何地方把客户端（含密钥）打印出来
        return "AlpacaBroker(paper=True)"

    # ---- 转换
    @staticmethod
    def _order(o) -> OrderStatus:
        return OrderStatus(id=str(o.id), client_order_id=o.client_order_id, symbol=o.symbol or "",
                           side=_enum_str(o.side), qty=_f(o.qty), filled_qty=_f(o.filled_qty),
                           status=_enum_str(o.status), type=_enum_str(o.type),
                           limit_price=_f(o.limit_price, None), submitted_at=o.submitted_at,
                           extended_hours=bool(o.extended_hours), filled_avg_price=_f(o.filled_avg_price, None))

    # ---- 查询
    def account(self) -> AccountSnapshot:
        a = self._tc.get_account()
        return AccountSnapshot(
            equity=_f(a.equity), last_equity=_f(a.last_equity), cash=_f(a.cash),
            buying_power=_f(a.buying_power), multiplier=_f(a.multiplier, 1.0),
            shorting_enabled=bool(a.shorting_enabled), status=_enum_str(a.status),
            trading_blocked=bool(a.trading_blocked), account_blocked=bool(a.account_blocked),
            pattern_day_trader=bool(a.pattern_day_trader), long_market_value=_f(a.long_market_value),
            short_market_value=_f(a.short_market_value))

    @staticmethod
    def _is_crypto(p) -> bool:
        return "crypto" in _enum_str(getattr(p, "asset_class", "") or "").lower()

    def positions(self) -> dict[str, PositionInfo]:
        """股票/ETF 持仓（不含加密货币；加密仓位由 quant.live.crypto 单独管理，见 crypto_positions）。"""
        return self._positions(crypto=False)

    def crypto_positions(self) -> dict[str, PositionInfo]:
        return self._positions(crypto=True)

    def _positions(self, crypto: bool) -> dict[str, PositionInfo]:
        out = {}
        for p in self._tc.get_all_positions():
            if self._is_crypto(p) != crypto:
                continue
            qty = _f(p.qty)
            if _enum_str(p.side) == "short" and qty > 0:
                qty = -qty
            out[p.symbol] = PositionInfo(
                symbol=p.symbol, qty=qty, market_value=_f(p.market_value), current_price=_f(p.current_price, None),
                avg_entry_price=_f(p.avg_entry_price, None), lastday_price=_f(p.lastday_price, None),
                unrealized_pl=_f(p.unrealized_pl, None), unrealized_intraday_pl=_f(p.unrealized_intraday_pl, None))
        return out

    def open_orders(self) -> list[OrderStatus]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        return [self._order(o) for o in self._tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500))]

    def orders_since(self, after: datetime) -> list[OrderStatus]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        req = GetOrdersRequest(status=QueryOrderStatus.ALL, after=after, limit=500)
        return [self._order(o) for o in self._tc.get_orders(req)]

    def get_order_by_client_id(self, client_order_id: str) -> OrderStatus | None:
        from alpaca.common.exceptions import APIError
        try:
            return self._order(self._tc.get_order_by_client_id(client_order_id))
        except APIError as e:
            if e.status_code == 404:
                return None
            raise

    def asset(self, symbol: str) -> AssetInfo | None:
        from alpaca.common.exceptions import APIError
        try:
            a = self._tc.get_asset(symbol)
        except APIError as e:
            if e.status_code == 404:
                return None
            raise
        return AssetInfo(symbol=a.symbol, tradable=bool(a.tradable), shortable=bool(a.shortable),
                         easy_to_borrow=bool(a.easy_to_borrow), fractionable=bool(a.fractionable),
                         status=_enum_str(a.status), name=a.name, exchange=_enum_str(a.exchange))

    def latest_prices(self, symbols) -> dict[str, float]:
        """最新成交价（免费账户 = IEX 数据源）。拿不到的代码不出现在结果里，由调用方回退。"""
        from alpaca.data.requests import StockLatestTradeRequest
        syms = sorted({s for s in symbols if s and not s.startswith("^")})
        if not syms:
            return {}
        try:
            res = self._dc.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=syms, feed=self._feed))
        except Exception as e:  # noqa: BLE001 —— 数据接口失败时让调用方回退到其它价格源
            log.warning("最新成交价获取失败：%s", type(e).__name__)
            return {}
        return {s: float(t.price) for s, t in res.items() if t is not None and t.price and t.price > 0}

    # ---- 下单
    def submit_order(self, spec: OrderSpec) -> SubmitResult:
        from alpaca.common.exceptions import APIError
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest
        if spec.order_type == "market":   # 竞价市价单（opg = 开盘竞价、cls = 收盘竞价）：只能整数股
            req = MarketOrderRequest(symbol=spec.symbol, qty=spec.qty, side=OrderSide(spec.side),
                                     time_in_force=TimeInForce(spec.time_in_force), client_order_id=spec.client_order_id)
        else:
            req = LimitOrderRequest(
                symbol=spec.symbol, qty=spec.qty, side=OrderSide(spec.side), time_in_force=TimeInForce(spec.time_in_force),
                limit_price=spec.limit_price, extended_hours=spec.extended_hours, client_order_id=spec.client_order_id)
        try:
            o = self._tc.submit_order(req)
        except APIError as e:
            msg = str(e)
            try:
                msg = e.message
            except Exception:  # noqa: BLE001
                pass
            return SubmitResult(client_order_id=spec.client_order_id, ok=False, error=f"{e.status_code}: {msg}")
        return SubmitResult(client_order_id=spec.client_order_id, ok=True, order_id=str(o.id), status=_enum_str(o.status))

    def cancel_order(self, order_id: str) -> None:
        self._tc.cancel_order_by_id(order_id)

    def cancel_all_orders(self) -> int:
        return len(self._tc.cancel_orders() or [])

    def close_all_positions(self) -> list[dict]:
        res = self._tc.close_all_positions(cancel_orders=True) or []
        return [{"symbol": r.symbol, "status": r.status, "order_id": str(r.order_id) if r.order_id else None}
                for r in res]

    # ---- 时间
    def clock(self) -> ClockInfo:
        c = self._tc.get_clock()
        return ClockInfo(timestamp=c.timestamp.astimezone(ET), is_open=bool(c.is_open),
                         next_open=c.next_open.astimezone(ET), next_close=c.next_close.astimezone(ET))

    def calendar(self, start: date, end: date) -> list[CalendarDay]:
        from alpaca.trading.requests import GetCalendarRequest
        days = self._tc.get_calendar(GetCalendarRequest(start=start, end=end))
        return [CalendarDay(date=c.date, open=c.open, close=c.close, session_open=c.session_open,
                            session_close=c.session_close) for c in days]


# --------------------------------------------------------------------------------------------- Fake

class FakeBroker(Broker):
    """内存里的假券商：测试用。订单立即按限价全部成交（fill_immediately=True）或挂着。"""

    def __init__(self, equity: float = 100_000.0, cash: float | None = None, last_equity: float | None = None,
                 positions: dict[str, float] | None = None, prices: dict[str, float] | None = None,
                 assets: dict[str, AssetInfo] | None = None, now: datetime | None = None, is_open: bool = True,
                 trading_days: list[date] | None = None, shorting_enabled: bool = True,
                 fill_immediately: bool = False, multiplier: float = 2.0):
        self.paper = True
        self.prices = dict(prices or {})
        self._equity = equity
        self._cash = equity if cash is None else cash
        self._last_equity = equity if last_equity is None else last_equity
        self.pos: dict[str, float] = dict(positions or {})
        self._assets = dict(assets or {})
        self.now = now or datetime(2026, 11, 20, 15, 45, tzinfo=ET)
        self.is_open = is_open
        self.trading_days = trading_days
        self.shorting_enabled = shorting_enabled
        self.fill_immediately = fill_immediately
        self.multiplier = multiplier
        self.orders: dict[str, OrderStatus] = {}     # client_order_id -> 状态
        self.submitted: list[OrderSpec] = []
        self.closed_all = False
        self.fail_account = False

    def set_equity(self, equity: float, last_equity: float | None = None) -> None:
        self._equity = equity
        if last_equity is not None:
            self._last_equity = last_equity

    def account(self) -> AccountSnapshot:
        if self.fail_account:
            raise ConnectionError("fake api down")
        lmv = sum(q * self.prices.get(s, 0) for s, q in self.pos.items() if q > 0)
        smv = sum(q * self.prices.get(s, 0) for s, q in self.pos.items() if q < 0)
        return AccountSnapshot(equity=self._equity, last_equity=self._last_equity, cash=self._cash,
                               buying_power=self._equity * self.multiplier, multiplier=self.multiplier,
                               shorting_enabled=self.shorting_enabled, long_market_value=lmv, short_market_value=smv)

    def positions(self) -> dict[str, PositionInfo]:
        return {s: PositionInfo(symbol=s, qty=q, market_value=q * self.prices.get(s, 0),
                                current_price=self.prices.get(s)) for s, q in self.pos.items() if q != 0}

    def open_orders(self) -> list[OrderStatus]:
        return [o for o in self.orders.values() if o.status in OPEN_STATUSES]

    def orders_since(self, after: datetime) -> list[OrderStatus]:
        return list(self.orders.values())

    def get_order_by_client_id(self, client_order_id: str) -> OrderStatus | None:
        return self.orders.get(client_order_id)

    def asset(self, symbol: str) -> AssetInfo | None:
        if symbol in self._assets:
            return self._assets[symbol]
        return AssetInfo(symbol=symbol, tradable=True, shortable=True, easy_to_borrow=True, fractionable=True)

    def latest_prices(self, symbols) -> dict[str, float]:
        return {s: self.prices[s] for s in symbols if s in self.prices}

    def submit_order(self, spec: OrderSpec) -> SubmitResult:
        if spec.client_order_id in self.orders:  # 和 Alpaca 一样：client_order_id 必须唯一
            return SubmitResult(client_order_id=spec.client_order_id, ok=False, error="422: client_order_id must be unique")
        oid = str(uuid.uuid4())
        status = "filled" if self.fill_immediately else "new"
        self.orders[spec.client_order_id] = OrderStatus(
            id=oid, client_order_id=spec.client_order_id, symbol=spec.symbol, side=spec.side, qty=spec.qty,
            filled_qty=spec.qty if self.fill_immediately else 0.0, status=status, type=spec.order_type,
            limit_price=spec.limit_price if spec.order_type == "limit" else None, submitted_at=self.now,
            extended_hours=spec.extended_hours,
            filled_avg_price=(spec.limit_price if spec.order_type == "limit" else spec.ref_price)
            if self.fill_immediately else None)
        self.submitted.append(spec)
        if self.fill_immediately:
            self.pos[spec.symbol] = round(self.pos.get(spec.symbol, 0.0) + spec.signed_qty, 9)
        return SubmitResult(client_order_id=spec.client_order_id, ok=True, order_id=oid, status=status)

    def cancel_order(self, order_id: str) -> None:
        for o in self.orders.values():
            if o.id == order_id and o.status in OPEN_STATUSES:
                o.status = "canceled"

    def cancel_all_orders(self) -> int:
        n = 0
        for o in self.orders.values():
            if o.status in OPEN_STATUSES:
                o.status = "canceled"
                n += 1
        return n

    def close_all_positions(self) -> list[dict]:
        self.cancel_all_orders()
        out = [{"symbol": s, "status": 200, "order_id": None} for s in self.pos]
        self.pos = {}
        self.closed_all = True
        return out

    def clock(self) -> ClockInfo:
        nxt = self.now + timedelta(days=1)
        return ClockInfo(timestamp=self.now, is_open=self.is_open, next_open=nxt, next_close=nxt)

    def calendar(self, start: date, end: date) -> list[CalendarDay]:
        out = []
        d = start
        while d <= end:
            ok = d in self.trading_days if self.trading_days is not None else d.weekday() < 5
            if ok:
                out.append(CalendarDay(date=d, open=datetime(d.year, d.month, d.day, 9, 30),
                                       close=datetime(d.year, d.month, d.day, 16, 0)))
            d += timedelta(days=1)
        return out


def make_broker(kind: str = "alpaca") -> Broker:
    if kind == "alpaca":
        return AlpacaBroker(paper=True)
    if kind == "fake":
        return FakeBroker()
    raise ValueError(kind)
