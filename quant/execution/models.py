"""执行层共用的数据结构（与券商 SDK 解耦，测试用 FakeBroker 也用这些）。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime


@dataclass
class AccountSnapshot:
    equity: float
    last_equity: float            # 上一交易日收盘时的权益（Alpaca 提供），用于当日亏损熔断
    cash: float
    buying_power: float
    multiplier: float
    shorting_enabled: bool
    status: str = "ACTIVE"
    trading_blocked: bool = False
    account_blocked: bool = False
    pattern_day_trader: bool = False
    long_market_value: float = 0.0
    short_market_value: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PositionInfo:
    symbol: str
    qty: float                    # 带符号：空头为负
    market_value: float           # 带符号
    current_price: float | None = None
    avg_entry_price: float | None = None
    lastday_price: float | None = None
    unrealized_pl: float | None = None
    unrealized_intraday_pl: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AssetInfo:
    symbol: str
    tradable: bool
    shortable: bool
    easy_to_borrow: bool
    fractionable: bool
    status: str = "active"
    name: str | None = None
    exchange: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClockInfo:
    timestamp: datetime           # 带时区（美东）
    is_open: bool
    next_open: datetime
    next_close: datetime

    def to_dict(self) -> dict:
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in asdict(self).items()}


@dataclass
class CalendarDay:
    date: date
    open: datetime                # 美东本地时间（无时区）
    close: datetime
    session_open: str | None = "0400"   # HHMM，盘前开始
    session_close: str | None = "2000"  # HHMM，盘后结束


@dataclass
class OrderSpec:
    """我们要下的一笔订单（券商无关）。qty 恒为正，方向看 side。"""
    symbol: str
    side: str                     # "buy" / "sell"
    qty: float
    limit_price: float
    ref_price: float              # 生成订单时用的最新价
    client_order_id: str
    time_in_force: str = "day"
    extended_hours: bool = False
    leg: str = "rebal"            # rebal / close / open（多空翻转的两条腿）/ flat
    reduces: bool = False         # True = 只减少已有仓位绝对值（平仓/减仓）
    depends_on: str | None = None # 多空翻转的开仓腿：依赖平仓腿成交
    target_weight: float = 0.0
    current_qty: float = 0.0
    order_type: str = "limit"     # limit / market（market 只用于开盘/收盘竞价单 opg/cls，limit_price 仅作记录）

    @property
    def notional(self) -> float:
        return abs(self.qty * self.ref_price)

    @property
    def signed_qty(self) -> float:
        return self.qty if self.side == "buy" else -self.qty

    def to_dict(self) -> dict:
        d = asdict(self)
        d["notional"] = round(self.notional, 2)
        return d


@dataclass
class OrderStatus:
    """券商端的订单状态（开放挂单 / 按 client_order_id 查询的结果）。"""
    id: str
    client_order_id: str
    symbol: str
    side: str
    qty: float
    filled_qty: float
    status: str
    type: str | None = None
    limit_price: float | None = None
    submitted_at: datetime | None = None
    extended_hours: bool = False
    filled_avg_price: float | None = None

    def to_dict(self) -> dict:
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in asdict(self).items()}


@dataclass
class SubmitResult:
    client_order_id: str
    ok: bool
    order_id: str | None = None
    status: str | None = None
    error: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
