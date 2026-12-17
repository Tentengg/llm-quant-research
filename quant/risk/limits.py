"""风控层（确定性代码，一票否决）。阈值全部来自 config/settings.yaml 的 risk / live 段。

三层：
1. 账户级熔断 evaluate_breakers()：
   - 当日亏损 ≥ daily_loss_halt（相对上一交易日收盘权益）→ 当天"只平仓"：目标清零、拒绝一切开仓，持续到下一交易日；
   - 回撤 ≥ drawdown_halve（相对历史峰值）→ 目标仓位 × 0.5；
   - 回撤 ≥ drawdown_stop → 全部平仓并停机，必须人工 reset（runner --reset-halt）；
   - 系统健康降级（数据过期 / API 报错）→ 只减仓不开仓。
   状态（峰值权益、停机标志）持久化在 data/live_state.json。
2. 目标权重检查 apply_target_limits()：单票 / 单 ETF 上限、单行业净敞口、总杠杆、净敞口区间。
   超限时按确定性规则裁剪/缩放，并逐条记录原因。
3. 订单检查 check_orders()：账户被封、熔断模式、价格偏离、单笔金额上限、非易借券做空、购买力、重复订单。
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from quant.config import all_etfs, data_dir, settings
from quant.execution.models import AccountSnapshot, AssetInfo, OrderSpec, PositionInfo

log = logging.getLogger("risk")
EPS = 1e-12


# ---------------------------------------------------------------------------------------------- 配置

@dataclass
class RiskConfig:
    max_single_stock: float = 0.03
    max_single_etf: float = 0.15
    max_sector_net: float = 0.15
    max_gross_leverage: float = 2.0
    net_exposure_range: tuple[float, float] = (-0.5, 0.5)
    daily_loss_halt: float = 0.02
    drawdown_halve: float = 0.08
    drawdown_stop: float = 0.12
    max_price_deviation: float = 0.03
    max_order_notional_frac: float = 0.20
    buying_power_buffer: float = 0.95

    @classmethod
    def from_settings(cls, strategy: str | None = None) -> "RiskConfig":
        """risk 段 + live 段的下单类参数，再用 risk_profiles.<strategy> 覆盖（任何字段都可覆盖）。"""
        lv = settings().get("live", {}) or {}
        vals: dict = {k: lv[k] for k in ("max_price_deviation", "max_order_notional_frac", "buying_power_buffer")
                      if k in lv}
        vals.update(settings()["risk"])
        if strategy:
            vals.update((settings().get("risk_profiles") or {}).get(strategy) or {})
        kw = {k: (tuple(float(x) for x in v) if k == "net_exposure_range" else float(v))
              for k, v in vals.items() if k in cls.__dataclass_fields__}
        return cls(**kw)


@lru_cache(maxsize=1)
def etf_set() -> frozenset[str]:
    return frozenset(all_etfs())


def load_sector_map(path: Path | None = None) -> dict[str, str] | None:
    p = path or (data_dir() / "sp500_sectors.parquet")
    if not p.exists():
        log.warning("行业表 %s 不存在：跳过行业净敞口检查", p)
        return None
    df = pd.read_parquet(p)
    return dict(zip(df["ticker"], df["sector"]))


# ---------------------------------------------------------------------------------------------- 状态

@dataclass
class RiskState:
    peak_equity: float = 0.0
    last_equity_seen: float = 0.0
    halted: bool = False                 # 回撤停机 / 手动一键停机：必须人工 reset
    halt_reason: str | None = None
    halted_at: str | None = None
    daily_halt_date: str | None = None   # 当日亏损熔断的日期（当天只平仓）
    degraded: bool = False               # 系统健康降级：只减仓不开仓
    degraded_reason: str | None = None
    updated_at: str | None = None
    history: list[dict] = field(default_factory=list)   # 最近的状态变化（最多 50 条）

    def note(self, event: str, **kw) -> None:
        self.history.append({"at": _now(), "event": event, **kw})
        self.history = self.history[-50:]

    def to_dict(self) -> dict:
        return asdict(self)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def state_path() -> Path:
    return data_dir() / "live_state.json"


def load_state(path: Path | None = None) -> RiskState:
    p = path or state_path()
    if not p.exists():
        return RiskState()
    d = json.loads(p.read_text(encoding="utf-8"))
    known = RiskState.__dataclass_fields__.keys()
    return RiskState(**{k: v for k, v in d.items() if k in known})


def save_state(state: RiskState, path: Path | None = None) -> Path:
    p = path or state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    state.updated_at = _now()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return p


def reset_halt(state: RiskState, who: str = "manual") -> RiskState:
    state.note("reset_halt", by=who, previous_reason=state.halt_reason)
    state.halted, state.halt_reason, state.halted_at = False, None, None
    state.daily_halt_date = None
    return state


def set_halt(state: RiskState, reason: str) -> RiskState:
    if not state.halted:
        state.note("halt", reason=reason)
    state.halted, state.halt_reason = True, reason
    state.halted_at = state.halted_at or _now()
    return state


# ---------------------------------------------------------------------------------------------- 熔断

@dataclass
class BreakerDecision:
    mode: str = "normal"          # normal / halve / flatten_only / halted
    scale: float = 1.0            # 目标仓位缩放
    flatten: bool = False         # True = 目标全部清零
    reduce_only: bool = False     # True = 拒绝一切增加仓位绝对值的订单
    reasons: list[str] = field(default_factory=list)
    drawdown: float = 0.0
    day_return: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_breakers(state: RiskState, account: AccountSnapshot, today: date, cfg: RiskConfig) -> BreakerDecision:
    """更新峰值，判断熔断。会修改 state（调用方决定是否持久化）。"""
    eq, last = float(account.equity), float(account.last_equity or 0)
    if eq > state.peak_equity:
        state.peak_equity = eq
    state.last_equity_seen = eq
    dd = eq / state.peak_equity - 1 if state.peak_equity > 0 else 0.0
    day_ret = eq / last - 1 if last > 0 else 0.0
    d = BreakerDecision(drawdown=dd, day_return=day_ret)

    if dd <= -cfg.drawdown_stop + EPS:
        set_halt(state, f"drawdown {dd:.2%} <= -{cfg.drawdown_stop:.0%} (drawdown_stop)")
    if state.halted:
        d.mode, d.flatten, d.reduce_only, d.scale = "halted", True, True, 0.0
        d.reasons.append(f"HALTED: {state.halt_reason} — flatten and require manual reset (--reset-halt)")
        return d

    if day_ret <= -cfg.daily_loss_halt + EPS and state.daily_halt_date != today.isoformat():
        state.daily_halt_date = today.isoformat()
        state.note("daily_loss_halt", day_return=round(day_ret, 5))
    if state.daily_halt_date == today.isoformat():
        d.mode, d.flatten, d.reduce_only, d.scale = "flatten_only", True, True, 0.0
        d.reasons.append(f"daily loss halt active for {today} (day return {day_ret:.2%}, limit -{cfg.daily_loss_halt:.0%})")
        return d

    if dd <= -cfg.drawdown_halve + EPS:
        d.mode, d.scale = "halve", 0.5
        d.reasons.append(f"drawdown {dd:.2%} <= -{cfg.drawdown_halve:.0%}: targets scaled x0.5")

    if state.degraded:
        d.reduce_only = True
        d.reasons.append(f"system degraded ({state.degraded_reason}): reduce-only")
    if account.trading_blocked or account.account_blocked or account.status.upper() != "ACTIVE":
        d.reduce_only = True
        d.reasons.append(f"account not tradable (status={account.status}, trading_blocked={account.trading_blocked})")
    return d


def apply_breaker(targets: dict[str, float], d: BreakerDecision) -> dict[str, float]:
    if d.flatten:
        return {}
    if d.scale != 1.0:
        return {k: v * d.scale for k, v in targets.items()}
    return dict(targets)


# ---------------------------------------------------------------------------------------------- 目标权重

def is_etf(ticker: str, asset: AssetInfo | None = None) -> bool:
    return ticker in etf_set()


def apply_target_limits(targets: dict[str, float], cfg: RiskConfig, sector_map: dict[str, str] | None,
                        assets: dict[str, AssetInfo] | None = None) -> tuple[dict[str, float], list[dict]]:
    """返回 (裁剪后的目标, 事件列表)。顺序：单票上限 → 行业净敞口 → 总杠杆 → 净敞口区间。"""
    events: list[dict] = []
    w = {k: float(v) for k, v in targets.items() if abs(v) > EPS and not math.isnan(v)}

    for t, v in list(w.items()):
        cap = cfg.max_single_etf if is_etf(t) else cfg.max_single_stock
        if abs(v) > cap + EPS:
            w[t] = math.copysign(cap, v)
            events.append({"rule": "max_single_etf" if is_etf(t) else "max_single_stock", "ticker": t,
                           "action": "clipped", "from": round(v, 6), "to": round(w[t], 6),
                           "reason": f"|{v:.4f}| > cap {cap}"})

    if sector_map is None:
        events.append({"rule": "max_sector_net", "action": "skipped", "reason": "sector map unavailable"})
    else:
        sec: dict[str, list[str]] = {}
        for t in w:
            if is_etf(t):
                continue
            s = sector_map.get(t)
            if s is None:
                continue
            sec.setdefault(s, []).append(t)
        for s, names in sec.items():
            net = sum(w[t] for t in names)
            if abs(net) > cfg.max_sector_net + EPS:
                # 只缩放与净敞口同方向的那一侧，使净敞口回到上限
                same = [t for t in names if (w[t] > 0) == (net > 0)]
                side_sum = sum(w[t] for t in same)
                other = net - side_sum
                f = (math.copysign(cfg.max_sector_net, net) - other) / side_sum
                for t in same:
                    w[t] *= f
                events.append({"rule": "max_sector_net", "sector": s, "action": "scaled", "factor": round(f, 6),
                               "reason": f"sector net {net:.4f} beyond ±{cfg.max_sector_net}"})

    gross = sum(abs(v) for v in w.values())
    if gross > cfg.max_gross_leverage + EPS:
        f = cfg.max_gross_leverage / gross
        w = {k: v * f for k, v in w.items()}
        events.append({"rule": "max_gross_leverage", "action": "scaled", "factor": round(f, 6),
                       "reason": f"gross {gross:.4f} > {cfg.max_gross_leverage}"})

    lo, hi = cfg.net_exposure_range
    L = sum(v for v in w.values() if v > 0)
    S = -sum(v for v in w.values() if v < 0)
    net = L - S
    if net > hi + EPS and L > 0:
        f = (hi + S) / L
        w = {k: (v * f if v > 0 else v) for k, v in w.items()}
        events.append({"rule": "net_exposure_range", "action": "scaled_longs", "factor": round(f, 6),
                       "reason": f"net {net:.4f} > {hi}"})
    elif net < lo - EPS and S > 0:
        f = (L - lo) / S
        w = {k: (v * f if v < 0 else v) for k, v in w.items()}
        events.append({"rule": "net_exposure_range", "action": "scaled_shorts", "factor": round(f, 6),
                       "reason": f"net {net:.4f} < {lo}"})

    for e in events:
        log.info("risk target %s", e)
    return w, events


def exposure(weights: dict[str, float]) -> dict[str, float]:
    L = sum(v for v in weights.values() if v > 0)
    S = -sum(v for v in weights.values() if v < 0)
    return {"long": L, "short": S, "gross": L + S, "net": L - S}


# ---------------------------------------------------------------------------------------------- 订单

def check_orders(orders: list[OrderSpec], account: AccountSnapshot, prices: dict[str, float],
                 positions: dict[str, PositionInfo], assets: dict[str, AssetInfo], decision: BreakerDecision,
                 cfg: RiskConfig, existing_client_ids: set[str] | None = None
                 ) -> tuple[list[OrderSpec], list[dict]]:
    """返回 (通过的订单, 被拒订单及原因)。减仓/平仓单只检查价格偏离和重复；开仓单检查全部规则。"""
    ok: list[OrderSpec] = []
    rejected: list[dict] = []
    existing = set(existing_client_ids or ())
    equity = float(account.equity)
    bp_left = float(account.buying_power) * cfg.buying_power_buffer
    max_notional = cfg.max_order_notional_frac * equity
    accepted_ids: set[str] = set()

    def reject(o: OrderSpec, rule: str, reason: str) -> None:
        r = {"client_order_id": o.client_order_id, "symbol": o.symbol, "side": o.side, "qty": o.qty,
             "rule": rule, "reason": reason}
        rejected.append(r)
        log.warning("risk reject %s", r)

    rejected_ids: set[str] = set()
    for o in orders:
        if o.client_order_id in existing or o.client_order_id in accepted_ids:
            reject(o, "duplicate", "client_order_id already submitted"); rejected_ids.add(o.client_order_id); continue
        if o.depends_on and o.depends_on in rejected_ids:
            reject(o, "dependency", f"close leg {o.depends_on} rejected"); rejected_ids.add(o.client_order_id); continue
        last = prices.get(o.symbol)
        if last is None or last <= 0:
            reject(o, "no_price", "no latest price"); rejected_ids.add(o.client_order_id); continue
        dev = abs(o.limit_price / last - 1)
        if dev > cfg.max_price_deviation + 1e-9:
            reject(o, "price_deviation", f"limit {o.limit_price} deviates {dev:.2%} from last {last}")
            rejected_ids.add(o.client_order_id); continue
        if o.qty <= 0:
            reject(o, "bad_qty", f"qty {o.qty}"); rejected_ids.add(o.client_order_id); continue

        if not o.reduces:
            notional = o.qty * last
            if decision.reduce_only or decision.flatten:
                reject(o, "breaker", f"mode={decision.mode} reduce_only: opening orders blocked ({'; '.join(decision.reasons)})")
                rejected_ids.add(o.client_order_id); continue
            if notional > max_notional + 1e-6:
                reject(o, "max_order_notional", f"notional {notional:,.0f} > {cfg.max_order_notional_frac:.0%} NAV ({max_notional:,.0f})")
                rejected_ids.add(o.client_order_id); continue
            cur = positions[o.symbol].qty if o.symbol in positions else 0.0
            after = cur + o.signed_qty
            if after < -1e-9:
                a = assets.get(o.symbol)
                if not account.shorting_enabled or a is None or not (a.shortable and a.easy_to_borrow):
                    reject(o, "short_not_etb", "short only allowed for shortable + easy_to_borrow names")
                    rejected_ids.add(o.client_order_id); continue
            if notional > bp_left + 1e-6:
                reject(o, "buying_power", f"notional {notional:,.0f} > remaining buying power {bp_left:,.0f}")
                rejected_ids.add(o.client_order_id); continue
            bp_left -= notional
        ok.append(o)
        accepted_ids.add(o.client_order_id)
    return ok, rejected
