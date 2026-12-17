"""按日推进的组合回测引擎（以目标权重驱动）。

约定（防未来函数的关键）：
- target_weights 的某一行 = 在该日"收盘后/收盘前"用当日及以前的信息算出的目标仓位。
  行索引就是调仓日；不在索引里的日子不调仓，仓位随价格漂移。行内 NaN 视为 0。
- execution="next_open"（默认，最保守）：第 t 天的目标在第 t+1 天开盘成交。
  t+1 天的收益 = 旧仓位 × 隔夜收益 + 新仓位 × 日内收益。
- execution="close"：第 t 天的目标在第 t 天收盘成交（模拟 15:45 用近似收盘价调仓，略乐观）。
- 权重是相对净值的比例，正为多头、负为空头；1 - Σw 为现金（为负即融资）。

成本：点差+滑点（按成交额）、SEC 卖出规费、融券费（按空头市值逐日计提）。
利息：自有现金（1 - 多头）按无风险利率计息；为负即融资买多，按无风险利率 + 融资利差付息；
空头卖出所得默认不计息（short_rebate=0，散户券商通常不返还）。
数据缺口：中间缺一天按最后已知价持有、当天不能交易；之后再无价格才视为退市并强制平仓。
非交易日的信号顺延到之后第一个交易日。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant.config import settings


@dataclass
class CostModel:
    slippage_bps: float = 5.0
    sec_fee_rate: float = 0.0000278
    borrow_annual: float = 0.003                # 默认融券费；可用 borrow_overrides 按股票覆盖
    borrow_overrides: dict = field(default_factory=dict)
    financing_spread_annual: float = 0.01       # 融资利差（Alpaca 保证金利率约为基准+若干个百分点，取保守值）
    short_rebate: float = 0.0                   # 空头卖出所得获得的利息比例（散户券商通常不返还，默认 0）

    @classmethod
    def from_settings(cls) -> "CostModel":
        c = settings()["costs"]
        return cls(slippage_bps=c["slippage_bps"], sec_fee_rate=c["sec_fee_rate"],
                   borrow_annual=c["borrow_fee_annual_easy"])

    @classmethod
    def zero(cls) -> "CostModel":
        return cls(slippage_bps=0.0, sec_fee_rate=0.0, borrow_annual=0.0, financing_spread_annual=0.0)


@dataclass
class BacktestResult:
    returns: pd.Series            # 扣费后日收益
    equity: pd.Series             # 净值（起点 1）
    weights: pd.DataFrame         # 每日收盘后的权重（已漂移）
    costs: pd.DataFrame           # 每日各项成本（占净值比例）
    exposure: pd.DataFrame        # long / short / gross / net
    turnover: pd.Series           # 每日单边换手（Σ|Δw|）
    clipped: pd.Series            # 因成交量限制没成交完的权重
    execution: str = "next_open"

    @property
    def gross_returns(self) -> pd.Series:
        """未扣交易成本（滑点+规费+融券）的收益，用于看成本拖累。"""
        return self.returns + self.costs[["slippage", "sec_fee", "borrow"]].sum(axis=1)


def _daily_rate(annual_pct: pd.Series) -> pd.Series:
    return (1 + annual_pct / 100.0) ** (1 / 252) - 1


def run_backtest(
    target_weights: pd.DataFrame,
    open_px: pd.DataFrame,
    close_px: pd.DataFrame,
    *,
    rf_annual_pct: pd.Series | None = None,
    costs: CostModel | None = None,
    execution: str = "next_open",
    capital: float = 1_000_000.0,
    dollar_volume: pd.DataFrame | None = None,
    max_participation: float | None = None,
    rebalance_threshold: float = 0.0,
    start=None,
    end=None,
) -> BacktestResult:
    if execution not in ("next_open", "close"):
        raise ValueError("execution 只能是 next_open 或 close")
    costs = costs or CostModel.from_settings()

    assets = sorted(set(target_weights.columns))
    cal = close_px.index
    tw = target_weights.reindex(columns=assets).sort_index()
    # 非交易日（周末/假日）的信号映射到之后的第一个交易日；同一天多条只保留最后一条
    pos = cal.searchsorted(tw.index, side="left")
    keep = pos < len(cal)
    tw = tw[keep]
    tw.index = cal[pos[keep]]
    tw = tw[~tw.index.duplicated(keep="last")]
    dates = cal
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    # 回测日历从第一个调仓信号之后开始
    first_sig = tw.dropna(how="all").index.min()
    dates = dates[dates >= first_sig]
    if len(dates) < 2:
        raise ValueError("回测区间太短")

    C = close_px.reindex(index=dates, columns=assets).to_numpy(float)
    O = open_px.reindex(index=dates, columns=assets).to_numpy(float)
    # 最后已知收盘价（跨过中间缺失的日子计算收益，避免丢掉缺口期间的涨跌）
    CFF = close_px.reindex(columns=assets).ffill().reindex(index=dates).to_numpy(float)
    finite_c = np.isfinite(C)
    last_valid = np.where(finite_c.any(axis=0), len(dates) - 1 - np.argmax(finite_c[::-1], axis=0), -1)
    # 回测起点之前最近一次的目标仓位，在起点当天生效（否则早于起点的信号会被丢掉）
    before = tw[tw.index < dates[0]]
    if len(before) and dates[0] not in tw.index:
        carry = before.iloc[[-1]].copy()
        carry.index = [dates[0]]
        tw = pd.concat([carry, tw[tw.index >= dates[0]]])
    is_rebal = pd.Series(dates.isin(tw.index), index=dates)
    TW = tw.reindex(dates).fillna(0.0).to_numpy(float)
    if dollar_volume is not None and max_participation:
        # 用前一日成交额做容量约束，避免用到当天才知道的成交量
        # 先在完整日历上后移一天，再截取回测区间（否则区间第一天会丢失前一日成交额）
        DV = dollar_volume.reindex(columns=assets).shift(1).reindex(index=dates).to_numpy(float)
    else:
        DV = None
    rf = (_daily_rate(rf_annual_pct.reindex(dates).ffill().fillna(0.0)).to_numpy()
          if rf_annual_pct is not None else np.zeros(len(dates)))
    fin_spread = costs.financing_spread_annual / 252

    def interest(own_cash: float, short_w: float, rf_t: float) -> float:
        """自有现金按无风险利率计息；为负（融资买多）付利率+利差；空头卖出所得按返还比例计息。"""
        base = own_cash * rf_t if own_cash >= 0 else own_cash * (rf_t + fin_spread)
        return base + short_w * rf_t * costs.short_rebate
    borrow = np.array([costs.borrow_overrides.get(a, costs.borrow_annual) for a in assets]) / 252
    slip = costs.slippage_bps / 1e4

    n, m = len(dates), len(assets)
    W = np.zeros((n, m))
    rets = np.zeros(n)
    cost_rows = np.zeros((n, 4))  # slippage, sec_fee, borrow, financing
    turnover = np.zeros(n)
    clipped = np.zeros(n)
    nav = 1.0
    w = np.zeros(m)  # 上一日收盘后的权重

    def trade(w_pre, tgt, can_trade, nav_dollars, dv_row):
        """从 w_pre 调到 tgt，返回 (成交后权重, 换手, 滑点成本, 规费, 未成交量)。"""
        tgt = np.where(can_trade, tgt, w_pre)              # 当天没价格的标的不能交易
        delta = tgt - w_pre
        if rebalance_threshold > 0:
            delta = np.where(np.abs(delta) < rebalance_threshold, 0.0, delta)
        clip_amt = 0.0
        if dv_row is not None:
            cap = np.where(np.isfinite(dv_row), dv_row * max_participation / max(nav_dollars, 1e-9), 0.0)
            new_delta = np.clip(delta, -cap, cap)
            clip_amt = float(np.abs(delta - new_delta).sum())
            delta = new_delta
        to = float(np.abs(delta).sum())
        sells = float(-delta[delta < 0].sum())
        return w_pre + delta, to, to * slip, sells * costs.sec_fee_rate, clip_amt

    for i in range(n):
        if i == 0:
            # 第一天：只建仓（按 execution 决定用哪天的信号）
            if execution == "close" and is_rebal.iloc[0]:
                can = np.isfinite(C[0])
                w, to, cs, cf, cl = trade(w, TW[0], can, nav * capital, DV[0] if DV is not None else None)
                w = w / (1 - cs - cf)
                rets[0] = -(cs + cf)
                nav *= 1 + rets[0]
                cost_rows[0, :2] = cs, cf
                turnover[0], clipped[0] = to, cl
            W[0] = w
            continue

        prev_c, cur_o, cur_c = CFF[i - 1], O[i], C[i]
        start_nav = nav
        held_ok = np.isfinite(prev_c)
        has_o, has_c = held_ok & np.isfinite(cur_o), held_ok & np.isfinite(cur_c)

        if execution == "next_open":
            r_on = np.where(has_o, cur_o / prev_c - 1, np.where(has_c, cur_c / prev_c - 1, 0.0))
            r_id = np.where(has_o & np.isfinite(cur_c), cur_c / cur_o - 1, 0.0)
            # 1) 隔夜：旧仓位承受开盘跳空
            a = w * (1 + r_on)
            cash = 1.0 - w.sum()
            nav_on = a.sum() + cash
            w_pre = a / nav_on
            # 2) 开盘按前一天的信号调仓
            cs = cf = to = cl = 0.0
            if is_rebal.iloc[i - 1]:
                can = np.isfinite(cur_o)
                w_new, to, cs, cf, cl = trade(w_pre, TW[i - 1], can, start_nav * nav_on * capital,
                                              DV[i] if DV is not None else None)
            else:
                w_new = w_pre
            # 3) 日内：新仓位承受日内涨跌；现金计息/融资付息；空头计提融券费
            cash_after = 1.0 - w_new.sum() - cs - cf
            a2 = w_new * (1 + r_id)
            short_new = float(np.clip(-w_new, 0, None).sum())
            b = float((np.clip(-w_new, 0, None) * borrow).sum())
            fin = interest(cash_after - short_new, short_new, rf[i])
            nav_end_rel = nav_on * (a2.sum() + cash_after + fin - b)
            w = a2 / (a2.sum() + cash_after + fin - b)
            rets[i] = nav_end_rel - 1
            cost_rows[i] = [cs * nav_on, cf * nav_on, b * nav_on, fin * nav_on]
        else:  # close
            r = np.where(has_c, cur_c / prev_c - 1, 0.0)
            cash = 1.0 - w.sum()
            short_w = float(np.clip(-w, 0, None).sum())
            b = float((np.clip(-w, 0, None) * borrow).sum())
            fin = interest(cash - short_w, short_w, rf[i])
            a = w * (1 + r)
            nav_c = a.sum() + cash + fin - b
            w_pre = a / nav_c
            cs = cf = to = cl = 0.0
            if is_rebal.iloc[i]:
                can = np.isfinite(cur_c)
                w_new, to, cs, cf, cl = trade(w_pre, TW[i], can, start_nav * nav_c * capital,
                                              DV[i] if DV is not None else None)
            else:
                w_new = w_pre
            nav_end_rel = nav_c * (1 - cs - cf)
            w = w_new / (1 - cs - cf)
            rets[i] = nav_end_rel - 1
            cost_rows[i] = [cs * nav_c, cf * nav_c, b, fin]

        # 之后再也没有价格（退市/数据终止）：按最后已知价格强制平仓进现金。
        # 中间偶尔缺一天不算退市：继续持有、当天不能交易，下个有价格的日子补上缺口涨跌。
        dead = (np.abs(w) > 0) & (i > last_valid)
        if dead.any():
            liq = float(np.abs(w[dead]).sum())
            w[dead] = 0.0
            pen = liq * slip
            cost_rows[i, 0] += pen * (1 + rets[i])
            rets[i] = (1 + rets[i]) * (1 - pen) - 1
            w = w / (1 - pen)
        nav = start_nav * (1 + rets[i])
        W[i] = w
        turnover[i], clipped[i] = to, cl

    idx = dates
    Wdf = pd.DataFrame(W, index=idx, columns=assets)
    long_, short_ = Wdf.clip(lower=0).sum(axis=1), -Wdf.clip(upper=0).sum(axis=1)
    return BacktestResult(
        returns=pd.Series(rets, index=idx, name="ret"),
        equity=pd.Series(np.cumprod(1 + rets), index=idx, name="equity"),
        weights=Wdf,
        costs=pd.DataFrame(cost_rows, index=idx, columns=["slippage", "sec_fee", "borrow", "financing"]),
        exposure=pd.DataFrame({"long": long_, "short": short_, "gross": long_ + short_, "net": long_ - short_}),
        turnover=pd.Series(turnover, index=idx, name="turnover"),
        clipped=pd.Series(clipped, index=idx, name="clipped"),
        execution=execution,
    )
