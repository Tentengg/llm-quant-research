"""P8 执行/风控/实盘运行测试（全部用 FakeBroker，不联网）。"""
from datetime import date, datetime

import pytest

from quant.execution.broker import ET, FakeBroker
from quant.execution.models import AccountSnapshot, AssetInfo, CalendarDay, ClockInfo, OrderSpec, PositionInfo
from quant.execution.orders import (OrderConfig, build_orders, client_order_id, limit_price, market_session,
                                    round_qty)
from quant.live import runner
from quant.risk import limits

CFG = OrderConfig(min_trade_weight=0.002, min_trade_notional=1.0, limit_band=0.003, fractional_longs=False)
RCFG = limits.RiskConfig()  # 默认值 = settings.yaml 的 risk 段
D = date(2026, 11, 20)      # 周五
CAL = CalendarDay(date=D, open=datetime(2026, 11, 20, 9, 30), close=datetime(2026, 11, 20, 16, 0))


def clock(h=15, m=45, is_open=True, d=D):
    ts = datetime(d.year, d.month, d.day, h, m, tzinfo=ET)
    return ClockInfo(timestamp=ts, is_open=is_open, next_open=ts, next_close=ts)


def pos(qty, px=100.0, sym="X"):
    return PositionInfo(symbol=sym, qty=qty, market_value=qty * px, current_price=px)


def asset(sym, etb=True, shortable=True, frac=True, tradable=True):
    return AssetInfo(symbol=sym, tradable=tradable, shortable=shortable, easy_to_borrow=etb, fractionable=frac)


def acct(equity=100_000.0, last=None, bp=None, shorting=True, **kw):
    return AccountSnapshot(equity=equity, last_equity=equity if last is None else last, cash=equity,
                           buying_power=2 * equity if bp is None else bp, multiplier=2, shorting_enabled=shorting, **kw)


def build(targets, positions=None, prices=None, assets=None, ck=None, cal=CAL, cfg=CFG, equity=100_000.0, **kw):
    prices = prices or {t: 100.0 for t in set(targets) | set(positions or {})}
    assets = assets or {t: asset(t) for t in prices}
    return build_orders(targets, equity, prices, positions or {}, assets, ck or clock(), cal, "test", cfg, **kw)


# ---------------------------------------------------------------------------------------------- 订单

def test_diff_against_positions():
    p = build({"AAA": 0.10, "BBB": 0.05}, positions={"AAA": pos(60, sym="AAA"), "CCC": pos(10, sym="CCC")})
    o = {x.symbol: x for x in p.orders}
    assert o["AAA"].side == "buy" and o["AAA"].qty == 40          # 100 目标 − 60 持有
    assert o["BBB"].side == "buy" and o["BBB"].qty == 50
    assert o["CCC"].side == "sell" and o["CCC"].qty == 10 and o["CCC"].reduces and o["CCC"].leg == "flat"
    assert o["AAA"].limit_price == pytest.approx(100.30) and o["CCC"].limit_price == pytest.approx(99.70)
    # 减仓单排在开仓单前面
    assert p.orders[0].symbol == "CCC"


def test_min_trade_threshold_skips_small_changes_but_not_full_close():
    # 0.1% NAV 的变化 < 0.2% → 跳过
    p = build({"AAA": 0.101}, positions={"AAA": pos(100, sym="AAA")})
    assert not p.orders and p.skipped and p.skipped[0]["ticker"] == "AAA"
    # 极小的残留仓位，目标 0 → 仍然平掉
    p = build({}, positions={"AAA": pos(1, sym="AAA")})
    assert len(p.orders) == 1 and p.orders[0].qty == 1 and p.orders[0].side == "sell"


def test_rounding_whole_and_fractional():
    assert round_qty(12.97, False) == 12 and round_qty(-12.97, False) == -12
    assert round_qty(12.97654, True) == pytest.approx(12.9765)
    p = build({"AAA": 0.10}, prices={"AAA": 333.0})
    assert p.orders[0].qty == 30                               # 10000/333 = 30.03 → 30
    cfg = OrderConfig(fractional_longs=True)
    p = build({"AAA": 0.10}, prices={"AAA": 333.0}, cfg=cfg)
    assert p.orders[0].qty == pytest.approx(30.03, abs=1e-3)   # 可碎股多头
    p = build({"AAA": -0.10}, prices={"AAA": 333.0}, cfg=cfg)
    assert p.orders[0].qty == 30                               # 空头永远整股
    p = build({"AAA": 0.10}, prices={"AAA": 333.0}, cfg=cfg, assets={"AAA": asset("AAA", frac=False)})
    assert p.orders[0].qty == 30                               # 不可碎股
    p = build({"AAA": 0.10}, prices={"AAA": 333.0}, cfg=cfg, ck=clock(17, 0, is_open=False))
    assert p.orders[0].qty == 30 and p.orders[0].extended_hours  # 盘后不用碎股


def test_limit_price_tick_rounding():
    assert limit_price(100.0, "buy", 0.003) == pytest.approx(100.30)
    assert limit_price(100.0, "sell", 0.003) == pytest.approx(99.70)
    assert limit_price(12.345, "buy", 0.003) == pytest.approx(12.39)   # 12.382 向上取整到分
    assert limit_price(0.5, "sell", 0.003) == pytest.approx(0.4985)     # <$1 用 0.0001


def test_long_to_short_flip_is_split():
    p = build({"AAA": -0.05}, positions={"AAA": pos(80, sym="AAA")})
    assert [(o.leg, o.side, o.qty) for o in p.orders] == [("close", "sell", 80), ("open", "sell", 50)]
    close, opn = p.orders
    assert close.reduces and not opn.reduces and opn.depends_on == close.client_order_id
    assert close.client_order_id != opn.client_order_id
    p = build({"AAA": 0.05}, positions={"AAA": pos(-30, sym="AAA")})
    assert [(o.leg, o.side, o.qty) for o in p.orders] == [("close", "buy", 30), ("open", "buy", 50)]


def test_non_etb_short_dropped_and_reported():
    assets = {"HTB": asset("HTB", etb=False), "NSH": asset("NSH", shortable=False), "OK": asset("OK")}
    p = build({"HTB": -0.05, "NSH": -0.05, "OK": -0.05}, assets=assets)
    assert [o.symbol for o in p.orders] == ["OK"]
    reasons = {d["ticker"]: d["reason"] for d in p.dropped}
    assert "not easy-to-borrow" in reasons["HTB"] and "not shortable" in reasons["NSH"]
    # 已有空头 + 不再易借 → 目标置 0，回补
    p = build({"HTB": -0.05}, positions={"HTB": pos(-50, sym="HTB")}, assets=assets)
    assert len(p.orders) == 1 and p.orders[0].side == "buy" and p.orders[0].qty == 50
    # 账户禁止做空
    p = build({"OK": -0.05}, shorting_enabled=False)
    assert not p.orders and "shorting disabled" in p.dropped[0]["reason"]


def test_untradable_or_unpriced_dropped():
    p = build({"AAA": 0.05, "BBB": 0.05}, prices={"AAA": 100.0, "BBB": float("nan")},
              assets={"AAA": asset("AAA", tradable=False), "BBB": asset("BBB")})
    assert not p.orders and {d["ticker"] for d in p.dropped} == {"AAA", "BBB"}


def test_client_order_id_deterministic():
    a = client_order_id(D, "demo", "SPY", "buy")
    assert a == client_order_id("2026-11-20", "demo", "SPY", "buy") == "demo-20261120-SPY-buy-rebal"
    assert client_order_id(D, "demo", "SPY", "buy", attempt=1) != a
    assert client_order_id(D, "demo", "BRK/B", "sell") == "demo-20261120-BRK_B-sell-rebal"
    p1, p2 = build({"AAA": 0.1}), build({"AAA": 0.1})
    assert p1.orders[0].client_order_id == p2.orders[0].client_order_id


def test_extended_hours_order_construction():
    pre = build({"AAA": 0.1}, ck=clock(8, 0, is_open=False))
    post = build({"AAA": 0.1}, ck=clock(17, 30, is_open=False))
    reg = build({"AAA": 0.1})
    night = build({"AAA": 0.1}, ck=clock(21, 0, is_open=False))
    holiday = build({"AAA": 0.1}, ck=clock(8, 0, is_open=False), cal=None)
    assert pre.session == "pre" and post.session == "post" and reg.session == "regular"
    assert night.session == "closed" and holiday.session == "closed"
    for p in (pre, post):
        o = p.orders[0]
        assert o.extended_hours and o.time_in_force == "day" and o.limit_price > 0
    for p in (reg, night, holiday):
        assert not p.orders[0].extended_hours and p.orders[0].time_in_force == "day"
    # 提前收盘日：13:00 收盘，14:00 已是盘后
    early = CalendarDay(date=D, open=datetime(2026, 11, 20, 9, 30), close=datetime(2026, 11, 20, 13, 0))
    assert market_session(clock(14, 0, is_open=False), early) == "post"


# ---------------------------------------------------------------------------------------------- 目标风控

def test_single_name_caps():
    w, ev = limits.apply_target_limits({"SPY": 0.50, "AAPL": -0.10, "MSFT": 0.02}, RCFG, sector_map={})
    assert w["SPY"] == pytest.approx(0.15) and w["AAPL"] == pytest.approx(-0.03) and w["MSFT"] == pytest.approx(0.02)
    assert {e["rule"] for e in ev if e["action"] == "clipped"} == {"max_single_etf", "max_single_stock"}


def test_sector_net_cap():
    smap = {f"T{i}": "Tech" for i in range(8)} | {"H1": "Health"}
    targets = {f"T{i}": 0.03 for i in range(8)} | {"H1": 0.03}       # Tech 净 24% > 15%
    targets["T7"] = -0.03                                          # 净 = 7×3% − 3% = 18%
    w, ev = limits.apply_target_limits(targets, RCFG, smap)
    tech = sum(v for k, v in w.items() if k.startswith("T"))
    assert tech == pytest.approx(0.15) and w["T7"] == pytest.approx(-0.03) and w["H1"] == pytest.approx(0.03)
    assert any(e["rule"] == "max_sector_net" and e["action"] == "scaled" for e in ev)
    _, ev = limits.apply_target_limits(targets, RCFG, None)
    assert any(e["rule"] == "max_sector_net" and e["action"] == "skipped" for e in ev)


def test_gross_leverage_and_net_band():
    longs = {f"L{i}": 0.03 for i in range(50)}       # 150%
    shorts = {f"S{i}": -0.03 for i in range(40)}     # 120% → 总 270%
    w, ev = limits.apply_target_limits(longs | shorts, RCFG, sector_map={})
    e = limits.exposure(w)
    assert e["gross"] <= 2.0 + 1e-9 and any(x["rule"] == "max_gross_leverage" for x in ev)
    w, ev = limits.apply_target_limits({f"L{i}": 0.03 for i in range(30)}, RCFG, sector_map={})  # 净 90%
    assert limits.exposure(w)["net"] == pytest.approx(0.5) and any(x["rule"] == "net_exposure_range" for x in ev)
    w, ev = limits.apply_target_limits({f"S{i}": -0.03 for i in range(30)}, RCFG, sector_map={})
    assert limits.exposure(w)["net"] == pytest.approx(-0.5)


# ---------------------------------------------------------------------------------------------- 订单风控

def _spec(sym="AAA", side="buy", qty=10, limit=100.3, ref=100.0, reduces=False, cid=None, **kw):
    return OrderSpec(symbol=sym, side=side, qty=qty, limit_price=limit, ref_price=ref,
                     client_order_id=cid or f"c-{sym}-{side}", reduces=reduces, **kw)


def test_price_deviation_reject():
    ok, rej = limits.check_orders([_spec(limit=104.0)], acct(), {"AAA": 100.0}, {}, {"AAA": asset("AAA")},
                                  limits.BreakerDecision(), RCFG)
    assert not ok and rej[0]["rule"] == "price_deviation"
    ok, rej = limits.check_orders([_spec(limit=102.9)], acct(), {"AAA": 100.0}, {}, {"AAA": asset("AAA")},
                                  limits.BreakerDecision(), RCFG)
    assert len(ok) == 1 and not rej


def test_max_order_notional_and_buying_power():
    a = acct(equity=100_000, bp=30_000)
    orders = [_spec(sym="AAA", qty=250), _spec(sym="BBB", qty=150), _spec(sym="CCC", qty=150)]   # 25k / 15k / 15k
    ok, rej = limits.check_orders(orders, a, {"AAA": 100.0, "BBB": 100.0, "CCC": 100.0}, {},
                                  {}, limits.BreakerDecision(), RCFG)
    rules = {r["symbol"]: r["rule"] for r in rej}
    assert rules["AAA"] == "max_order_notional"          # 25k > 20% × 100k
    assert [o.symbol for o in ok] == ["BBB"] and rules["CCC"] == "buying_power"   # 28.5k 购买力只够一笔
    # 减仓单不受金额上限
    ok, rej = limits.check_orders([_spec(sym="AAA", side="sell", qty=500, limit=99.7, reduces=True)], a,
                                  {"AAA": 100.0}, {"AAA": pos(500, sym="AAA")}, {}, limits.BreakerDecision(), RCFG)
    assert len(ok) == 1


def test_short_etb_check_in_risk_layer():
    o = _spec(sym="HTB", side="sell", qty=10, limit=99.7)
    ok, rej = limits.check_orders([o], acct(), {"HTB": 100.0}, {}, {"HTB": asset("HTB", etb=False)},
                                  limits.BreakerDecision(), RCFG)
    assert not ok and rej[0]["rule"] == "short_not_etb"


def test_duplicate_and_dependency_reject():
    close = _spec(sym="AAA", side="sell", qty=10, limit=99.7, reduces=True, cid="c1")
    opn = _spec(sym="AAA", side="sell", qty=10, limit=104.0, cid="c2", depends_on="c1")
    ok, rej = limits.check_orders([close, opn], acct(), {"AAA": 100.0}, {"AAA": pos(10, sym="AAA")},
                                  {"AAA": asset("AAA")}, limits.BreakerDecision(), RCFG, existing_client_ids={"c1"})
    assert not ok and [r["rule"] for r in rej] == ["duplicate", "dependency"]


def test_breaker_blocks_opening_orders_only():
    d = limits.BreakerDecision(mode="flatten_only", flatten=True, reduce_only=True, reasons=["x"])
    orders = [_spec(sym="AAA", side="sell", qty=10, limit=99.7, reduces=True), _spec(sym="BBB")]
    ok, rej = limits.check_orders(orders, acct(), {"AAA": 100.0, "BBB": 100.0}, {"AAA": pos(10, sym="AAA")},
                                  {}, d, RCFG)
    assert [o.symbol for o in ok] == ["AAA"] and rej[0]["rule"] == "breaker"


# ---------------------------------------------------------------------------------------------- 熔断 + 状态

def test_daily_loss_halt_persists_for_the_day(tmp_path):
    st = limits.RiskState(peak_equity=100_000)
    d = limits.evaluate_breakers(st, acct(equity=97_900, last=100_000), D, RCFG)   # −2.1%
    assert d.mode == "flatten_only" and d.flatten and d.reduce_only and st.daily_halt_date == D.isoformat()
    # 当天反弹也保持熔断
    d = limits.evaluate_breakers(st, acct(equity=99_500, last=100_000), D, RCFG)
    assert d.mode == "flatten_only"
    # 下一交易日恢复
    d = limits.evaluate_breakers(st, acct(equity=99_500, last=99_500), date(2026, 11, 23), RCFG)
    assert d.mode == "normal"
    # −1.9% 不触发
    st2 = limits.RiskState(peak_equity=100_000)
    assert limits.evaluate_breakers(st2, acct(equity=98_100, last=100_000), D, RCFG).mode == "normal"


def test_drawdown_halve_and_stop(tmp_path):
    st = limits.RiskState(peak_equity=100_000)
    d = limits.evaluate_breakers(st, acct(equity=91_500, last=91_600), D, RCFG)   # 回撤 −8.5%
    assert d.mode == "halve" and d.scale == 0.5
    assert limits.apply_breaker({"SPY": 0.1}, d) == {"SPY": 0.05}
    d = limits.evaluate_breakers(st, acct(equity=87_500, last=87_600), D, RCFG)   # −12.5%
    assert d.mode == "halted" and d.flatten and st.halted and "drawdown_stop" in st.halt_reason
    assert limits.apply_breaker({"SPY": 0.1}, d) == {}
    # 权益恢复也不会自动解除，必须人工 reset
    d = limits.evaluate_breakers(st, acct(equity=99_000, last=98_900), date(2026, 11, 24), RCFG)
    assert d.mode == "halted"
    limits.reset_halt(st)
    d = limits.evaluate_breakers(st, acct(equity=99_000, last=98_900), date(2026, 11, 24), RCFG)
    assert d.mode == "normal"


def test_peak_tracking_and_state_persistence(tmp_path):
    p = tmp_path / "live_state.json"
    st = limits.load_state(p)
    assert st.peak_equity == 0 and not st.halted
    limits.evaluate_breakers(st, acct(equity=105_000), D, RCFG)
    limits.set_halt(st, "test")
    limits.save_state(st, p)
    st2 = limits.load_state(p)
    assert st2.peak_equity == 105_000 and st2.halted and st2.halt_reason == "test" and st2.history
    limits.evaluate_breakers(st2, acct(equity=101_000), D, RCFG)
    assert st2.peak_equity == 105_000            # 峰值不下降


def test_degraded_and_blocked_account_reduce_only():
    st = limits.RiskState(peak_equity=100_000, degraded=True, degraded_reason="data stale")
    d = limits.evaluate_breakers(st, acct(), D, RCFG)
    assert d.reduce_only and not d.flatten
    st = limits.RiskState(peak_equity=100_000)
    d = limits.evaluate_breakers(st, acct(trading_blocked=True), D, RCFG)
    assert d.reduce_only


# ---------------------------------------------------------------------------------------------- runner 端到端

def _fake(**kw):
    kw.setdefault("prices", {"SPY": 500.0, "IEF": 95.0, "GLD": 250.0, "AAPL": 200.0})
    return FakeBroker(now=datetime(2026, 11, 20, 15, 45, tzinfo=ET), **kw)


def _run(b, tmp_path, targets, mode="paper", **kw):
    return runner.run_rebalance(b, "test", mode, state_path=tmp_path / "s.json", sector_map={}, check_data=False,
                                write_log=False, targets_override=targets, flip_timeout=0, **kw)


def test_runner_dry_run_submits_nothing(tmp_path):
    b = _fake()
    rec = _run(b, tmp_path, {"SPY": 0.5, "IEF": 0.1}, mode="dry-run")
    assert not b.submitted and not (tmp_path / "s.json").exists()
    assert rec["targets_final"]["SPY"] == pytest.approx(0.15)       # 风控裁剪到 ETF 上限
    assert {o["symbol"] for o in rec["approved"]} == {"SPY", "IEF"}


def test_runner_paper_is_idempotent(tmp_path):
    b = _fake()
    rec1 = _run(b, tmp_path, {"SPY": 0.10, "IEF": 0.10})
    assert len(b.submitted) == 2 and all(s["ok"] for s in rec1["submissions"])
    rec2 = _run(b, tmp_path, {"SPY": 0.10, "IEF": 0.10})            # 重跑：订单还挂着
    assert len(b.submitted) == 2 and not rec2["submissions"]
    assert {r["rule"] for r in rec2["rejected"]} == {"duplicate"}
    rec3 = _run(b, tmp_path, {"SPY": 0.10, "IEF": 0.10}, attempt=1)  # 有意重下：新 id，但同代码有挂单 → 拦截
    assert len(b.submitted) == 2 and {r["rule"] for r in rec3["rejected"]} == {"open_order_conflict"}
    assert (tmp_path / "s.json").exists()


def test_runner_flip_waits_for_close_fill(tmp_path):
    b = _fake(positions={"AAPL": 100}, fill_immediately=True)
    rec = _run(b, tmp_path, {"AAPL": -0.02})
    assert [(s.leg, s.side, s.qty) for s in b.submitted] == [("close", "sell", 100), ("open", "sell", 10)]
    assert b.pos["AAPL"] == -10 and not rec["deferred"]
    b2 = _fake(positions={"AAPL": 100}, fill_immediately=False)
    rec = _run(b2, tmp_path, {"AAPL": -0.02})
    assert [s.leg for s in b2.submitted] == ["close"] and rec["deferred"]


def test_runner_closed_market_does_not_submit(tmp_path):
    b = FakeBroker(now=datetime(2026, 11, 21, 12, 0, tzinfo=ET), is_open=False, prices={"SPY": 500.0})
    rec = _run(b, tmp_path, {"SPY": 0.1})
    assert rec["session"] == "closed" and not b.submitted and rec["warnings"]


def test_runner_daily_halt_flattens(tmp_path):
    b = _fake(positions={"SPY": 20, "IEF": 100}, equity=100_000, last_equity=103_000)   # −2.9%
    rec = _run(b, tmp_path, {"SPY": 0.15, "GLD": 0.1})
    assert rec["breaker"]["mode"] == "flatten_only"
    assert {(s.symbol, s.side) for s in b.submitted} == {("SPY", "sell"), ("IEF", "sell")}
    assert limits.load_state(tmp_path / "s.json").daily_halt_date == "2026-11-20"


def test_flatten_kill_switch(tmp_path):
    b = _fake(positions={"SPY": 20})
    rec = runner.run_flatten(b, "dry-run", state_path=tmp_path / "s.json", write_log=False)
    assert not b.closed_all and not limits.load_state(tmp_path / "s.json").halted
    rec = runner.run_flatten(b, "paper", state_path=tmp_path / "s.json", write_log=False)
    assert b.closed_all and not b.pos
    st = limits.load_state(tmp_path / "s.json")
    assert st.halted and st.halt_reason == "manual kill switch"
    rec = _run(b, tmp_path, {"SPY": 0.1})                       # 停机后不再开仓
    assert rec["breaker"]["mode"] == "halted" and not b.submitted


def test_flatten_extended_hours_uses_limit_orders(tmp_path):
    b = FakeBroker(now=datetime(2026, 11, 20, 17, 0, tzinfo=ET), is_open=False, positions={"SPY": 20, "AAPL": -5},
                   prices={"SPY": 500.0, "AAPL": 200.0})
    runner.run_flatten(b, "paper", state_path=tmp_path / "s.json", write_log=False)
    assert not b.closed_all
    assert {(s.symbol, s.side, s.qty, s.extended_hours) for s in b.submitted} == {("SPY", "sell", 20, True),
                                                                                ("AAPL", "buy", 5, True)}


def test_daily_report(tmp_path):
    from quant.live import report
    b = _fake(positions={"SPY": 20, "AAPL": -10}, equity=101_000, last_equity=100_000)
    limits.save_state(limits.RiskState(peak_equity=102_000), tmp_path / "s.json")
    mp, jp, r = report.write_report(b, state_path=tmp_path / "s.json", out_dir=tmp_path, log_dir=tmp_path)
    assert r["pnl_day"] == pytest.approx(1000) and r["drawdown"] == pytest.approx(101_000 / 102_000 - 1)
    assert r["exposure"]["long"] == pytest.approx(10_000 / 101_000)
    assert r["exposure"]["short"] == pytest.approx(2_000 / 101_000)
    assert mp.exists() and jp.exists() and "SPY" in mp.read_text()


def test_trade_date_rolls_to_next_session_when_closed():
    from quant.execution.orders import trade_date_of
    sat = ClockInfo(timestamp=datetime(2026, 11, 21, 10, 0, tzinfo=ET), is_open=False,
                    next_open=datetime(2026, 11, 23, 9, 30, tzinfo=ET), next_close=datetime(2026, 11, 23, 16, 0, tzinfo=ET))
    assert trade_date_of(sat, None) == date(2026, 11, 23)
    post = ClockInfo(timestamp=datetime(2026, 11, 20, 17, 0, tzinfo=ET), is_open=False,
                     next_open=datetime(2026, 11, 23, 9, 30, tzinfo=ET), next_close=datetime(2026, 11, 23, 16, 0, tzinfo=ET))
    assert trade_date_of(post, CAL) == D                         # 盘后仍算当天
    night = ClockInfo(timestamp=datetime(2026, 11, 20, 21, 0, tzinfo=ET), is_open=False,
                      next_open=datetime(2026, 11, 23, 9, 30, tzinfo=ET), next_close=datetime(2026, 11, 23, 16, 0, tzinfo=ET))
    assert trade_date_of(night, CAL) == date(2026, 11, 23)
    p = build({"AAA": 0.1}, ck=night)
    assert p.orders[0].client_order_id == "test-20261123-AAA-buy-rebal"


def test_scheduler_jobs_skip_non_trading_and_outside_window(tmp_path, monkeypatch):
    from quant.live import scheduler
    sat = FakeBroker(now=datetime(2026, 11, 21, 15, 45, tzinfo=ET), is_open=False)
    assert "skipped" in scheduler.job_rebalance(broker=sat)
    assert "skipped" in scheduler.job_report(broker=sat)
    early = FakeBroker(now=datetime(2026, 11, 20, 12, 45, tzinfo=ET))   # 常规日 12:45 → 不在收盘前窗口
    assert "min to close" in scheduler.job_rebalance(broker=early)["skipped"]


def test_risk_profile_overrides_for_core_hedge():
    from quant.risk.limits import RiskConfig, apply_target_limits
    base, ch = RiskConfig.from_settings(), RiskConfig.from_settings("core_hedge")
    assert base.max_single_etf == 0.15 and ch.max_single_etf >= 1.14
    assert ch.max_order_notional_frac == 0.70 and base.max_order_notional_frac == 0.20
    w, ev = apply_target_limits({"SPY": 0.9, "UUP": 0.4, "TLT": -0.1}, ch, sector_map={})
    assert w["SPY"] == 0.9 and not [e for e in ev if e.get("action") != "skipped"]


def test_core_hedge_weights_no_lookahead():
    import pandas as pd
    from quant.backtest.data import load_panel
    from quant.portfolio import core_hedge
    close = load_panel(None, kind="etf").close
    full = core_hedge.weights(close).loc["2024-06-28"]
    cut = core_hedge.weights(close.loc[:"2024-06-28"]).iloc[-1]
    pd.testing.assert_series_equal(full.reindex(cut.index).fillna(0), cut.fillna(0), check_names=False, atol=1e-9)


def test_crypto_band_targets_match_research_buffer():
    import pandas as pd
    from quant.live.crypto import band_targets
    tgt = pd.Series({"BTC": 0.40, "ETH": 0.0})
    cur = pd.Series({"BTC": 0.05, "ETH": 0.30})
    out = band_targets(tgt, cur, 0.10)
    assert abs(out["BTC"] - 0.30) < 1e-12 and out["ETH"] == 0.0     # 调到缓冲带边缘；目标 0 清仓
    assert band_targets(pd.Series({"BTC": 0.40}), pd.Series({"BTC": 0.45}), 0.10)["BTC"] == 0.45


def test_crypto_plan_orders_and_halt():
    import numpy as np
    import pandas as pd
    from quant.config import settings
    from quant.live import crypto
    idx = pd.date_range("2025-01-01", periods=400, freq="D")
    up = pd.DataFrame({"BTC": 50000 * np.exp(np.linspace(0, 0.8, 400)), "ETH": 3000 * np.exp(np.linspace(0, 0.8, 400))},
                      index=idx)
    p = crypto.plan(100_000, {}, {"BTC": up["BTC"].iloc[-1], "ETH": up["ETH"].iloc[-1]}, up)
    assert abs(p.sleeve_nav - 100_000 * settings()["live"]["crypto_sleeve"]) < 1e-6 and all(o["action"] == "buy" for o in p.orders) and len(p.orders) == 2
    assert sum(o["notional"] for o in p.orders) <= p.sleeve_nav + 1e-6
    h = crypto.plan(100_000, {"BTC": 3000.0}, {"BTC": 1.0, "ETH": 1.0}, up, halted=True)
    assert h.orders == [{"coin": "BTC", "action": "close"}]


def test_crypto_live_signal_equals_research_signal():
    import pandas as pd
    from quant.data import storage
    from quant.live.crypto import FINAL
    from quant.research.crypto_trend import raw_targets
    px = storage.load("prices_crypto_trend").pivot(index="date", columns="ticker", values="close")[["BTC", "ETH"]]
    full = raw_targets(px, FINAL).loc["2024-03-01"]
    cut = raw_targets(px.loc["2022-01-01":"2024-03-01"], FINAL).iloc[-1]   # 实盘只取约 800 天也要一致
    assert (full - cut).abs().max() < 0.02


def test_crypto_complete_days_fills_missing_yesterday():
    import pandas as pd
    from quant.live.crypto import complete_days
    idx = pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-05"])
    close = pd.DataFrame({"BTC": [1.0, 2.0, 9.0], "ETH": [10.0, 20.0, 90.0]}, index=idx)
    opens = pd.DataFrame({"BTC": [0.9, 1.0, 3.0], "ETH": [9.0, 10.0, 30.0]}, index=idx)
    out = complete_days(close.copy(), opens, pd.Timestamp("2026-12-05 00:10", tz="UTC"))
    assert list(out.index.strftime("%m-%d")) == ["12-02", "12-03", "12-04"]   # 今天（未完成）去掉，昨天用今天开盘价补
    assert out.loc["2026-12-04", "BTC"] == 3.0 and out.loc["2026-12-04", "ETH"] == 30.0
    full = complete_days(close.drop(idx[-1]).copy(), opens.drop(idx[-1]), pd.Timestamp("2026-12-05 00:10", tz="UTC"))
    assert full.index[-1] == pd.Timestamp("2026-12-03")                      # 没有今天这一行就不补
