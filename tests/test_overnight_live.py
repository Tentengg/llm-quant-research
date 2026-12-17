"""隔夜 3× 策略模拟盘执行（quant.live.overnight）的测试：全部用 FakeBroker 和合成行情，不联网。"""
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from quant.execution.broker import ET, FakeBroker
from quant.live import overnight as ov
from quant.risk import limits

MON = date(2026, 12, 14)          # 周一；上一个交易日是 12-11（周五）
FRI = date(2026, 12, 11)


def closes(last=FRI, spy_up=True, qqq_up=True, n=260):
    """合成复权收盘：最后一天相对 200 日均线在上方（up）或下方。"""
    idx = pd.bdate_range(end=pd.Timestamp(last), periods=n)
    base = np.linspace(100, 120, n)
    spy = base.copy()
    qqq = base.copy()
    spy[-1] = 130 if spy_up else 90
    qqq[-1] = 130 if qqq_up else 90
    return pd.DataFrame({"SPY": spy, "QQQ": qqq}, index=idx)


def broker(h, m, is_open=True, d=MON, positions=None, prices=None, equity=100_000.0, last_equity=None):
    b = FakeBroker(equity=equity, last_equity=last_equity, positions=positions or {},
                   prices=prices or {"UPRO": 100.0, "TQQQ": 50.0, "SPY": 700.0, "HYG": 80.0},
                   now=datetime(d.year, d.month, d.day, h, m, tzinfo=ET), is_open=is_open)
    return b


def run_close(b, tmp_path, mode="paper", **kw):
    return ov.close_job(b, mode, refresh=False, state_path=tmp_path / "state.json", write_log=False, **kw)


# ---------------------------------------------------------------------------------------------- 信号

def test_signal_above_below_and_stale():
    s = ov.signal(FRI, closes(spy_up=True, qqq_up=False))
    assert s["weights"] == {"UPRO": 0.5, "TQQQ": 0.0}
    assert s["info"]["UPRO"]["above"] and not s["info"]["TQQQ"]["above"]
    # 数据只到前一天 → 两条腿都空仓，并说明原因
    stale = ov.signal(FRI, closes(last=date(2026, 12, 10)))
    assert stale["weights"] == {"UPRO": 0.0, "TQQQ": 0.0}
    assert "error" in stale["info"]["UPRO"]


def test_signal_uses_200_days_including_asof():
    c = closes()
    s = ov.signal(FRI, c)
    assert s["info"]["UPRO"]["sma200"] == pytest.approx(c["SPY"].iloc[-200:].mean(), abs=1e-3)


# ---------------------------------------------------------------------------------------------- 收盘任务

def test_close_job_buys_legs_and_flattens_legacy(tmp_path):
    b = broker(15, 40, positions={"SPY": 65.0, "HYG": -75.0})
    rec = run_close(b, tmp_path, closes=closes())
    o = {x.symbol: x for x in b.submitted}
    sleeve = 100_000 * ov.sleeve_frac()
    assert o["UPRO"].side == "buy" and o["UPRO"].qty == int(sleeve * 0.5 / 100.0)
    assert o["TQQQ"].qty == int(sleeve * 0.5 / 50.0)
    assert o["UPRO"].time_in_force == "cls" and o["UPRO"].order_type == "limit"
    assert o["UPRO"].limit_price == pytest.approx(105.0)
    # core_hedge 遗留：多头卖出、空头买回，都用市价收盘单
    assert o["SPY"].side == "sell" and o["SPY"].qty == 65 and o["SPY"].time_in_force == "cls"
    assert o["HYG"].side == "buy" and o["HYG"].qty == 75 and o["HYG"].order_type == "market"
    assert not rec["rejected"]


def test_close_job_only_up_legs(tmp_path):
    b = broker(15, 40)
    run_close(b, tmp_path, closes=closes(spy_up=False, qqq_up=True))
    assert [x.symbol for x in b.submitted] == ["TQQQ"]


def test_close_job_breakers_block_buys_not_exits(tmp_path):
    st = limits.load_state(tmp_path / "state.json")
    limits.set_halt(st, "test")
    limits.save_state(st, tmp_path / "state.json")
    b = broker(15, 40, positions={"SPY": 10.0})
    rec = run_close(b, tmp_path, closes=closes())
    assert [x.symbol for x in b.submitted] == ["SPY"] and b.submitted[0].side == "sell"
    assert rec["no_buy_reasons"]


def test_close_job_daily_loss_under_limit_still_buys(tmp_path):
    # 当天亏 10%（隔夜跳空），没到 overnight_b3 的 20% 当日熔断线 → 照常买入
    b = broker(15, 40, equity=90_000.0, last_equity=100_000.0)
    run_close(b, tmp_path, closes=closes())
    assert {x.symbol for x in b.submitted} == {"UPRO", "TQQQ"}


def test_close_job_time_window_and_idempotent(tmp_path):
    for h, m in [(15, 52), (12, 0), (15, 5)]:
        b = broker(h, m)
        assert "skipped" in run_close(b, tmp_path, closes=closes())
        assert not b.submitted
    b = broker(15, 40)
    run_close(b, tmp_path, closes=closes())
    n = len(b.submitted)
    rec2 = run_close(b, tmp_path, closes=closes())          # 同一天再跑一次：client_order_id 已存在 → 不重复下单
    assert len(b.submitted) == n and len(rec2["skipped_existing"]) == n


def test_close_job_dry_run_submits_nothing(tmp_path):
    b = broker(15, 40, positions={"SPY": 5.0})
    rec = run_close(b, tmp_path, mode="dry-run", closes=closes())
    assert not b.submitted and len(rec["approved"]) == 3


def test_close_job_stale_data_no_buy(tmp_path):
    b = broker(15, 40)
    rec = run_close(b, tmp_path, closes=closes(last=date(2026, 12, 10)))
    assert not b.submitted and rec["warnings"]


# ---------------------------------------------------------------------------------------------- 开盘卖出任务

def test_exit_evening_submits_opg_once():
    b = broker(19, 5, is_open=False, positions={"UPRO": 400.0, "TQQQ": 800.0})
    rec = ov.exit_job(b, "paper", write_log=False)
    o = {x.symbol: x for x in b.submitted}
    assert o["UPRO"].side == "sell" and o["UPRO"].qty == 400 and o["UPRO"].time_in_force == "opg"
    assert o["TQQQ"].order_type == "market" and rec["approved"]
    rec2 = ov.exit_job(b, "paper", write_log=False)          # 已有足量开盘卖单 → 不再下单
    assert rec2.get("skipped") == "exit orders already pending" and len(b.submitted) == 2


def test_exit_respects_opg_window_and_market_hours():
    assert "skipped" in ov.exit_job(broker(17, 0, is_open=False, positions={"UPRO": 1.0}), "paper", write_log=False)
    assert "skipped" in ov.exit_job(broker(9, 31, positions={"UPRO": 1.0}), "paper", write_log=False)
    assert "skipped" in ov.exit_job(broker(15, 40, positions={"UPRO": 1.0}), "paper", write_log=False)
    b = broker(8, 40, is_open=False, positions={"UPRO": 3.0})
    ov.exit_job(b, "paper", write_log=False)
    assert b.submitted[0].time_in_force == "opg"
    b = broker(10, 15, positions={"UPRO": 3.0, "HYG": -2.0})   # 盘中兜底：市价单，空头买回
    ov.exit_job(b, "paper", write_log=False)
    o = {x.symbol: x for x in b.submitted}
    assert o["UPRO"].time_in_force == "day" and o["UPRO"].side == "sell"
    assert o["HYG"].side == "buy" and o["HYG"].qty == 2


def test_exit_ignores_opposite_side_pending():
    b = broker(19, 5, is_open=False, positions={"UPRO": 10.0})
    from quant.execution.models import OrderSpec
    b.submit_order(OrderSpec("UPRO", "buy", 5, 101.0, 100.0, "other-buy", time_in_force="day"))
    ov.exit_job(b, "paper", write_log=False)
    sells = [x for x in b.submitted if x.side == "sell"]
    assert len(sells) == 1 and sells[0].qty == 10


def test_exit_no_positions_noop():
    b = broker(19, 5, is_open=False)
    assert ov.exit_job(b, "paper", write_log=False)["skipped"] == "no stock/ETF positions"
