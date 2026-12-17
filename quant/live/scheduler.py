"""全天候调度（美东时间，APScheduler）。不会自动启动。

    uv run python -m quant.live.scheduler --once premarket   # 手动跑一个任务（--force 跳过交易日/时间检查）
    uv run python -m quant.live.scheduler --once rebalance --mode dry-run
    uv run python -m quant.live.scheduler --once report
    uv run python -m quant.live.scheduler --once health
    uv run python -m quant.live.scheduler --run              # 常驻（Docker 里用这个）

任务：
- premarket  08:30 交易日：更新 ETF 行情 + 宏观数据（quant.data.pipeline 的 etfs / macro 步骤）
- rebalance  15:45 交易日（提前收盘日 12:45）：信号 + 调仓（runner.run_rebalance）
- report     16:15 交易日（提前收盘日 13:15）：日报 + 更新峰值权益
- health     盘中每 5 分钟：数据新鲜度、API 可达、挂单卡住；失败 → 风控降级为只减仓
- 策略 overnight_b3（quant.live.overnight，2026-12-14 起）不用 rebalance，改为：
  overnight_close 15:40（提前收盘日 12:40）收盘竞价买入；overnight_exit 19:05 提交次日开盘竞价卖单、08:40 补查、
  盘中每 10 分钟兜底（还有仓位就市价卖出）

模式：--mode 或环境变量 LIVE_MODE（dry-run / paper，默认 dry-run）；策略：--strategy 或 LIVE_STRATEGY（默认 demo）。
交易日由券商日历判断（自动跳过节假日、识别提前收盘）。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime

from quant.execution.broker import ET, Broker, make_broker
from quant.live import health as health_mod
from quant.live.paths import live_log_dir
from quant.risk import limits

log = logging.getLogger("scheduler")
JOBS = ["premarket", "rebalance", "report", "health", "shadow", "crypto", "overnight_close", "overnight_exit"]


def _broker() -> Broker:
    return make_broker("alpaca")


def _today(broker: Broker):
    clock = broker.clock()
    d = clock.timestamp.astimezone(ET).date()   # 当前美东日期；非交易日 → None
    return clock, broker.calendar_day(d)


def job_premarket(broker: Broker | None = None, force: bool = False, **_) -> dict:
    broker = broker or _broker()
    clock, cal = _today(broker)
    if cal is None and not force:
        return {"job": "premarket", "skipped": "not a trading day"}
    from quant.data import pipeline
    pipeline.run(["etfs", "macro"])
    return {"job": "premarket", "ok": True, "data": health_mod.data_freshness(broker, clock.timestamp)}


def job_rebalance(broker: Broker | None = None, force: bool = False, mode: str = "dry-run",
                  strategy: str = "demo", **_) -> dict:
    broker = broker or _broker()
    clock, cal = _today(broker)
    if cal is None and not force:
        return {"job": "rebalance", "skipped": "not a trading day"}
    if not force:
        mins = (cal.close - clock.timestamp.astimezone(ET).replace(tzinfo=None)).total_seconds() / 60
        if not (5 <= mins <= 30):  # 15:45 常规日 / 12:45 提前收盘日，其它触发自动跳过
            return {"job": "rebalance", "skipped": f"{mins:.0f} min to close (need 5–30)"}
        if not clock.is_open:
            return {"job": "rebalance", "skipped": "market not open"}
    try:  # 电脑睡眠会错过盘前更新：数据落后就先补下载 ETF 行情（core_hedge 只用行情；宏观数据不在关键路径上）
        if health_mod.data_freshness(broker, clock.timestamp).get("lag_sessions") != 0:
            from quant.data import pipeline
            pipeline.run(["etfs"])
    except Exception:  # noqa: BLE001 —— 下载失败交给 runner 的新鲜度检查（只减仓）
        log.exception("pre-rebalance data refresh failed")
    from quant.live.runner import run_rebalance
    rec = run_rebalance(broker, strategy, mode)
    return {"job": "rebalance", "ok": True, "log": rec.get("log_path"), "approved": len(rec["approved"]),
            "rejected": len(rec["rejected"]), "submitted": len(rec["submissions"]), "breaker": rec["breaker"]["mode"]}


def job_report(broker: Broker | None = None, force: bool = False, mode: str = "dry-run",
               strategy: str = "demo", **_) -> dict:
    broker = broker or _broker()
    clock, cal = _today(broker)
    if cal is None and not force:
        return {"job": "report", "skipped": "not a trading day"}
    if not force and clock.timestamp.astimezone(ET).replace(tzinfo=None) < cal.close:
        return {"job": "report", "skipped": "market not closed yet"}
    if mode == "paper":  # 收盘后更新峰值权益 / 熔断状态
        st = limits.load_state()
        limits.evaluate_breakers(st, broker.account(), clock.timestamp.astimezone(ET).date(), limits.RiskConfig.from_settings(strategy))
        limits.save_state(st)
    from quant.live.report import write_report
    mp, jp, _r = write_report(broker)
    return {"job": "report", "ok": True, "markdown": str(mp), "json": str(jp)}


def job_health(broker: Broker | None = None, force: bool = False, mode: str = "dry-run", **_) -> dict:
    try:
        broker = broker or _broker()
        clock = broker.clock()
    except Exception as e:  # noqa: BLE001
        res = {"ok": False, "checks": {"api": {"ok": False, "error": type(e).__name__}}}
        clock = None
    else:
        if not clock.is_open and not force:
            return {"job": "health", "skipped": "market closed"}
        res = health_mod.health_check(broker)
    res["job"] = "health"
    res["at"] = datetime.now(ET).isoformat(timespec="seconds")
    if mode == "paper":
        st = limits.load_state()
        bad = [k for k, c in res.get("checks", {}).items() if not c.get("ok", False) and k != "orders"]
        if bad and not st.degraded:
            st.degraded, st.degraded_reason = True, f"health check failed: {bad}"
            st.note("degraded", checks=bad)
            limits.save_state(st)
        elif not bad and st.degraded:
            st.note("recovered", previous=st.degraded_reason)
            st.degraded, st.degraded_reason = False, None
            limits.save_state(st)
    p = live_log_dir() / f"health_{datetime.now(ET):%Y%m%d}.jsonl"
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(res, default=str) + "\n")
    if not res["ok"]:
        log.warning("HEALTH CHECK FAILED: %s", {k: v for k, v in res.get("checks", {}).items() if not v.get("ok")})
    return res


def _subprocess_job(name: str, args: list[str], timeout: int) -> dict:
    """在子进程里跑、带超时：电脑睡眠时网络请求可能永远挂住，进程内线程无法强杀，会一直占着任务槽。"""
    import subprocess
    import sys
    from quant.config import ROOT
    try:
        r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"job": name, "ok": False, "error": f"timeout after {timeout}s (killed)"}
    return {"job": name, "ok": r.returncode == 0, "returncode": r.returncode,
            "tail": (r.stdout if r.returncode == 0 else r.stderr)[-600:]}


def job_shadow(force: bool = False, **_) -> dict:
    """新闻影子记录：下载新新闻 + 打分（受 $8 总上限约束）+ 记录反转组合名单。不下单。"""
    return _subprocess_job("shadow", ["quant.live.shadow"], timeout=45 * 60)


def job_crypto(force: bool = False, mode: str = "dry-run", **_) -> dict:
    """加密趋势仓位：每天 UTC 00:10 运行一次（7×24 市场，没有交易日概念）。"""
    return _subprocess_job("crypto", ["quant.live.crypto", "--paper" if mode == "paper" else "--dry-run"],
                           timeout=10 * 60)


def job_overnight_close(force: bool = False, mode: str = "dry-run", **_) -> dict:
    """隔夜策略收盘任务（子进程 + 超时；Alpaca 收盘前 10 分钟停止接受收盘竞价单，所以超时设 8 分钟）。"""
    args = ["quant.live.overnight", "--close", "--paper" if mode == "paper" else "--dry-run"] + (["--force"] if force else [])
    return _subprocess_job("overnight_close", args, timeout=8 * 60)


def job_overnight_exit(force: bool = False, mode: str = "dry-run", **_) -> dict:
    """隔夜策略卖出任务：开盘竞价卖单 / 盘中兜底。没有仓位时什么也不做。"""
    args = ["quant.live.overnight", "--exit", "--paper" if mode == "paper" else "--dry-run"] + (["--force"] if force else [])
    return _subprocess_job("overnight_exit", args, timeout=5 * 60)


JOB_FUNCS = {"premarket": job_premarket, "rebalance": job_rebalance, "report": job_report, "health": job_health,
             "shadow": job_shadow, "crypto": job_crypto, "overnight_close": job_overnight_close,
             "overnight_exit": job_overnight_exit}


def _safe(fn, **kw):
    def run():
        try:
            out = fn(**kw)
            log.info("job result: %s", out)
        except Exception:  # noqa: BLE001 —— 单个任务失败不能拖垮调度器
            log.exception("job %s failed", fn.__name__)
    run.__name__ = fn.__name__
    return run


def build_scheduler(mode: str, strategy: str):
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger
    tz = "America/New_York"
    s = BlockingScheduler(timezone=tz, job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 300})
    wk = "mon-fri"
    s.add_job(_safe(job_premarket), CronTrigger(day_of_week=wk, hour=8, minute=30, timezone=tz), id="premarket")
    if strategy == "overnight_b3":
        for h in (12, 15):  # 12:40 只在提前收盘日生效（任务内按"距收盘 11–30 分钟"判断）
            s.add_job(_safe(job_overnight_close, mode=mode), CronTrigger(day_of_week=wk, hour=h, minute=40, timezone=tz),
                      id=f"overnight_close_{h}")
        s.add_job(_safe(job_overnight_exit, mode=mode), CronTrigger(day_of_week=wk, hour=19, minute=5, timezone=tz),
                  id="overnight_exit_evening")
        s.add_job(_safe(job_overnight_exit, mode=mode), CronTrigger(day_of_week=wk, hour=8, minute=40, timezone=tz),
                  id="overnight_exit_morning")
        s.add_job(_safe(job_overnight_exit, mode=mode), CronTrigger(day_of_week=wk, hour="9-15", minute="5-55/10",
                                                                    timezone=tz), id="overnight_exit_fallback")
    else:
        for h in (12, 15):  # 12:45 只在提前收盘日生效（job 内按"距收盘 5–30 分钟"判断）
            s.add_job(_safe(job_rebalance, mode=mode, strategy=strategy),
                      CronTrigger(day_of_week=wk, hour=h, minute=45, timezone=tz), id=f"rebalance_{h}")
    for h in (13, 16):
        s.add_job(_safe(job_report, mode=mode, strategy=strategy), CronTrigger(day_of_week=wk, hour=h, minute=15, timezone=tz),
                  id=f"report_{h}")
    s.add_job(_safe(job_crypto, mode=mode), CronTrigger(hour=0, minute=10, timezone="UTC"), id="crypto")
    s.add_job(_safe(job_shadow), CronTrigger(day_of_week=wk, hour=17, minute=0, timezone=tz), id="shadow")
    s.add_job(_safe(job_health, mode=mode), CronTrigger(day_of_week=wk, hour="9-15", minute="*/5", timezone=tz),
              id="health")
    return s


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", choices=JOBS, help="立即运行一个任务后退出")
    ap.add_argument("--run", action="store_true", help="常驻运行调度器")
    ap.add_argument("--force", action="store_true", help="--once 时跳过交易日/时间窗口检查")
    ap.add_argument("--mode", choices=["dry-run", "paper"], default=os.getenv("LIVE_MODE", "dry-run"))
    ap.add_argument("--strategy", default=os.getenv("LIVE_STRATEGY", "demo"))
    a = ap.parse_args(argv)
    if a.once:
        out = JOB_FUNCS[a.once](force=a.force, mode=a.mode, strategy=a.strategy)
        print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
        return
    if a.run:
        s = build_scheduler(a.mode, a.strategy)
        log.info("scheduler starting: mode=%s strategy=%s jobs=%s", a.mode, a.strategy, [j.id for j in s.get_jobs()])
        s.start()
        return
    ap.print_help()


if __name__ == "__main__":
    main()
