"""回测报告：终端文本 + reports/<名称>/ 下的图表和 Markdown。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from quant.backtest import metrics as M  # noqa: E402
from quant.backtest.engine import BacktestResult  # noqa: E402
from quant.config import ROOT  # noqa: E402

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PCT = {"年化收益", "年化波动", "最大回撤", "月度胜率", "最差月份", "最好月份", "成本拖累(年化)"}


def fmt(k, v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if k in PCT:
        return f"{v:.2%}"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def slice_result(res: BacktestResult, start, end) -> BacktestResult:
    """截取回测结果的一段（仓位连续、净值从该段起点重新归一），用于分别报告训练期/验证期。"""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    cut = lambda x: x.loc[s:e]
    r = cut(res.returns)
    return BacktestResult(returns=r, equity=(1 + r).cumprod(), weights=cut(res.weights), costs=cut(res.costs),
                          exposure=cut(res.exposure), turnover=cut(res.turnover), clipped=cut(res.clipped),
                          execution=res.execution)


def summarize(res: BacktestResult, bench: pd.Series, rf_daily: pd.Series) -> dict:
    return M.summary(res.returns, bench, rf_daily, res.turnover, res.gross_returns)


def compare_table(results: dict[str, BacktestResult], bench: pd.Series, rf_daily: pd.Series) -> pd.DataFrame:
    rows = {k: summarize(v, bench, rf_daily) for k, v in results.items()}
    df = pd.DataFrame(rows)
    return df.apply(lambda col: [fmt(k, v) for k, v in zip(df.index, col)])


def crisis_compare(results: dict[str, BacktestResult], bench: pd.Series) -> pd.DataFrame:
    out = None
    for k, v in results.items():
        t = M.crisis_table(v.returns, bench)
        if t.empty:   # 区间内没有危机窗口
            return pd.DataFrame()
        t = t.set_index("窗口")
        if out is None:
            out = t[["基准"]].rename(columns={"基准": bench.name or "基准"})
        out[k] = t["策略"]
    return out.map(lambda x: f"{x:+.1%}") if out is not None else pd.DataFrame()


def save(name: str, results: dict[str, BacktestResult], bench: pd.Series, rf_daily: pd.Series) -> Path:
    d = ROOT / "reports" / name
    d.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    start = min(v.returns.index.min() for v in results.values())
    b = bench.loc[start:].fillna(0)
    ax1.plot((1 + b).cumprod(), color="#999", lw=1, label=f"{bench.name}（基准）")
    for k, v in results.items():
        ax1.plot(v.equity, lw=1.4, label=k)
        ax2.plot(M.drawdown(v.returns), lw=1, label=k)
    ax2.plot(M.drawdown(b), color="#999", lw=1)
    ax1.set_yscale("log")
    ax1.set_title(f"{name}：净值（对数坐标）")
    ax1.legend(loc="upper left")
    ax2.set_title("回撤")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for a in (ax1, ax2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(d / "equity.png", dpi=120)
    plt.close(fig)

    tbl = compare_table(results, bench, rf_daily)
    crisis = crisis_compare(results, bench)
    yearly = pd.DataFrame({k: M.yearly(v.returns) for k, v in results.items()})
    yearly[bench.name] = M.yearly(bench.loc[start:].dropna())
    md = [f"# 回测报告：{name}\n", "![净值](equity.png)\n", "## 汇总\n", tbl.to_markdown(), "\n## 危机窗口\n",
          crisis.to_markdown(), "\n## 分年收益\n", yearly.map(lambda x: f"{x:+.1%}").to_markdown()]
    (d / "report.md").write_text("\n".join(md), encoding="utf-8")
    return d


def print_report(name: str, results: dict[str, BacktestResult], bench: pd.Series, rf_daily: pd.Series) -> None:
    print(f"\n==== {name} ====")
    print(compare_table(results, bench, rf_daily).to_string())
    print("\n-- 危机窗口 --")
    print(crisis_compare(results, bench).to_string())
