"""加密货币截面因子：开发期（≤2019）研究脚本。

    uv run python -m quant.research.crypto_xs_run build   # 合并价格、存 storage（prices_crypto_xs 等）
    uv run python -m quant.research.crypto_xs_run dev     # 开发期网格 + 幸存者偏差估计
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from quant.config import ROOT
from quant.data import storage
from quant.research import crypto_xs as X

OUT = ROOT / "reports" / "research_crypto_xs"
DEV_END = pd.Timestamp("2019-12-31")
HOLD_START, HOLD_END = pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-20")

# Alpaca 今天可交易的币（2026-11-21 用 alpaca-py 查询，见 data/crypto_xs_raw/alpaca_crypto_assets.json）→ CMC slug
# 改名的币把前身也算上（MATIC→POL，MKR→SKY）。稳定币 USDC/USDT/USDG 与黄金代币 PAXG 不参与。
ALPACA_SLUGS = {
    "BTC": ["bitcoin"], "ETH": ["ethereum"], "XRP": ["xrp"], "LTC": ["litecoin"], "BCH": ["bitcoin-cash"],
    "ADA": ["cardano"], "DOGE": ["dogecoin"], "LINK": ["chainlink"], "BAT": ["basic-attention-token"],
    "XTZ": ["tezos"], "DOT": ["polkadot-new"], "SOL": ["solana"], "AVAX": ["avalanche"], "UNI": ["uniswap"],
    "AAVE": ["aave"], "FIL": ["filecoin"], "GRT": ["the-graph"], "CRV": ["curve-dao-token"],
    "SUSHI": ["sushiswap"], "YFI": ["yearn-finance"], "SHIB": ["shiba-inu"], "PEPE": ["pepe"],
    "BONK": ["bonk1"], "WIF": ["dogwifhat"], "ARB": ["arbitrum"], "LDO": ["lido-dao"],
    "ONDO": ["ondo-finance"], "RENDER": ["render", "render-token"], "POL": ["polygon-ecosystem-token", "polygon"],
    "SKY": ["sky", "maker"], "TRUMP": ["official-trump"], "HYPE": ["hyperliquid"],
}
ALPACA = {s for v in ALPACA_SLUGS.values() for s in v}


def build() -> None:
    from quant.research import crypto_xs_data as D
    D.build_snapshot_table()
    px, rank, diag = D.build_prices(max_rank=60)
    long = px.stack().rename("close").reset_index()
    long.columns = ["date", "slug", "close"]
    storage.save(long, "prices_crypto_xs")
    rl = rank.stack().rename("rank").reset_index()
    rl.columns = ["date", "slug", "rank"]
    storage.save(rl, "crypto_xs_rank")
    diag["start"] = diag.get("start").astype(str) if "start" in diag else None
    diag["end"] = diag.get("end").astype(str) if "end" in diag else None
    storage.save(diag.astype(str), "crypto_xs_diag")
    print(px.shape, rank.shape)
    print(diag["status"].str[:14].value_counts())


def load(end: pd.Timestamp | None = DEV_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读入并截断到 end（开发期默认 2019-12-31）。"""
    long = storage.load("prices_crypto_xs")
    px = long.pivot(index="date", columns="slug", values="close").sort_index()
    rl = storage.load("crypto_xs_rank")
    rank = rl.pivot(index="date", columns="slug", values="rank").sort_index()
    if end is not None:
        px, rank = px.loc[:end], rank.loc[:end]
    return px, rank


def dev_grid() -> dict[str, dict]:
    """开发期配置（按顺序登记；计数 k = 全部条目，含后来追加的）。"""
    g = {}
    for L in (7, 14, 28, 56, 84):                                     # 1–12 周动量
        g[f"mom_N20_L{L}_K5"] = dict(N=20, L=L, k=5, side="mom")
    g["rev_N20_L7_K5"] = dict(N=20, L=7, k=5, side="rev")             # 1 周反转
    g["mom_N50_L28_K5"] = dict(N=50, L=28, k=5, side="mom")
    g["rev_N50_L7_K5"] = dict(N=50, L=7, k=5, side="rev")
    g["mom_N20_L28_K3"] = dict(N=20, L=28, k=3, side="mom")
    g["mom_N20_L28_K5_iv"] = dict(N=20, L=28, k=5, side="mom", weight="iv")
    g["mom_N20_L28_K5_m"] = dict(N=20, L=28, k=5, side="mom", rebal_weeks=4)
    g["mom_N20_L28_K5_btcf"] = dict(N=20, L=28, k=5, side="mom", filter="btc_ma200")
    # —— 以下 4 个是看过前 12 个开发期结果后追加的（1 周动量最好，围绕它做稳健性），同样计入 k ——
    g["mom_N20_L7_K3"] = dict(N=20, L=7, k=3, side="mom")
    g["mom_N50_L7_K5"] = dict(N=50, L=7, k=5, side="mom")
    g["mom_N20_L7_K5_iv"] = dict(N=20, L=7, k=5, side="mom", weight="iv")
    g["mom_N20_L7_K5_btcf"] = dict(N=20, L=7, k=5, side="mom", filter="btc_ma200")
    return g


BENCH = {"EW_N20": dict(N=20, L=7, k=0, side="ew"), "EW_N50": dict(N=50, L=7, k=0, side="ew")}


def btc_bh(px: pd.DataFrame) -> pd.Series:
    b = px["bitcoin"].dropna()
    return (b / b.shift(1) - 1).dropna()


def btc_eth(px: pd.DataFrame, start) -> pd.Series:
    """BTC+ETH 等权，每周再平衡，不计成本（基准）。"""
    r = px[["bitcoin", "ethereum"]].pct_change().loc[start:].dropna()
    return r.mean(axis=1)


def run_cfg(px, rank, cfg, start, end, cost="tier", lag=0, dead_haircut=0.0):
    tw = X.target_weights(px, rank, cfg)
    tw = tw.loc[:end]
    cb = X.tiered_costs(tw, rank) if cost == "tier" else float(cost)
    res = X.simulate(tw, px, cb, lag=lag, start=start, end=end, dead_haircut=dead_haircut)
    return tw, res


def coverage(px: pd.DataFrame, rank: pd.DataFrame, N: int, L: int = 28) -> pd.DataFrame:
    """每周：前 N 中有日线价格（当天与 L 天前）的比例。"""
    rows = []
    for d in rank.index:
        if d not in px.index:
            continue
        names = X.pit_universe(px, rank, d, N, slots=True)
        have = [c for c in names if c in px.columns and pd.notna(px.at[d, c])]
        dl = d - pd.Timedelta(days=L)
        have_l = [c for c in have if px[c].loc[:dl].iloc[-3:].notna().any()]
        rows.append({"date": d, "n": len(names), "priced": len(have), "priced_L": len(have_l)})
    df = pd.DataFrame(rows).set_index("date")
    df["cov"] = df["priced"] / df["n"]
    return df


def missing_bias(px: pd.DataFrame, rank: pd.DataFrame, N: int = 20, start="2017-01-01") -> dict:
    """用 CMC 周快照自带的价格（只在前 20 名时有），比较"有日线"与"缺日线"的币下一周收益。

    缺日线的币若下周跌出前 20 就没有价格——这本身是坏结果，所以缺口组的估计是**偏乐观**的下限。
    """
    start = pd.Timestamp(start)
    snaps = pd.read_parquet(ROOT / "data" / "crypto_xs_raw" / "cmc_snapshots.parquet")
    cp = snaps.dropna(subset=["price"]).pivot_table(index="date", columns="slug", values="price")
    cp = cp.loc[: rank.index[-1]]
    nxt = cp.shift(-1) / cp - 1              # 诊断用（偏差估计），不进入任何信号
    out = {"priced": [], "missing": [], "missing_drop": 0, "missing_n": 0}
    for d in rank.index[:-1]:
        if d < start or d not in nxt.index:
            continue
        names = X.pit_universe(px, rank, d, N, slots=True)
        for c in names:
            if c not in nxt.columns:
                continue
            has = c in px.columns and d in px.index and pd.notna(px.at[d, c])
            v = nxt.at[d, c]
            if not has:
                out["missing_n"] += 1
                if pd.isna(v) and pd.notna(cp.at[d, c]):
                    out["missing_drop"] += 1
            if pd.notna(v):
                out["priced" if has else "missing"].append(v)
    return {"周均收益_有日线": round(float(np.mean(out["priced"])), 4) if out["priced"] else None,
            "周中位_有日线": round(float(np.median(out["priced"])), 4) if out["priced"] else None,
            "周均收益_缺日线(仍在前20)": round(float(np.mean(out["missing"])), 4) if out["missing"] else None,
            "周中位_缺日线": round(float(np.median(out["missing"])), 4) if out["missing"] else None,
            "缺日线币周数": out["missing_n"], "其中下周跌出前20无价": out["missing_drop"]}


def rerank(rank: pd.DataFrame, keep: set[str]) -> pd.DataFrame:
    r = rank[[c for c in rank.columns if c in keep]]
    return r.rank(axis=1, method="first")


def survivors() -> set[str]:
    """事后幸存者：2026-11-15 快照仍在前 200 名的币（只用于估计幸存者偏差，不进入任何策略）。"""
    rl = storage.load("crypto_xs_rank")
    last = rl["date"].max()
    return set(rl.loc[(rl["date"] == last) & rl["rank"].notna(), "slug"])


def survivor_bias(px, rank, start, names) -> dict:
    """同样的配置在三种币池上跑：当时前 N（含后来死掉的币）/ 只用事后幸存者重排 / 只用 Alpaca 今天的币重排。"""
    pools = {"PIT当时前N": rank, "事后幸存者重排": rerank(rank, survivors()), "Alpaca今天的币重排": rerank(rank, ALPACA)}
    btc = btc_bh(px).loc[start:DEV_END]
    out = {}
    for nm in names:
        cfg = {**BENCH, **dev_grid()}[nm]
        out[nm] = {}
        for pn, rk in pools.items():
            _, res = run_cfg(px, rk, cfg, start, DEV_END)
            out[nm][pn] = X.stats(res["ret"], btc)
    return out


def dev() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    px, rank = load(DEV_END)
    assert px.index.max() <= DEV_END and rank.index.max() <= DEV_END
    cov20, cov50 = coverage(px, rank, 20), coverage(px, rank, 50)
    cov_y = pd.DataFrame({"cov_N20": cov20["cov"].groupby(cov20.index.year).mean(),
                          "cov_N50": cov50["cov"].groupby(cov50.index.year).mean()}).round(3)
    print("覆盖率（前 N 中有日线价格的比例）\n", cov_y)
    start = pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2 else pd.Timestamp("2016-01-01")
    fname = "dev.json" if start == pd.Timestamp("2017-01-01") else f"dev_from{start.year}.json"
    btc = btc_bh(px).loc[start:DEV_END]
    res_all = {}
    rows = {}
    for name, cfg in {**BENCH, **dev_grid()}.items():
        _, res = run_cfg(px, rank, cfg, start, DEV_END)
        r = res["ret"]
        st = X.stats(r, btc, res)
        st["毛夏普"] = X.stats(res["gross"])["夏普"]
        for c in (15, 50):
            st[f"夏普_{c}bp"] = X.stats(run_cfg(px, rank, cfg, start, DEV_END, cost=c)[1]["ret"])["夏普"]
        st["夏普_lag1"] = X.stats(run_cfg(px, rank, cfg, start, DEV_END, lag=1)[1]["ret"])["夏普"]
        rows[name] = st
        res_all[name] = r
    rows["BTC_BH"] = X.stats(btc, btc)
    rows["BTC_ETH_EW"] = X.stats(btc_eth(px, start).loc[:DEV_END], btc)
    for name in list(dev_grid()):
        rows[name]["超额t_vs_EW_N20"] = round(X.excess_t(res_all[name], res_all["EW_N20"]), 2)
    tab = pd.DataFrame(rows).T
    pd.set_option("display.width", 250)
    print(tab)
    # 年度
    yr = pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in res_all.items()})
    yr["BTC_BH"] = (1 + btc).groupby(btc.index.year).prod() - 1
    print(yr.round(3).T)
    sb = survivor_bias(px, rank, start, ["EW_N20", "mom_N20_L7_K5", "mom_N20_L28_K5", "rev_N20_L7_K5",
                                         "mom_N20_L84_K5"])
    for k, v in sb.items():
        print(k, pd.DataFrame(v).T[["年化", "夏普", "回撤", "t"]].to_string())
    json.dump({"start": str(start.date()), "survivor_bias": sb, "coverage_by_year": cov_y.to_dict(), "table": tab.to_dict(orient="index"),
               "yearly": yr.round(4).to_dict(), "missing_bias_N20": missing_bias(px, rank, 20, start),
               "k": len(dev_grid()), "threshold_t": 2 + 0.1 * len(dev_grid())},
              open(OUT / fname, "w"), ensure_ascii=False, indent=1, default=str)
    print(json.load(open(OUT / fname))["missing_bias_N20"])



def dev_portfolio(names=("mom_N20_L7_K5_btcf", "mom_N20_L7_K5", "EW_N20"), start="2017-01-01") -> dict:
    """开发期（2017–2019）组合层面：core_hedge v1 90% + 本策略 10%，与 core_hedge 相关系数。"""
    from quant.backtest.data import load_panel
    from quant.backtest.engine import CostModel, run_backtest
    from quant.portfolio.core_hedge import weights
    from quant.research.crypto_xs_holdout import bstats, to_bdays
    p = load_panel(None, kind="etf")
    close = p.close.loc[:DEV_END]
    bt = run_backtest(weights(close), p.open.loc[:DEV_END], close, rf_annual_pct=p.rf_annual_pct,
                      costs=CostModel.from_settings(), start="2016-06-01")
    ch = bt.returns.loc[start:DEV_END]
    px, rank = load(DEV_END)
    rets = {n: run_cfg(px, rank, {**BENCH, **dev_grid()}[n], pd.Timestamp(start), DEV_END)[1]["ret"] for n in names}
    rets["BTC_BH"] = btc_bh(px).loc[start:DEV_END]
    out = {"core_hedge": bstats(ch), "core_hedge_2018": bstats(ch.loc["2018"])}
    for n, r in rets.items():
        rb = to_bdays(r, ch.index)
        mix = 0.9 * ch + 0.1 * rb
        out[n] = {"corr_core_hedge": round(float(np.corrcoef(ch, rb)[0, 1]), 3), "mix90_10": bstats(mix),
                  "mix90_10_2018": bstats(mix.loc["2018"])}
    (OUT / "dev_portfolio.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    {"build": build, "dev": dev, "devport": dev_portfolio}[sys.argv[1]]()
