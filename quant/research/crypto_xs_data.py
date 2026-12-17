"""加密货币截面研究的数据管道（免费、无需注册的来源）。

1. CoinMarketCap 每周历史快照页面 coinmarketcap.com/historical/YYYYMMDD/（robots.txt 允许，公开页面）：
   服务端渲染的前 200 名（按当时市值排名，包含后来消失的币）——前 20 名带价格/市值/成交额，21–200 名只有 slug。
   用途：当时的币池（纠正幸存者偏差），以及前 20 名的周度价格（兜底）。
2. CoinMetrics Community API：日度 PriceUSD（约 1100 个资产，偏向活下来的币）。
3. Binance 公共数据 data.binance.vision：日 K 线（含已下架交易对），USDT 对直接用，BTC 对 × BTCUSDT 折算。

    uv run python -m quant.research.crypto_xs_data snapshots   # 抓 CMC 周快照（约 710 页，限速 1 页/秒）
    uv run python -m quant.research.crypto_xs_data prices      # 拉 CoinMetrics + Binance 日线并合并
"""
from __future__ import annotations

import gzip
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from quant.config import ROOT

RAW = ROOT / "data" / "crypto_xs_raw"
SNAP_DIR = RAW / "cmc_snapshots"
FIRST_SNAPSHOT = "2013-04-28"
LAST_DATE = "2026-11-20"
UA = {"User-Agent": "quant-research-script/0.1 (python-requests)"}

# 稳定币 / 包装币 / 质押衍生品：不参与截面排序（不是独立风险资产）
STABLE_OR_WRAPPED = {
    "tether", "usd-coin", "binance-usd", "multi-collateral-dai", "dai", "trueusd", "paxos-standard", "usdp",
    "gemini-dollar", "husd", "first-digital-usd", "ethena-usde", "paypal-usd", "usdd", "stasis-euro",
    "single-collateral-dai", "nubits", "terrausd", "frax", "neutrino-usd", "pax-gold", "tether-gold",
    "usds", "ethena-staked-usde", "bitcoin-bep2", "wrapped-bitcoin", "steth", "lido-finance-wsteth",
    "weth", "wrapped-beacon-eth", "wrapped-eeth", "coinbase-wrapped-btc", "bitcoin-bep2", "btcb",
    "rocket-pool-eth", "binance-bitcoin", "wrapped-tron", "solv-protocol-solvbtc", "usd1", "blackrock-usd",
    "global-dollar", "ripple-usd", "falcon-usd", "usdtb", "susds", "bitget-wallet-usd", "leo-token-placeholder",
    "staked-ether", "wrapped-steth", "mantle-staked-ether", "jito-staked-sol", "kelp-dao-restaked-eth",
    "renzo-restaked-eth", "binance-staked-sol", "lombard-staked-btc", "wrapped-solana", "tbtc",
    "usdx", "bitusd", "nusd", "stableusd", "usdk", "digix-gold-token", "xaut", "eurc", "sky-dollar-usds",
}


def snapshot_dates(end: str = LAST_DATE) -> list[pd.Timestamp]:
    return list(pd.date_range(FIRST_SNAPSHOT, end, freq="7D"))


def _num(s: str) -> float:
    s = re.sub(r"<[^>]+>", "", s).replace("$", "").replace(",", "").strip()
    s = s.split(" ")[0]
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_snapshot(html: str, date: pd.Timestamp) -> pd.DataFrame:
    rows = re.findall(r'<tr class="[^"]*cmc-table-row.*?</tr>', html, re.S)
    out = []
    for r in rows:
        slug = re.search(r'href="/currencies/([^/"]+)/', r)
        if not slug:
            continue
        cells = re.findall(r"<td.*?</td>", r, re.S)
        nm = re.search(r'href="/currencies/[^/"]+/"[^>]*>([^<]+)</a>(?!.*href="/currencies/[^/"]+/"[^>]*>[^<]+</a>)', r, re.S)
        nm2 = re.search(r'title="([^"]+)" class="cmc-table__column-name--name', r)
        rec = {"date": date, "rank": len(out) + 1, "slug": slug.group(1),
               "name": (nm2.group(1) if nm2 else (nm.group(1) if nm else None))}
        if len(cells) >= 7 and "sort-by__price" in r:
            rec["symbol"] = re.sub(r"<[^>]+>", "", cells[2]).strip()
            rec["mcap"] = _num(cells[3])
            rec["price"] = _num(cells[4])
            rec["volume"] = _num(cells[6])
        out.append(rec)
    return pd.DataFrame(out)


def fetch_snapshots(dates=None, sleep: float = 1.0) -> None:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update(UA)
    for d in dates or snapshot_dates():
        f = SNAP_DIR / f"{d:%Y%m%d}.html.gz"
        if f.exists() and f.stat().st_size > 10_000:
            continue
        for attempt in range(4):
            try:
                r = s.get(f"https://coinmarketcap.com/historical/{d:%Y%m%d}/", timeout=40)
                if r.status_code == 200 and "cmc-table-row" in r.text:
                    f.write_bytes(gzip.compress(r.content))
                    break
                print(d.date(), "status", r.status_code, flush=True)
            except requests.RequestException as e:
                print(d.date(), "err", e, flush=True)
            time.sleep(5 * (attempt + 1))
        time.sleep(sleep)


def build_snapshot_table() -> pd.DataFrame:
    parts = []
    for f in sorted(SNAP_DIR.glob("*.html.gz")):
        d = pd.Timestamp(f.name[:8])
        parts.append(parse_snapshot(gzip.decompress(f.read_bytes()).decode("utf-8", "ignore"), d))
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(RAW / "cmc_snapshots.parquet", index=False)
    return df


# ---------------------------------------------------------------- CoinMetrics
CM = "https://community-api.coinmetrics.io/v4"


def cm_price_catalog() -> pd.DataFrame:
    d = json.loads((RAW / "cm_cat_price.json").read_text())["data"]
    rows = []
    for a in d:
        for m in a["metrics"]:
            for fr in m["frequencies"]:
                if fr["frequency"] == "1d":
                    rows.append((a["asset"], fr["min_time"][:10], fr["max_time"][:10]))
    return pd.DataFrame(rows, columns=["asset", "start", "end"])


def fetch_cm(assets: list[str]) -> pd.DataFrame:
    out = []
    s = requests.Session()
    for i in range(0, len(assets), 10):
        chunk = ",".join(assets[i:i + 10])
        url = (f"{CM}/timeseries/asset-metrics?assets={chunk}&metrics=PriceUSD&frequency=1d"
               f"&start_time=2010-01-01&end_time={LAST_DATE}&page_size=10000&ignore_unsupported_errors=true"
               f"&ignore_forbidden_errors=true")
        while url:
            for attempt in range(5):
                r = s.get(url, timeout=60)
                if r.status_code == 200:
                    break
                time.sleep(6 * (attempt + 1))
            j = r.json()
            out.extend(j.get("data", []))
            url = j.get("next_page_url")
            time.sleep(0.7)
        print("cm", i + 10, "/", len(assets), flush=True)
    df = pd.DataFrame(out)
    df["date"] = pd.to_datetime(df["time"].str[:10])
    df["price"] = pd.to_numeric(df["PriceUSD"], errors="coerce")
    return df[["asset", "date", "price"]]


# ---------------------------------------------------------------- Binance
BV = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BV_DL = "https://data.binance.vision"


def binance_symbols() -> list[str]:
    """data.binance.vision 上所有现货交易对（含已下架）。"""
    f = RAW / "binance_symbols.json"
    if f.exists():
        return json.loads(f.read_text())
    syms, marker = [], ""
    while True:
        r = requests.get(f"{BV}?prefix=data/spot/monthly/klines/&delimiter=/&marker={marker}", timeout=60)
        found = re.findall(r"<Prefix>data/spot/monthly/klines/([^/<]+)/</Prefix>", r.text)
        syms += found
        if "<IsTruncated>true" not in r.text or not found:
            break
        marker = f"data/spot/monthly/klines/{found[-1]}/"
    f.write_text(json.dumps(syms))
    return syms


def _binance_rest(pair: str) -> pd.DataFrame | None:
    """公共行情接口 data-api.binance.vision（只含仍在交易的交易对）。"""
    rows, start = [], 1483228800000
    while True:
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params={"symbol": pair, "interval": "1d", "limit": 1000, "startTime": start}, timeout=60)
        if r.status_code != 200:
            return None if not rows else _kl(rows)
        j = r.json()
        if not j:
            break
        rows += j
        if len(j) < 1000:
            break
        start = j[-1][0] + 86_400_000
        time.sleep(0.3)
    return _kl(rows) if rows else None


def _kl(rows) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime([x[0] for x in rows], unit="ms").normalize(),
                         "close": [float(x[4]) for x in rows], "quote_volume": [float(x[7]) for x in rows]}
                        ).drop_duplicates("date").sort_values("date")


def fetch_binance(pair: str) -> pd.DataFrame:
    """一个交易对的全部日 K 线（月度 zip 拼接）。返回 date, close, quote_volume。"""
    cache = RAW / "binance" / f"{pair}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    rest = _binance_rest(pair)
    if rest is not None:
        rest.to_parquet(cache, index=False)
        return rest
    r = requests.get(f"{BV}?prefix=data/spot/monthly/klines/{pair}/1d/", timeout=60)
    keys = [k for k in re.findall(r"<Key>([^<]+\.zip)</Key>", r.text)]
    frames = []
    for k in keys:
        for attempt in range(4):
            try:
                z = requests.get(f"{BV_DL}/{k}", timeout=60)
                if z.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        else:
            continue
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            raw = zf.read(zf.namelist()[0]).decode()
        frames.append(pd.read_csv(io.StringIO(raw), header=None))
    if not frames:
        df = pd.DataFrame(columns=["date", "close", "quote_volume"])
    else:
        k = pd.concat(frames)
        k = k[pd.to_numeric(k[0], errors="coerce").notna()]
        ot = pd.to_numeric(k[0])
        ot = np.where(ot > 1e14, ot // 1000, ot)   # 2025 起部分文件用微秒
        df = pd.DataFrame({"date": pd.to_datetime(ot, unit="ms").normalize(),
                           "close": pd.to_numeric(k[4]).values, "quote_volume": pd.to_numeric(k[7]).values})
        df = df.drop_duplicates("date").sort_values("date")
    df.to_parquet(cache, index=False)
    return df


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "snapshots"
    if cmd == "snapshots":
        fetch_snapshots()
        t = build_snapshot_table()
        print(t.groupby("date").size().describe())


# ---------------------------------------------------------------- 合并：slug -> 日线价格
def ranked_table(snaps: pd.DataFrame) -> pd.DataFrame:
    """剔除稳定币/包装币后按当时市值重新排名。"""
    s = snaps[~snaps["slug"].isin(STABLE_OR_WRAPPED)].copy()
    s = s[~s["symbol"].fillna("").str.upper().isin(STABLE_SYMBOLS)]
    s["rank_x"] = s.groupby("date")["rank"].rank(method="first")
    return s


STABLE_SYMBOLS = {"USDT", "USDC", "BUSD", "DAI", "TUSD", "PAX", "USDP", "GUSD", "HUSD", "FDUSD", "USDE", "PYUSD",
                  "USDD", "USNBT", "BITUSD", "UST", "USTC", "FRAX", "PAXG", "XAUT", "WBTC", "STETH", "WSTETH",
                  "WETH", "WBETH", "WEETH", "CBBTC", "BTCB", "USDS", "SUSDE", "USD1", "BUIDL", "USDTB", "RLUSD",
                  "USDF", "BSC-USD", "SUSDS", "EURC", "EURS", "LEO-PLACEHOLDER"}


def cmc_page_symbols(slugs: list[str]) -> dict[str, str]:
    """CMC 币种页面标题里的代码（"Bittensor price today, TAO to USD ..."），缓存到 cmc_page_symbols.json。"""
    f = RAW / "cmc_page_symbols.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    sess = requests.Session()
    sess.headers.update(UA)
    for i, slug in enumerate(slugs):
        if slug in cache:
            continue
        sym = ""
        try:
            r = sess.get(f"https://coinmarketcap.com/currencies/{slug}/", timeout=40)
            m = re.search(r"<title[^>]*>[^<]*? price today, ([^ ]+) to USD", r.text)
            sym = m.group(1) if m else ""
        except requests.RequestException:
            pass
        cache[slug] = sym
        if i % 20 == 0:
            f.write_text(json.dumps(cache, indent=0))
        time.sleep(1.0)
    f.write_text(json.dumps(cache, indent=0))
    return cache


def symbol_map(snaps: pd.DataFrame, slugs: list[str]) -> dict[str, list[str]]:
    """slug -> 候选代码（小写）：CMC 前 20 名行里的代码、CoinMetrics 名称匹配。"""
    ref = json.loads((RAW / "cm_ref_assets.json").read_text())["data"]
    by_name: dict[str, list[str]] = {}
    for a in ref:
        by_name.setdefault(str(a.get("full_name", "")).strip().lower(), []).append(a["asset"])
    sym = snaps.dropna(subset=["symbol"]).groupby("slug")["symbol"].agg(lambda x: x.mode().iloc[0])
    names = snaps.dropna(subset=["name"]).groupby("slug")["name"].agg(lambda x: x.mode().iloc[0])
    page = cmc_page_symbols([s for s in slugs if s not in sym.index])
    out = {}
    for s in slugs:
        c = []
        if s in sym.index:
            c.append(str(sym[s]).lower())
        elif page.get(s):
            c.append(page[s].lower())
        nm = str(names.get(s, "")).strip().lower()
        c += [x for x in by_name.get(nm, []) if "_" not in x]
        c += [x for x in by_name.get(s.replace("-", " "), []) if "_" not in x]
        out[s] = list(dict.fromkeys(c))
    return out


BINANCE_ALIAS = {"bch": ["BCC", "BCHABC", "BCH"], "vet": ["VEN", "VET"], "bsv": ["BCHSV", "BSV"], "pol": ["MATIC", "POL"],
                 "xlm": ["XLM"], "nano": ["XRB", "NANO"], "sky": ["MKR", "SKY"], "s": ["FTM", "S"], "miota": ["IOTA"], "iota": ["IOTA"]}


def _validate(series: pd.Series, ref: pd.Series) -> float | None:
    """两条价格序列在重叠日期上的 |log 比值| 中位数（无重叠返回 None）。"""
    df = pd.concat([series, ref], axis=1, join="inner").dropna()
    df = df[(df.iloc[:, 0] > 0) & (df.iloc[:, 1] > 0)]
    if len(df) < 3:
        return None
    return float(np.median(np.abs(np.log(df.iloc[:, 0] / df.iloc[:, 1]))))


def build_prices(max_rank: int = 60) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (px 日收盘宽表 slug 列, rank 周排名宽表, 覆盖/匹配诊断表)。"""
    snaps = pd.read_parquet(RAW / "cmc_snapshots.parquet")
    rt = ranked_table(snaps)
    rank = rt.pivot_table(index="date", columns="slug", values="rank_x", aggfunc="min")
    need = sorted(rank.columns[(rank.loc["2015-06-01":] <= max_rank).any()])
    smap = symbol_map(snaps, need)
    cm = pd.read_parquet(RAW / "cm_prices.parquet").pivot_table(index="date", columns="asset", values="price")
    bsyms = set(binance_symbols())
    btcusdt = fetch_binance("BTCUSDT").set_index("date")["close"]
    cmc_px = snaps.dropna(subset=["price"]).pivot_table(index="date", columns="slug", values="price")
    # CMC 周快照日期 D 与 CoinMetrics/Binance 的 D 日收盘（D+1 日 00:00 UTC）对齐，见 check_alignment()
    series, diag = {}, []
    for s in need:
        ref = cmc_px[s].dropna() if s in cmc_px.columns else pd.Series(dtype=float)
        first_seen = rank.index[rank[s].notna()].min()
        last_seen = rank.index[rank[s].notna()].max()
        need_days = pd.date_range(first_seen - pd.Timedelta(days=120), min(last_seen, pd.Timestamp(LAST_DATE)))
        cands = []
        for tk in smap.get(s, []):
            if tk in cm.columns:
                ser = cm[tk].dropna()
                v = _validate(ser[ser > 0], ref)
                cands.append(("cm:" + tk, ser))
                if (v is None or v <= 0.15) and ser.index.isin(need_days).sum() >= 0.97 * len(need_days):
                    break                      # CoinMetrics 已覆盖整个在榜期，不再拉 Binance
        else:
          for tk in smap.get(s, []):
            for b in BINANCE_ALIAS.get(tk, [tk.upper()]):
                if f"{b}USDT" in bsyms:
                    k = fetch_binance(f"{b}USDT").set_index("date")["close"]
                    cands.append((f"bn:{b}USDT", k))
                if f"{b}BTC" in bsyms and b != "BTC":
                    k = fetch_binance(f"{b}BTC").set_index("date")["close"]
                    cands.append((f"bn:{b}BTC", (k * btcusdt.reindex(k.index)).dropna()))
        good = []
        for nm, ser in cands:
            ser = ser[ser > 0]
            if ser.empty:
                continue
            v = _validate(ser, ref)
            if v is not None and v > 0.15:
                diag.append({"slug": s, "source": nm, "status": f"rejected_vs_cmc({v:.2f})"})
                continue
            if v is None and ser.index.min() < first_seen - pd.Timedelta(days=400):
                # 没有 CMC 价格可以核对，且比 CMC 首次进榜早一年以上：可能代码撞名，只保留进榜前 180 天起的部分
                ser = ser[ser.index >= first_seen - pd.Timedelta(days=180)]
                diag.append({"slug": s, "source": nm, "status": "truncated_possible_clash"})
                if ser.empty:
                    continue
            good.append((nm, ser, v))
        if not good:
            diag.append({"slug": s, "source": None, "status": "no_daily_price"})
            continue
        # 优先 CoinMetrics，其次 Binance USDT，再次 BTC 对折算；后者只补前者缺的日子
        order = sorted(good, key=lambda g: (0 if g[0].startswith("cm:") else 1 if g[0].endswith("USDT") else 2))
        # 已有 CMC 核对通过的源之间交叉核对；与第一源偏离过大的弃用
        base = order[0][1]
        merged = base.copy()
        for nm, ser, v in order[1:]:
            vv = _validate(ser, base)
            if vv is not None and vv > 0.15:
                diag.append({"slug": s, "source": nm, "status": f"rejected_vs_primary({vv:.2f})"})
                continue
            merged = merged.combine_first(ser)
        series[s] = merged.sort_index()
        diag.append({"slug": s, "source": "+".join(g[0] for g in order), "status": "ok",
                     "start": merged.index.min(), "end": merged.index.max()})
    px = pd.DataFrame(series).sort_index()
    px = px.loc[:LAST_DATE]
    return px, rank, pd.DataFrame(diag)


def check_alignment() -> pd.DataFrame:
    """CMC 快照 BTC 价格 vs CoinMetrics 日线（D-1 与 D 日），确定快照时点。"""
    snaps = pd.read_parquet(RAW / "cmc_snapshots.parquet")
    cm = pd.read_parquet(RAW / "cm_prices.parquet")
    b = cm[cm.asset == "btc"].set_index("date")["price"]
    c = snaps[snaps.slug == "bitcoin"].set_index("date")["price"]
    out = {}
    for lag in (-1, 0, 1):
        x = b.copy()
        x.index = x.index - pd.Timedelta(days=lag)
        out[lag] = float(np.median(np.abs(np.log(c / x.reindex(c.index)).dropna())))
    return pd.Series(out, name="median|log ratio| (CM date = D+lag)")
