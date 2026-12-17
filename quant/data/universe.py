"""标普 500 历史成分股（按时点），用来消除幸存者偏差。

数据源：
- fja05680/sp500：1996 年起每次成分变动后的完整名单（"Updated" 版本已把代码换成最新代码）
- 维基百科当前成分表：补上数据集最后更新日之后的名单，同时提供 GICS 行业
"""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from quant.data import storage

log = logging.getLogger(__name__)

HIST_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
            "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HEADERS = {"User-Agent": "Mozilla/5.0 (quant research script)"}

# ---------------------------------------------------------------------------
# 旧代码 -> 当前 Yahoo 代码（同一家公司/同一法律实体改名或换代码）。
# fja05680 的 "Updated" 文件并没有把所有改名都换成最新代码，于是同一家公司被拆成两段成员期，
# 旧代码那段在 Yahoo 上下载不到（或者下到的是后来占用这个代码的另一家公司）。
# 约定：成员区间一律改写成【新代码】，行情也只按新代码存一份。
# 每一条都核对过：新代码在 Yahoo 的历史覆盖旧成员期，且历史价格与旧公司一致
# （例如 GEN 2018 年末 18.90 = Symantec，LIN 2017 年末 154.68 = Praxair）。
# 新代码已退市/Yahoo 不再提供的（CTRA、DAY、WBD、PSKY）也照样映射，保证身份一致，只是仍然缺数据。
# 刻意不映射：CHK->EXE（破产重组后是新上市，Yahoo 只有 2021 年起的数据）、WRK->SW（新实体）、
#            KRFT->KHC（亨氏是存续方）、DDR->SITC（Yahoo 的 SITC 早期价格被分拆调整严重扭曲）。
SYMBOL_MAP: dict[str, str] = {
    "ABC": "COR",     # AmerisourceBergen -> Cencora (2023)
    "ADS": "BFH",     # Alliance Data -> Bread Financial (2022)
    "ANTM": "ELV",    # Anthem -> Elevance Health (2022)
    "ARNC": "HWM",    # Arconic Inc.（原 Alcoa Inc.）-> Howmet Aerospace (2020)；Yahoo 只有 2016-11 起
    "BHGE": "BKR",    # Baker Hughes, a GE company -> Baker Hughes (2019)
    "BK": "BNY",      # Bank of New York Mellon -> BNY
    "BBT": "TFC",     # BB&T（存续方）+ SunTrust -> Truist (2019)；现在 Yahoo 的 BBT 是别的标的
    "BLL": "BALL",    # Ball Corp (2022)
    "CBS": "PSKY",    # CBS -> ViacomCBS (VIAC) -> Paramount (PARA) -> Paramount Skydance (PSKY)
    "VIAC": "PSKY",
    "PARA": "PSKY",   # 现在 Yahoo 的 PARA 是另一只低价股
    "CDAY": "DAY",    # Ceridian -> Dayforce (2024)
    "COG": "CTRA",    # Cabot Oil & Gas -> Coterra (2021)
    "CTL": "LUMN",    # CenturyLink -> Lumen (2020)
    "DISCA": "WBD",   # Discovery 是 Warner Bros. Discovery 的存续方（DISCK 为另一类股，不映射）
    "DWDP": "DD",     # DowDuPont -> DuPont (2019)
    "FB": "META",     # Facebook -> Meta (2022)；现在 Yahoo 的 FB 是别的标的
    "FBHS": "FBIN",   # Fortune Brands Home & Security -> Fortune Brands Innovations (2022)
    "FI": "FISV",     # Fiserv: FISV -> FI (2023) -> FISV (2025)
    "FII": "FHI",     # Federated Investors -> Federated Hermes (2020)
    "FLT": "CPAY",    # FleetCor -> Corpay (2024)
    "GPS": "GAP",     # Gap Inc. (2024)
    "HCP": "DOC",     # HCP -> Healthpeak (PEAK, 2019) -> DOC (2024)
    "PEAK": "DOC",
    "HFC": "DINO",    # HollyFrontier -> HF Sinclair (2022)
    "HRS": "LHX",     # Harris（存续方）-> L3Harris (2019)
    "JEC": "J",       # Jacobs Engineering -> Jacobs (2019)
    "KORS": "CPRI",   # Michael Kors -> Capri Holdings (2018)
    "LB": "BBWI",     # L Brands -> Bath & Body Works (2021)；现在 Yahoo 的 LB 是 LandBridge
    "MMC": "MRSH",    # Marsh & McLennan -> MRSH (2026)
    "MYL": "VTRS",    # Mylan -> Viatris (2020)，Yahoo 沿用 Mylan 历史
    "NLOK": "GEN",    # Symantec (SYMC) -> NortonLifeLock (NLOK, 2019) -> Gen Digital (GEN, 2022)
    "SYMC": "GEN",
    "PKI": "RVTY",    # PerkinElmer -> Revvity (2023)
    "PX": "LIN",      # Praxair -> Linde plc (2018)，Yahoo 沿用 Praxair 历史
    "RE": "EG",       # Everest Re -> Everest Group (2023)
    "TMK": "GL",      # Torchmark -> Globe Life (2019)
    "UTX": "RTX",     # United Technologies（存续方）-> Raytheon Technologies -> RTX (2020)
    "WLTW": "WTW",    # Willis Towers Watson (2022)
    "WYND": "TNL",    # Wyndham Worldwide (WYN) -> Wyndham Destinations (WYND) -> Travel + Leisure (TNL)
}

# 按日期生效的映射 (旧代码, 新代码, 截止日[不含])：同一个代码在不同时期属于不同公司。
#   IR：2020-03-03 之前是 Ingersoll-Rand plc（现 Trane Technologies, TT）；之后是原 Gardner Denver
#       （Ingersoll Rand Inc.）。fja 数据把两者连成了一段 IR。
#   TT：2008-06 之前是 Trane Inc.（原 American Standard, ASD），被 Ingersoll-Rand 收购，Yahoo 不再提供。
DATED_SYMBOL_MAP: list[tuple[str, str, str]] = [
    ("TT", "ASD", "2008-06-07"),
    ("IR", "TT", "2020-03-03"),
]


def yf_symbol(t: str) -> str:
    """BF.B -> BF-B（Yahoo 的写法）。"""
    return t.strip().replace(".", "-")


def map_symbol(t: str, date=None) -> str:
    """把（某个日期的）成分代码换成当前 Yahoo 代码。DATED 规则优先，且不与 SYMBOL_MAP 串联，
    避免 TT->ASD 之后又被 IR->TT 之类的规则二次改写。"""
    if date is not None:
        d = pd.Timestamp(date)
        for old, new, until in DATED_SYMBOL_MAP:
            if t == old and d < pd.Timestamp(until):
                return new
    seen = set()
    while t in SYMBOL_MAP and t not in seen:  # 支持链式改名（防环）
        seen.add(t)
        t = SYMBOL_MAP[t]
    return t


def apply_symbol_map(snaps: pd.DataFrame) -> pd.DataFrame:
    """对每个快照应用 map_symbol，去重排序。"""
    out = snaps.copy()
    out["tickers"] = [sorted({map_symbol(t, d) for t in ts}) for d, ts in zip(out["date"], out["tickers"])]
    return out


def fetch_snapshots() -> pd.DataFrame:
    """返回 (date, tickers:list[str])，每行是一次成分变动后的完整名单。"""
    r = requests.get(HIST_URL, headers=HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["date"] = pd.to_datetime(df["date"])
    df["tickers"] = df["tickers"].str.split(",").apply(lambda xs: sorted({yf_symbol(x) for x in xs if x}))
    return df.sort_values("date").reset_index(drop=True)


def fetch_current() -> pd.DataFrame:
    """维基百科当前成分 + 行业。"""
    r = requests.get(WIKI_URL, headers=HEADERS, timeout=60)
    r.raise_for_status()
    t = pd.read_html(io.StringIO(r.text))[0]
    out = pd.DataFrame({
        "ticker": t["Symbol"].map(yf_symbol),
        "name": t["Security"],
        "sector": t["GICS Sector"],
        "sub_industry": t["GICS Sub-Industry"],
        "cik": t["CIK"],
        "date_added": pd.to_datetime(t["Date added"], errors="coerce"),
    })
    return out


def snapshots_to_intervals(snaps: pd.DataFrame) -> pd.DataFrame:
    """把逐次快照转成成员区间 (ticker, start, end)，end 为不含当天的结束日，NaT 表示至今。"""
    rows = []
    open_since: dict[str, pd.Timestamp] = {}
    for date, tickers in zip(snaps["date"], snaps["tickers"]):
        cur = set(tickers)
        for t in list(open_since):
            if t not in cur:
                rows.append((t, open_since.pop(t), date))
        for t in cur:
            open_since.setdefault(t, date)
    for t, s in open_since.items():
        rows.append((t, s, pd.NaT))
    return pd.DataFrame(rows, columns=["ticker", "start", "end"]).sort_values(["ticker", "start"]).reset_index(drop=True)


def members_on(intervals: pd.DataFrame, date) -> list[str]:
    d = pd.Timestamp(date)
    m = (intervals["start"] <= d) & (intervals["end"].isna() | (intervals["end"] > d))
    return sorted(intervals.loc[m, "ticker"].unique())


def membership_mask(intervals: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """返回 日期 × 股票 的布尔矩阵：当天是否是指数成分。"""
    tickers = sorted(intervals["ticker"].unique())
    mask = pd.DataFrame(False, index=dates, columns=tickers)
    for t, s, e in intervals.itertuples(index=False):
        sel = (dates >= s) if pd.isna(e) else ((dates >= s) & (dates < e))
        mask.loc[sel, t] = True
    return mask


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    snaps = apply_symbol_map(fetch_snapshots())
    current = fetch_current()
    current["ticker"] = current["ticker"].map(map_symbol)
    last = snaps["date"].max()
    cur_set = sorted(current["ticker"])
    if set(cur_set) != set(snaps["tickers"].iloc[-1]):
        # 数据集最后更新之后又有变动：用今天的维基名单补一个快照
        snaps = pd.concat([snaps, pd.DataFrame({"date": [pd.Timestamp.today().normalize()],
                                                "tickers": [cur_set]})], ignore_index=True)
        log.info("数据集截至 %s，已用维基百科当前名单补齐", last.date())
    intervals = snapshots_to_intervals(snaps)
    storage.save(intervals, "sp500_intervals")
    storage.save(current, "sp500_current_info")
    log.info("成分区间 %d 条，涉及 %d 只股票", len(intervals), intervals["ticker"].nunique())
    return intervals, current


def tickers_since(intervals: pd.DataFrame, start) -> list[str]:
    s = pd.Timestamp(start)
    m = intervals["end"].isna() | (intervals["end"] > s)
    return sorted(intervals.loc[m, "ticker"].unique())
