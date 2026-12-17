"""历史新闻匿名化：公司名 / 代码 / 人名 / 具体日期 → 占位符，保留行业词和事件内容。

为什么：给历史新闻打分时，大模型可能认出"这是 2020 年 3 月某公司的某事件"，进而回忆起之后股价怎么走
（未来函数）。把能定位事件的标识去掉，只留"某半导体公司上调全年指引"这种事件本身的信息。

规则（尽量做、不追求完美，局限见 PLAN 的 P5 说明）：
- 文章 symbols 里的代码按出现顺序编号为 Company A、Company B…；文中出现的其他标普 500 公司名也依次编号。
  ETF/指数代码（SPY、XLK…）不是公司，不编号也不替换。
- 公司名变体：去掉 Inc./Corp./Corporation/Co./Company/Holdings/Group/plc/Ltd./N.V./S.A./(Class A)/The 等后缀。
  像 Target、Ball、Visa 这种普通英文单词，只在该公司本身在 symbols 里时才替换，并避开 "price target" 之类搭配。
- 代码：(NASDAQ:AAPL)、NYSE: AAPL、$AAPL 一律替换；裸写的 AAPL 只替换本文 symbols 里的、且不是常见大写单词的。
- 人名：职位 + 人名（"CEO Tim Cook"、"Tim Cook, CEO"、"analyst Jane Doe"）→ "the company's CEO" / "an analyst"；
  Mr./Ms./Dr. + 姓 → "the executive"。
- 日期：完整日期 → [DATE]；年份 → [YEAR]（"Q3 2019" → "Q3 [YEAR]"，"fiscal 2020" → "fiscal [YEAR]"）。
"""
from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from functools import lru_cache

# 公司名后缀（反复剥离，大小写不敏感）
_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:Inc|Incorporated|Corp|Corporation|Co|Company|Companies|Holdings?|Group|plc|PLC|Ltd|Limited|"
    r"N\.?V|S\.?A|SE|AG|LP|L\.P|LLC|Trust|Bancorp|& Co|and Company)\.?)$",
    re.IGNORECASE,
)
_PAREN_RE = re.compile(r"\s*\([^)]*\)")

# 本身是普通英文单词的公司短名：只有该公司在 symbols 里时才替换
AMBIGUOUS_NAMES = {
    # 国家/地区泛称：曾把 "U.S. Navy" 里的 "U.S." 当成 U.S. Bancorp（2026-11-21 新闻快报中发现）
    "u.s.", "us", "u.s", "usa", "america", "u.k.", "uk", "china", "japan", "europe",
    "target", "ball", "visa", "gap", "match", "block", "fox", "news", "southern", "progressive", "general",
    "oracle", "best", "public", "first", "american", "united", "global", "digital", "republic", "realty",
    "equity", "edison", "consolidated", "discover", "progress", "align", "regions", "citizens", "carrier",
    "ross", "baker", "dover", "snap", "zoom", "square", "booking", "mosaic", "franklin", "ford", "state street",
    "corning", "monster", "waters", "wells", "lilly", "citi",
}
# 新闻里常见的公司简称/旧名（标普名单里没有的写法）
ALIASES: dict[str, list[str]] = {
    "GOOGL": ["Google", "Alphabet"], "GOOG": ["Google", "Alphabet"], "META": ["Facebook", "Meta Platforms"],
    "BRK-B": ["Berkshire"], "JPM": ["JPMorgan", "J.P. Morgan", "JP Morgan"], "GS": ["Goldman"],
    "BAC": ["BofA", "Bank of America"], "WFC": ["Wells Fargo"], "C": ["Citi", "Citigroup", "Citibank"],
    "KO": ["Coca-Cola", "Coke"], "PEP": ["Pepsi"], "DIS": ["Disney"], "WMT": ["Wal-Mart"], "XOM": ["Exxon"],
    "T": ["AT&T"], "PG": ["P&G", "Procter & Gamble"], "JNJ": ["J&J"], "UNH": ["UnitedHealth"],
    "LLY": ["Eli Lilly", "Lilly"], "NVDA": ["Nvidia", "NVIDIA"], "TSLA": ["Tesla"], "AMZN": ["Amazon"],
    "MSFT": ["Microsoft"], "AAPL": ["Apple"], "BA": ["Boeing"], "MCD": ["McDonald's"], "HD": ["Home Depot"],
    "CVS": ["CVS Health"], "MMM": ["3M"], "IBM": ["IBM"], "GE": ["General Electric", "GE"],
}
_LABEL_SUFFIX = re.compile(r"(Company [A-Z]{1,2})(?:,?\s+(?:Inc|Incorporated|Corp|Corporation|Co|Company|Holdings|"
                           r"Group|plc|PLC|Ltd|Limited|LLC|N\.V|S\.A)\b\.?)+")

# 裸写代码时不替换的常见大写词（防止把 "IT"、"ON"、"ALL" 当代码）
COMMON_CAPS = {
    "A", "I", "IT", "ON", "ALL", "ARE", "NOW", "SO", "KEY", "LOW", "HAS", "CAN", "BIG", "CEO", "CFO", "USA", "US",
    "AI", "EV", "EPS", "GDP", "FDA", "SEC", "FED", "ETF", "IPO", "Q1", "Q2", "Q3", "Q4", "PT", "UK", "EU", "NYSE",
    "AM", "PM", "OR", "AN", "BE", "GO", "BY", "AT", "TO", "IN", "OF", "UP", "NO", "DO", "IS", "ED", "HE", "WELL",
    "CAT", "MAR", "TECH", "FAST", "LIN", "MAS", "HAL", "DAY", "CARR", "PAYX", "PEAK", "TRUE", "FOR", "OUT", "NEW",
    "ONE", "BIO", "CARE", "LIFE", "WAT", "COO", "CTO", "GE", "GM", "HP", "IBM", "ESG", "M", "C", "D", "F", "K",
    "L", "O", "T", "V", "X", "J", "SPAC", "COVID", "OTC", "API",
}
EXCHANGES = r"(?:NASDAQ|Nasdaq|NYSE|NYSEARCA|NYSEAMERICAN|NYSEAmerican|NYSE ?American|NYSE ?Arca|AMEX|BATS|CBOE|OTC|OTCQX|OTCQB|OTCMKTS|TSX|TSXV|LSE)"
TICKER_TOKEN = r"[A-Z]{1,5}(?:[.\-][A-Z])?"

# 职位 -> (替换用的称呼, 是否属于公司内部职位)
ROLES = {
    "ceo": ("CEO", True), "chief executive officer": ("CEO", True), "chief executive": ("CEO", True),
    "cfo": ("CFO", True), "chief financial officer": ("CFO", True), "coo": ("COO", True),
    "chief operating officer": ("COO", True), "cto": ("CTO", True), "chief technology officer": ("CTO", True),
    "founder": ("founder", True), "co-founder": ("founder", True), "executive chairman": ("chairman", True),
    "board member": ("director", True), "director": ("director", True),
    # 下面这些也常指政府/美联储官员（President Trump、Fed Chair Powell），只去掉人名、保留职位
    "chairman": ("chairman", False), "chairwoman": ("chairman", False), "chair": ("chair", False),
    "president": ("president", False), "secretary": ("secretary", False), "governor": ("governor", False),
    "senator": ("senator", False), "minister": ("minister", False),
}
_ROLE_ALT = "|".join(sorted((re.escape(r) for r in ROLES), key=len, reverse=True))
_WORD = r"(?:[A-Z][a-zA-Z'\-]+|[A-Z]\.)"
_ROLE_BEFORE = re.compile(rf"(?<![A-Za-z])(?P<role>(?i:{_ROLE_ALT}))\s+(?P<name>{_WORD}(?:\s+{_WORD}){{0,2}})")
_ROLE_AFTER = re.compile(rf"(?P<name>{_WORD}(?:\s+{_WORD}){{1,2}}),\s+(?:the\s+)?(?:company's\s+)?(?P<role>(?i:{_ROLE_ALT}))\b")
_ANALYST = re.compile(rf"(?<![A-Za-z])(?P<role>[Aa]nalyst|[Ss]trategist|[Ee]conomist)s?\s+(?P<name>{_WORD}(?:\s+{_WORD}){{1,2}})")
_HONORIFIC = re.compile(r"\b(?:Mr|Mrs|Ms|Dr)\.?\s+[A-Z][a-zA-Z'\-]+\b")
# 标题里首字母大写的普通词，遇到就认为人名到此为止
NAME_STOP = {
    "says", "said", "sees", "expects", "is", "was", "will", "to", "on", "in", "and", "at", "of", "for", "the",
    "sells", "buys", "talks", "discusses", "steps", "resigns", "joins", "out", "down", "up", "as", "after",
    "ratings", "rating", "estimates", "estimate", "upgrades", "downgrades", "coverage", "note", "notes", "day",
    "call", "calls", "price", "target", "remains", "stays", "turns", "has", "had", "says,", "with", "from",
    "company", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "tells", "warns",
    "touts", "highlights", "comments", "interview", "letter", "pay", "compensation", "succession", "search",
    "change", "transition", "departure", "exit", "appointment", "named", "appointed", "hired", "retires", "speaks",
    "a", "an", "fed", "federal", "reserve", "u.s.", "us", "china", "inc", "corp",
    # 标题里紧跟人名的常见动词
    "announces", "unveils", "reports", "launches", "files", "plans", "wants", "urges", "slams", "signs",
    "threatens", "imposes", "raises", "cuts", "lowers", "hikes", "boosts", "acquires", "agrees", "rejects",
    "approves", "denies", "confirms", "outlines", "pushes", "defends", "criticizes", "blasts", "praises",
    "considers", "weighs", "eyes", "nominates", "picks", "names", "hits", "predicts", "believes", "thinks",
    "asks", "meets", "visits", "delays", "extends", "ends", "starts", "responds", "reiterates", "maintains",
    "upgrades", "downgrades", "initiates", "reaffirms", "doubles", "takes", "makes", "gets", "gives", "goes",
    "leaves", "quits", "returns", "testifies", "speech", "remarks", "statement", "could", "would", "may",
    "might", "should", "not", "won't", "can't", "isn't", "doesn't", "vs", "vs.", "amid", "over", "about",
}
_PERSON_LOOKS_LIKE_LABEL = re.compile(r"^Company\b")
_MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
           r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
_DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b"),                                   # 2020-03-15
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),                                 # 03/15/2020
    re.compile(rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}}\b"),  # March 15, 2020
    re.compile(rf"\b\d{{1,2}}\s+{_MONTHS}\s+(?:19|20)\d{{2}}\b"),               # 15 March 2020
    re.compile(rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?!\s*(?:%|percent|million|billion))"),  # March 15
    re.compile(rf"\b{_MONTHS}\s+(?:19|20)\d{{2}}\b"),                           # March 2020
]
# 年份（1990–2039），避开金额/数量（$2020、2,020、2020 shares 不太常见，接受少量误伤）
_YEAR = re.compile(r"(?<![\$\d,.])\b(?:199\d|20[0-3]\d)\b(?![,.]\d)")
_FY = re.compile(r"\b(FY|fy)\s?'?(\d{2,4})\b")


def company_label(i: int) -> str:
    """0 -> Company A … 25 -> Company Z，26 -> Company AA …"""
    letters = string.ascii_uppercase
    s, n = "", i
    while True:
        s = letters[n % 26] + s
        n = n // 26 - 1
        if n < 0:
            break
    return f"Company {s}"


def name_variants(name: str) -> list[str]:
    """标普公司名 → 文本里可能出现的写法，从长到短。"""
    if not name:
        return []
    out = set()
    base = name.replace("–", "-").replace("—", "-").strip()
    for n in {name.strip(), base}:
        out.add(n)
        n2 = _PAREN_RE.sub("", n).strip()
        out.add(n2)
        cur = n2
        for _ in range(4):
            nxt = _SUFFIX_RE.sub("", cur).strip().rstrip(",").strip()
            if nxt == cur:
                break
            cur = nxt
            out.add(cur)
        if cur.lower().startswith("the "):
            out.add(cur[4:])
        if cur.endswith("'s") and len(cur) > 4:
            out.add(cur)  # Lowe's / McDonald's 保留撇号写法
    out = {v for v in out if len(v) >= 2}
    return sorted(out, key=len, reverse=True)


@dataclass
class Anonymized:
    headline: str
    summary: str
    label_to_ticker: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"Headline: {self.headline}\nSummary: {self.summary}".strip()


class Anonymizer:
    """name_map: ticker -> 公司名（data/sp500_current_info.parquet 的 ticker, name）。
    non_company：ETF/指数代码，不当作公司处理。"""

    def __init__(self, name_map: dict[str, str], non_company: set[str] | None = None,
                 extra_names: dict[str, list[str]] | None = None, global_tickers: set[str] | None = None):
        self.name_map = {k.upper(): v for k, v in name_map.items()}
        self.non_company = {s.upper() for s in (non_company or set())}
        self.variants: dict[str, list[str]] = {t: name_variants(n) for t, n in self.name_map.items()}
        aliases = {**ALIASES, **(extra_names or {})}
        for t, extra in aliases.items():
            self.variants.setdefault(t.upper(), [])
            self.variants[t.upper()] = sorted(set(self.variants[t.upper()]) | set(extra), key=len, reverse=True)
        # 全局扫描用：变体 -> ticker（只用不模糊的名字，避免普通单词误伤）
        self._global: list[tuple[re.Pattern, str]] = []
        # 全文扫描"其他公司"只用 global_tickers（默认全部）；补充的 SEC 名录只用于本文标记的公司，否则太慢
        gset = {g.upper() for g in global_tickers} if global_tickers is not None else None
        for t, vs in self.variants.items():
            if gset is not None and t not in gset:
                continue
            for v in vs:
                if v.lower() in AMBIGUOUS_NAMES or (len(v) < 4 and not any(ch.isdigit() for ch in v)):
                    continue
                self._global.append((self._name_pattern(v), t))
        self._global.sort(key=lambda x: len(x[0].pattern), reverse=True)

    @staticmethod
    @lru_cache(maxsize=20000)
    def _name_pattern(v: str, guard_price: bool = False) -> re.Pattern:
        lead = r"(?<![A-Za-z0-9])"
        if guard_price:  # "price target"、"Price Target"、"PT" 之类不当公司名
            lead += r"(?<![Pp]rice )(?<!PRICE )"
        return re.compile(lead + re.escape(v) + r"(?![A-Za-z0-9])")

    # ------------------------------------------------------------------
    def anonymize(self, headline: str, summary: str, symbols: list[str] | None) -> Anonymized:
        syms = [s.upper().replace(".", "-") for s in (symbols or [])]
        company_syms = [s for s in dict.fromkeys(syms) if s not in self.non_company]
        labels: dict[str, str] = {}

        def label_for(ticker: str) -> str:
            t = ticker.upper().replace(".", "-")
            if t not in labels:
                labels[t] = company_label(len(labels))
            return labels[t]

        # 只给正文里真正出现的公司分配占位符：新闻标记了但正文没提到的公司不打分
        # （否则模型会看到一个找不到的 "Company X"，校准时发现过这类问题）。
        # 先试扫描找出出现的公司，再按 symbols 顺序分配字母，保证标签稳定。
        found: list[str] = []

        def probe(ticker: str) -> str:
            found.append(ticker.upper().replace(".", "-"))
            return "\x00"

        for t0 in (headline or "", summary or ""):
            self._replace_names(self._replace_tickers(t0, set(company_syms), probe), company_syms, probe)
        for s in company_syms:
            if s in found:
                label_for(s)

        texts = [headline or "", summary or ""]
        texts = [self._replace_tickers(t, set(company_syms), label_for) for t in texts]
        texts = [self._replace_names(t, company_syms, label_for) for t in texts]
        texts = [_LABEL_SUFFIX.sub(r"\1", t) for t in texts]
        texts = [self._replace_people(t) for t in texts]
        texts = [self._replace_dates(t) for t in texts]
        texts = [re.sub(r"\s{2,}", " ", t).strip() for t in texts]
        return Anonymized(texts[0], texts[1], {v: k for k, v in labels.items()})

    # ------------------------------------------------------------------
    def _replace_tickers(self, text: str, article_syms: set[str], label_for) -> str:
        def repl_exch(m):
            t = m.group("t").replace(".", "-")
            return f"({label_for(t)})" if m.group(0).startswith("(") else label_for(t)

        text = re.sub(rf"\(\s*{EXCHANGES}\s*:\s*(?P<t>{TICKER_TOKEN})\s*\)", repl_exch, text)
        text = re.sub(rf"\b{EXCHANGES}\s*:\s*(?P<t>{TICKER_TOKEN})\b", repl_exch, text)

        def repl_cash(m):
            t = m.group("t").replace(".", "-")
            return m.group(0) if t in self.non_company else label_for(t)

        text = re.sub(rf"\$(?P<t>{TICKER_TOKEN})\b", repl_cash, text)
        for t in sorted(article_syms, key=len, reverse=True):
            if t in COMMON_CAPS or len(t) < 2:
                continue
            for form in {t, t.replace("-", ".")}:
                # 用函数做替换：只有真的匹配到才分配占位符（之前会提前分配，导致未出现的公司也有标签）
                text = re.sub(rf"(?<![A-Za-z0-9$]){re.escape(form)}(?![A-Za-z0-9])", lambda m, t=t: label_for(t), text)
        return text

    def _replace_names(self, text: str, article_syms: list[str], label_for) -> str:
        # 1) 本文 symbols 里的公司：包括模糊短名（带 "price target" 保护）
        for t in article_syms:
            for v in self.variants.get(t, []):
                amb = v.lower() in AMBIGUOUS_NAMES
                if amb and not v[0].isupper():
                    continue
                pat = self._name_pattern(v, guard_price=amb)
                text = pat.sub(lambda m, t=t: label_for(t), text)
                if v.upper() != v and len(v) >= 4:
                    text = self._name_pattern(v.upper(), guard_price=amb).sub(lambda m, t=t: label_for(t), text)
        # 2) 其他标普公司（只用不模糊的名字）
        for pat, t in self._global:
            if pat.search(text):
                text = pat.sub(label_for(t), text)
        return text

    @staticmethod
    def _trim_name(name: str) -> str:
        """把人名截断到第一个"普通词"之前；返回空串表示这不是人名。"""
        words = name.split()
        out = []
        for w in words:
            if w.lower().strip(",") in NAME_STOP:
                break
            out.append(w)
        return " ".join(out)

    @classmethod
    def _replace_people(cls, text: str) -> str:
        def prefixed(m) -> bool:  # 前面紧挨着一个词（"Company A CEO ..."、"Fed Chair ..."）
            pre = text_ref[0][:m.start()].rstrip()
            return bool(pre) and (pre[-1].isalnum() or pre[-1] == "'")

        def role_text(m, raw_role: str) -> str:
            title, internal = ROLES.get(raw_role.lower(), (raw_role, True))
            if prefixed(m) or not internal:
                return raw_role if not internal else title
            return f"the company's {title}"

        def before(m):
            name = cls._trim_name(m.group("name"))
            if not name or _PERSON_LOOKS_LIKE_LABEL.match(name):
                return m.group(0)
            rest = m.group("name")[len(name):]
            return role_text(m, m.group("role")) + rest

        def after(m):
            name = cls._trim_name(m.group("name"))
            if name != m.group("name") or _PERSON_LOOKS_LIKE_LABEL.match(name):
                return m.group(0)
            title, internal = ROLES.get(m.group("role").lower(), (m.group("role"), True))
            return f"the company's {title}" if internal else f"the {title}"

        def analyst(m):
            name = cls._trim_name(m.group("name"))
            if len(name.split()) < 2:
                return m.group(0)
            rest = m.group("name")[len(name):]
            role = m.group("role").lower()
            return (role if prefixed(m) else f"an {role}" if role[0] in "ae" else f"a {role}") + rest

        text_ref = [text]
        for pat, fn in ((_ROLE_AFTER, after), (_ROLE_BEFORE, before), (_ANALYST, analyst)):
            text_ref[0] = pat.sub(fn, text_ref[0])
        return _HONORIFIC.sub("the executive", text_ref[0])

    @staticmethod
    def _replace_dates(text: str) -> str:
        for p in _DATE_PATTERNS:
            text = p.sub("[DATE]", text)
        text = _FY.sub(lambda m: f"{m.group(1)}[YEAR]", text)
        text = _YEAR.sub("[YEAR]", text)
        return text


# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def default_anonymizer() -> Anonymizer:
    """公司名：维基百科标普 500 当前成分（优先）+ SEC 公司名录（约 1 万家，补充非成分股和已退市公司）。
    ETF / 基金 / 信托 / 指数不当公司（避免把国家 ETF 的"Brazil"之类替换成公司占位符）。"""
    from quant.config import all_etfs
    from quant.data import storage

    info = storage.load("sp500_current_info")
    name_map = dict(zip(info["ticker"], info["name"]))
    etfs = {e for e in all_etfs() if not e.startswith("^")} | {"SPY", "QQQ", "DIA", "IWM", "VIX", "VXX", "UVXY"}
    for extra in ("prices_extra_trend", "prices_extra_vrp"):
        if storage.exists(extra):
            etfs |= set(storage.load(extra)["ticker"].unique())
    sp500 = set(name_map) | set(ALIASES)
    for t, title in sec_titles().items():
        if FUND_WORDS.search(title):
            etfs.add(t)
        elif t not in name_map:
            name_map[t] = _title_case(title)
    return Anonymizer(name_map, non_company=etfs, global_tickers=sp500)


FUND_WORDS = re.compile(r"\b(ETF|ETN|FUND|TRUST|ISHARES|SPDR|VANGUARD|PROSHARES|INVESCO|DIREXION|WISDOMTREE|"
                        r"SCHWAB STRATEGIC|SELECT SECTOR|PORTFOLIO|INDEX)\b", re.IGNORECASE)


def _title_case(name: str) -> str:
    """SEC 名录是全大写（"APPLE INC"）：转成常见写法，保留 2–3 个字母的缩写（"IBM"、"AT&T"）。"""
    suffixes = {"INC", "CO", "CORP", "LTD", "PLC", "LLC", "LP", "NV", "SA", "AG", "SE", "THE", "OF", "AND"}
    words = []
    for w in name.split():
        core = re.sub(r"[^A-Za-z]", "", w)
        keep = (len(core) <= 3 and core.isupper() and core not in suffixes) or "&" in w
        words.append(w if keep else w.capitalize())
    return " ".join(words)


@lru_cache(maxsize=1)
def sec_titles() -> dict[str, str]:
    """SEC company_tickers.json（ticker → 公司名），缓存在 data/sec_company_tickers.json；没有缓存且无法联网时返回空。"""
    import json

    from quant.config import data_dir

    path = data_dir() / "sec_company_tickers.json"
    if not path.exists():
        try:
            from quant.data.fundamentals import TICKER_URL, _get

            r = _get(TICKER_URL)
            r.raise_for_status()
            path.write_text(r.text, encoding="utf-8")
        except Exception:
            return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {v["ticker"].upper().replace(".", "-"): v["title"] for v in raw.values()}


def anonymize_article(headline: str, summary: str, symbols: list[str] | None,
                      anonymizer: Anonymizer | None = None) -> Anonymized:
    return (anonymizer or default_anonymizer()).anonymize(headline, summary, symbols)
