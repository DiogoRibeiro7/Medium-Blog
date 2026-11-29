"""Classify 8-Ks into buyback announcements and earnings placebo dates."""
import html
import re

AUTH = re.compile(r"(authoriz|approv)\w*", re.I)
BUYBACK = re.compile(r"(share|stock)\s+(repurchase|buy-?back)|repurchase\s+(program|plan|authorization)|buy-?back", re.I)
BOARD = re.compile(r"board of directors|board", re.I)
TAG = re.compile(r"<[^>]+>")


def clean(text):
    text = TAG.sub(" ", text)
    return re.sub(r"\s+", " ", html.unescape(text))


NEW = re.compile(r"\bnew\b|additional|increas|up to|replac|extend|renew|expand", re.I)
# "announces a new $20 billion share repurchase program": the company itself announces a new
# program, so a separate board mention is not required and "replace its existing" is not a restatement.
ANNOUNCE_NEW = re.compile(
    r"announc\w*\s+(a|an|its|the)?\s*(new|additional|expanded|increased)\b[^.]{0,80}(repurchase|buyback)", re.I)
AMOUNT = re.compile(r"\$\s?[\d.,]+\s*(billion|million|bn|mm|b|m)?", re.I)
EXISTING = re.compile(
    r"remaining (share )?(repurchase )?authoriz|remained available|repurchased|purchased\s+\$"
    r"|previously (authorized|approved)|intends? to .{0,60}authoriz", re.I)
ALLOWED_TYPES = re.compile(r"^(8-K(/A)?|EX-99(\..*)?)$", re.I)  # body and press-release exhibits only


HEAD_CHARS = 5000  # an announcement sits at the top of the filing body or press release
DOC_SPLIT = re.compile(r"<DOCUMENT>", re.I)


def find_authorization(text):
    """Return a snippet when a document announces a NEW or enlarged authorization near its top.

    The text may be a full-submission file holding several documents (8-K body, EX-99 press
    release, financial supplements); each is checked on its first HEAD_CHARS characters, so a
    footnote deep in an earnings supplement that restates an old program is not an announcement.
    Needs, in one window around buyback wording: authorization wording, a board mention, a
    dollar amount and new/additional/increase wording. Windows that only report past purchases
    or remaining capacity are rejected.
    """
    for doc in DOC_SPLIT.split(text):
        mt = re.match(r"\s*<TYPE>\s*([^\s<]+)", doc, re.I)
        if mt and not ALLOWED_TYPES.match(mt.group(1)):
            continue  # XBRL pages, 10-Q parts, graphics: not announcements
        t = clean(doc)[:HEAD_CHARS]
        for m in BUYBACK.finditer(t):
            window = t[max(0, m.start() - 250): m.end() + 250]
            direct = bool(ANNOUNCE_NEW.search(window)) and bool(AMOUNT.search(window))
            if not direct and not (AUTH.search(window) and BOARD.search(window)
                                   and AMOUNT.search(window) and NEW.search(window)):
                continue
            if not direct and EXISTING.search(window) and not re.search(
                    r"authorized (a|an) (new|additional)|new .{0,40}authoriz|additional \$", window, re.I):
                continue
            return window.strip()
    return None


def mentions_buyback(text):
    """Best candidate for a missed announcement: a buyback window anywhere in the 8-K body or
    exhibits that has authorization wording AND a dollar amount. Returns (flags, context), where
    flags records which announcement conditions the window met (A=authorization, B=board,
    N=new/additional, H=in the first HEAD_CHARS), so rejections can be read off the audit file."""
    best = None
    for doc in DOC_SPLIT.split(text):
        mt = re.match(r"\s*<TYPE>\s*([^\s<]+)", doc, re.I)
        if mt and not ALLOWED_TYPES.match(mt.group(1)):
            continue
        t = clean(doc)
        for m in BUYBACK.finditer(t):
            w = t[max(0, m.start() - 250): m.end() + 250]
            if not (AUTH.search(w) and AMOUNT.search(w)):
                continue
            flags = ("A" + ("B" if BOARD.search(w) else "-") + ("N" if NEW.search(w) else "-")
                     + ("H" if m.start() < HEAD_CHARS else "-"))
            if best is None or flags.count("-") < best[0].count("-"):
                best = (flags, w.strip())
    return best or ("", "")


UNITS = {"billion": 1.0, "bn": 1.0, "b": 1.0, "million": 1e-3, "mm": 1e-3, "m": 1e-3}


def authorization_amount(snippet):
    """First dollar amount in the snippet, in USD billions (None if absent)."""
    m = re.search(r"\$\s?([\d.,]+)\s*(billion|million|bn|mm|b|m)?\b", snippet or "", re.I)
    if not m:
        return None
    try:
        v = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    return v * UNITS.get((m.group(2) or "").lower(), 1e-9)


def announces_buyback(text):
    return find_authorization(text) is not None


def classify(items, text):
    """Return (kind, snippet). kind is 'announcement', 'announcement_with_earnings',
    'earnings_placebo' or None. An announcement filed together with earnings (2.02) is kept
    apart, because that is the calendar confound the analysis must handle."""
    its = {i.strip() for i in items.split(",") if i.strip()}
    snippet = find_authorization(text)
    if snippet and its & {"8.01", "7.01", "2.02"}:
        return ("announcement_with_earnings" if "2.02" in its else "announcement"), snippet
    if "2.02" in its and not snippet:
        return "earnings_placebo", ""
    return None, ""
