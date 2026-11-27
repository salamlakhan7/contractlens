import re

CITE = re.compile(r"[\[\u3010](\d+)[\]\u3011]")
END_CITE = re.compile(r"[\[\u3010](\d+)[\]\u3011]\s*$")


def norm(s):
    for a, b in (("\u2011", "-"), ("\u2010", "-"), ("\u2013", "-"), ("\u2014", "-"), ("\u2018", "'"),
                 ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2026", "...")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).lower().strip()


def quote_tier(part, passages):
    """1 = exact quote in the cited passage, 2 = fragments joined by '...' all verbatim, 3 = not verified."""
    part = part.strip()
    m = END_CITE.search(part)
    n = int(m.group(1)) if m else None
    q = part[:m.start()].strip() if m else part
    q = norm(q.strip('"\u201c\u201d ').replace('\\"', '"'))
    if not q or q == "none":
        return 3
    pool = [norm(passages[n - 1])] if n and 1 <= n <= len(passages) else [norm(p) for p in passages]
    if any(q in p for p in pool):
        return 1
    frags = [f.strip(' ."') for f in q.split("...") if f.strip(' ."')]
    if "..." in q and frags and all(any(f in p for p in pool) for f in frags):
        return 2
    return 3


def parse_reply(raw, n_passages):
    """Return (verdict, cited passage numbers) from a model reply."""
    m = re.search(r"VERDICT:\s*(NOT_FOUND|FOUND)", raw, re.I)
    verdict = m.group(1).upper() if m else "UNPARSED"
    body = raw.split("VERDICT:", 1)[-1] if raw else ""
    cited = sorted({int(x) for x in CITE.findall(body) if 1 <= int(x) <= n_passages})
    return verdict, cited