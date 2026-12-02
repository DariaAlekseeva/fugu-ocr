import collections, json, math, os, random, re, sys

DASH = "-‐‑−–—"
PRE = r"(?P<pre>[" + DASH + r"+(\[$€£]*)"
QUOTES = "\"'“”‘’"
NUMTOK = re.compile(r"^[" + DASH + r"+(\[$€£]*(\d[\d.,]*)[%x)\]]*$")

US_GROUPS = (re.compile(r"\d,\d{3}\.\d{1,2}$"), re.compile(r"\d,\d{3},\d{3}$"))
US_DEC = re.compile(r"^\d+\.\d{1,2}$")
EU_EV = (re.compile(r"\d\.\d{3},\d{1,2}$"), re.compile(r"\d\.\d{3}\.\d{3}$"), re.compile(r"^\d+,\d{1,2}$"))


def convention(cores, min_ev=5, min_strong=3, max_ratio=0.1):
    u = e = strong = 0
    for t in cores:
        m = NUMTOK.match(t)
        if not m: continue
        b = m.group(1)
        if b.count(".") > 1 and "," not in b and not re.fullmatch(r"\d{1,3}(\.\d{3})+", b): continue
        g = any(r.search(b) for r in US_GROUPS); d = bool(US_DEC.search(b))
        u += g or d; strong += g or (d and t != b); e += any(r.search(b) for r in EU_EV)
    if u >= min_ev and strong >= min_strong and e <= max_ratio * u: return "US"
    if e >= min_ev and u <= max_ratio * e: return "EU"
    return None


def binom_tail(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def r_pct8(c, ctx):
    if ctx["conv"] != "US" or not ctx["pct8"]: return None
    m = re.fullmatch(PRE + r"(?P<a>\d{1,2}\.\d)8(?P<suf>\)?)", c)
    return f"{m.group('pre')}{m.group('a')}%{m.group('suf')}" if m else None


def split_token(w):
    body = w.lstrip(QUOTES); core = body.rstrip(",.;:").rstrip(QUOTES).rstrip(",.;:")
    return w[:len(w) - len(body)], core, body[len(core):]
