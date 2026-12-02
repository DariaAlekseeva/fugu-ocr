from collections import defaultdict
import re


PAIRS = {"8": "%", "0": "Q", "o": "0", ".": ",", ",": "."}
THRESHOLDS = {'0': 0.005, 'o': 0.01, '.': 0.1, ',': 0.1}
PERCENT_THRESHOLD = 0.02
FOLDS = str.maketrans({"\ufd3e":"(", "\ufd3f":")", "\u2010":"-", "\u00ad":"-", "\u2212":"-", "\u2019":"'"})
BASE = re.compile(r'[($+\-€£]*\d[\d.,]*[%x)]*')
Q = re.compile(r"(?:[1-4]Q|Q[1-4])'?\d{2}")


def norm(t):
    return t.translate(FOLDS)


def number_locale(t):
    core = t.strip('($£€+-)%x')
    if re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+\.\d{1,2}|\d{1,3}(?:,\d{3}){2,}|\d+\.\d{1,2})', core):
        return 1
    if re.fullmatch(r'(?:\d{1,3}(?:\.\d{3})+,\d{1,2}|\d{1,3}(?:\.\d{3}){2,}|\d+,\d{1,2})', core):
        return -1
    return 0


class Context:

    def __init__(self, words):
        self.words = words
        self.cores = [norm(w["text"]) for w in words]
        self.evidence = [number_locale(t) for t in self.cores]
        self.us = self.evidence.count(1)
        self.eu = self.evidence.count(-1)
        self.peer_cache = {}
        self.rowbins = defaultdict(list)
        heights = sorted(max(1., w["box"][3] - w["box"][1]) for w in words)
        self.bin_height = heights[len(heights) // 2] if heights else 1.
        for i, (word, text) in enumerate(zip(words, self.cores)):
            if BASE.fullmatch(text) or Q.fullmatch(text):
                box = word["box"]
                band = int((box[1] + box[3]) / (2 * self.bin_height))
                self.rowbins[band].append(i)

    def peers(self, i):
        if i in self.peer_cache:
            return self.peer_cache[i]
        box = self.words[i]["box"]
        height = max(1., box[3] - box[1])
        y = (box[1] + box[3]) / 2
        choices = []
        first = int((y - 12 * height) // self.bin_height)
        last = int((y + 12 * height) // self.bin_height)
        for band in range(first, last + 1):
            for j in self.rowbins.get(band, ()):
                other = self.words[j]["box"]
                other_y = (other[1] + other[3]) / 2
                dy, dx = abs(other_y - y), abs(box[2] - other[2])
                if .70 * height <= dy <= 12 * height and dx <= .90 * height:
                    choices.append((dy, dx, other_y, j))
        selected = []
        for _, _, other_y, j in sorted(choices):
            if all(abs(other_y - prev_y) > .55 * height for prev_y, _ in selected):
                selected.append((other_y, j))
                if len(selected) == 6:
                    break
        self.peer_cache[i] = [self.cores[j] for _, j in selected]
        return self.peer_cache[i]

    def reason(self, i, pos):
        token = self.cores[i]
        src = token[pos]
        new = token[:pos] + PAIRS[src] + token[pos + 1:]
        left_digit = pos > 0 and token[pos - 1].isdigit()
        right_digit = pos + 1 < len(token) and token[pos + 1].isdigit()
        if src == "o":
            if BASE.fullmatch(new) and (left_digit or right_digit):
                return "numeric_letter"
            if Q.fullmatch(new.strip("()")) or re.fullmatch(r"10-[QK]", new):
                return "quarter_or_filing_letter"
        if src == "0" and Q.fullmatch(new.strip("()")):
            if "'" in token:
                return "quarter_apostrophe"
            if not re.fullmatch(r"20\d\d", token):
                if sum(bool(Q.fullmatch(peer)) for peer in self.peers(i)) >= 2:
                    return "quarter_column"
        if src not in ".," or not (left_digit and right_digit and BASE.fullmatch(new)):
            return ""

        us = self.us - (self.evidence[i] == 1)
        eu = self.eu - (self.evidence[i] == -1)
        if us >= 5 and eu * 10 <= us:
            decimal, group, reason = ".", ",", "us_separator"
        elif eu >= 5 and us * 10 <= eu:
            decimal, group, reason = ",", ".", "eu_separator"
        else:
            return ""
        grouped = rf"\d{{1,3}}(?:{re.escape(group)}\d{{3}})+"
        grammar = rf"(?:\d+|{grouped})(?:{re.escape(decimal)}\d{{1,2}})?"
        old, changed = (value.strip("($£€+-)%x") for value in (token, new))
        if not re.fullmatch(grammar, changed) or re.fullmatch(grammar, old):
            return ""
        if old.count(".") + old.count(",") == 1 and len(old.rsplit(src, 1)[-1]) == 3:
            peers = (p.strip("($£€+-)%x") for p in self.peers(i))
            if sum(bool(re.fullmatch(grouped, p)) for p in peers) < 2:
                return ""
        return reason


def thresholds(flags):
    active = dict(THRESHOLDS) if "--rescue-amounts" in flags else {}
    if "--rescue-percent" in flags:
        active["8"] = PERCENT_THRESHOLD
    return active


def percent_positions(tokens):
    import number_repair as legacy

    parts = [legacy.split_token(word) for word in tokens]
    cores = [core for _, core, _ in parts]
    small_pattern = re.compile(legacy.PRE + r"\d{1,2}\.\d\d\)?")
    pct_pattern = re.compile(legacy.PRE + r"\d{1,2}\.\d%\)?")
    small = [t for t in cores if small_pattern.fullmatch(t)]
    k = sum(t.rstrip(")").endswith("8") for t in small)
    if k < 2 or sum(bool(pct_pattern.fullmatch(t)) for t in cores) < 5:
        return {}
    if len(small) <= 256:
        tail = legacy.binom_tail(k, len(small), .1)
    else:
        from scipy.special import betainc
        tail = betainc(k, len(small) - k + 1, .1)
    if tail > .01 or legacy.convention(cores) != "US":
        return {}
    answer = {}
    for i, (prefix, core, _) in enumerate(parts):
        changed = legacy.r_pct8(core, {"conv": "US", "pct8": True})
        if changed is not None:
            answer[tokens[i]] = len(prefix) + changed.index("%")
    return answer


SIGN_CHARS = "-().,"
SIGN_FLOOR = 1e-4
SIGN_TRACE = None
SIGN_THRESHOLDS = {"group": 0.01, "join": 0.01}
TAIL = re.compile(r"[,.;:]+$")


def page_format(tokens):
    evidence = [number_locale(norm(t)) for t in tokens]
    us, eu = evidence.count(1), evidence.count(-1)
    return 1 if us >= 5 and eu * 10 <= us else -1 if eu >= 5 and us * 10 <= eu else 0


def group_slot(core, sep):
    other = "." if sep == "," else ","
    whole, mark, decimals = core.partition(other)
    if mark and not re.fullmatch(r"\d{1,2}", decimals) or sep not in whole:
        return None
    groups = whole.split(sep)
    if not all(g.isdigit() for g in groups):
        return None
    bad = [i for i, g in enumerate(groups) if not (1 <= len(g) <= 3 if i == 0 else len(g) == 3)]
    if len(bad) != 1 or not 4 <= len(groups[bad[0]]) <= 6 or (bad[0] and len(groups[bad[0]]) != 6):
        return None
    return sum(len(g) + 1 for g in groups[:bad[0]]) + len(groups[bad[0]]) - 3


def sign_slots(token, fmt=0):
    token = norm(token)
    body = TAIL.sub("", token)
    if not BASE.fullmatch(body):
        return []
    first = next(i for i, c in enumerate(body) if c.isdigit())
    last = max(i for i, c in enumerate(body) if c.isdigit()) + 1
    out = []
    if "-" not in body and "+" not in body:
        out += [(p, "-", "minus") for p in range(first + 1)]
    if body.count(")") == 1 and "(" not in body:
        out += [(p, "(", "open") for p in range(first + 1)]
    if body.count("(") == 1 and ")" not in body:
        out += [(p, ")", "close") for p in sorted({last, len(body)})]
    if fmt:
        sep = "," if fmt == 1 else "."
        p = group_slot(body[first:last], sep)
        if p is not None:
            out.append((first + p, sep, "group"))
    return out


def join_slot(left, right, fmt):
    if fmt != 1 or not re.fullmatch(r"[($+\-€£]*(?:\d+|\d{1,3}(?:,\d{3})+)", norm(left)) or not re.fullmatch(r"\d{1,2}[%x)]*[,.;:]*", norm(right)):
        return None
    return left + "." + right


class SignLine:

    def __init__(self, probs, j0, j1, space, x0, dx, lo, hi):
        import numpy as np
        self.probs, self.j0, self.j1, self.space, self.x0, self.dx, self.lo, self.hi = probs, j0, j1, space, x0, dx, lo, hi
        self.chars = np.nonzero(~space)[0]
        self.gaps = None

    def _prepare(self):
        import numpy as np
        t = len(self.probs)
        mark = np.zeros(t + 1, np.int32)
        np.add.at(mark, self.j0, 1)
        np.add.at(mark, self.j1 + 1, -1)
        blank = np.cumsum(mark)[:t] == 0
        self.gaps = np.maximum.reduceat(self.probs * blank[:, None], np.r_[0, self.j0], axis=0)
        padded = np.concatenate([self.probs, self.probs[-1:]])
        self.runs = np.maximum.reduceat(padded, np.c_[self.j0, self.j1 + 1].ravel(), axis=0)[::2]

    def evidence(self, a, b, col):
        if self.gaps is None:
            self._prepare()
        n = len(self.j0)
        g, r = self.gaps[:, col], self.runs[:, col]
        symbol = float(max(r[a] if a >= 0 else 0.0, r[b] if b < n else 0.0))
        if b == a + 1:
            return float(g[b]), 0.0, float(g[b]), symbol
        space = max(float(r[a + 1:b].max()), float(g[a + 2:b].max()) if b > a + 2 else 0.0)
        return float(g[a + 1]), space, float(g[b]), symbol

    def peak(self, a, b, col):
        import numpy as np
        s0 = self.j1[a] + 1 if a >= 0 else 0
        s1 = self.j0[b] if b < len(self.j0) else len(self.probs)
        if s1 <= s0:
            s0, s1 = max(s0 - 1, 0), min(s0 + 1, len(self.probs))
        x = self.x0 + (s0 + int(np.argmax(self.probs[s0:s1, col])) + 0.5) * self.dx
        return x, not (self.lo <= x <= self.hi)


def sign_candidates(word, symbols, line, fmt=0, kinds=None):
    n, m = len(line.j0), len(word)
    out = []
    for pos, char, kind in sign_slots(word, fmt):
        if kinds is not None and kind not in kinds:
            continue
        if pos == 0:
            b = symbols[0]
            a = b - 1
            while a >= 0 and line.space[a]:
                a -= 1
        elif pos == m:
            a = symbols[-1]
            b = a + 1
            while b < n and line.space[b]:
                b += 1
        else:
            a, b = symbols[pos - 1], symbols[pos]
        out.append((pos, char, kind, a, b, *line.evidence(a, b, SIGN_CHARS.index(char))))
    return out


def sign_score(cand):
    pos, char, kind, a, b, left, space, right, symbol = cand
    return max(left, space, right) if kind == "join" else left if kind == "close" else right


def sign_pick(candidates, thresholds=None):
    thresholds = SIGN_THRESHOLDS if thresholds is None else thresholds
    best = None
    for cand in candidates:
        limit = thresholds.get(cand[2])
        if limit is not None and sign_score(cand) >= limit and (best is None or sign_score(cand) > sign_score(best)):
            best = cand
    return best
