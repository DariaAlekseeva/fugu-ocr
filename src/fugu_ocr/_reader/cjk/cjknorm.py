import unicodedata

def _nfkc_ranges(c):
    o = ord(c)
    return (0x2E80 <= o <= 0x2FDF) or (0xF900 <= o <= 0xFAFF) or (0x2F800 <= o <= 0x2FA1F) or (0xFF61 <= o <= 0xFF9F) \
        or (0xFF10 <= o <= 0xFF19) or (0xFF21 <= o <= 0xFF3A) or (0xFF41 <= o <= 0xFF5A)

def fold(c):
    if _nfkc_ranges(c):
        t = unicodedata.normalize("NFKC", c)
        return t if len(t) == 1 else c
    return c

def norm(s):
    return "".join(fold(c) for c in s)

def _codec_chars(codec):
    out = set()
    for b1 in range(0x81, 0xFF):
        for b2 in range(0x40, 0xFF):
            try: c = bytes([b1, b2]).decode(codec)
            except UnicodeDecodeError: continue
            if len(c) == 1 and not c.isspace() and unicodedata.category(c)[0] != "C": out.add(fold(c))
    return out

ASCII = [chr(i) for i in range(0x21, 0x7F)]

def vocab_ja():
    s = _codec_chars("cp932") | set(ASCII)
    s = {c for c in s if not ("" <= c <= "")}
    return sorted(s)

def vocab_ko():
    s = _codec_chars("euc_kr") | set(ASCII)
    return sorted(c for c in s if not ("" <= c <= ""))

def vocab(name):
    if name == "ja": return vocab_ja()
    if name == "ko": return vocab_ko()
    if name == "jako": return sorted(set(vocab_ja()) | set(vocab_ko()))
    raise ValueError(name)

if __name__ == "__main__":
    v = vocab_ja(); import collections
    cat = collections.Counter("kanji" if "一" <= c <= "鿿" or "㐀" <= c <= "䶿" else "hira" if "぀" <= c <= "ゟ" else "kata" if "゠" <= c <= "ヿ" else "ascii" if c < "\x7f" else "other" for c in v)
    print(len(v), dict(cat)); print(norm("⾦ＡＢＣ１２３ｶﾀｶﾅ，。（）％"))
