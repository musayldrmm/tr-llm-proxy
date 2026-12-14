"""NLLB-200 (CTranslate2) two-way TR<->EN translation with code/command protection.

- translate_tr_en(text): Turkish -> English (user input). Non-Turkish text passes through.
- translate_en_tr(text): English -> Turkish (model answers). Fenced code blocks, inline
  code, commands, flags, URLs, file paths, numbers and CONSTANTS are masked out and restored
  verbatim, so code is never altered. Each line is translated one sentence at a time.

The model is loaded lazily on first use. Point NLLB_DIR at the CTranslate2 model folder
(see scripts/download-model.sh); it defaults to ./models/nllb-600M-ct2 next to this file.
"""
import os, re

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR = os.environ.get("NLLB_DIR", os.path.join(_HERE, "models", "nllb-600M-ct2"))
SRC_LANG = os.environ.get("SRC_LANG", "tur_Latn")   # the user's language
TGT_LANG = os.environ.get("TGT_LANG", "eng_Latn")   # the model's language
_translator = None
_tok = None


def _load():
    global _translator, _tok
    if _translator is None:
        import ctranslate2
        from transformers import AutoTokenizer
        inter = int(os.environ.get("NLLB_THREADS", "6"))
        _translator = ctranslate2.Translator(_MODEL_DIR, device="cpu", compute_type="int8",
                                             inter_threads=1, intra_threads=inter)
        _tok = AutoTokenizer.from_pretrained(_MODEL_DIR)
    return _translator, _tok


def _raw(text, src, tgt):
    tr, tok = _load()
    tok.src_lang = src
    ids = tok(text).input_ids
    toks = tok.convert_ids_to_tokens(ids)
    res = tr.translate_batch([toks], target_prefix=[[tgt]], beam_size=2, max_decoding_length=512)
    out = res[0].hypotheses[0]
    if out and out[0] == tgt:
        out = out[1:]
    return tok.decode(tok.convert_tokens_to_ids(out), skip_special_tokens=True).strip()


# spans never to translate: inline code, URLs, paths, filenames, flags, CONSTANTS, numbers
_PROTECT = re.compile(
    r"(\[[^\]]*\]\([^)\s]+\)"
    r"|`[^`]*`"
    r"|https?://\S+"
    r"|(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,24}(?:/[^\s]*)?"
    r"|~?/?[\w.-]+/[\w./-]*"
    r"|\b[\w.-]+\.(?:py|js|ts|sh|md|json|txt|c|cpp|h|go|rs|java|yaml|yml|toml|cfg|ini|log|gguf|apk|xml|html|css|png|jpg|pdf)\b"
    r"|\B--?[A-Za-z][\w-]*"
    r"|\b[A-Z][A-Z0-9_]{2,}\b"
    r"|\b\d[\d.,:/x_-]*\b)"
)
_LEAD = re.compile(r"^(\s*(?:[-*+]|\d+[.)]|#{1,6}|>)+\s*)")
_PH = re.compile(r"\[\s*\[?\s*(\d+)\s*\]\s*\]?")


def _has_letters(s):
    return len(re.sub(r"[^A-Za-zışğİĞŞçöüÇÖÜ]", "", _PH.sub("", s))) >= 2


def _translate_line(line, src, tgt):
    m = _LEAD.match(line)
    prefix, rest = (m.group(1), line[m.end():]) if m else ("", line)
    if not _has_letters(rest):
        return line
    spans = []

    def grab(mo):
        spans.append(mo.group(0))
        return f"[[{len(spans) - 1}]]"

    masked = _PROTECT.sub(grab, rest)
    if not _has_letters(masked):
        return line
    # translate one sentence at a time: NLLB can drop sentences if given several at once
    pieces = re.split(r"(?<=[.!?])\s+", masked)
    out = " ".join(_raw(p, src, tgt) if _has_letters(p) else p for p in pieces)
    for i, s in enumerate(spans):
        new, n = _PH.subn(lambda mo: s if int(mo.group(1)) == i else mo.group(0), out)
        out = new
        if n == 0 and s not in out:          # placeholder dropped by the model: append it
            out = out.rstrip() + " " + s
    out = _PH.sub("", out).strip()
    return prefix + out


def _translate_block(text, src, tgt):
    return "\n".join(_translate_line(ln, src, tgt) if ln.strip() else ln for ln in text.split("\n"))


# --- Turkish detection so English / code is passed through untouched ---
_TR_CHARS = re.compile(r"[ışğİĞŞ]")
_TR_WORDS = re.compile(r"\b(bir|bu|ve|ya|ile|için|ama|değil|nasıl|neden|ne|mi|mu|mı|çok|yok|var|"
                       r"yap|çalıştır|dosya|klasör|kod|komut|hata|düzelt|bak|göster|oku|yaz|sil|"
                       r"kur|aç|kapat|getir|bul|lütfen|şu|şey|olan|gibi|sonra|önce|içinde|miyim|musun)\b", re.I)


def is_turkish(text):
    if len(re.sub(r"[^A-Za-zışğİĞŞçöüÇÖÜ]", "", text)) < 2:
        return False
    return bool(_TR_CHARS.search(text)) or len(_TR_WORDS.findall(text)) >= 1


def translate_tr_en(text):
    """User input: Turkish -> English. Non-Turkish text is returned unchanged."""
    if not text or not is_turkish(text):
        return text
    return _translate_block(text, SRC_LANG, TGT_LANG)


_FENCE = re.compile(r"```.*?```|~~~.*?~~~", re.S)


def translate_en_tr(text):
    """Model answer: English -> Turkish, with fenced code blocks kept verbatim."""
    if not text:
        return text
    out, last = [], 0
    for m in _FENCE.finditer(text):
        out.append(_translate_block(text[last:m.start()], TGT_LANG, SRC_LANG))
        out.append(m.group(0))               # fenced code: verbatim
        last = m.end()
    out.append(_translate_block(text[last:], TGT_LANG, SRC_LANG))
    return "".join(out)


if __name__ == "__main__":
    import sys
    fn = {"tr": translate_tr_en, "en": translate_en_tr}[sys.argv[1]]
    print(fn(sys.stdin.read()))


# --- session-only URL correction -------------------------------------------
# Fixes the MODEL\x27s mangled echoes of URLs the user actually typed this session.
# Anchors ONLY to hosts seen in input; nothing is persisted (cleared on restart).
_URL_TOKEN = re.compile(r"https?://[^\s)\]]+|(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,24}(?:/[^\s)\]]*)?")
_KNOWN_HOSTS = set()


def _host_of(tok):
    t = tok.split("://", 1)[1] if "://" in tok else tok
    return t.split("/", 1)[0].lower()


def _split_url(tok):
    i = tok.find("://"); start = i + 3 if i != -1 else 0
    rest = tok[start:]; j = rest.find("/")
    host = rest if j == -1 else rest[:j]
    suffix = "" if j == -1 else rest[j:]
    return tok[:start], host, suffix


def _strip_www(h):
    return h[4:] if h.startswith("www.") else h


def note_known_urls(obj):
    """Record correct hosts from user input. Ephemeral; never written to disk."""
    if isinstance(obj, str):
        for m in _URL_TOKEN.finditer(obj):
            h = _host_of(m.group(0))
            if "." in h:
                _KNOWN_HOSTS.add(h)
    elif isinstance(obj, list):
        for x in obj:
            note_known_urls(x)
    elif isinstance(obj, dict):
        note_known_urls(obj.get("text") or obj.get("content") or "")


def _lev(a, b):
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 4:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[len(b)]


def fix_known_urls(text):
    """Replace a host that is a near-miss (<=~15%, same TLD, unambiguous) of a
    user-typed host with the correct one. Exact and clearly-different hosts are left alone."""
    if not text or not _KNOWN_HOSTS or not isinstance(text, str):
        return text

    def repl(m):
        tok = m.group(0)
        pre, host, suf = _split_url(tok)
        hl = host.lower()
        if "." not in hl or hl in _KNOWN_HOSTS:
            return tok
        hs = _strip_www(hl)
        best, bestd, amb = None, 99, False
        for k in _KNOWN_HOSTS:
            d = min(_lev(hl, k), _lev(hs, _strip_www(k)))
            if d < bestd:
                best, bestd, amb = k, d, False
            elif d == bestd:
                amb = True
        if best is None or amb or bestd == 0:
            return tok
        if bestd > min(3, max(1, int(len(best) * 0.2))):
            return tok
        if hl.rsplit(".", 1)[-1] != best.rsplit(".", 1)[-1]:   # TLD must match
            return tok
        corrected = best
        if hl.startswith("www.") and not corrected.startswith("www."):
            corrected = "www." + corrected
        elif not hl.startswith("www.") and corrected.startswith("www."):
            corrected = corrected[4:]
        return pre + corrected + suf

    return _URL_TOKEN.sub(repl, text)
