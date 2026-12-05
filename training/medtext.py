"""Shared medicine-text helpers: DB-name cleaning, normalisation and catalogue snapping.

snap_text() is the post-processing step for SOAP notes: Latin-script spans in an ASR
transcript are matched against the drug catalogue (annotations.db) and replaced by the
closest real brand name when the match is strong enough.
"""
import re, sqlite3, unicodedata
from functools import lru_cache

FORM_WORDS = r"(Tablets?|Capsules?|Caps|Syrup|Injection|Suspension|Drops|Cream|Gel)"
KEEP_UPPER = {"DS", "XR", "SR", "XL", "LA", "MR", "IV", "ORS", "HCL", "CR", "ER", "OD", "MAX", "ODT", "MG", "ML",
              "BMT", "WFI", "DPCA", "CAPD", "RL", "D3"}


def clean_label(s: str) -> str:
    """DB brand string -> spoken/written transcript form (same rules as the dataset build)."""
    s = unicodedata.normalize("NFKC", s).replace("�", " ")
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\(.*$", " ", s)
    s = re.sub(r"[*\"]+", " ", s)
    s = re.sub(r"\s*[+&/,]\s*$", " ", s.strip())
    s = re.sub(r"\s+for$", "", s.strip(), flags=re.I)
    s = re.sub(r"(?<=[a-z])(?=" + FORM_WORDS + r"\b)", " ", s)
    s = re.sub(r"(?<=\d)(?=" + FORM_WORDS + r"\b)", " ", s)
    s = re.sub(r"(?<=[a-z])(?=\d)", " ", s)
    s = re.sub(r"(?<=[A-Za-z])(?=\d+(mg|ml|g)\b)", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -.,")
    out = []
    for w in s.split(" "):
        fixed = []
        for p in re.split(r"([-.])", w):
            if p.isalpha() and p.isupper() and len(p) >= 4 and p not in KEEP_UPPER:
                p = p.capitalize()
            fixed.append(p)
        out.append("".join(fixed))
    return " ".join(out)


def norm(s: str) -> str:
    """Spacing/hyphen/case-insensitive key: 'Cef-Midox' == 'cefmidox'."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def text_norm(s: str) -> str:
    """For WER: lowercase, drop punctuation (Latin + Urdu), collapse spaces."""
    s = re.sub(r"[۔،؟.,!?;:\"'()\[\]]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def load_catalogue(db_path):
    """Clean, de-duplicated brand names from annotations.db -> list[str]."""
    con = sqlite3.connect(db_path)
    seen, out = set(), []
    for (b,) in con.execute("select brand_name from medicines"):
        c = clean_label(b or "")
        k = norm(c)
        if len(k) >= 2 and re.fullmatch(r"[A-Za-z0-9 .\-%/']+", c) and k not in seen:
            seen.add(k); out.append(c)
    return out


LATIN_SPAN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-%/']*(?:\s+[A-Za-z0-9][A-Za-z0-9.\-%/']*)*")


class Snapper:
    """Replace Latin spans with the closest catalogue name (rapidfuzz ratio >= threshold)."""

    def __init__(self, names, threshold=80):
        from rapidfuzz import process, fuzz
        self.process, self.fuzz = process, fuzz
        self.names = names
        self.keys = [norm(n) for n in names]
        self.threshold = threshold

    @lru_cache(maxsize=200000)
    def best(self, span):
        k = norm(span)
        if len(k) < 3 or k.isdigit():
            return None, 0
        m = self.process.extractOne(k, self.keys, scorer=self.fuzz.ratio)
        return (self.names[m[2]], m[1]) if m else (None, 0)

    def snap_span(self, span):
        words = span.split()
        out, i = [], 0
        while i < len(words):                         # greedy: longest sub-span that matches well
            hit = None
            for j in range(min(len(words), i + 4), i, -1):
                name, score = self.best(" ".join(words[i:j]))
                if name and score >= self.threshold:
                    hit = (j, name); break
            if hit:
                out.append(hit[1]); i = hit[0]
            else:
                out.append(words[i]); i += 1
        return " ".join(out)

    def snap_text(self, text):
        return LATIN_SPAN.sub(lambda m: self.snap_span(m.group(0)), text)
