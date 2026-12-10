"""Sentence splitting for system output and references.

The default splitter is a dependency-free, rule-based splitter that works
reasonably well for most languages written with Latin, Cyrillic or Greek
script and for CJK text. If `pysbd <https://github.com/nipunsadvilkar/pySBD>`_
is installed (``pip install docmt-eval[pysbd]``) it can be selected with
``splitter="pysbd"``.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional

__all__ = ["split_sentences", "join_sentences", "SPLITTERS", "NEWLINE_MODES"]

#: How line breaks inside a text are treated before sentence splitting.
NEWLINE_MODES = ("split", "join")

# Common abbreviations (lower-cased, without the trailing period) after which a
# period does not end a sentence. Kept deliberately small and multilingual.
_ABBREVIATIONS = {
    # English
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "e.g", "i.e",
    "cf", "approx", "dept", "est", "fig", "figs", "inc", "ltd", "co", "corp",
    "nos", "vol", "vols", "p", "pp", "ed", "eds", "rev", "gen", "gov",
    "sen", "rep", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "mt", "ave", "u.s", "u.k", "a.m", "p.m",
    # German
    "z.b", "bzw", "ca", "usw", "vgl", "d.h", "u.a", "s", "nr", "hr", "fr",
    "dipl", "ing", "str", "abs", "evtl", "ggf", "inkl", "max", "min", "mio",
    "mrd", "bspw", "sog", "u.ä", "o.ä", "z.t",
    # French / Spanish / Italian / Portuguese
    "m", "mme", "mlle", "sr", "sra", "srta", "dra", "sig", "sto", "av",
    # Dutch / Scandinavian / Finnish
    "bijv", "dhr", "mevr", "nl", "bl.a", "f.eks", "osv", "mm", "esim", "ym",
    # Russian (Cyrillic)
    "т.е", "т.д", "т.п", "др", "г", "гг", "ул", "им", "см", "стр",
}

# Sentence-final punctuation followed by optional closing quotes/brackets.
_CANDIDATE = re.compile(
    r"(?P<punct>[.!?…‼⁇⁈⁉;]*[.!?…‼⁇⁈⁉]|[。！？｡]+|[।॥؟۔።]+)"
    r"(?P<close>[\"'”’»›)\]）」』】〉》]*)"
    r"(?P<space>\s*)"
)
_CJK_PUNCT = set("。！？｡")
_NO_SPACE_PUNCT = _CJK_PUNCT  # scripts that do not use spaces after a full stop
_WORD_BEFORE = re.compile(r"([^\s\"'“”‘’«»(\[]+)$")


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF  # Hiragana, Katakana
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF  # CJK unified ideographs
        or 0xF900 <= cp <= 0xFAFF
        or 0xAC00 <= cp <= 0xD7AF  # Hangul syllables (they use spaces, harmless)
        or 0x3000 <= cp <= 0x303F  # CJK punctuation
        or 0xFF00 <= cp <= 0xFFEF  # full-width forms
    )


def _split_line_regex(line: str) -> List[str]:
    sentences: List[str] = []
    start = 0
    for m in _CANDIDATE.finditer(line):
        end = m.end()
        punct = m.group("punct")
        space = m.group("space")
        if end >= len(line):
            break  # end of the line is always a boundary; handled below
        if not space and punct[-1] not in _NO_SPACE_PUNCT:
            continue  # "3.5", "e.g.x", "www.example.org"
        nxt = line[end]
        if nxt.islower():
            continue  # "etc. and", "z. B. der"
        if punct == ".":
            before = _WORD_BEFORE.search(line[: m.start()])
            word = before.group(1) if before else ""
            low = word.lower().rstrip(".")
            if low in _ABBREVIATIONS:
                continue
            if len(word) == 1 and word.isalpha() and word.isupper():
                continue  # initials: "J. Smith"
            if "." in word and len(word) <= 6 and not word.isdigit():
                continue  # "U.S.", "e.g." variants not listed above
            if word.isdigit() and len(word) <= 2 and nxt.isalpha():
                continue  # ordinals: "am 3. Mai", "the 2. Bundesliga"
        sentences.append(line[start:end].strip())
        start = end
    rest = line[start:].strip()
    if rest:
        sentences.append(rest)
    return [s for s in sentences if s]


def _split_regex(text: str, lang: Optional[str] = None) -> List[str]:
    out: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            out.extend(_split_line_regex(line))
    return out


def _split_lines(text: str, lang: Optional[str] = None) -> List[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _split_none(text: str, lang: Optional[str] = None) -> List[str]:
    text = " ".join(_split_lines(text))
    return [text] if text else []


def _split_pysbd(text: str, lang: Optional[str] = None) -> List[str]:
    try:
        import pysbd  # type: ignore
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError(
            "The 'pysbd' splitter needs the pysbd package: pip install 'docmt-eval[pysbd]'"
        ) from e
    seg = _PYSBD_CACHE.get(lang or "en")
    if seg is None:
        seg = pysbd.Segmenter(language=lang or "en", clean=False)
        _PYSBD_CACHE[lang or "en"] = seg
    out: List[str] = []
    for line in text.splitlines():
        if line.strip():
            out.extend(s.strip() for s in seg.segment(line) if s.strip())
    return out


_PYSBD_CACHE: dict = {}

SPLITTERS: dict = {
    "regex": _split_regex,
    "pysbd": _split_pysbd,
    "line": _split_lines,
    "none": _split_none,
}


def split_sentences(
    text: str,
    splitter: "str | Callable[[str], List[str]]" = "regex",
    lang: Optional[str] = None,
    newlines: str = "split",
) -> List[str]:
    """Split ``text`` into sentences.

    With ``newlines="split"`` (default) line breaks are hard sentence
    boundaries and the splitter runs on each line separately (except for
    ``splitter="none"``, which returns the whole text as one segment). With
    ``newlines="join"`` line breaks are treated as ordinary spaces (e.g.
    text wrapped at a fixed width) and sentences may span lines.

    :param text: paragraph or document text.
    :param splitter: ``"regex"`` (default, rule-based), ``"pysbd"`` (needs the
        optional dependency), ``"line"`` (one sentence per line, no further
        splitting), ``"none"`` (no splitting), or any callable mapping a string
        to a list of sentences.
    :param lang: ISO 639-1 language code, used by ``pysbd``.
    :param newlines: ``"split"`` or ``"join"``, see above.
    """
    if newlines == "join":
        text = join_sentences([ln.strip() for ln in text.splitlines()])
    elif newlines != "split":
        raise ValueError(f"newlines must be one of {NEWLINE_MODES}")
    if callable(splitter):
        return [s.strip() for s in splitter(text) if s and s.strip()]
    try:
        fn = SPLITTERS[splitter]
    except KeyError:
        raise ValueError(
            f"Unknown splitter {splitter!r}; choose from {sorted(SPLITTERS)}"
        ) from None
    return fn(text, lang)


def join_sentences(sentences: List[str]) -> str:
    """Join sentences into one segment, without spaces between CJK sentences."""
    out = ""
    for s in sentences:
        if not s:
            continue
        if out and not (_is_cjk(out[-1]) and _is_cjk(s[0])):
            out += " "
        out += s
    return out
