"""Reading documents from plain-text and JSONL files."""

from __future__ import annotations

import json
import re
from typing import IO, List, Optional, Sequence, Tuple, Union

__all__ = [
    "read_documents",
    "read_jsonl",
    "read_jsonl_documents",
    "unescape",
    "DOC_SEPARATORS",
]

DOC_SEPARATORS = ("blank", "line", "none")

_ESCAPE = re.compile(r"\\(\\|n|t|r)")
_ESCAPES = {"\\": "\\", "n": "\n", "t": "\t", "r": "\n"}


def unescape(text: str) -> str:
    r"""Turn the two-character sequences ``\n`` (and ``\r``) into line breaks,
    ``\t`` into a tab and ``\\`` into a single backslash."""
    return _ESCAPE.sub(lambda m: _ESCAPES[m.group(1)], text)


def _lines(source: Union[str, IO[str]]) -> List[str]:
    if isinstance(source, str):
        with open(source, encoding="utf-8") as f:
            return f.read().splitlines()
    return source.read().splitlines()


def read_documents(
    source: Union[str, IO[str]], doc_sep: str = "blank", unescape_newlines: bool = True
) -> List[List[str]]:
    """Read a text file as a list of documents, each a list of lines.

    By default (``unescape_newlines=True``) the escape sequence ``\\n``
    inside a line becomes a real line break (see :func:`unescape`); it does not separate
    documents, but by default it is a sentence boundary when splitting.

    :param doc_sep: ``"blank"``: documents are separated by one or more
        empty lines (a file without empty lines is one document);
        ``"line"``: every line is its own document (paragraph-level
        evaluation with line-parallel files); ``"none"``: the whole file is
        one document.
    """
    docs = _read_documents(_lines(source), doc_sep)
    if unescape_newlines:
        docs = [[unescape(ln) for ln in doc] for doc in docs]
    return docs


def _read_documents(lines: List[str], doc_sep: str) -> List[List[str]]:
    if doc_sep == "line":
        return [[ln] if ln.strip() else [] for ln in lines]
    if doc_sep == "none":
        return [[ln for ln in lines if ln.strip()]]
    if doc_sep != "blank":
        raise ValueError(f"doc_sep must be one of {DOC_SEPARATORS}")
    docs: List[List[str]] = []
    cur: List[str] = []
    for ln in lines:
        if ln.strip():
            cur.append(ln)
        elif cur:
            docs.append(cur)
            cur = []
    if cur:
        docs.append(cur)
    return docs


def read_jsonl(
    source: Union[str, IO[str]],
) -> Tuple[List[object], List[List[object]], Optional[List[object]]]:
    """Read documents from JSON lines.

    Each line is an object with ``"hyp"`` (string or list of strings),
    ``"ref"`` or ``"refs"`` (a document, or a list of documents for multiple
    references) and optionally ``"src"``. Returns ``(hyp_docs, ref_docs,
    src_docs)`` in the layout expected by :func:`docmt_eval.evaluate`.
    """
    hyps: List[object] = []
    refs_per_doc: List[List[object]] = []
    srcs: List[object] = []
    for n, line in enumerate(_lines(source), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        hyps.append(obj["hyp"])
        if "refs" in obj:
            refs_per_doc.append(list(obj["refs"]))
        elif "ref" in obj:
            refs_per_doc.append([obj["ref"]])
        else:
            raise ValueError(f"line {n}: no 'ref' or 'refs' field")
        if "src" in obj:
            srcs.append(obj["src"])
    n_refs = {len(r) for r in refs_per_doc}
    if len(n_refs) > 1:
        raise ValueError("All documents must have the same number of references")
    k = n_refs.pop() if n_refs else 1
    ref_docs = [[r[i] for r in refs_per_doc] for i in range(k)]
    if srcs and len(srcs) != len(hyps):
        raise ValueError("Either all or no documents must have a 'src' field")
    return hyps, ref_docs, (srcs or None)


_DEFAULT_KEYS = ("text", "hyp", "mt", "ref", "src", "source", "translation")


def read_jsonl_documents(
    source: Union[str, IO[str]], keys: Sequence[str] = _DEFAULT_KEYS
) -> List[object]:
    """Read one document per JSON line from a single-side file.

    A line holds a JSON string (the document text, which may contain line
    breaks), a list of strings (paragraphs or sentences) or an object; for
    an object the first field found in ``keys`` is used.
    """
    docs: List[object] = []
    for n, line in enumerate(_lines(source), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            for k in keys:
                if k in obj:
                    obj = obj[k]
                    break
            else:
                raise ValueError(f"line {n}: none of the fields {list(keys)} found")
        if isinstance(obj, list):
            if not all(isinstance(x, str) for x in obj):
                raise ValueError(f"line {n}: a document list must contain strings")
        elif not isinstance(obj, str):
            raise ValueError(f"line {n}: expected a string, a list of strings or an object")
        docs.append(obj)
    return docs
