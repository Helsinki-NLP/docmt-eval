"""Local SQLite cache and shareable read-only *packs* of COMET segment scores.

COMET is deterministic for a given model and input, but expensive. Scores
are stored under a SHA-256 hash of

* a namespace: the COMET model name and whether Doc-COMET's context pooling
  was on, and
* the exact model input: ``src``, ``mt`` and ``ref`` as passed to
  ``model.predict`` (for Doc-COMET these strings include the context),

so a changed segment, context or model is simply a cache miss. Only misses
are sent to the model. The key deliberately leaves out the unbabel-comet
version, so that packs stay valid across COMET releases.

**Local cache.** A writable file, chosen by, in order: an explicit path
(``--comet-cache`` / ``comet_cache=``), the environment variable
``DOCMT_EVAL_CACHE``, and ``$XDG_CACHE_HOME/docmt-eval/comet-scores.sqlite``
(default ``~/.cache/docmt-eval/comet-scores.sqlite``). Pass ``False`` /
``--no-comet-cache`` to switch caching (and packs) off.

**Packs.** Read-only files with the same table (hashes and scores only, no
text) plus a ``meta`` table, installed in the packs directory:
``DOCMT_EVAL_PACKS``, or ``packs/`` next to the default local cache. Lookups
try the local cache first, then every installed pack. Packs are built with
``docmt-eval cache pack`` and installed with ``docmt-eval cache download``
or ``docmt-eval cache install``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Union

__all__ = [
    "ScoreCache",
    "default_cache_path",
    "default_packs_dir",
    "open_cache",
    "list_packs",
    "pack_info",
    "build_pack",
    "install_pack",
    "download_pack",
    "remove_pack",
    "file_sha256",
    "CACHE_ENV",
    "PACKS_ENV",
    "PACK_FORMAT",
]

CACHE_ENV = "DOCMT_EVAL_CACHE"
PACKS_ENV = "DOCMT_EVAL_PACKS"
#: Version of the key/pack format; files of another format are refused.
PACK_FORMAT = "1"
PACK_SUFFIX = ".sqlite"
_FIELDS = ("src", "mt", "ref")

#: ``None``: default location; ``False``: no cache; a path: that file;
#: a :class:`ScoreCache`: use it as is.
CacheSpec = Union[None, bool, str, "os.PathLike[str]", "ScoreCache"]
PathLike = Union[str, "os.PathLike[str]"]


def _cache_home() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "docmt-eval")


def default_cache_path() -> str:
    return os.environ.get(CACHE_ENV) or os.path.join(_cache_home(), "comet-scores.sqlite")


def default_packs_dir() -> str:
    if os.environ.get(PACKS_ENV):
        return os.environ[PACKS_ENV]
    return os.path.join(os.path.dirname(os.path.abspath(default_cache_path())), "packs")


def file_sha256(path: PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _init_schema(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT)")
    db.execute("INSERT OR IGNORE INTO meta VALUES ('format', ?)", (PACK_FORMAT,))


def _file_uri(path: PathLike) -> str:
    from urllib.parse import quote

    return "file:" + quote(os.path.abspath(os.fspath(path)))


def _ro_uri(path: PathLike, immutable: bool = True) -> str:
    uri = _file_uri(path) + "?mode=ro"
    return uri + "&immutable=1" if immutable else uri


def pack_info(path: PathLike) -> Dict[str, str]:
    """The ``meta`` table of a pack (or local cache) file plus its entry count.

    Raises ``ValueError`` if the file is not a docmt-eval score file of the
    supported format."""
    if not os.path.isfile(path):
        raise ValueError(f"{path}: no such file")
    try:
        db = sqlite3.connect(_ro_uri(path, immutable=False), uri=True)
        try:
            meta = dict(db.execute("SELECT name, value FROM meta").fetchall())
            n = db.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
        finally:
            db.close()
    except sqlite3.DatabaseError as e:
        raise ValueError(f"{path} is not a docmt-eval score pack: {e}") from None
    if meta.get("format") != PACK_FORMAT:
        raise ValueError(
            f"{path} has pack format {meta.get('format')!r}; this version of docmt-eval "
            f"reads format {PACK_FORMAT!r}"
        )
    meta["entries"] = str(n)
    return meta


def list_packs(packs_dir: Optional[PathLike] = None) -> List[str]:
    d = os.fspath(packs_dir) if packs_dir is not None else default_packs_dir()
    if not os.path.isdir(d):
        return []
    return sorted(
        os.path.join(d, f)
        for f in os.listdir(d)
        if f.endswith(PACK_SUFFIX) and not f.startswith(".")
    )


class ScoreCache:
    """Maps (namespace, input triple) to a float score.

    :param path: the writable local cache file (created if missing).
    :param packs: read-only pack files consulted after the local cache;
        ``None`` uses every pack in :func:`default_packs_dir`.
    """

    def __init__(self, path: PathLike, packs: Optional[Sequence[PathLike]] = None) -> None:
        self.path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._db = sqlite3.connect(self.path, timeout=60)
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:  # pragma: no cover - e.g. some network file systems
            pass
        with self._db:
            _init_schema(self._db)
        self.packs: List[str] = []
        self._pack_dbs: List[sqlite3.Connection] = []
        for p in list_packs() if packs is None else packs:
            p = os.fspath(p)
            if os.path.abspath(p) == os.path.abspath(self.path):
                continue
            pack_info(p)  # validates the format
            self._pack_dbs.append(sqlite3.connect(_ro_uri(p), uri=True))
            self.packs.append(p)
        self.reset_counts()

    def reset_counts(self) -> None:
        self.hits = 0  # items answered from the local cache or a pack
        self.pack_hits = 0  # ... of which from a pack
        self.misses = 0  # items not cached anywhere
        self.scored = 0  # distinct items sent to the model

    @staticmethod
    def key(namespace: str, item: Mapping[str, str]) -> str:
        payload = json.dumps(
            [namespace] + [item.get(f) for f in _FIELDS],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _lookup(db: sqlite3.Connection, keys: List[str]) -> Dict[str, float]:
        found: Dict[str, float] = {}
        for i in range(0, len(keys), 500):  # stay below SQLite's variable limit
            chunk = keys[i : i + 500]
            q = "SELECT key, score FROM scores WHERE key IN (%s)" % ",".join("?" * len(chunk))
            found.update(db.execute(q, chunk).fetchall())
        return found

    def _get(self, keys: Iterable[str]):
        todo = list(dict.fromkeys(keys))
        found = self._lookup(self._db, todo)
        from_packs: Set[str] = set()
        for db in self._pack_dbs:
            rest = [k for k in todo if k not in found]
            if not rest:
                break
            got = self._lookup(db, rest)
            from_packs.update(got)
            found.update(got)
        return found, from_packs

    def get_many(self, keys: Iterable[str]) -> Dict[str, float]:
        return self._get(keys)[0]

    def put_many(self, items: Mapping[str, float]) -> None:
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO scores (key, score) VALUES (?, ?)",
                [(k, float(v)) for k, v in items.items()],
            )

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM scores").fetchone()[0]

    def close(self) -> None:
        self._db.close()
        for db in self._pack_dbs:
            db.close()

    def score(self, namespace: str, data: Sequence[Mapping[str, str]], predict) -> List[float]:
        """Scores for ``data``; ``predict(list_of_items) -> list_of_floats`` is
        called once, on the distinct items that are not cached anywhere."""
        keys = [self.key(namespace, d) for d in data]
        known, from_packs = self._get(keys)
        todo: Dict[str, Mapping[str, str]] = {}
        for k, d in zip(keys, data):
            if k not in known and k not in todo:
                todo[k] = d
        n_hit = sum(1 for k in keys if k in known)
        self.hits += n_hit
        self.pack_hits += sum(1 for k in keys if k in from_packs)
        self.misses += len(keys) - n_hit
        self.scored += len(todo)
        if todo:
            new = predict(list(todo.values()))
            fresh = dict(zip(todo.keys(), (float(x) for x in new)))
            self.put_many(fresh)
            known.update(fresh)
        return [known[k] for k in keys]


def open_cache(spec: CacheSpec) -> Optional[ScoreCache]:
    """Resolve a cache specification (see :data:`CacheSpec`)."""
    if spec is False:
        return None
    if isinstance(spec, ScoreCache):
        return spec
    if spec is None or spec is True:
        return ScoreCache(default_cache_path())
    return ScoreCache(spec)


# --------------------------------------------------------------------------
# Building and installing packs


def build_pack(
    out: PathLike,
    sources: Sequence[PathLike],
    name: Optional[str] = None,
    description: str = "",
) -> Dict[str, str]:
    """Merge score files (local caches or packs) into a compact pack file.

    Returns the pack's metadata including its ``sha256``.
    """
    out = os.fspath(out)
    if os.path.exists(out):
        raise FileExistsError(out)
    if not sources:
        raise ValueError("no source files")
    for src in sources:
        pack_info(src)  # validates
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(_file_uri(tmp), uri=True)  # uri: ATTACH read-only
    try:
        with db:
            _init_schema(db)
        for src in sources:
            db.execute("ATTACH DATABASE ? AS src", (_ro_uri(src, immutable=False),))
            with db:
                db.execute("INSERT OR IGNORE INTO scores SELECT key, score FROM src.scores")
            db.execute("DETACH DATABASE src")
        meta = {
            "name": name or os.path.splitext(os.path.basename(out))[0],
            "description": description,
            "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with db:
            db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
        db.execute("VACUUM")
    finally:
        db.close()
    os.replace(tmp, out)
    info = pack_info(out)
    info["sha256"] = file_sha256(out)
    return info


def install_pack(
    path: PathLike,
    packs_dir: Optional[PathLike] = None,
    sha256: Optional[str] = None,
    name: Optional[str] = None,
) -> str:
    """Check a pack file (checksum if given, format) and copy it into the
    packs directory. Returns the installed path."""
    if sha256:
        got = file_sha256(path)
        if got.lower() != sha256.lower():
            raise ValueError(f"checksum mismatch for {path}: expected {sha256}, got {got}")
    info = pack_info(path)
    d = os.fspath(packs_dir) if packs_dir is not None else default_packs_dir()
    os.makedirs(d, exist_ok=True)
    base = name or info.get("name") or os.path.splitext(os.path.basename(os.fspath(path)))[0]
    base = os.path.basename(base)  # no path components from pack metadata
    if base.endswith(PACK_SUFFIX):
        base = base[: -len(PACK_SUFFIX)]
    target = os.path.join(d, base + PACK_SUFFIX)
    tmp = os.path.join(d, "." + base + ".part")
    shutil.copyfile(path, tmp)
    os.replace(tmp, target)
    return target


def download_pack(
    url: str,
    packs_dir: Optional[PathLike] = None,
    sha256: Optional[str] = None,
    name: Optional[str] = None,
) -> str:
    """Download a pack (e.g. a GitHub release asset or an Allas object URL)
    and install it. Without ``sha256``, ``<url>.sha256`` is fetched and
    checked if it exists."""
    import urllib.error
    import urllib.request

    if sha256 is None:
        try:
            with urllib.request.urlopen(url + ".sha256", timeout=60) as r:
                sha256 = r.read().decode("utf-8").split()[0]
        except (urllib.error.URLError, IndexError, ValueError, OSError):
            sha256 = None
    fd, tmp = tempfile.mkstemp(suffix=PACK_SUFFIX)
    os.close(fd)
    try:
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        if name is None:
            stem = os.path.basename(url.split("?")[0])
            name = stem[: -len(PACK_SUFFIX)] if stem.endswith(PACK_SUFFIX) else (stem or None)
        return install_pack(tmp, packs_dir, sha256, name)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def remove_pack(name: str, packs_dir: Optional[PathLike] = None) -> str:
    d = os.fspath(packs_dir) if packs_dir is not None else default_packs_dir()
    base = os.path.basename(name)
    target = os.path.join(d, base if base.endswith(PACK_SUFFIX) else base + PACK_SUFFIX)
    if not os.path.isfile(target):
        raise FileNotFoundError(target)
    os.remove(target)
    return target
