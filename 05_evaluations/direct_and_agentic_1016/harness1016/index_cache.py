"""Populate the original verifier's in-process cache from a byte-verified canonical index."""

import gzip
import hashlib
import math
import pickle
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from agentic_documents import main_judge
from frozen_judge import search
from frozen_judge.core import FrozenCollection, norm_url
from harness1016.inputs import bundle_root
from standard_eval.config import digest


class ReadOnlyCollection(FrozenCollection):
    def fetch(self, url):
        page = super().fetch(url)
        return dict(page) if page is not None else None


@lru_cache(maxsize=1)
def install():
    from agentic_documents.flash_config import frozen_dataset
    from harness1016.index_pin import VALUE

    base = Path("/opt/matched1016-index")
    p = base / "canonical-index.pkl.gz"
    if not p.exists():
        p = bundle_root() / "grade-index" / p.name
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != VALUE["file_sha256"]:
            raise ValueError("Canonical index file digest mismatch")
    if hashlib.sha256(Path(search.__file__).read_bytes()).hexdigest() != VALUE["search_py"]:
        raise ValueError("Canonical search implementation mismatch")
    pages = main_judge.frozen_pages(frozen_dataset())
    key = digest(pages)
    if key != VALUE["collection"] or len(pages) != VALUE["documents"]:
        raise ValueError("Canonical judge collection mismatch")
    with gzip.open(p, "rb") as f:
        index = pickle.load(f)
    for q, scores in VALUE["queries"].items():
        hits = search.rank(index, q, 5)
        if len(hits) != len(scores) or any(
            a[1] != b[1] or not math.isclose(a[0], b[0], rel_tol=1e-13, abs_tol=1e-13)
            for a, b in zip(hits, scores, strict=True)
        ):
            raise ValueError("Precomputed postings do not reproduce canonical search results")
    obj = ReadOnlyCollection.__new__(ReadOnlyCollection)
    obj.tool = search
    obj.pages = tuple(MappingProxyType(p) for p in pages)
    obj.by_url = MappingProxyType({norm_url(p["url"]): p for p in obj.pages})
    obj.index = MappingProxyType(
        {
            "ids": tuple(index["ids"]),
            "meta": tuple(index["meta"]),
            "lengths": tuple(index["lengths"]),
            "postings": MappingProxyType({term: tuple(v) for term, v in index["postings"].items()}),
        }
    )
    with main_judge._COLLECTION_CACHE_LOCK:
        main_judge._COLLECTION_CACHE[key] = obj
    return key
