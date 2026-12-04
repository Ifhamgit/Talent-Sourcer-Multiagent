"""Profile corpus + search index behind the MCP `search_profiles` tool (MCP-01, PERF-02).

Lexical: BM25 over tokens plus canonical skill tokens (so "Apache Kafka" and "kafka" meet).
Semantic: cosine over profile embeddings. Hybrid: reciprocal-rank fusion of the two.
"""

from __future__ import annotations

import json
import math
import threading
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import normalize as N
from .config import settings
from .embed import get_embedder
from .models import Profile

STOP = {"a", "an", "and", "or", "the", "of", "in", "with", "for", "to", "on", "at", "by", "is", "are", "be",
        "years", "year", "experience", "engineer", "engineers", "strong", "must", "have", "has", "who", "our"}


class DuplicateProfileId(ValueError):
    pass


def profile_text(p: Profile) -> str:
    parts = [p.title or "", " ".join(s for s in p.skills if isinstance(s, str)), p.summary or ""]
    for j in p.jobs:
        parts += [j.title or "", j.description or ""]
    return " \n".join(x for x in parts if x)


class Corpus:
    def __init__(self, raw: list[dict]):
        seen: set[str] = set()
        self.raw: dict[str, dict] = {}
        self.profiles: dict[str, Profile] = {}
        for item in raw:
            p = Profile.model_validate(item)
            if p.id in seen:
                raise DuplicateProfileId(f"duplicate profile id in corpus: {p.id}")
            seen.add(p.id)
            self.raw[p.id] = item
            self.profiles[p.id] = p
        self.ids = list(self.profiles)
        self._index: SearchIndex | None = None
        self._lock = threading.Lock()

    @classmethod
    def from_dicts(cls, raw: list[dict]) -> "Corpus":
        return cls(raw)

    @classmethod
    def load(cls, path: Path | None = None) -> "Corpus":
        path = path or settings().data_dir / "profiles.json"
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def __len__(self) -> int:
        return len(self.ids)

    def get(self, pid: str) -> Profile | None:
        return self.profiles.get(pid)

    @property
    def index(self) -> "SearchIndex":
        with self._lock:
            if self._index is None:
                self._index = SearchIndex(self)
            return self._index


class SearchIndex:
    def __init__(self, corpus: Corpus, k1: float = 1.2, b: float = 0.75):
        self.corpus, self.k1, self.b = corpus, k1, b
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_len: dict[str, int] = {}
        self.skills: dict[str, set[str]] = {}
        self.as_of = settings().as_of
        self.years: dict[str, float | None] = {}
        self.city: dict[str, str | None] = {}
        for pid, p in corpus.profiles.items():
            text = profile_text(p)
            skills = set(N.skills_in_text(text))
            for s in p.skills:
                if isinstance(s, str):
                    c = N.canonical_skill(s)
                    if c:
                        skills.add(c)
            self.skills[pid] = skills
            toks = [t for t in N.tokens(text) if t not in STOP] + [f"skill:{s}" for s in skills]
            for t, tf in Counter(toks).items():
                self.postings[t][pid] = tf
            self.doc_len[pid] = len(toks)
            self.city[pid] = N.canonical_city(p.city)
            computed = N.computed_months(p, self.as_of) / 12.0
            claimed = p.years_experience
            cands = [x for x in (computed if computed > 0 else None, claimed) if x is not None]
            self.years[pid] = max(cands) if cands else None
        self.n = max(1, len(self.doc_len))
        self.avgdl = (sum(self.doc_len.values()) / self.n) if self.doc_len else 1.0
        self._vecs: np.ndarray | None = None
        self._vec_ids: list[str] = []
        self._vec_lock = threading.Lock()

    # ------------------------------------------------------------ query parsing
    @staticmethod
    def query_terms(query: str) -> tuple[list[str], list[str]]:
        skills = N.skills_in_text(query)
        covered = set()
        for s in skills:
            for a, b in N.alias_spans(query, s):
                covered.update(N.tokens(query[a:b]))
        raw = [t for t in N.tokens(query) if t not in STOP and t not in covered and len(t) > 1]
        return skills, raw

    def _bm25(self, token: str) -> dict[str, float]:
        post = self.postings.get(token)
        if not post:
            return {}
        idf = math.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
        out = {}
        for pid, tf in post.items():
            dl = self.doc_len[pid]
            out[pid] = idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return out

    def lexical(self, query: str) -> list[tuple[str, float, list[str]]]:
        skills, raw = self.query_terms(query)
        scores: dict[str, float] = defaultdict(float)
        matched: dict[str, list[str]] = defaultdict(list)
        for s in skills:
            for pid, sc in self._bm25(f"skill:{s}").items():
                scores[pid] += 2.0 * sc
                matched[pid].append(s)
        for t in raw:
            for pid, sc in self._bm25(t).items():
                scores[pid] += sc
                if t not in matched[pid]:
                    matched[pid].append(t)
        return sorted(((pid, sc, matched[pid]) for pid, sc in scores.items()), key=lambda x: (-x[1], x[0]))

    def _ensure_vecs(self) -> None:
        with self._vec_lock:
            if self._vecs is not None:
                return
            emb = get_embedder()
            self._vec_ids = list(self.corpus.profiles)
            texts = [profile_text(self.corpus.profiles[pid])[:2000] or pid for pid in self._vec_ids]
            self._vecs = emb.encode(texts)

    def semantic(self, query: str) -> list[tuple[str, float, list[str]]]:
        self._ensure_vecs()
        if not self._vec_ids:
            return []
        q = get_embedder().encode([query])[0]
        sims = self._vecs @ q
        order = np.argsort(-sims, kind="stable")
        return [(self._vec_ids[i], float(sims[i]), ["semantic"]) for i in order if sims[i] > 0.05]

    def search(self, query: str, *, cities: list[str] | None = None, min_years: float | None = None,
               mode: str = "lexical", limit: int = 20, offset: int = 0) -> dict:
        if mode == "lexical":
            ranked = self.lexical(query)
        elif mode == "semantic":
            ranked = self.semantic(query)
        else:  # hybrid: reciprocal-rank fusion
            lex, sem = self.lexical(query), self.semantic(query)
            fused: dict[str, float] = defaultdict(float)
            terms: dict[str, list[str]] = {}
            for lst in (lex, sem):
                for rank, (pid, _sc, m) in enumerate(lst[:200]):
                    fused[pid] += 1.0 / (60 + rank)
                    terms.setdefault(pid, [])
                    terms[pid] += [t for t in m if t not in terms[pid]]
            ranked = sorted(((pid, sc, terms[pid]) for pid, sc in fused.items()), key=lambda x: (-x[1], x[0]))
        city_set = {N.canonical_city(c) for c in cities} if cities else None
        out = []
        for pid, sc, m in ranked:
            if city_set is not None and self.city[pid] not in city_set:
                continue
            yrs = self.years[pid]
            if min_years is not None and yrs is not None and yrs < min_years - 1.0:
                continue
            out.append((pid, sc, m))
        total = len(out)
        page = out[offset:offset + limit]
        results = []
        for pid, sc, m in page:
            p = self.corpus.profiles[pid]
            results.append({"profile_id": pid, "title": p.title, "city": p.city, "years_experience": p.years_experience,
                            "score": round(float(sc), 4), "matched_terms": m[:8]})
        return {"results": results, "total": total, "offset": offset, "mode": mode}
