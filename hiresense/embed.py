"""Sentence embeddings (A-07): bge-small via onnxruntime+tokenizers, or a deterministic hashing fallback.

`auto` tries ONNX (downloads 34MB once into the HF cache) and silently falls back to hashing if unavailable.
Tests force `hash`: offline, deterministic, fast. The scorer ships one artifact per backend.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from functools import lru_cache

import numpy as np

from .config import settings

ONNX_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
DIM_HASH = 512


class HashEmbedder:
    """Feature hashing of word unigrams+bigrams and char 4-grams, L2-normalised. No semantics beyond overlap."""

    name = "hash"
    dim = DIM_HASH

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"[a-z0-9+#]+", text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            padded = f" {w} "
            feats += [padded[i:i + 4] for i in range(max(1, len(padded) - 3))]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class OnnxEmbedder:
    name = "onnx"
    dim = 384

    def __init__(self):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model = hf_hub_download(ONNX_REPO, "model_optimized.onnx")
        tok = hf_hub_download(ONNX_REPO, "tokenizer.json")
        self.tok = Tokenizer.from_file(tok)
        self.tok.enable_truncation(256)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
        self.sess = ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.lock = threading.Lock()

    def encode(self, texts: list[str], batch: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            with self.lock:
                cls = self.sess.run(None, feed)[0][:, 0]
            out.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
        return np.concatenate(out).astype(np.float32)


class CachedEmbedder:
    """Memoises per text; the corpus re-embeds the same sentences across runs."""

    def __init__(self, inner):
        self.inner, self.name, self.dim = inner, inner.name, inner.dim
        self.cache: dict[str, np.ndarray] = {}
        self.lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            vecs = self.inner.encode(missing)
            with self.lock:
                for t, v in zip(missing, vecs):
                    self.cache[t] = v
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.stack([self.cache[t] for t in texts])


@lru_cache(maxsize=4)
def _build(kind: str) -> CachedEmbedder:
    if kind in ("auto", "onnx"):
        try:
            return CachedEmbedder(OnnxEmbedder())
        except Exception:
            if kind == "onnx":
                raise
    return CachedEmbedder(HashEmbedder())


def get_embedder(kind: str | None = None) -> CachedEmbedder:
    return _build((kind or settings().embedder).lower())


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T
