"""Embedding providers.

HashEmbedder  - local, deterministic hashing-trick embeddings. No network, no model
                download; good enough for keyword-ish semantic search and keeps
                tests hermetic.
VoyageEmbedder - Voyage AI embeddings (Anthropic's recommended embedding partner).

The provider name is stored on every Document so retrieval only compares vectors
produced by the same model.
"""
import hashlib
import math
import re
from typing import Protocol

import httpx

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""a an and are as at be by can do does for from has have how i if in is it its
of on or our please that the their this to was we what when where which who will with you your
my me any all may must should""".split())


class Embedder(Protocol):
    name: str
    dim: int
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def tokens(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


class HashEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hash-v1-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        n = int.from_bytes(h, "big")
        return n % self.dim, (1.0 if (n >> 63) & 1 else -1.0)

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        toks = tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]  # unigrams + bigrams
        for f in feats:
            i, sign = self._bucket(f)
            v[i] += sign
        # sublinear term frequency
        return _normalize([math.copysign(math.log1p(abs(x)), x) for x in v])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class VoyageEmbedder:
    URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, api_key: str, model: str, dim: int):
        self.api_key, self.model, self.dim = api_key, model, dim
        self.name = f"voyage:{model}:{dim}"
        self._http = httpx.Client(timeout=60)

    def _call(self, texts: list[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            r = self._http.post(self.URL, headers={"Authorization": f"Bearer {self.api_key}"}, json={
                "input": texts[i:i + 128], "model": self.model,
                "input_type": input_type, "output_dimension": self.dim,
            })
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._call(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._call([text], "query")[0]


def build_embedder(settings) -> Embedder:
    if settings.embedding_provider == "voyage":
        if not settings.voyage_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=voyage requires VOYAGE_API_KEY")
        return VoyageEmbedder(settings.voyage_api_key, settings.voyage_model, settings.embedding_dim)
    return HashEmbedder(settings.embedding_dim)
