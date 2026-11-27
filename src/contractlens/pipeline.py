import os
import time

import numpy as np
from dotenv import load_dotenv

from .config import load_config
from .generation.citation_check import parse_reply, quote_tier
from .generation.prompts import SYSTEM, USER
from .ingestion.chunking import chunk_text
from .retrieval.embedder import Embedder
from .retrieval.reranker import Reranker


class ContractLens:
    """Fine-tuned dense retrieval -> re-ranker score on the top-1 chunk (abstention) -> LLM verdict with citations."""

    def __init__(self, config_path="configs/default.yaml"):
        self.cfg = load_config(config_path)
        c = self.cfg
        self.size, self.overlap = c["chunking"]["size"], c["chunking"]["overlap"]
        self.top_k = c["retrieval"]["top_k"]
        self.conf, self.nf = c["abstain"]["confident_above"], c["abstain"]["not_found_below"]
        self.embedder = Embedder(c["embedder_ft"])
        self._reranker = None
        self._client = None

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = Reranker(self.cfg["reranker"])
        return self._reranker

    def index(self, text):
        chunks = chunk_text(text, self.size, self.overlap)
        vecs = self.embedder.encode([c["text"] for c in chunks])
        return {"chunks": chunks, "vecs": vecs}

    def retrieve(self, idx, question):
        qv = self.embedder.encode([question])[0]
        order = np.argsort(-(idx["vecs"] @ qv), kind="stable")[: self.top_k]
        return [idx["chunks"][int(i)] for i in order]

    def _generate(self, question, passages):
        from groq import Groq

        if self._client is None:
            load_dotenv()
            key = os.getenv("GROQ_API_KEY")
            if not key:
                raise RuntimeError("GROQ_API_KEY not set (see .env.example)")
            self._client = Groq(api_key=key)
        user = USER.format(q=question, passages="\n\n".join(f"[{k + 1}] {p['text']}" for k, p in enumerate(passages)))
        for attempt in range(3):
            try:
                r = self._client.chat.completions.create(
                    model=self.cfg["generator"], temperature=0, max_completion_tokens=900, reasoning_effort="low",
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
                return (r.choices[0].message.content or "").strip()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(15 * (attempt + 1))

    def ask(self, idx, question):
        passages = self.retrieve(idx, question)
        score = float(self.reranker.score([(question, passages[0]["text"])])[0])
        zone = "confident" if score >= self.conf else ("not_found" if score < self.nf else "low")
        out = {"question": question, "zone": zone, "rerank_score": score, "passages": passages,
               "verdict": "NOT_FOUND", "answer": "Not found in this contract.", "cited": [], "quote_tier": None}
        if zone == "not_found":
            return out
        raw = self._generate(question, passages)
        verdict, cited = parse_reply(raw, len(passages))
        parts = raw.split("QUOTE:")[1:]
        tier = min((quote_tier(p, [x["text"] for x in passages]) for p in parts), default=3) if verdict == "FOUND" else None
        out.update(verdict=verdict, answer=raw, cited=cited, quote_tier=tier)
        return out