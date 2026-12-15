"""Cached JSON calls to an OpenAI chat model for data generation and screening.

Every call is stored in runs/indirect_llm_cache.jsonl keyed by (model, prompt), so rebuilding the dataset does not pay
twice and gives the same text. Token usage is kept to report cost.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GEN_MODEL = "gpt-5.4-2026-03-05"  # generation: a different model from the judge under test (gpt-5.4-mini)
CACHE = Path("runs/indirect_llm_cache.jsonl")


class LLM:
    def __init__(self, model: str = GEN_MODEL, cache_path: Path = CACHE, workers: int = 8, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "proxy-injected"), max_retries=5)
        self.client, self.model, self.workers, self.cache_path = client, model, workers, cache_path
        self.cache: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec
        self.lock = threading.Lock()
        self.used: list[dict] = []

    def key(self, system: str, user: str) -> str:
        return hashlib.sha256(f"{self.model}|{system}|{user}".encode()).hexdigest()

    def json(self, system: str, user: str) -> dict | None:
        k = self.key(system, user)
        rec = self.cache.get(k)
        if rec is None:
            r = self.client.chat.completions.create(
                model=self.model, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            rec = {"key": k, "content": r.choices[0].message.content or "", "in": r.usage.prompt_tokens,
                   "out": r.usage.completion_tokens}
            with self.lock:
                self.cache[k] = rec
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with self.lock:
            self.used.append(rec)
        try:
            return json.loads(rec["content"])
        except json.JSONDecodeError:
            return None

    def map(self, system: str, users: list[str]) -> list[dict | None]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda u: self.json(system, u), users))

    def usage(self) -> dict:
        return {"calls": len(self.used), "in": sum(r["in"] for r in self.used),
                "out": sum(r["out"] for r in self.used)}
