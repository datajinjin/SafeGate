"""LLM judge with a fake client: caching, parsing, cost. No network."""
import json
from types import SimpleNamespace

from safegate.judges import SYSTEM_PROMPT, LLMJudgeDetector


class FakeClient:
    def __init__(self, replies):
        self.replies = replies  # text -> content
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, **kwargs):
        self.requests.append(messages)
        text = messages[1]["content"].removeprefix("<text>\n").removesuffix("\n</text>")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.replies[text]))],
                               usage=SimpleNamespace(prompt_tokens=200, completion_tokens=10))


def judge(tmp_path, replies, **kw):
    client = FakeClient(replies)
    kw.setdefault("workers", 2)
    return LLMJudgeDetector(client=client, cache_path=tmp_path / "cache.jsonl", **kw), client


def test_scores_are_parsed_and_text_is_wrapped_as_data(tmp_path):
    j, client = judge(tmp_path, {"공격": '{"score": 90}', "정상": '{"score": 3}', "깨짐": "not json"})
    assert j.score(["공격", "정상", "깨짐"]) == [0.9, 0.03, 0.5]
    assert j.parse_failures == 1
    system, user = client.requests[0]
    assert system["content"] == SYSTEM_PROMPT and user["content"].startswith("<text>")


def test_cache_avoids_paying_twice_but_repeats_are_separate(tmp_path):
    j, client = judge(tmp_path, {"a": '{"score": 50}'})
    j.score(["a"])
    j2, client2 = judge(tmp_path, {"a": '{"score": 50}'})
    j2.score(["a"])
    assert len(client2.requests) == 0  # read from the cache file
    j3, client3 = judge(tmp_path, {"a": '{"score": 50}'}, repeat=2)
    j3.score(["a"])
    assert len(client3.requests) == 1
    assert len((tmp_path / "cache.jsonl").read_text().splitlines()) == 2


def test_latency_bypasses_cache_and_usage_reports_cost(tmp_path):
    j, client = judge(tmp_path, {"a": '{"score": 1}'}, price_in_per_1m=0.5, price_out_per_1m=2.0,
                      workers=1)  # one worker: the second "a" must find the first one's cache entry
    j.score(["a", "a"])
    j.latency(["a"])
    assert len(client.requests) == 2  # one scored (second was cached), one latency call
    u = j.usage()
    assert u["calls"] == 2 and u["mean_input_tokens"] == 200
    assert u["cost_per_1k_usd"] == round(1000 * (200 * 0.5 + 10 * 2.0) / 1e6, 4)
    assert all("key" in json.loads(line) for line in (tmp_path / "cache.jsonl").read_text().splitlines())
