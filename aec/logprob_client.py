"""S1: generation confidence from the unchanged answer call.

Opt-in subclass of the project's NativeTokenClient, written like the existing
schema adapters (generation/answer_schema_native.py): the prompt, thinking
switch, decoding mode, temperature and output budget are untouched; the only
change to the wire request is `logprobs=K` and `return_tokens_as_token_ids`.
With temperature 0 the returned answer text must equal the saved answer; the
caller checks that and drops any cell where it does not.

This module performs no network I/O by itself beyond what NativeTokenClient
does when `complete` is called. Stage 0 only exercises it against a mocked
`_request`.
"""
from __future__ import annotations

import copy
import math

from paretomem.generation.native import NativeTokenClient

TOP_K = 20  # vLLM default --max-logprobs
CONTRACT = "aec_answer_logprob_passthrough_v1"


class AnswerLogprobClient(NativeTokenClient):
    def __init__(self, *, top_k: int = TOP_K, **kwargs):
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be within the server's logprob limit")
        self.top_k = top_k
        self.exchanges: list[dict] = []
        super().__init__(**kwargs)
        if self.backend != "vllm" or self.enable_thinking or self.mcq_decoding != "generate":
            raise ValueError("logprob passthrough requires the original non-thinking vLLM generate path")

    @property
    def identity(self):
        return {**super().identity, "logprob_contract": CONTRACT, "logprob_top_k": self.top_k,
                "not_automatically_enabled_for_existing_jobs": True}

    def _request(self, path, body=None):
        if path != "/v1/completions":
            return super()._request(path, body)
        if body is None or any(k in body for k in ("allowed_token_ids", "structured_outputs", "response_format", "logprobs")):
            raise ValueError("conflicting constraint on the answer request")
        request = {**body, "logprobs": self.top_k, "return_tokens_as_token_ids": True}
        exchange = {"path": path, "native_token_request": copy.deepcopy(request), "native_response": None}
        self.exchanges.append(exchange)
        response = super()._request(path, request)
        exchange["native_response"] = response
        return response

    def last_logprobs(self):
        if not self.exchanges or self.exchanges[-1]["native_response"] is None:
            raise ValueError("no completed exchange")
        return self.exchanges[-1]["native_response"]["choices"][0].get("logprobs")


def _tid(token: str) -> int:
    if not token.startswith("token_id:"):
        raise ValueError("server must return tokens as token ids")
    return int(token.split(":", 1)[1])


def sequence_features(logprobs: dict, special_ids: set[int]) -> dict:
    """Free-text answer confidence from per-token log-probabilities."""
    toks = [_tid(t) for t in logprobs["tokens"]]
    lps = [float(x) for x in logprobs["token_logprobs"]]
    keep = [(t, lp) for t, lp in zip(toks, lps) if t not in special_ids]
    if not keep:
        return {"s1_n": 0, "s1_mean_lp": 0.0, "s1_min_lp": 0.0, "s1_first_lp": 0.0, "s1_first_margin": 0.0,
                "s1_first_entropy": 0.0, "s1_valid": 0.0}
    vals = [lp for _, lp in keep]
    first_index = next(i for i, t in enumerate(toks) if t not in special_ids)
    top = sorted((float(v) for v in logprobs["top_logprobs"][first_index].values()), reverse=True)
    probs = [math.exp(v) for v in top]
    z = sum(probs)
    ent = -sum((p / z) * math.log(p / z) for p in probs if p > 0) / math.log(max(len(probs), 2))
    return {
        "s1_n": len(vals),
        "s1_mean_lp": sum(vals) / len(vals),
        "s1_min_lp": min(vals),
        "s1_first_lp": vals[0],
        "s1_first_margin": (top[0] - top[1]) if len(top) > 1 else 0.0,
        "s1_first_entropy": ent,
        "s1_valid": 1.0,
    }


def choice_features(logprobs: dict, letter_ids: dict[str, int], chosen: str, special_ids: set[int]) -> dict:
    """Four-option confidence read at the first generated answer token.

    Unlike the project's `direct` decoding, the answer is still produced by the
    unchanged generate path. A letter missing from the top-K is assigned the
    smallest reported log-probability (an upper bound) and the record is
    flagged incomplete instead of being silently repaired.
    """
    if set(letter_ids) != set("ABCD") or chosen not in letter_ids:
        raise ValueError("four single-token letters and a valid chosen letter are required")
    toks = [_tid(t) for t in logprobs["tokens"]]
    pos = next((i for i, t in enumerate(toks) if t in letter_ids.values()), None)
    if pos is None:
        return {"s1_p_chosen": 0.0, "s1_margin": 0.0, "s1_entropy": 1.0, "s1_complete": 0.0, "s1_valid": 0.0,
                "s1_probs": {}}
    top = {_tid(k): float(v) for k, v in logprobs["top_logprobs"][pos].items()}
    floor = min(top.values())
    lp = {L: top.get(i, floor) for L, i in letter_ids.items()}
    m = max(lp.values())
    w = {L: math.exp(v - m) for L, v in lp.items()}
    z = sum(w.values())
    p = {L: v / z for L, v in w.items()}
    order = sorted(p.values(), reverse=True)
    others = max(v for L, v in p.items() if L != chosen)
    return {
        "s1_p_chosen": p[chosen],
        "s1_margin": p[chosen] - others,
        "s1_entropy": -sum(v * math.log(v) for v in p.values() if v > 0) / math.log(4.0),
        "s1_complete": float(all(i in top for i in letter_ids.values())),
        "s1_valid": 1.0,
        "s1_probs": p,
        "s1_top_margin": order[0] - order[1],
    }
