import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.expanduser("~/ParetoMem/src"))

TOKENIZER = "/mnt/data2/cks/csemem-posttrained31-pilot-20261028-v1/model"
MODEL_ALIAS = "csemem-coder390-FP8-20261104-v1"


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)


class FakeServer:
    """Stands in for NativeTokenClient._request. No socket is ever opened."""

    def __init__(self, tokenizer, answer="B", first_top=None):
        self.tok, self.answer, self.first_top, self.bodies = tokenizer, answer, first_top, []

    def __call__(self, client, path, body=None):
        if path == "/v1/models":
            return {"data": [{"id": MODEL_ALIAS}]}
        assert path == "/v1/completions"
        self.bodies.append(body)
        if "allowed_token_ids" in body:  # project's direct-choice path
            ids = body["allowed_token_ids"]
            lps = [-0.2, -2.0, -3.0, -4.0]
            top = {f"token_id:{i}": lp for i, lp in zip(ids, lps)}
            return {"usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 1},
                    "choices": [{"text": "A", "logprobs": {"top_logprobs": [top]}}]}
        out = self.tok.encode(self.answer, add_special_tokens=False)
        resp = {"usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(out)},
                "choices": [{"text": self.answer}]}
        if "logprobs" in body:
            tops = []
            for k, t in enumerate(out):
                top = {f"token_id:{t}": -0.1 * (k + 1), "token_id:1": -5.0}
                if k == 0 and self.first_top:
                    top.update(self.first_top)
                tops.append(top)
            resp["choices"][0]["logprobs"] = {"tokens": [f"token_id:{t}" for t in out],
                                              "token_logprobs": [-0.1 * (k + 1) for k in range(len(out))],
                                              "top_logprobs": tops}
        return resp


@pytest.fixture()
def fake_server(tokenizer, monkeypatch):
    from paretomem.generation.native import NativeTokenClient

    def install(**kw):
        server = FakeServer(tokenizer, **kw)
        monkeypatch.setattr(NativeTokenClient, "_request", lambda self, path, body=None: server(self, path, body))
        return server
    return install


def client_kwargs(tokenizer, **extra):
    return dict(backend="vllm", base_url="http://127.0.0.1:1", model=MODEL_ALIAS, tokenizer_path=TOKENIZER,
                enable_thinking=False, max_input_tokens=49152, context_length=57344, tokenizer=tokenizer, **extra)
