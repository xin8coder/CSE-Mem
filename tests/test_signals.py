import math

import pytest
from conftest import client_kwargs

from aec import prompts
from aec.logprob_client import AnswerLogprobClient, choice_features, sequence_features

CTX = "[Evidence 1] John's father signed John up for a local basketball league when John turned ten.\n" \
      "[Evidence 2] John watched NBA games with his father."
Q = "How did John get introduced to basketball?"


# ----------------------------------------------------------------------- S1
def test_logprob_request_differs_only_by_logprob_fields(tokenizer, fake_server):
    from paretomem.generation.native import NativeTokenClient
    server = fake_server(answer="his father signed him up")
    plain = NativeTokenClient(**client_kwargs(tokenizer)).complete(system="", user=CTX + "\n\nQuestion: " + Q, max_tokens=64)
    lp_client = AnswerLogprobClient(**client_kwargs(tokenizer))
    got = lp_client.complete(system="", user=CTX + "\n\nQuestion: " + Q, max_tokens=64)
    a, b = server.bodies
    assert {k: v for k, v in b.items() if k not in ("logprobs", "return_tokens_as_token_ids")} == a
    assert b["logprobs"] == 20 and b["return_tokens_as_token_ids"] is True
    assert got.text == plain.text == "his father signed him up"       # the answer itself is untouched
    assert lp_client.identity["logprob_contract"] == "aec_answer_logprob_passthrough_v1"


def test_logprob_client_refuses_other_decoding_paths(tokenizer):
    with pytest.raises(ValueError):
        AnswerLogprobClient(**client_kwargs(tokenizer, mcq_decoding="direct"))
    with pytest.raises(ValueError):
        AnswerLogprobClient(**{**client_kwargs(tokenizer), "enable_thinking": True})


def test_sequence_features(tokenizer, fake_server):
    fake_server(answer="abstract art")
    c = AnswerLogprobClient(**client_kwargs(tokenizer))
    c.complete(system="", user="x", max_tokens=8)
    f = sequence_features(c.last_logprobs(), set(tokenizer.all_special_ids))
    n = f["s1_n"]
    assert n >= 1 and f["s1_valid"] == 1.0
    assert f["s1_first_lp"] == pytest.approx(-0.1)
    assert f["s1_min_lp"] == pytest.approx(-0.1 * n)
    assert f["s1_mean_lp"] == pytest.approx(-0.1 * (n + 1) / 2)
    assert f["s1_first_margin"] == pytest.approx(4.9)
    assert 0.0 <= f["s1_first_entropy"] <= 1.0


def test_choice_letters_are_single_distinct_tokens(tokenizer):
    ids = [tokenizer.encode(L, add_special_tokens=False) for L in "ABCD"]
    assert all(len(i) == 1 for i in ids) and len({i[0] for i in ids}) == 4


def test_choice_features_complete_and_incomplete(tokenizer, fake_server):
    letters = {L: tokenizer.encode(L, add_special_tokens=False)[0] for L in "ABCD"}
    full = {f"token_id:{letters[L]}": lp for L, lp in zip("ABCD", (-3.0, -0.1, -4.0, -5.0))}
    fake_server(answer="B", first_top=full)
    c = AnswerLogprobClient(**client_kwargs(tokenizer))
    out = c.complete(system="s", user="q", max_tokens=4)
    assert out.text == "B"
    f = choice_features(c.last_logprobs(), letters, "B", set(tokenizer.all_special_ids))
    assert f["s1_complete"] == 1.0 and sum(f["s1_probs"].values()) == pytest.approx(1.0)
    assert f["s1_p_chosen"] == max(f["s1_probs"].values()) and f["s1_margin"] > 0
    # a letter missing from the top-K is flagged, not silently repaired
    part = {k: v for k, v in full.items() if k != f"token_id:{letters['D']}"}
    fake_server(answer="B", first_top=part)
    c2 = AnswerLogprobClient(**client_kwargs(tokenizer))
    c2.complete(system="s", user="q", max_tokens=4)
    g = choice_features(c2.last_logprobs(), letters, "B", set(tokenizer.all_special_ids))
    assert g["s1_complete"] == 0.0 and g["s1_valid"] == 1.0


# ----------------------------------------------------------------------- S2
def test_verification_prompt_uses_existing_direct_choice_path(tokenizer, fake_server):
    from paretomem.generation.client import _direct_choice_format
    from paretomem.generation.native import NativeTokenClient
    system, user, mapping = prompts.build_verification(context=CTX, question=Q, answer="watched NBA games")
    assert system == "" and user.startswith(CTX + "\n\n")
    assert _direct_choice_format(user) == "final_answer"
    assert "Lake" not in user and "gold" not in user.lower() and "reference" not in user.lower()
    server = fake_server()
    res = NativeTokenClient(**client_kwargs(tokenizer, mcq_decoding="direct")).complete(system=system, user=user, max_tokens=1)
    body = server.bodies[-1]
    assert body["max_tokens"] == 1 and len(body["allowed_token_ids"]) == 4
    assert set(res.choice_probabilities) == set("ABCD")
    f = prompts.verification_features(res.choice_probabilities, mapping)
    assert f["s2_valid"] == 1.0 and f["s2_supported"] == pytest.approx(res.choice_probabilities["A"])
    assert f["s2_supported"] + f["s2_partial"] + f["s2_contradicted"] + f["s2_insufficient"] == pytest.approx(1.0)


def test_verification_option_order_can_be_rotated():
    _, u0, m0 = prompts.build_verification(context=CTX, question=Q, answer="x", order=0)
    _, u1, m1 = prompts.build_verification(context=CTX, question=Q, answer="x", order=1)
    assert m0["A"] == "supported" and m1["D"] == "supported" and u0 != u1
    probs = {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4}
    assert prompts.verification_features(probs, m1)["s2_supported"] == 0.4
    assert prompts.verification_features({}, m0)["s2_valid"] == 0.0


def test_s2_and_s3_share_the_context_prefix(tokenizer):
    _, u2, _ = prompts.build_verification(context=CTX, question=Q, answer="x")
    _, u3 = prompts.build_citation(context=CTX, question=Q, answer="x")
    shared = len(tokenizer.encode(CTX, add_special_tokens=False))
    a, b = tokenizer.encode(u2, add_special_tokens=False), tokenizer.encode(u3, add_special_tokens=False)
    common = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    assert common >= shared - 2          # the whole context is a common token prefix


# ----------------------------------------------------------------------- S3
def test_citation_schema_is_valid_and_prompt_has_no_labels():
    from jsonschema import Draft202012Validator
    Draft202012Validator.check_schema(prompts.S3_SCHEMA)
    ok = {"evidence_ids": [1], "quote": "signed John up for a local basketball league", "covers": "full"}
    Draft202012Validator(prompts.S3_SCHEMA).validate(ok)
    with pytest.raises(Exception):
        Draft202012Validator(prompts.S3_SCHEMA).validate({**ok, "answer": "new answer"})   # cannot rewrite the answer
    _, user = prompts.build_citation(context=CTX, question=Q, answer="x")
    assert user.startswith(CTX + "\n\n") and "reference" not in user.lower()


def test_evidence_units_and_citation_checks():
    units = prompts.evidence_units(CTX)
    assert set(units) == {1, 2} and units[2].startswith("John watched")
    good = {"evidence_ids": [1], "quote": "signed John up for a local basketball league", "covers": "full"}
    f = prompts.citation_features(good, context=CTX, answer_text="his father signed John up for a local league",
                                  anchor_context="[Evidence 1] John watched NBA games with his father.")
    assert f["s3_ids_exist"] == f["s3_quote_in_cited"] == f["s3_quote_in_context"] == f["s3_full"] == 1.0
    assert f["s3_quote_in_anchor"] == 0.0 and f["s3_answer_in_quote"] > 0.5
    wrong_unit = {**good, "evidence_ids": [2]}
    g = prompts.citation_features(wrong_unit, context=CTX, answer_text="x")
    assert g["s3_quote_in_cited"] == 0.0 and g["s3_quote_in_context"] == 1.0
    invented = {**good, "quote": "John joined the school team in 2015"}
    assert prompts.citation_features(invented, context=CTX, answer_text="x")["s3_quote_in_context"] == 0.0
    missing = {**good, "evidence_ids": [7]}
    assert prompts.citation_features(missing, context=CTX, answer_text="x")["s3_ids_exist"] == 0.0
    assert prompts.citation_features(None, context=CTX, answer_text="x")["s3_valid"] == 0.0
    assert prompts.citation_features({"quote": "x"}, context=CTX, answer_text="x")["s3_valid"] == 0.0
