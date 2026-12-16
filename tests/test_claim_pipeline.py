import json
from types import SimpleNamespace

import pytest

from alisa.claim_pipeline import run_claim_pipeline
from alisa.parser import as_client


class FakeCompletions:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = json.dumps(self.results.pop(0), ensure_ascii=False)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=content, refusal=None),
            )]
        )


def finding(source, text):
    return {"source": source, "finding": text}


def answer(verdict="partially_supported"):
    return {
        "verdict": verdict,
        "conclusion": "Есть ограниченные подтверждения, но данных недостаточно для сильного вывода.",
        "supporting_evidence": [finding("paper-1#results", "Наблюдался эффект.")],
        "limitations_and_counterevidence": [finding("paper-2#limits", "Малая выборка.")],
        "confidence": "medium",
    }


EVIDENCE = [
    {"source": "paper-1#results", "text": "Результат исследования: наблюдался эффект."},
    {"source": "paper-2#limits", "text": "Ограничение: малая выборка."},
]


def test_two_agent_pipeline_uses_same_evidence_and_synthesizes():
    completions = FakeCompletions([
        {"findings": [finding("paper-1#results", "Наблюдался эффект.")], "notes": ""},
        {"findings": [finding("paper-2#limits", "Малая выборка.")], "notes": ""},
        answer(),
    ])
    result = run_claim_pipeline(
        "Утверждение о научном эффекте", EVIDENCE, as_client(completions)
    )

    assert result["verdict"] == "partially_supported"
    assert result["mode"] == "two_agents"
    assert result["model_calls"] == 3
    assert result["agent_analyses"]["support"]["findings"][0]["source"] == "paper-1#results"
    assert result["agent_analyses"]["challenge"]["findings"][0]["source"] == "paper-2#limits"
    payloads = [json.loads(call["messages"][1]["content"]) for call in completions.calls]
    assert payloads[0]["evidence"] == payloads[1]["evidence"] == payloads[2]["evidence"]
    assert payloads[2]["agent_analyses"]["support"]["findings"]
    assert all(call["response_format"]["type"] == "json_schema" for call in completions.calls)


def test_single_agent_mode_makes_one_call():
    completions = FakeCompletions([answer("supported")])
    result = run_claim_pipeline(
        "Утверждение", EVIDENCE, as_client(completions), mode="single_agent"
    )
    assert result["mode"] == "single_agent"
    assert result["model_calls"] == 1
    assert result["agent_analyses"] is None
    assert len(completions.calls) == 1


def test_rejects_unknown_source_citation():
    bad = answer()
    bad["supporting_evidence"] = [finding("made-up-paper", "Что-то подтверждает тезис.")]
    completions = FakeCompletions([bad])
    with pytest.raises(ValueError, match="отсутствующий источник"):
        run_claim_pipeline(
            "Утверждение", EVIDENCE, as_client(completions), mode="single_agent"
        )


def test_synthesizes_without_an_invalid_intermediate_citation():
    completions = FakeCompletions([
        {"findings": [finding("paper-1#results", "Наблюдался эффект.")], "notes": ""},
        {"findings": [finding("unknown", "Вывод без опоры.")], "notes": ""},
        answer(),
    ])
    result = run_claim_pipeline("Утверждение", EVIDENCE, as_client(completions))

    synthesis = json.loads(completions.calls[2]["messages"][1]["content"])
    assert result["verdict"] == "partially_supported"
    assert synthesis["agent_analyses"]["challenge"]["findings"] == []
    schema = completions.calls[1]["response_format"]["json_schema"]["schema"]
    allowed = schema["properties"]["findings"]["items"]["properties"]["source"]["enum"]
    assert allowed == ["paper-1#results", "paper-2#limits"]


def test_rejects_invalid_input_and_mode():
    client = as_client(FakeCompletions([]))
    with pytest.raises(ValueError, match="пустым"):
        run_claim_pipeline("  ", EVIDENCE, client)
    with pytest.raises(ValueError, match="mode"):
        run_claim_pipeline("Тезис", EVIDENCE, client, mode="three_agents")
    with pytest.raises(ValueError, match="source ID"):
        run_claim_pipeline("Тезис", [{"text": "нет ID"}], client)
