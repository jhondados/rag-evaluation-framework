import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

from eval.rag_evaluator import HallucinationVerdict, RAGEvaluator, build_ragas_scorers
from eval.vertex import GeminiEmbeddings, GeminiJudge


class FakeScorer:
    def __init__(self, *values):
        self.values = list(values)
        self.calls = []

    async def ascore(self, **inputs):
        self.calls.append(inputs)
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(value=value)


def evaluate(scorers, rows=2):
    evaluator = RAGEvaluator(llm=None, scorers=scorers, max_concurrency=1)
    return evaluator.evaluate_rag(
        [f"q{i}" for i in range(rows)], [f"a{i}" for i in range(rows)],
        [[f"c{i}"] for i in range(rows)], [f"g{i}" for i in range(rows)])


def test_means_and_low_faithfulness_examples():
    result = evaluate({"faithfulness": FakeScorer(1.0, 0.5), "answer_relevancy": FakeScorer(0.8, 0.6)})
    assert result["mean_faithfulness"] == 0.75
    assert result["overall_score"] == pytest.approx((0.75 + 0.7) / 2)
    assert result["low_faith_examples"] == [{"question": "q1", "answer": "a1", "faithfulness": 0.5}]
    assert result["errors"] == []


def test_each_metric_receives_only_its_inputs():
    recall = FakeScorer(1.0)
    evaluate({"context_recall": recall}, rows=1)
    assert recall.calls == [{"user_input": "q0", "retrieved_contexts": ["c0"], "reference": "g0"}]


def test_failed_score_is_reported_and_not_counted_as_zero():
    result = evaluate({"faithfulness": FakeScorer(RuntimeError("timeout"), 0.9)})
    assert result["mean_faithfulness"] == 0.9
    assert result["errors"] == [{"row": 0, "metric": "faithfulness", "error": "RuntimeError: timeout"}]


def test_nan_is_an_error():
    result = evaluate({"faithfulness": FakeScorer(float("nan"), 1.0)})
    assert result["mean_faithfulness"] == 1.0
    assert len(result["errors"]) == 1


def test_overall_score_is_missing_when_a_metric_has_no_scores():
    result = evaluate({"faithfulness": FakeScorer(1.0), "answer_relevancy": FakeScorer(ValueError("x"))}, rows=1)
    assert result["mean_answer_relevancy"] is None
    assert result["overall_score"] is None


def test_invalid_datasets_are_rejected():
    evaluator = RAGEvaluator(None, {"faithfulness": FakeScorer()})
    with pytest.raises(ValueError, match="same length"):
        evaluator.evaluate_rag(["q"], ["a", "b"], [["c"]], ["g"])
    with pytest.raises(ValueError, match="empty"):
        evaluator.evaluate_rag([], [], [], [])


def test_concurrency_limit_is_respected():
    active = peak = 0

    class Slow:
        async def ascore(self, **_):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return SimpleNamespace(value=1.0)

    RAGEvaluator(None, {"faithfulness": Slow()}, max_concurrency=2).evaluate_rag(
        ["q"] * 6, ["a"] * 6, [["c"]] * 6, ["g"] * 6)
    assert peak == 2


class ScriptedLLM(InstructorBaseRagasLLM):
    """Answers each structured request of the real RAGAS metrics by its output fields."""

    def _reply(self, model):
        fields = set(model.model_fields)
        if fields == {"statements"}:
            item = model.model_fields["statements"].annotation.__args__[0]
            if item is str:
                return model(statements=["Rooms cost up to R$ 420.", "Breakfast is free."])
            return model(statements=[item(statement="s1", reason="r", verdict=1),
                                     item(statement="s2", reason="r", verdict=0)])
        if fields == {"question", "noncommittal"}:
            return model(question="What is the limit?", noncommittal=0)
        if fields == {"classifications"}:
            item = model.model_fields["classifications"].annotation.__args__[0]
            return model(classifications=[item(statement="s", reason="r", attributed=1)])
        if fields == {"reason", "verdict"}:
            return model(reason="r", verdict=1)
        raise AssertionError(f"Unexpected request: {model.__name__} {fields}")

    def generate(self, prompt, response_model):
        return self._reply(response_model)

    async def agenerate(self, prompt, response_model):
        return self._reply(response_model)


class SameVector(BaseRagasEmbedding):
    def embed_text(self, text, **_):
        return [1.0, 0.0]

    async def aembed_text(self, text, **_):
        return [1.0, 0.0]


def test_runs_with_the_real_ragas_metrics():
    llm = ScriptedLLM()
    result = RAGEvaluator(llm, build_ragas_scorers(llm, SameVector())).evaluate_rag(
        ["What is the limit?"], ["R$ 420, with free breakfast."], [["The limit is R$ 420."]], ["R$ 420."])
    assert result["errors"] == []
    assert result["mean_faithfulness"] == 0.5  # one of two claims is supported
    assert result["mean_answer_relevancy"] == pytest.approx(1.0)
    assert result["mean_context_recall"] == pytest.approx(1.0)
    assert result["mean_context_precision"] == pytest.approx(1.0)


class FakeModels:
    def __init__(self, text):
        self.text, self.request = text, None

    def generate_content(self, **request):
        self.request = request
        return SimpleNamespace(text=self.text)

    def embed_content(self, model, contents):
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])


def test_hallucination_judge_sees_the_whole_context():
    models = FakeModels('{"unsupported_claims": ["Breakfast is free."], "confidence": 0.9}')
    evaluator = RAGEvaluator(GeminiJudge(SimpleNamespace(models=models), "m"), {"faithfulness": FakeScorer()})
    result = evaluator.detect_hallucination("Breakfast is free.", "x" * 5000 + "END")
    assert result == {"hallucination_detected": True, "confidence": 0.9,
                      "unsupported_claims": ["Breakfast is free."]}
    assert "END" in models.request["contents"]  # the old code stopped at 2,000 characters


@pytest.mark.parametrize("text", ['{"unsupported_claims": [], "confidence": 7}', "not json"])
def test_invalid_judge_output_raises(text):
    judge = GeminiJudge(SimpleNamespace(models=FakeModels(text)), "m")
    with pytest.raises(ValidationError):
        judge.generate("p", HallucinationVerdict)


def test_empty_judge_output_raises():
    with pytest.raises(ValueError, match="empty"):
        GeminiJudge(SimpleNamespace(models=FakeModels(None)), "m").generate("p", HallucinationVerdict)


def test_embeddings_adapter():
    assert GeminiEmbeddings(SimpleNamespace(models=FakeModels("")), "m").embed_text("a") == [0.1, 0.2]
