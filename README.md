# RAG Evaluation Framework

Score a RAG system on four RAGAS metrics, see which answers are not grounded in their sources, and catch unsupported claims with an LLM judge.

> **Status:** study project with automated tests. The tests use simulated model responses, and this repository contains no benchmark results yet.

## What it does

| Method | Result |
| --- | --- |
| `evaluate_rag()` | Mean faithfulness, answer relevancy, context recall and context precision, plus their average |
| `evaluate_rag()` | Answers with faithfulness below 0.7, ready for failure analysis |
| `evaluate_rag()` | Every score that failed, with its row, metric and error |
| `detect_hallucination()` | The claims that the context does not support, with the judge's confidence |

Two design choices keep the scores honest:

- **A failed score is never counted as zero or hidden.** It appears in `errors`.
- **The overall score is `None` if any metric has no scores.** An average that skips a metric can look better than it is.

## Example

You need Python 3.12, a Google Cloud project with Vertex AI enabled and application default credentials.

```bash
pip install -r requirements.txt
```

```python
from eval.rag_evaluator import RAGEvaluator

evaluator = RAGEvaluator.from_vertex(project="your-project", model="gemini-3.8-flash")

scores = evaluator.evaluate_rag(
    questions=["What is the hotel limit in state capitals?"],
    answers=["The limit is R$ 420 per night."],
    contexts=[["The hotel limit is R$ 420 in capitals and R$ 300 in other cities."]],
    ground_truths=["R$ 420 per night."],
)

print(scores["overall_score"], scores["errors"])
```

## Tests

```bash
pytest
```

The tests cover the scoring rules, failed and missing scores, and the concurrency limit. One test runs the real RAGAS metrics with a scripted model.

## Known limits

- The Vertex AI adapter is tested with a fake client only. It has not been run against the live service.
- The judge has not been compared with human labels, so treat its scores as a signal.

## Next steps

- [ ] Add a small labeled dataset and publish the results with the code that produced them
- [ ] Measure how often the judge agrees with human labels

## License

See [LICENSE](LICENSE).
