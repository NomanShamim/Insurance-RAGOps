# Evaluation: baseline

- Collection: `insurance_policies (default)`, top-k: 5
- Generation model: gemini-2.5-flash (mode: gemini); judge model: gemini-3.5-flash-lite
- Questions in set: 55 - completed: 55, failed: 0, pending: 0
- Request errors: 0, judge errors: 0

| Metric (answerable questions) | Value |
|---|---|
| faithfulness | 1.0 |
| answer_relevancy | 0.7091 |
| context_precision | 0.6666 |
| context_recall | 0.7459 |
| answer_correctness | 0.6636 |
| false_abstention_rate | 0.2093 |

| Category | n | Metrics |
|---|---|---|
| complex_conditional | 11 | faithfulness=1.0, answer_relevancy=0.6474, context_precision=0.5894, context_recall=0.75, answer_correctness=0.6115 |
| cross_document | 10 | faithfulness=1.0, answer_relevancy=0.5395, context_precision=0.6922, context_recall=0.4638, answer_correctness=0.4518 |
| exclusions_limitations | 6 | faithfulness=1.0, answer_relevancy=0.8785, context_precision=0.8583, context_recall=0.8222, answer_correctness=0.9386 |
| irrelevant | 6 | abstention_accuracy=1.0 |
| simple_factual | 16 | faithfulness=1.0, answer_relevancy=0.7939, context_precision=0.6317, context_recall=0.8906, answer_correctness=0.7288 |
| unanswerable | 6 | abstention_accuracy=1.0 |

Latency (client): avg 3.4428 s, P50 2.42 s, P95 9.494 s; server avg 3.3987 s

Tokens per LLM call: input 2704.28, output 136.2; estimated generation cost 0.057589 USD
