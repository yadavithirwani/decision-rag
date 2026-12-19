# Results (128 passages, 256 questions, lexical decision model)

| Method | R@1 all | R@1 same wording | R@1 paraphrased | R@5 all | Candidates read / query |
|---|---|---|---|---|---|
| Flat TF-IDF over all passages | 51.2% | 82.8% | 19.5% | 100.0% | 128 |
| DecisionRAG tree, beam 1 | 40.6% | 70.3% | 10.9% | 61.7% | 17 |
| DecisionRAG tree, beam 2 | 45.3% | 75.8% | 14.8% | 68.4% | 27 |
| DecisionRAG tree, beam 4 | 49.6% | 79.7% | 19.5% | 81.2% | 47 |

## Where navigation goes wrong

Share of questions whose answer is still inside the kept branches after each level:

| Beam | after level 1 | after level 2 |
|---|---|---|
| 1 | 68.0% | 60.8% |
| 2 | 73.0% | 68.4% |
| 4 | 83.6% | 81.2% |

## How good must the decision model be?

Simulated decision model that picks the right branch with probability p at each of the 3 decisions (levels + the final passage choice):

| Per-decision accuracy p | End-to-end R@1, beam 1 | beam 2 |
|---|---|---|
| 80% | 49.6% | 59.0% |
| 90% | 73.0% | 78.1% |
| 95% | 86.7% | 89.8% |
| 99% | 96.5% | 98.4% |
