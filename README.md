<div align="center">

# 🧭 decision-rag

### Retrieval by navigation instead of search

Instead of a retriever scoring every passage, a **decision model walks a topic tree**:<br/>
pick a branch, then a sub-branch, then the passage. Each step is **one forward pass, nothing generated**.

[![tests](https://github.com/yadavithirwani/decision-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/yadavithirwani/decision-rag/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-tree_building-F7931E?logo=scikitlearn&logoColor=white)
![paper](https://img.shields.io/badge/inspired_by-DecisionRAG_(arXiv_2610.35868)-b31b1b)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## The idea

[*Retriever-Free Retrieval: Navigating Documents with Decision Models*](https://arxiv.org/abs/2610.35868) (Wan et al., Cornell, 2026) proposes **DecisionRAG**. The corpus is organised as a tree, from broad topics down to passages. At each node a decision model looks at **all the candidate branches together** and scores them in a single forward pass. The paper reports beating dense retrieval with an 8B reranker by 13.8 R@1 on MultiDoc2Dial and 17.4 Hit@1 on Natural Questions, with no task-specific training.

The paper's code isn't public, and a follow-up systems study found the default setup struggles on long candidate lists. So I built a **small, transparent re-implementation of the idea** to answer the practical questions:

1. How much reading does navigation save versus scoring every passage?
2. Where does it go wrong? (Errors compound down the tree.)
3. **How good must the decision model be at each step** for navigation to win?

## How it works

```
                ┌──────────── root ────────────┐       decision 1: which topic?
                ▼               ▼              ▼
          oncology drugs    suppliers    airline policy   decision 2: which sub-topic?
            ▼       ▼
        dosing   half-life ...                            decision 3: which passage?
```

1. **Build the tree** (`build_tree`): TF-IDF vectors, recursive k-means (branching 6, leaves ≤ 12). Each node gets a summary: top terms plus its most central examples.
2. **Navigate** (`navigate`): beam search from the root. The decision model scores children's summaries **jointly**; keep the top `beam` branches; at the leaves, score the passages.
3. **Plug in any decision model:**
   - `LexicalDecisionModel`: TF-IDF cosine, offline baseline
   - `EmbeddingDecisionModel`: any embedding function
   - `LogprobDecisionModel`: an LLM sees lettered options and we read the probability of each letter from the **first token's logprobs** (`max_tokens=1`). One pass, nothing generated, as in the paper.

## Results

`python -m decision_rag.evaluate` on a synthetic enterprise knowledge base (128 passages across drugs, suppliers, forecasting models and fare policies; 256 questions, half paraphrased):

| Method | R@1 | R@1 paraphrased | Candidates read / query |
|---|---|---|---|
| Flat TF-IDF over all passages | **51.2%** | 19.5% | 128 |
| Tree, beam 1 | 40.6% | 10.9% | **17** (7.5× less) |
| Tree, beam 2 | 45.3% | 14.8% | 27 |
| Tree, beam 4 | 49.6% | 19.5% | 47 |

**How good must the decision model be?** I simulated a decision model that picks the right branch with probability *p* at each of the 3 decisions:

| Per-decision accuracy *p* | End-to-end R@1, beam 1 | beam 2 |
|---|---|---|
| 80% | 49.6% | 59.0% |
| 90% | 73.0% | 78.1% |
| 95% | 86.7% | 89.8% |
| 99% | 96.5% | 98.4% |

## What I take from it

- **Navigation with a weak decision model loses to flat search, but by less than you'd think.** With plain TF-IDF as the decision model, beam 4 gets within 1.6 points of flat retrieval while reading **63% fewer candidates**.
- **Errors compound roughly as *p*^depth.** At 90% per decision, a 3-step walk lands at ~73%. The decision model needs to be **~95%+ accurate per step** to clearly beat a decent flat retriever. That's why DecisionRAG uses a strong LLM as the decision model.
- **Beam width is the cheap insurance.** Going from beam 1 to 2 buys back most of the early-level mistakes for ~60% more reading.
- **Paraphrases are where an LLM should earn its keep.** Lexical matching collapses on "how long does it stay in the body?" vs "half-life". Reading a cluster summary and *understanding* it is exactly what a language model adds.
- **The tree is a precomputed structure.** As critics of the paper note, "retriever-free" still needs clustering up front. Tree quality caps everything downstream.

## Try it with an LLM

```python
from openai import OpenAI
from decision_rag import build_tree, navigate, LogprobDecisionModel, make_corpus

client = OpenAI()
def top_logprobs(prompt):
    r = client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": prompt}],
                                       max_tokens=1, logprobs=True, top_logprobs=20, temperature=0)
    return {t.token.strip(): t.logprob for t in r.choices[0].logprobs.content[0].top_logprobs}

passages, queries = make_corpus()
texts = [p.text for p in passages]
root, vec = build_tree(texts)
hit = navigate(root, "How long does Velrastatin stay in the body?", LogprobDecisionModel(top_logprobs), texts, beam=2)
print(texts[hit.ranked[0]])
```

Any provider that returns top logprobs works (OpenAI-compatible servers, vLLM, llama.cpp).

## Roadmap

- [ ] LLM decision-model results on this benchmark and on a public QA set
- [ ] Better node summaries (LLM-written, built once at index time)
- [ ] Hybrid: flat retrieval for the first hop, navigation within the top cluster

Related: [eval-atlas](https://github.com/yadavithirwani/eval-atlas) (RAG evaluation page) · [agentic-ai-handbook](https://github.com/yadavithirwani/agentic-ai-handbook)

---
<sub>MIT · built by <a href="https://github.com/yadavithirwani">Yadavi Thirwani</a> · paper by Wan, Jünger, Du, Liu, Krishnan & Weinberger</sub>
