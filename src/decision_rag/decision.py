"""Decision models: score ALL candidate branches for a query jointly, in one call, without generating text.

`choose(query, candidates) -> probabilities over candidates`.

* LexicalDecisionModel: TF-IDF cosine + softmax. Offline baseline, no model needed.
* EmbeddingDecisionModel: any `embed(list[str]) -> np.ndarray`.
* LogprobDecisionModel: an LLM reads the options once and we read the probability of each
  option letter from the logprobs of the *first token*: one forward pass, nothing generated.
"""
from __future__ import annotations

import string
from typing import Callable, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class DecisionModel(Protocol):
    calls: int

    def choose(self, query: str, candidates: list[str]) -> np.ndarray: ...


def _softmax(x: np.ndarray, temp: float) -> np.ndarray:
    z = (x - x.max()) / max(temp, 1e-9)
    e = np.exp(z)
    return e / e.sum()


class LexicalDecisionModel:
    def __init__(self, vectorizer: TfidfVectorizer, temperature: float = 0.05):
        self.vec, self.temp, self.calls = vectorizer, temperature, 0

    def choose(self, query: str, candidates: list[str]) -> np.ndarray:
        self.calls += 1
        q = self.vec.transform([query])
        c = self.vec.transform(candidates)
        sims = (c @ q.T).toarray().ravel()
        return _softmax(sims, self.temp)


class EmbeddingDecisionModel:
    def __init__(self, embed: Callable[[list[str]], np.ndarray], temperature: float = 0.05):
        self.embed, self.temp, self.calls = embed, temperature, 0

    def choose(self, query: str, candidates: list[str]) -> np.ndarray:
        self.calls += 1
        v = self.embed([query] + candidates)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return _softmax(v[1:] @ v[0], self.temp)


PROMPT = """You are navigating a document collection to find the passage that answers a question.

Question: {query}

Options:
{options}

Which option most likely contains the answer? Reply with the option letter only."""


class LogprobDecisionModel:
    """`top_logprobs(prompt) -> dict[token, logprob]` for the first generated token.

    With an OpenAI-compatible API:
        def top_logprobs(prompt):
            r = client.chat.completions.create(model=..., messages=[{"role": "user", "content": prompt}],
                                               max_tokens=1, logprobs=True, top_logprobs=20, temperature=0)
            return {t.token.strip(): t.logprob for t in r.choices[0].logprobs.content[0].top_logprobs}
    """

    LETTERS = string.ascii_uppercase

    def __init__(self, top_logprobs: Callable[[str], dict[str, float]], max_chars: int = 400):
        self.top_logprobs, self.max_chars, self.calls = top_logprobs, max_chars, 0

    def prompt(self, query: str, candidates: list[str]) -> str:
        if len(candidates) > len(self.LETTERS):
            raise ValueError(f"at most {len(self.LETTERS)} candidates per decision; lower the branching factor")
        opts = "\n".join(f"{self.LETTERS[i]}. {c[:self.max_chars]}" for i, c in enumerate(candidates))
        return PROMPT.format(query=query, options=opts)

    def choose(self, query: str, candidates: list[str]) -> np.ndarray:
        self.calls += 1
        lp = self.top_logprobs(self.prompt(query, candidates))
        scores = np.array([lp.get(self.LETTERS[i], -1e9) for i in range(len(candidates))], dtype=float)
        if not np.isfinite(scores).any() or scores.max() <= -1e8:
            return np.full(len(candidates), 1 / len(candidates))
        return _softmax(scores, 1.0)


class NoisyOracleDecisionModel:
    """For design studies only: knows which candidate holds the answer and picks it with probability
    `accuracy` (otherwise a random wrong one). Answers "how good must my decision model be per level?"."""

    def __init__(self, contains_gold: Callable[[str], bool], accuracy: float, seed: int = 0):
        self.contains_gold, self.accuracy, self.calls = contains_gold, accuracy, 0
        self.rng = np.random.default_rng(seed)

    def choose(self, query: str, candidates: list[str]) -> np.ndarray:
        self.calls += 1
        n = len(candidates)
        good = [i for i, c in enumerate(candidates) if self.contains_gold(c)]
        p = np.full(n, 1e-6)
        if good and (n == 1 or self.rng.random() < self.accuracy):
            p[good[0]] = 1.0
        else:
            wrong = [i for i in range(n) if i not in good] or list(range(n))
            p[self.rng.choice(wrong)] = 1.0
        return p / p.sum()
