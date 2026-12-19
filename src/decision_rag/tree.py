"""Build a topic tree over the corpus (recursive k-means), then navigate it with a decision model."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from .decision import DecisionModel


@dataclass
class Node:
    summary: str
    passage_ids: list[int]
    children: list["Node"] = field(default_factory=list)
    depth: int = 0

    @property
    def is_leaf(self) -> bool:
        return not self.children


def _summary(X, ids, vec: TfidfVectorizer, texts: list[str], n_terms: int = 8, n_examples: int = 2) -> str:
    sub = X[ids]
    centroid = np.asarray(sub.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()[np.argsort(-centroid)[:n_terms]]
    central = np.argsort(-(sub @ centroid))[:n_examples]
    examples = " | ".join(texts[ids[i]][:120] for i in central)
    return f"Topics: {', '.join(terms)}. Examples: {examples}"


def build_tree(texts: list[str], branching: int = 6, leaf_size: int = 12, seed: int = 0,
               vectorizer: TfidfVectorizer | None = None) -> tuple[Node, TfidfVectorizer]:
    vec = vectorizer or TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    X = vec.fit_transform(texts)

    def split(ids: list[int], depth: int) -> Node:
        node = Node(_summary(X, ids, vec, texts), ids, depth=depth)
        if len(ids) <= leaf_size:
            return node
        k = min(branching, len(ids))
        labels = KMeans(k, n_init=4, random_state=seed).fit_predict(X[ids])
        groups = [[ids[i] for i in np.where(labels == c)[0]] for c in range(k)]
        groups = [g for g in groups if g]
        if len(groups) == 1:              # can't split further
            return node
        node.children = [split(g, depth + 1) for g in groups]
        return node

    return split(list(range(len(texts))), 0), vec


@dataclass
class NavResult:
    ranked: list[int]
    decisions: int
    candidates_read: int
    path_ok: list[bool]


def navigate(root: Node, query: str, model: DecisionModel, texts: list[str], beam: int = 1,
             gold: int | None = None) -> NavResult:
    """Beam search from the root. At each level the model scores the children's summaries jointly and
    keeps the top `beam` branches. At the leaves it scores the passages themselves."""
    frontier = [(root, 1.0)]
    decisions = read = 0
    path_ok: list[bool] = []
    while any(not n.is_leaf for n, _ in frontier):
        scored = []
        for node, p in frontier:
            if node.is_leaf:
                scored.append((node, p))
                continue
            probs = model.choose(query, [c.summary for c in node.children])
            decisions += 1
            read += len(node.children)
            scored += [(c, p * float(q)) for c, q in zip(node.children, probs)]
        frontier = sorted(scored, key=lambda t: -t[1])[:beam]
        if gold is not None:
            path_ok.append(any(gold in n.passage_ids for n, _ in frontier))
    pool = [pid for n, _ in frontier for pid in n.passage_ids]
    probs = model.choose(query, [texts[i] for i in pool])
    decisions += 1
    read += len(pool)
    ranked = [pool[i] for i in np.argsort(-probs)]
    return NavResult(ranked, decisions, read, path_ok)


def flat_retrieve(query: str, vec: TfidfVectorizer, X, k: int = 10) -> list[int]:
    """The usual first stage: score every passage against the query."""
    sims = (X @ vec.transform([query]).T).toarray().ravel()
    return list(np.argsort(-sims)[:k])
