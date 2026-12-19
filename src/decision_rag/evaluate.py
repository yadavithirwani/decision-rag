"""Compare flat retrieval with tree navigation and write results/RESULTS.md.

    python -m decision_rag.evaluate
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .corpus import make_corpus
from .decision import LexicalDecisionModel, NoisyOracleDecisionModel
from .tree import build_tree, flat_retrieve, navigate


def run(branching: int = 6, leaf_size: int = 12, beams=(1, 2, 4), seed: int = 0) -> dict:
    passages, queries = make_corpus(seed)
    texts = [p.text for p in passages]
    root, vec = build_tree(texts, branching=branching, leaf_size=leaf_size, seed=seed)
    X = vec.transform(texts)
    rows = []

    def score(name, ranked_lists, cost, extra=None):
        for subset, label in ((lambda q: True, "all"), (lambda q: not q.paraphrased, "same wording"),
                              (lambda q: q.paraphrased, "paraphrased")):
            idx = [i for i, q in enumerate(queries) if subset(q)]
            r1 = np.mean([ranked_lists[i][:1] == [queries[i].gold] for i in idx])
            r5 = np.mean([queries[i].gold in ranked_lists[i][:5] for i in idx])
            rows.append({"method": name, "subset": label, "R@1": r1, "R@5": r5, "cost": cost, **(extra or {})})

    flat = [flat_retrieve(q.text, vec, X, k=10) for q in queries]
    score("Flat TF-IDF over all passages", flat, len(texts))

    level_acc = {}
    for b in beams:
        model = LexicalDecisionModel(vec)
        res = [navigate(root, q.text, model, texts, beam=b, gold=q.gold) for q in queries]
        depth = max(len(r.path_ok) for r in res)
        level_acc[b] = [np.mean([r.path_ok[d] for r in res if len(r.path_ok) > d]) for d in range(depth)]
        score(f"DecisionRAG tree, beam {b}", [r.ranked for r in res], float(np.mean([r.candidates_read for r in res])),
              {"decisions": float(np.mean([r.decisions for r in res]))})
    # How good must the decision model be? Simulated per-decision accuracy -> end-to-end R@1.
    members = {}
    def walk(n):
        members[n.summary] = set(n.passage_ids)
        for c in n.children:
            walk(c)
    walk(root)
    oracle = {}
    for acc in (0.8, 0.9, 0.95, 0.99):
        for b in (1, 2):
            hits = []
            for qi, q in enumerate(queries):
                m = NoisyOracleDecisionModel(lambda c, g=q.gold: g in members.get(c, set()) or c == texts[g], acc, seed=qi)
                hits.append(navigate(root, q.text, m, texts, beam=b).ranked[:1] == [q.gold])
            oracle[(acc, b)] = float(np.mean(hits))
    return {"rows": rows, "level_acc": level_acc, "oracle": oracle, "n_passages": len(texts), "n_queries": len(queries),
            "depth": max(len(v) for v in level_acc.values())}


def to_markdown(out: dict) -> str:
    md = [f"# Results ({out['n_passages']} passages, {out['n_queries']} questions, lexical decision model)", "",
          "| Method | R@1 all | R@1 same wording | R@1 paraphrased | R@5 all | Candidates read / query |",
          "|---|---|---|---|---|---|"]
    methods = list(dict.fromkeys(r["method"] for r in out["rows"]))
    for m in methods:
        g = {r["subset"]: r for r in out["rows"] if r["method"] == m}
        md.append(f"| {m} | {g['all']['R@1']:.1%} | {g['same wording']['R@1']:.1%} | {g['paraphrased']['R@1']:.1%} | "
                  f"{g['all']['R@5']:.1%} | {g['all']['cost']:.0f} |")
    md += ["", "## Where navigation goes wrong", "", "Share of questions whose answer is still inside the kept branches after each level:", "",
           "| Beam | " + " | ".join(f"after level {d + 1}" for d in range(out["depth"])) + " |",
           "|---|" + "---|" * out["depth"]]
    for b, acc in out["level_acc"].items():
        md.append(f"| {b} | " + " | ".join(f"{a:.1%}" for a in acc) + " |")
    md += ["", "## How good must the decision model be?", "",
           f"Simulated decision model that picks the right branch with probability p at each of the {out['depth'] + 1} decisions "
           "(levels + the final passage choice):", "",
           "| Per-decision accuracy p | End-to-end R@1, beam 1 | beam 2 |", "|---|---|---|"]
    for acc in sorted({a for a, _ in out["oracle"]}):
        md.append(f"| {acc:.0%} | {out['oracle'][(acc, 1)]:.1%} | {out['oracle'][(acc, 2)]:.1%} |")
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/RESULTS.md")
    a = ap.parse_args(argv)
    text = to_markdown(run())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
