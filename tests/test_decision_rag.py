import numpy as np
import pytest

from decision_rag.corpus import make_corpus
from decision_rag.decision import LexicalDecisionModel, LogprobDecisionModel, NoisyOracleDecisionModel
from decision_rag.evaluate import main
from decision_rag.tree import build_tree, flat_retrieve, navigate


@pytest.fixture(scope="module")
def setup():
    passages, queries = make_corpus()
    texts = [p.text for p in passages]
    root, vec = build_tree(texts, branching=6, leaf_size=12)
    return passages, queries, texts, root, vec


def leaves(n):
    return [n] if n.is_leaf else [l for c in n.children for l in leaves(c)]


def test_corpus_has_two_questions_per_passage(setup):
    passages, queries, *_ = setup
    assert len(queries) == 2 * len(passages)
    assert sum(q.paraphrased for q in queries) == len(passages)


def test_tree_partitions_every_passage_once(setup):
    _, _, texts, root, _ = setup
    ids = [i for l in leaves(root) for i in l.passage_ids]
    assert sorted(ids) == list(range(len(texts)))
    assert all(len(l.passage_ids) <= 12 or not l.children for l in leaves(root))


def test_navigation_reads_fewer_candidates_than_flat(setup):
    _, queries, texts, root, vec = setup
    r = navigate(root, queries[0].text, LexicalDecisionModel(vec), texts, beam=1)
    assert r.candidates_read < len(texts) and r.decisions >= 2


def test_flat_retrieval_finds_exact_wording(setup):
    _, queries, texts, _, vec = setup
    X = vec.transform(texts)
    hits = np.mean([q.gold in flat_retrieve(q.text, vec, X, k=5) for q in queries if not q.paraphrased])
    assert hits > 0.9


def test_perfect_decision_model_gets_everything(setup):
    _, queries, texts, root, _ = setup
    members = {}

    def walk(n):
        members[n.summary] = set(n.passage_ids)
        [walk(c) for c in n.children]
    walk(root)
    for q in queries[:40]:
        m = NoisyOracleDecisionModel(lambda c, g=q.gold: g in members.get(c, set()) or c == texts[g], accuracy=1.0)
        assert navigate(root, q.text, m, texts).ranked[0] == q.gold


def test_logprob_model_reads_letter_probabilities():
    seen = {}

    def fake_top_logprobs(prompt):
        seen["prompt"] = prompt
        return {"B": -0.1, "A": -2.5, "Z": -0.01}  # Z is not an option and must be ignored

    m = LogprobDecisionModel(fake_top_logprobs)
    p = m.choose("what is the dose?", ["dose info", "lead time info", "baggage info"])
    assert p.argmax() == 1 and abs(p.sum() - 1) < 1e-9 and p[2] < 1e-6
    assert "A. dose info" in seen["prompt"] and "C. baggage info" in seen["prompt"]


def test_logprob_model_falls_back_to_uniform():
    m = LogprobDecisionModel(lambda prompt: {"hello": -0.1})
    assert np.allclose(m.choose("q", ["a", "b"]), [0.5, 0.5])


def test_evaluate_writes_results(tmp_path):
    out = tmp_path / "r.md"
    main(["--out", str(out)])
    assert "How good must the decision model be" in out.read_text()
