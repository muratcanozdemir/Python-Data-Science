import io
import json
import tarfile

import numpy as np
import pytest
import torch

from pyds.language import rag


def make_archive(path):
    files = {
        "data/corpus.jsonl": [{"doc_id": 7, "title": "T", "abstract": ["A one.", "B two."], "structured": False}],
        "data/claims_train.jsonl": [
            {"id": 1, "claim": "x", "evidence": {"7": [{"sentences": [0], "label": "SUPPORT"}]}, "cited_doc_ids": [7]},
            {"id": 2, "claim": "y", "evidence": {}, "cited_doc_ids": []},
        ],
        "data/claims_dev.jsonl": [
            {
                "id": 3,
                "claim": "z",
                "evidence": {"7": [{"sentences": [1], "label": "CONTRADICT"}]},
                "cited_doc_ids": [7],
            }
        ],
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, rows in files.items():
            data = "\n".join(json.dumps(r) for r in rows).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def test_load_labelled_reads_claims_with_and_without_evidence(tmp_path, monkeypatch):
    make_archive(tmp_path / "data.tar.gz")
    monkeypatch.setattr(rag, "fetch", lambda url, path, md5: path)
    ids, titles, sentences, claims = rag.load_labelled(tmp_path)
    assert ids == [7] and titles == ["T"] and sentences == [["A one.", "B two."]]
    assert claims["train"] == [("x", {7: "SUPPORT"}), ("y", {})]
    assert claims["dev"] == [("z", {7: "CONTRADICT"})]


def test_claim_verdict():
    assert rag.claim_verdict({}) == "NOT ENOUGH INFO"
    assert rag.claim_verdict({1: "SUPPORT", 2: "SUPPORT", 3: "CONTRADICT"}) == "SUPPORT"
    assert rag.claim_verdict({1: "CONTRADICT"}) == "CONTRADICT"


def test_best_sentences_keep_the_order_of_the_abstract():
    assert rag.best_sentences([0.1, 0.9, 0.2, 0.8, 0.0], 2) == [1, 3]
    assert rag.best_sentences([1.0], 3) == [0]
    assert rag.premise("Title", ["a", "b", "c"], [0, 2]) == "Title. a c"


class Tokenizer:
    def __call__(self, premises, claims, **kwargs):
        return {"x": torch.tensor([[float(len(p))] for p in premises])}


class Model:
    class config:
        id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}  # noqa: RUF012

    def eval(self):
        return self

    def __call__(self, x):
        logits = torch.zeros(len(x), 3)
        logits[:, 1] = x[:, 0]  # the longer the premise, the likelier 'entailment' (column 1 in this model)

        class Out:
            pass

        out = Out()
        out.logits = logits
        return out


def test_reader_orders_its_columns_whatever_the_model_calls_them():
    reader = rag.Reader(Tokenizer(), Model())
    assert reader.columns == [1, 2, 0]
    p = reader(["short", "a much longer premise indeed"], "claim", batch=1)
    assert p.shape == (2, 3) and p.sum(1) == pytest.approx([1, 1])
    assert p[1, 0] > p[0, 0] and p[1, 0] > 0.99  # column 0 is now entailment
    assert reader([], "claim").shape == (0, 3)


def test_verdict_features_and_the_fitted_rule():
    probs = np.array([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])
    assert rag.verdict_features(probs, [2.0, 5.0]).tolist() == pytest.approx([0.7, 0.1, 5.0])
    assert rag.verdict_features(np.zeros((0, 3)), []).tolist() == [0.0, 0.0, 0.0]
    rng = np.random.default_rng(0)
    entail = np.c_[rng.uniform(0.7, 1, 40), rng.uniform(0, 0.2, 40), rng.normal(5, 1, 40)]
    contra = np.c_[rng.uniform(0, 0.2, 40), rng.uniform(0.7, 1, 40), rng.normal(5, 1, 40)]
    nothing = np.c_[rng.uniform(0, 0.2, 40), rng.uniform(0, 0.2, 40), rng.normal(-5, 1, 40)]
    x = np.vstack([entail, contra, nothing])
    y = ["SUPPORT"] * 40 + ["CONTRADICT"] * 40 + ["NOT ENOUGH INFO"] * 40
    model = rag.fit_verdict(x, y)
    assert (model.predict(x) == np.repeat([0, 1, 2], 40)).mean() > 0.95


def test_scores():
    assert rag.scores([0, 1, 2, 2], [0, 1, 2, 2]) == {"accuracy": 1.0, "macro F1": 1.0}
    s = rag.scores([0, 0, 1, 2], [0, 0, 0, 0])
    assert s["accuracy"] == 0.5 and s["macro F1"] == pytest.approx(2 / 9)  # only class 0 scores, F1 of 2/3
