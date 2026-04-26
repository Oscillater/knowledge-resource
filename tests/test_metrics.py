from src.data.schema import Citation, Prediction, Sample
from src.eval.metrics import citation_prf, trust_classification_acc


def _gold(sid, chunks, atom="a0"):
    return Sample(
        sample_id=sid,
        question="",
        answer="",
        gold_citations=[Citation(chunk_ids=chunks, atom_id=atom, relation="quotation")],
    )


def _pred(sid, chunks, atom="a0", conf=0.9):
    return Prediction(
        sample_id=sid,
        predicted_citations=[Citation(chunk_ids=chunks, atom_id=atom, relation="quotation")],
        scores={"confidence": conf},
    )


def test_perfect_match():
    g = [_gold("s1", ["c1", "c2"])]
    p = [_pred("s1", ["c1", "c2"])]
    m = citation_prf(p, g, level="sentence")
    assert m["f1"] == 1.0
    m_atom = citation_prf(p, g, level="atom")
    assert m_atom["f1"] == 1.0


def test_all_wrong():
    g = [_gold("s1", ["c1"])]
    p = [_pred("s1", ["c2"])]
    m = citation_prf(p, g, level="sentence")
    assert m["f1"] == 0.0


def test_partial_credit():
    g = [_gold("s1", ["c1", "c2"])]
    p = [_pred("s1", ["c1"])]
    m = citation_prf(p, g, level="sentence")
    assert m["precision"] == 1.0
    assert m["recall"] == 0.5
    assert 0 < m["f1"] < 1


def test_trust_buckets():
    g = [_gold("s1", ["c1", "c2"]), _gold("s2", ["c3"])]
    p = [_pred("s1", ["c1", "c2"], conf=0.9), _pred("s2", ["c4"], conf=0.1)]
    m = trust_classification_acc(p, g)
    # s1: pred strong, gold strong → correct; s2: pred unsupported, gold unsupported → correct
    assert m["accuracy"] == 1.0
