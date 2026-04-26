from src.data.schema import (
    AtomicFact,
    Chunk,
    Citation,
    Doc,
    Prediction,
    Sample,
    dump_jsonl,
    load_jsonl,
)


def test_round_trip(tmp_path):
    s = Sample(
        sample_id="s0",
        question="q",
        docs=[
            Doc(
                doc_id="d0",
                title="t",
                text="hello world",
                chunks=[Chunk(chunk_id="d0::c0", doc_id="d0", text="hello", span=(0, 5))],
            )
        ],
        answer="a",
        gold_citations=[Citation(chunk_ids=["d0::c0"], atom_id="a0", relation="quotation")],
    )
    p = tmp_path / "s.jsonl"
    n = dump_jsonl([s], p)
    assert n == 1
    loaded = load_jsonl(p, Sample)
    assert loaded[0].sample_id == "s0"
    assert loaded[0].docs[0].chunks[0].chunk_id == "d0::c0"


def test_prediction_and_atom():
    p = Prediction(
        sample_id="s0",
        predicted_citations=[Citation(chunk_ids=["c1"], atom_id="a0")],
        scores={"confidence": 0.8},
    )
    assert p.scores["confidence"] == 0.8
    af = AtomicFact(atom_id="a0", text="hello")
    assert af.atom_id == "a0"
