"""Tests for the TROVE dataset adapter."""

from __future__ import annotations

from src.data.trove import _RELATION_MAP, parse_trove_record


def _trove_row():
    """Synthetic TROVE eval row matching the format from Part4_evaluation_data."""
    return {
        "id": "trove-sample-1",
        "target_id": 0,
        "target_sent": '"Bunk\'d" was renewed for a third season by Disney Channel on August 31, 2017.',
        "prompt_global": (
            "Target Sentence: ...\n"
            "Candidate Sentence [0-0]: The series was renewed for a third season by Disney Channel on August 31, 2017.\n"
            "Candidate Sentence [0-1]: On June 1, 2018, it was announced that Peyton List would return.\n"
            "Candidate Sentence [0-2]: The third season premiered on Disney Channel on June 18, 2018.\n"
            "Candidate Sentence [1-0]: Some unrelated multi-doc filler sentence."
        ),
        "ground_truth_global": {
            "0-0": "Quotation",
            "0-2": "Compression",
            "1-0": "Inference",
        },
        "global2local_id": {"0-0": "1", "0-1": "2", "0-2": "3", "1-0": "4"},
        "Candidate Relationship Sets": ["Quotation", "Compression", "Inference"],
    }


def test_parse_trove_record_basic():
    s = parse_trove_record(_trove_row(), lang="en")
    assert s.sample_id == "trove-sample-1"
    # 2 docs: doc_id "0" with 3 sentences, doc_id "1" with 1 sentence
    assert {d.doc_id for d in s.docs} == {"0", "1"}
    by_doc = {d.doc_id: d for d in s.docs}
    assert len(by_doc["0"].chunks) == 3
    assert len(by_doc["1"].chunks) == 1
    # Chunk ids carry the trove:: prefix and round-trip the doc-sent key
    all_ids = {ch.chunk_id for d in s.docs for ch in d.chunks}
    assert "trove::0-0" in all_ids
    assert "trove::1-0" in all_ids


def test_parse_trove_record_gold_relation_mapping():
    s = parse_trove_record(_trove_row(), lang="en")
    # 3 gold citations, each with the right relation
    rels_by_key = {}
    for c in s.gold_citations:
        for cid in c.chunk_ids:
            rels_by_key[cid] = c.relation
    assert rels_by_key["trove::0-0"] == "quotation"
    assert rels_by_key["trove::0-2"] == "compression"
    assert rels_by_key["trove::1-0"] == "inference"


def test_parse_trove_record_meta_carries_difficulty():
    s = parse_trove_record(_trove_row(), lang="en", doc_kind="multi", scenario="MultiNews")
    # difficulty=trove drops these into a separate bucket from "lbc"/"synonym"/etc.
    assert s.meta["difficulty"] == "trove"
    assert s.meta["dataset"] == "trove"
    assert s.meta["language"] == "en"
    assert s.meta["doc_kind"] == "multi"
    assert s.meta["scenario"] == "MultiNews"


def test_parse_trove_record_skips_unknown_relation():
    row = _trove_row()
    row["ground_truth_global"]["0-1"] = "WeirdNewLabel"
    s = parse_trove_record(row, lang="en")
    # Unknown label dropped; 3 mapped + 0 unknown = 3 gold citations.
    assert len(s.gold_citations) == 3


def test_negation_folds_into_inference():
    row = _trove_row()
    row["ground_truth_global"] = {"0-0": "Negation"}
    s = parse_trove_record(row, lang="en")
    assert s.gold_citations[0].relation == "inference"


def test_parse_trove_record_falls_back_to_candidate_text():
    """When prompt_global is missing, candidates come from `Candidate Text`."""
    row = {
        "id": "fallback-1",
        "target_sent": "x",
        "ground_truth_global": {"5-2": "Quotation"},
        "Candidate Text": [
            {
                "Doc_ID": "5",
                "Original Sentence": [
                    {"Critical Sentence": "hello world", "Sent_ID": "2"},
                ],
            }
        ],
    }
    s = parse_trove_record(row, lang="en")
    assert len(s.docs) == 1
    assert s.docs[0].chunks[0].chunk_id == "trove::5-2"
    assert s.docs[0].chunks[0].text == "hello world"
    assert s.gold_citations[0].chunk_ids == ["trove::5-2"]


def test_parse_trove_record_empty_candidates_does_not_crash():
    row = {"id": "empty-1", "target_sent": "x", "ground_truth_global": {}}
    s = parse_trove_record(row, lang="en")
    assert s.docs == []
    assert s.gold_citations == []
    assert s.meta["empty_candidates"] is True


def test_relation_map_keys_match_trove_labels():
    # All 4 TROVE labels covered; values are valid internal Relation literals.
    assert set(_RELATION_MAP.keys()) == {"Quotation", "Compression", "Inference", "Negation"}
    assert set(_RELATION_MAP.values()) <= {"quotation", "compression", "inference"}
