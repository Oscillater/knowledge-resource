from src.attribution.tune import grid_search
from src.data.schema import Citation, Sample


def _samples():
    return [
        Sample(
            sample_id="s1",
            question="q",
            gold_citations=[Citation(atom_id="a1", chunk_ids=["c1"])],
        ),
        Sample(
            sample_id="s2",
            question="q",
            gold_citations=[Citation(atom_id="a1", chunk_ids=["c2"])],
        ),
    ]


def _signals():
    # Strong signal on the gold chunk, weak signal on distractor.
    return {
        "s1": {
            "a1": {
                "c1": {"sim": 0.9, "nli": 0.9, "jsd": 0.9},
                "c9": {"sim": 0.05, "nli": 0.05, "jsd": 0.05},
            }
        },
        "s2": {
            "a1": {
                "c2": {"sim": 0.85, "nli": 0.85, "jsd": 0.85},
                "c9": {"sim": 0.02, "nli": 0.02, "jsd": 0.02},
            }
        },
    }


def test_grid_search_picks_perfect_threshold():
    res = grid_search(
        _samples(),
        _signals(),
        sim_grid=[0.5],
        nli_grid=[0.5],
        decision_grid=[0.3, 0.5, 0.7],
    )
    assert res.f1 > 0.99
    assert 0.3 <= res.decision_th <= 0.7
