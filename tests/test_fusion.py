from src.attribution.fusion import DynamicFusion, FusionThresholds


def test_route_balanced_when_sim_high():
    f = DynamicFusion()
    score, route = f.fuse({"sim": 0.9, "nli": 0.1, "jsd": 0.1})
    assert route == "balanced"
    # balanced ≈ mean = (0.9 + 0.1 + 0.1)/3
    assert abs(score - (0.9 + 0.1 + 0.1) / 3) < 1e-6


def test_route_nli_dominant_when_sim_low_nli_high():
    f = DynamicFusion()
    score, route = f.fuse({"sim": 0.1, "nli": 0.9, "jsd": 0.1})
    assert route == "nli_dominant"
    # NLI weight is the largest contributor
    assert score > 0.5


def test_route_jsd_dominant_when_both_low():
    f = DynamicFusion()
    score, route = f.fuse({"sim": 0.1, "nli": 0.2, "jsd": 0.9})
    assert route == "jsd_dominant"
    assert score > 0.5


def test_thresholds_are_configurable():
    f = DynamicFusion(thresholds=FusionThresholds(sim_high=0.3, nli_high=0.3))
    _, route = f.fuse({"sim": 0.4, "nli": 0.0, "jsd": 0.0})
    assert route == "balanced"
