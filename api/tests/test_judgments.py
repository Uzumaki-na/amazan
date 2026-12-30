import pytest

from offline.stages.judgments import evaluate


def test_judgments_include_abstentions_and_avoid_shortlist_duplicates(api, tmp_path):
    cases = [
        {"id": "known", "request": {"query": "gloves"}, "relevant": ["P2"]},
        {"id": "unknown", "request": {"query": "no such item"}, "relevant": ["absent"]},
    ]
    result = evaluate(cases, api, tmp_path)["text"]
    assert result["ndcg@10"] == 0.5
    assert result["hit@1"] == 0.5
    assert result["confidence_curve"][13] == {"threshold": 0.65, "coverage": 0.5, "precision": 1}
    with pytest.raises(ValueError):
        evaluate(cases * 2, api, tmp_path)


def test_reviewed_no_match_counts_as_miss(api, tmp_path):
    cases = [{"id": "none", "request": {"query": "gloves"}, "relevant": [], "judged_empty": True}]
    result = evaluate(cases, api, tmp_path)["text"]
    assert result["hit@1"] == result["ndcg@10"] == 0


def test_calibration_files_and_overlap(api, tmp_path):
    import json

    pytest.importorskip("sklearn")
    from offline.stages.calibrate import run

    paths = []
    for i in range(2):
        cases = [
            {"id": f"g{i}", "request": {"query": f"gloves {i}"}, "relevant": ["P2"]},
            {"id": f"n{i}", "request": {"query": f"unknown {i}"}, "relevant": ["absent"]},
        ]
        path = tmp_path / f"cases{i}.jsonl"
        path.write_text(chr(10).join(json.dumps(c) for c in cases))
        paths.append(path)
    assert run(*paths, api)["text"]["test_count"] == 2
    with pytest.raises(ValueError, match="Overlapping"):
        run(paths[0], paths[0], api)
