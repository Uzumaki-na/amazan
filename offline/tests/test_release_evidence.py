"""Cheap checks of the published evidence. No corpus, server or accelerator required."""

import json
from pathlib import Path

import pytest

from core.partners import checksum

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf8"))


def test_partner_release_matches_checkpoint_and_disjoint_samples():
    report = read("partners")
    model = read("listwise")
    assert report["split"] == "test" and model["fit_split"] == "validation"
    hashes = report["sha256"]
    assert hashes["listwise.json"] == checksum(ROOT / "listwise.json")
    assert model["graph_sha256"] == hashes["training_graph"]
    assert model["inputs"].items() <= hashes.items()
    seen = set()
    for key, size in (("reference", 2000), ("replication", 8000)):
        cohort = report[key]
        path = ROOT / "samples" / f"{key}.txt"
        assert checksum(path) == cohort["query_sha256"]
        ids = path.read_text(encoding="utf8").splitlines()
        assert cohort["queries"] == len(ids) == len(set(ids)) == size
        assert seen.isdisjoint(ids)
        seen.update(ids)
        metrics = cohort["results"]
        delta = cohort["ndcg_delta"]["pairwise_unseen"]
        assert delta["mean"] == pytest.approx(
            metrics["listwise"]["ndcg@10"] - metrics["pairwise_unseen"]["ndcg@10"]
        )
        assert 0 < delta["ci95"][0] <= delta["mean"] <= delta["ci95"][1]
        assert metrics["listwise"]["recall@100"] > metrics["pairwise_unseen"]["recall@100"]
        assert sum(s["queries"] for s in cohort["degree_slices"].values()) == size


@pytest.mark.parametrize(
    "names",
    [
        ("pairwise", "listwise", "pairwise-warm", "listwise-warm"),
        ("unique-8", "unique-8-unbounded", "unique-lookup"),
        ("image",),
        ("repeated",),
    ],
)
def test_http_comparisons_use_same_cases_and_count_every_request(names):
    reports = [read(f"http-{name}") for name in names]
    assert len({r["sample_sha256"] for r in reports}) == 1
    for report in reports:
        levels = [1, 5, 10, 25, 50] if report["workload"] == "repeated" else [1, 5, 10]
        assert [run["concurrency"] for run in report["runs"]] == levels
        for run in report["runs"]:
            assert run["requests"] == run["successes"] == 100
            assert not run["errors"] and run["successful_rps"] > 0
            ms = run["success_ms"]
            assert 0 < ms["p50"] <= ms["p95"] <= ms["p99"]


def test_refit_and_compiled_index_match_evaluated_model():
    from core.partners import ROW
    from core.recommendations import POOL

    model = read("listwise")
    refit, build = read("partner-refit"), read("partner-build")
    assert refit["model_sha256"] == build["model_sha256"] == checksum(ROOT / "listwise.json")
    assert refit["reviews"] and refit["reviews"].items() <= model["inputs"].items()
    errors = refit["max_absolute_error"]
    assert set(errors) == {"mean", "scale", "losses", "parameters"}
    assert all(0 <= x <= refit["absolute_tolerance"] <= 1e-5 for x in errors.values())
    assert refit["identical_state"] == (max(errors.values()) == 0)
    assert build["limit"] == POOL and build["anchors"] > 0
    assert build["storage_bytes"] >= build["anchors"] * POOL * ROW.itemsize
    assert len(bytes.fromhex(build["table_sha256"])) == 32
    assert build["seconds"] > 0 and refit["seconds"] > 0


def test_history_excludes_old_samples_and_matches_model():
    report = read("history")
    path = ROOT / "samples/history.txt"
    ids = set(path.read_text().splitlines())
    assert len(ids) == report["queries"] == 10000 and checksum(path) == report["query_sha256"]
    assert report["model_sha256"] == checksum(ROOT / "listwise.json")
    assert report["edges_sha256"] == read("listwise")["inputs"]["edges-v2.parquet"]
    for key in ("reference", "replication"):
        assert ids.isdisjoint((ROOT / f"samples/{key}.txt").read_text().splitlines())
    r = report["results"]
    assert r["oracle_at_100"]["recall@100"] == r["refreshed"]["recall@100"]
    assert r["oracle_at_100"]["ndcg@10"] >= r["refreshed"]["ndcg@10"]
    assert report["ndcg_delta"]["frozen"]["mean"] == pytest.approx(
        r["refreshed"]["ndcg@10"] - r["frozen"]["ndcg@10"]
    )


def test_esci_same_judged_pools_and_verified_artifacts():
    from core.config.stage_models import _CHECKPOINT_SHA256
    from core.title_rank import MODEL
    from offline.stages.esci import SHA

    cross, trees = read("esci"), read("esci-rank")
    assert cross["checkpoint_sha256"] == _CHECKPOINT_SHA256["model.safetensors"]
    assert trees["model_sha256"] == checksum(MODEL)
    assert cross["sha256"] == trees["source_sha256"] == SHA
    assert cross["catalog_sha256"] == trees["catalog_sha256"]
    assert cross["counts"] == trees["counts"]
    assert cross["results"]["token_coverage"] == trees["results"]["token_coverage"]
    assert sum(x["count"] for x in cross["counts"]["labels"]) == cross["counts"]["scored_pairs"]

    repair = read("checkpoint-repair")
    assert repair["rejected_sha256"] != repair["verified_sha256"] == cross["checkpoint_sha256"]
    assert repair["verified_metrics"] == cross["results"]["bge"]
    assert repair["onnx"]["pearson_vs_fp32"] >= 0.99


def test_adaptive_evaluation_uses_locked_validation_policy_and_fresh_queries():
    report = read("adaptive")
    policy = read("partner-policy")
    assert report["split"] == "test" and policy["split"] == "validation"
    import hashlib

    raw = (ROOT / "partner-policy.json").read_bytes()
    assert b"\r" not in raw
    assert report["policy_sha256"] == checksum(ROOT / "partner-policy.json")
    if "original_crlf_sha256" in report:
        original = raw.replace(b"\n", b"\r\n")
        assert hashlib.sha256(original).hexdigest() == report["original_crlf_sha256"]
    assert policy["model_sha256"] == report["model_sha256"] == checksum(ROOT / "listwise.json")

    def sample_path(name):
        return ROOT / f"samples/{name}.txt"

    for name, data in (("adaptive", report), ("tune", policy)):
        assert checksum(sample_path(name)) == data["query_sha256"]
        assert len(set(sample_path(name).read_text().splitlines())) == data["queries"]
    ids = set(sample_path("adaptive").read_text().splitlines())
    for name in ("reference", "replication", "history", "tune"):
        assert ids.isdisjoint(sample_path(name).read_text().splitlines())
    assert sum(v["queries"] for v in report["degree_slices"].values()) == 15000
    for key, delta in report["ndcg_delta"].items():
        assert delta["mean"] == pytest.approx(
            report["results"]["adaptive"]["ndcg@10"] - report["results"][key]["ndcg@10"]
        )


def test_published_quality_floors():
    assert read("esci")["results"]["bge"]["ndcg@10"] >= 0.88
    assert read("fresh-lookup")["prefix"]["phrase"]["hit@10"] >= 0.95
    replication = read("partners")["replication"]["results"]["listwise"]
    assert replication["ndcg@10"] >= 0.041 and replication["recall@100"] >= 0.15
    adaptive = read("adaptive")["results"]["adaptive"]
    assert adaptive["ndcg@10"] >= 0.044 and adaptive["recall@100"] >= 0.16


def test_graph_snapshot():
    report = read("graph-release")
    assert report["points"] == 1356431 and report["verified_samples"] >= 256
    assert report["collection"] == "amazan-graph-" + report["sha256"][:16]
    assert len(bytes.fromhex(report["sha256"])) == 32


@pytest.mark.parametrize("name", ["soak", "soak-full-index"])
def test_mixed_load_budget(name):
    report = read(name)
    workers = {"listwise": 4, "pairwise": 1, "unique": 3, "image": 2}
    assert report["workers"] == workers and len(report["windows"]) >= 3
    for window in report["windows"]:
        assert window["seconds"] >= 45 and window["groups"].keys() == workers.keys()
        count = 0
        for k, g in window["groups"].items():
            assert not g["errors"]
            assert g["requests"] == g["successes"] == 8 * workers[k] * g["batches"] > 0
            assert 0 < g["worst_batch_p95_ms"] <= 5000
            count += g["successes"]
        assert (
            window["successful_rps"] == round(count / window["seconds"], 2)
            or abs(window["successful_rps"] - count / window["seconds"]) < 0.01
        )
        assert window["successful_rps"] >= 40


def test_retrieval_cohorts_and_validation_selection():
    report = read("learned-retrieval")
    seen = set()
    for name in ("tune", "adaptive", "history", "reference", "replication"):
        seen.update((ROOT / f"samples/{name}.txt").read_text().splitlines())
    candidates = ("ridge_low", "ridge_mid", "ridge_high")
    scores = report["validation"]["results"]
    chosen = max(candidates, key=lambda k: scores[k]["recall@100"])
    for split in ("validation", "test"):
        data = report[split]
        path = ROOT / f"samples/retrieval-{split}.txt"
        keys = path.read_text().splitlines()
        assert checksum(path) == data["query_sha256"]
        assert len(keys) == len(set(keys)) == 2000 and seen.isdisjoint(keys)
        seen.update(keys)
        slices = data["degree_slices"]
        assert slices["0"]["queries"] == 1000
        assert sum(v["queries"] for v in slices.values()) == 2000
        assert data["candidate"] == chosen
        assert data["joint_scoring_batch_p95_ms"] > 0
        for key, stats in data["results"].items():
            assert 0 <= stats["recall@10"] <= stats["recall@50"] <= stats["recall@100"] <= 1
            assert stats["ndcg@10"] == pytest.approx(
                sum(v["queries"] * v[key]["ndcg@10"] for v in slices.values()) / 2000
            )
    assert set(report["test"]["results"]) == {"wide", "text", "visual", chosen}


def test_full_index_matches_dvc_and_catalog():
    import yaml

    data = read("full-index")
    lock = yaml.safe_load((ROOT.parent / "dvc.lock").read_text(encoding="utf8"))
    (marker,) = lock["stages"]["build_index"]["outs"]
    assert marker["path"].endswith("/index-build.stats.json")
    assert marker["md5"] == data["stats_dvc_md5"]
    build = data["build"]
    assert data["collection"] == build["collection"]
    assert build["collection_status"] == "green"
    assert build["total_points"] == data["points"] == read("graph-release")["points"]
    assert data["sampled_products"] >= 256
    assert data["omitted_images_checked"] == build["partial_image_omitted"]
    assert data["coverage"] == {
        "text_dense": data["points"],
        "graph": data["points"],
        "image": data["points"] - data["omitted_images_checked"],
    }
    assert (
        0.99 * sum(data["coverage"].values())
        <= data["indexed_vectors"]
        <= sum(data["coverage"].values())
    )
    assert 0 < build["upload_seconds"] < build["wall_seconds"]


def test_snapshot_matches_verified_release():
    release = read("full-index")
    drill = read("recovery")
    assert drill["source"] == release["collection"] != drill["collection"]
    assert drill["live_alias_unchanged"] and drill["snapshot_bytes"] > 0
    assert len(bytes.fromhex(drill["snapshot_sha256"])) == 32
    for key in (
        "points",
        "coverage",
        "indexed_vectors",
        "sampled_products",
        "omitted_images_checked",
        "stats_sha256",
    ):
        assert drill[key] == release[key]


def test_coverage_evidence_pins_fit_manifest_and_disjoint_samples():
    report = read("coverage")
    model = read("listwise")
    assert report["model_sha256"] == checksum(ROOT / "listwise.json")
    assert report["fit_manifest_sha256"] == model["query_sha256"]
    assert report["edges_sha256"] == model["inputs"]["edges-v2.parquet"]
    sample_path = ROOT / "samples/coverage.txt"
    assert checksum(sample_path) == report["query_sha256"]
    ids = set(sample_path.read_text(encoding="utf8").splitlines())
    assert len(ids) == report["queries"] == 5000
    for name in (
        "reference",
        "replication",
        "history",
        "tune",
        "adaptive",
        "retrieval-validation",
        "retrieval-test",
    ):
        assert ids.isdisjoint(
            (ROOT / f"samples/{name}.txt").read_text(encoding="utf8").splitlines()
        )


def test_public_esci_evidence_pins_both_files_and_model():
    from core.title_rank import MODEL
    from offline.stages.esci import SHA

    report = read("esci-public")
    assert report["examples_sha256"] == SHA
    assert len(bytes.fromhex(report["products_sha256"])) == 32
    assert report["model_sha256"] == checksum(MODEL)
    assert sum(x["count"] for x in report["counts"]["labels"]) == report["counts"]["scored_pairs"]
    delta = report["results"]["paired_ndcg_delta"]
    lo, hi = report["results"]["ci95"]
    assert 0 < lo <= delta <= hi


def test_reproduction_helpers_fail_closed(tmp_path):
    import importlib.util

    from offline.stages.partner_metrics import load_fit_exclusions

    missing = tmp_path / "missing-fit.txt"
    with pytest.raises(FileNotFoundError):
        load_fit_exclusions(missing, "0" * 64)

    bad_fit = tmp_path / "bad-fit.txt"
    bad_fit.write_text("B0001\n", encoding="utf8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_fit_exclusions(bad_fit, "0" * 64)

    good_fit = tmp_path / "good-fit.txt"
    good_fit.write_text("B0001\nB0002\n", encoding="utf8")
    ids, digest = load_fit_exclusions(good_fit, checksum(good_fit))
    assert ids == {"B0001", "B0002"} and digest == checksum(good_fit)

    spec = importlib.util.spec_from_file_location(
        "repro_esci", ROOT.parent / "scripts/repro_esci.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(bytes.fromhex(mod.PRODUCTS_SHA)) == 32
    bad_parquet = tmp_path / "products.parquet"
    bad_parquet.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        mod._download(mod.PRODUCTS_URL, bad_parquet, mod.PRODUCTS_SHA)
