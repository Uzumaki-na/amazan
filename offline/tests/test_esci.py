import numpy as np
import polars as pl
import pytest

from offline.stages.esci import evaluate, extract, verify


def fixture():
    examples = pl.DataFrame(
        [
            ("us", "test", 1, "red hat", "a", "I"),
            ("us", "test", 1, "red hat", "b", "E"),
            ("us", "test", 1, "red hat", "b", "E"),
            ("us", "train", 2, "hat", "a", "E"),
            ("us", "test", 2, "hat", "b", "I"),
            ("jp", "test", 3, "hat", "a", "I"),
            ("us", "test", 3, "hat", "b", "E"),
            ("us", "test", 3, "hat", "z", "I"),
        ],
        schema=["product_locale", "split", "query_id", "query", "product_id", "esci_label"],
        orient="row",
    )
    return examples, pl.DataFrame({"asin": ["a", "b"], "title": ["red hat box", "cap"]})


def test_closed_pool_has_only_unambiguous_judged_test_products():
    examples, products = fixture()
    rows, stats = extract(examples.reverse(), products)
    assert rows["product_id"].to_list() == ["a", "b"]
    assert stats["excluded_ambiguous_ids"] == 1 and stats["queries"] == 1
    report = evaluate(rows, [0.0, 1.0])
    assert report["bge"] == {"ndcg@10": 1.0, "exact@1": 1.0}
    assert report["token_coverage"]["ndcg@10"] == pytest.approx(1 / np.log2(3))
    assert report["ci95"][0] > 0
    with pytest.raises(ValueError):
        evaluate(rows, [np.nan, 1])


def test_conflicting_labels_and_bad_checksum_fail(tmp_path):
    examples, products = fixture()
    with pytest.raises(ValueError, match="Ambiguous"):
        extract(
            pl.concat([examples, examples.head(1).with_columns(esci_label=pl.lit("C"))]), products
        )
    path = tmp_path / "bad.parquet"
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="checksum"):
        verify(path, True)


def test_training_excludes_normalized_duplicates_and_uses_only_title_features():
    from offline.stages.esci_rank import features, separate

    train = pl.DataFrame({"query": ["RED-hat!", "other"]})
    test = pl.DataFrame({"query": ["red hat"]})
    assert separate(train, test)["query"].to_list() == ["other"]
    assert features("x-15", "X 15") != features("x-15", "X 18")
    assert np.isfinite(features("", "")).all()
