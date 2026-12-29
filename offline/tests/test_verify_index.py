from types import SimpleNamespace

import pytest
from qdrant_client import models

from offline.stages.verify_index import check_counts


def test_counts_reject_missing_named_vectors_and_incomplete_hnsw():
    info = SimpleNamespace(
        status=models.CollectionStatus.GREEN, payload_schema={"asin": {}}, indexed_vectors_count=299
    )
    counts = {"text_dense": 100, "graph": 100, "image": 99}

    def count(name, exact, count_filter=None):
        assert exact
        return SimpleNamespace(
            count=counts[count_filter.must[0].has_vector] if count_filter else 100
        )

    client = SimpleNamespace(get_collection=lambda name: info, count=count)
    stats = dict(
        collection="test",
        total_points=100,
        text_coverage=100,
        graph_coverage=100,
        image_coverage=99,
        payload_fields=["asin", "title"],
    )
    assert check_counts(client, stats)["coverage"] == counts
    info.indexed_vectors_count = 100
    with pytest.raises(ValueError, match="HNSW"):
        check_counts(client, stats)
    counts["graph"] = 99
    with pytest.raises(ValueError, match="coverage"):
        check_counts(client, stats)
