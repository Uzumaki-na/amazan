"""Switch a local Qdrant alias after verification. Repeat with the old name to roll back."""

import argparse

from qdrant_client import QdrantClient, models

from core.adapters.qdrant_ann import verify_vectors


def promote(client, target, expected, alias="amazan-live", *, expected_previous=...):
    if expected <= 0 or target == alias:
        raise ValueError("Expected a nonempty physical collection")
    physical = {c.name for c in client.get_collections().collections}
    if alias in physical or target not in physical:
        raise ValueError("Expected a physical target and a separate alias")
    info = client.get_collection(target)
    if (
        info.status != models.CollectionStatus.GREEN
        or client.count(target, exact=True).count != expected
    ):
        raise ValueError("Collection is not green or its count differs from the manifest")
    verify_vectors(info.config.params.vectors, {"text_dense": 1024, "image": 512, "graph": 64})
    previous = next(
        (a.collection_name for a in client.get_aliases().aliases if a.alias_name == alias), None
    )
    if previous == target:
        return previous
    if expected_previous is not ... and previous != expected_previous:
        raise ValueError("Unexpected previous alias target")
    ops = []
    if previous:
        ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    ops.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=target, alias_name=alias)
        )
    )
    if not client.update_collection_aliases(change_aliases_operations=ops):
        raise RuntimeError("Alias update failed")
    if not any(
        a.alias_name == alias and a.collection_name == target for a in client.get_aliases().aliases
    ):
        raise RuntimeError("Promotion failed")
    return previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target")
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    client = QdrantClient(url="http://127.0.0.1:6333")
    print("Previous target", promote(client, args.target, args.expected))
