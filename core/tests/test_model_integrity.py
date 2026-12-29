import hashlib

import pytest

from core.config import stage_models


def test_invalid_local_checkpoint_is_rejected_before_loading(tmp_path, monkeypatch):
    repo = "BAAI/bge-reranker-v2-m3"
    path = tmp_path / "model.safetensors"
    digest = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setitem(stage_models._CHECKPOINT_SHA256, path.name, digest)
    with pytest.raises(RuntimeError, match="stage_models"):
        stage_models.verify_reranker(tmp_path, repo)
    path.write_bytes(b"good")
    assert stage_models.verify_reranker(tmp_path, repo) == digest
    path.write_bytes(b"oops")
    with pytest.raises(RuntimeError, match="mismatched"):
        stage_models.verify_reranker(tmp_path, repo)
    assert stage_models.verify_reranker(tmp_path, "custom") is None
